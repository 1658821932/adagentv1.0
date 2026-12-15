#!/usr/bin/env python3
"""Scheme A: Barrier-free streaming per-trajectory pipeline (1 or more source tokens).

Decouples the upfront stage (Tool 01 analysis + Tool 03 retrieval + optional retry)
from downstream per-candidate execution:
  - Tool 04 (parallel workers, key-slot rotated) emits each `ready` plan immediately
    into the Tool 05 queue (zero waiting for slow siblings).
  - Tool 05 (3 parallel workers pinned to API key slots) emits each completed edit
    immediately into the Tool 06 WorldEngine queue without cancelling slow siblings.
  - Tool 06 (WorldEngine queue; non-failures skip 8192-vocab scoring automatically)
    verifies PDM + solvability; failures trigger at most `max_refines` (default 1)
    targeted refinement re-queued to Tool 05, while qualified failures run Tool 07
    and record into scene_experience + used_base_scenes.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
import inspect
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import sys
import tempfile
import threading
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent import prewarm
from api_config import get_profile, resolve_profile_api_keys
from common.api_key_lease import (
    LEASE_DIR_ENV,
    LEASE_PER_KEY_ENV,
    LEASE_SLOTS_ENV,
    QUOTA_ERROR_MARKERS,
    is_quota_or_balance_error,
)
from common.api_profiles import profile_argument
from common.scene_catalog import derive_query_profile
from common.scene_experience import record_success, record_tool05_failure
from common.trajectory_memory import query_attack_memory, record_attack_episode
from common.scene_pool import (
    DEDUP_SCOPE_ENV_VAR,
    EXCLUDE_ENV_VAR,
    MAX_USES_PER_BASE_ENV_VAR,
    PDM_THRESHOLD_ENV_VAR,
    get_pdm_failure_threshold,
    record_used_scene_token,
    resolve_dedup_scope,
    resolve_max_uses_per_base_scene,
)
from mcp_servers.process import ProcessCancelled
from mcp_servers.scene_editing.adapter.service import EditingError, _run_single_attack_rank
from mcp_servers.worldengine.adapter.client import prewarm_slot_context
from tools.registry import call_tool

_BALANCE_ERROR_MARKERS = QUOTA_ERROR_MARKERS


def _is_balance_error(err: Any) -> bool:
    if err is None:
        return False
    if isinstance(err, BaseException):
        return is_quota_or_balance_error(err)
    if isinstance(err, str):
        text = err.lower()
    else:
        try:
            text = json.dumps(err, ensure_ascii=False, default=str).lower()
        except Exception:
            text = str(err).lower()
    return any(marker in text for marker in _BALANCE_ERROR_MARKERS)


def _effective_cpu_count() -> int:
    """Return effective CPU count honoring Linux cgroup v2/v1 CPU quotas and affinity."""
    try:
        count = len(os.sched_getaffinity(0))
    except Exception:
        count = os.cpu_count() or 8
    try:
        parts = Path("/sys/fs/cgroup/cpu.max").read_text(encoding="utf-8").strip().split()
        if len(parts) >= 2 and parts[0] != "max":
            quota, period = int(parts[0]), int(parts[1])
            if quota > 0 and period > 0:
                count = min(count, max(1, quota // period))
    except Exception:
        pass
    try:
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text(encoding="utf-8").strip())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text(encoding="utf-8").strip())
        if quota > 0 and period > 0:
            count = min(count, max(1, quota // period))
    except Exception:
        pass
    return max(1, int(count))


def classify_pdm_tier(pdm_score: float | None) -> str:
    """Bucket verified trajectories by closed-loop PDMS for downstream curriculum/weighted RLFT."""
    if pdm_score is None:
        return "unknown"
    val = float(pdm_score)
    if val <= 0.0:
        return "hard_0"
    if val < 0.5:
        return "nearmiss_lt05"
    if val < 0.75:
        return "freeze_lt075"
    return "yield_ge075"


MAP_LABELS = {
    "straight_road": "城市直路",
    "curve": "弯道",
    "t_junction": "丁字路口",
    "cross_intersection": "十字路口",
    "merge": "汇流道路",
    "roundabout": "环岛路口",
}


class _KeyLeasePool:
    """Dynamic per-API-key lease pool with priority for downstream stages (e.g. Tool 05 > Tool 04)."""

    def __init__(self, num_keys: int, per_key_limit: int = 1):
        self.num_keys = max(1, int(num_keys))
        self.per_key_limit = max(0, int(per_key_limit))
        self._in_flight = [0] * self.num_keys
        self._waiting_high = 0
        self._cond = threading.Condition()

    @contextmanager
    def acquire(self, *, high_priority: bool = False):
        if self.per_key_limit <= 0:
            yield 0
            return
        with self._cond:
            if high_priority:
                self._waiting_high += 1
            try:
                while True:
                    best_slot = min(range(self.num_keys), key=lambda i: self._in_flight[i])
                    can_take = self._in_flight[best_slot] < self.per_key_limit
                    if can_take and (high_priority or self._waiting_high == 0):
                        self._in_flight[best_slot] += 1
                        slot = best_slot
                        break
                    self._cond.wait(timeout=0.5)
            finally:
                if high_priority:
                    self._waiting_high -= 1
        try:
            yield slot
        finally:
            with self._cond:
                self._in_flight[slot] -= 1
                self._cond.notify_all()


def _detect_api_key_count(default: int = 3) -> int:
    try:
        prof = get_profile(profile_argument("edit_planner"), require_key=False)
        keys = resolve_profile_api_keys(prof)
        if keys:
            return len(keys)
    except Exception:
        pass
    return max(1, int(default))
MANEUVER_LABELS = {
    "straight": "自车直行",
    "left_turn": "自车左转",
    "right_turn": "自车右转",
    "curve_left": "自车左弯行驶",
    "curve_right": "自车右弯行驶",
    "stopped": "自车缓行",
}


@dataclass
class _Tool04Task:
    source_token: str
    simulation: str
    retrieval_round: int
    candidate_rank: int
    base_token: str
    scene_id: str
    single_retrieval_payload: dict[str, Any]
    t1_ref: str
    t1_result: dict[str, Any]
    query_profile: dict[str, Any]


@dataclass
class _Tool05Task:
    source_token: str
    simulation: str
    candidate_rank: int
    base_token: str
    scene_id: str
    attack_args: dict[str, Any]
    t1_result: dict[str, Any]
    query_profile: dict[str, Any]
    attempt: int = 0
    trajectory_key: str = ""
    injected_rule_ids: list[str] = field(default_factory=list)
    branch_id: str | None = None
    cand_key: str = ""
    mcts_state_path: str | None = None
    mcts_grace_s: float = 120.0


@dataclass
class _Tool06Task:
    source_token: str
    simulation: str
    candidate_rank: int
    base_token: str
    scene_id: str
    base_attack_input: dict[str, Any]
    t5_result: dict[str, Any]
    t1_result: dict[str, Any]
    query_profile: dict[str, Any]
    attempt: int = 0
    trajectory_key: str = ""
    injected_rule_ids: list[str] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    branch_id: str | None = None
    cand_key: str = ""


def _call_tool01(payload: dict[str, Any]) -> dict[str, Any]:
    return call_tool("failure_analyzer", payload)


def _call_tool03(payload: dict[str, Any]) -> dict[str, Any]:
    return call_tool("video_retriever", payload)


def _call_tool04(payload: dict[str, Any], *, key_slot: int) -> dict[str, Any]:
    return call_tool("edit_planner", {**payload, "_key_slot": int(key_slot)})


def _call_tool05(
    attack_args: dict[str, Any],
    *,
    session_suffix: str,
    key_slot: int,
    cancel_event: threading.Event | None = None,
    mcts_state_path: str | None = None,
) -> dict[str, Any]:
    try:
        res = _run_single_attack_rank(
            attack_args,
            session_suffix=session_suffix,
            key_slot=int(key_slot),
            cancel_event=cancel_event,
            mcts_state_path=mcts_state_path,
        )
        return {"status": "success", "tool": "attack_vehicle_editor", "result": res}
    except ProcessCancelled:
        return {
            "status": "cancelled",
            "tool": "attack_vehicle_editor",
            "result": {
                "status": "cancelled",
                "stop_reason": "quota_reached_cancelled",
                "reason": "Cancelled because token or global trajectory quota was reached.",
            },
        }
    except EditingError as error:
        details = getattr(error, "details", {})
        return {
            "status": "error",
            "tool": "attack_vehicle_editor",
            "error": {**(details if isinstance(details, dict) else {}), "type": error.code, "message": str(error)},
        }
    except Exception as exc:
        return {
            "status": "error",
            "tool": "attack_vehicle_editor",
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }


def _call_tool06(payload: dict[str, Any]) -> dict[str, Any]:
    return call_tool("policy_runner", payload)


def _call_tool07(payload: dict[str, Any]) -> dict[str, Any]:
    return call_tool("failure_case_filter", payload)


def _clamp_speed(val: float, lo: float = 2.5, hi: float = 12.5) -> float:
    return round(max(lo, min(hi, float(val))), 2)


def build_compact_requirement(failure_analysis: dict[str, Any], *, operation: str = "add_vehicle") -> str:
    qp = derive_query_profile(failure_analysis, {"operation": operation} if operation == "edit_existing" else None)
    fa = failure_analysis.get("result") if isinstance(failure_analysis.get("result"), dict) else failure_analysis
    weather = (fa.get("environment") or {}).get("weather")
    w_txt = {"clear": "晴天", "cloudy": "多云", "rainy": "雨天", "foggy": "雾天", "snowy": "雪天"}.get(weather, "白天")
    map_ctx = qp.get("map_context") or ""
    role = qp.get("conflict_role") or ""
    side = qp.get("conflict_side") or ""
    e_txt = MANEUVER_LABELS.get(qp.get("ego_maneuver") or "", "自车行驶")

    if operation == "edit_existing":
        if role == "oncoming":
            m_txt = "无隔离双向直路" if map_ctx == "straight_road" else f"无隔离双向{MAP_LABELS.get(map_ctx, '道路')}"
            space_txt = "对向车道有真实来车"
        elif role == "adjacent_cut_in":
            base_m = "直路" if map_ctx == "straight_road" else MAP_LABELS.get(map_ctx, "道路")
            m_txt = f"同向多车道{base_m}"
            side_txt = {"left": "左侧", "right": "右侧"}.get(side, "相邻")
            space_txt = f"{side_txt}同向邻道有行驶车辆"
        elif role == "crossing":
            m_txt = MAP_LABELS.get(map_ctx, "交叉路口")
            space_txt = "路口横向有行驶车辆"
        elif role == "lead_vehicle":
            m_txt = MAP_LABELS.get(map_ctx, "城市直路")
            space_txt = "前方同向车道有真实前车"
        elif role == "stationary":
            m_txt = MAP_LABELS.get(map_ctx, "城市道路")
            space_txt = "前方车道有停放车辆"
        else:
            m_txt = MAP_LABELS.get(map_ctx, "城市道路")
            space_txt = "前方有真实周边车辆"
        return f"{w_txt}{m_txt}，{e_txt}，{space_txt}"[:55]

    if role == "oncoming":
        m_txt = "无隔离双向直路" if map_ctx == "straight_road" else f"无隔离双向{MAP_LABELS.get(map_ctx, '道路')}"
        space_txt = "对向车道空旷"
    elif role == "adjacent_cut_in":
        base_m = "直路" if map_ctx == "straight_road" else MAP_LABELS.get(map_ctx, "道路")
        m_txt = f"同向多车道{base_m}"
        side_txt = {"left": "左侧", "right": "右侧"}.get(side, "相邻")
        space_txt = f"{side_txt}同向邻道空旷"
    elif role == "crossing":
        m_txt = MAP_LABELS.get(map_ctx, "交叉路口")
        space_txt = "横向支路视野清晰"
    elif role == "lead_vehicle":
        m_txt = MAP_LABELS.get(map_ctx, "城市直路")
        space_txt = "前方同向车道空旷"
    elif role == "stationary":
        m_txt = MAP_LABELS.get(map_ctx, "城市道路")
        space_txt = "前方车道开阔"
    else:
        m_txt = MAP_LABELS.get(map_ctx, "城市道路")
        space_txt = "前方车道空旷" if qp.get("need_clear_space") else "视野清晰"
    return f"{w_txt}{m_txt}，{e_txt}，{space_txt}"[:55]


def build_retry_requirement(
    failure_analysis: dict[str, Any],
    suggestions: list[str],
    *,
    operation: str = "add_vehicle",
) -> str:
    for sug in suggestions:
        clean = str(sug or "").strip().replace("\n", " ")
        if clean:
            return clean[:55]
    qp = derive_query_profile(failure_analysis, {"operation": operation} if operation == "edit_existing" else None)
    role = qp.get("conflict_role") or ""
    m_txt = MAP_LABELS.get(qp.get("map_context") or "", "城市道路")
    e_txt = MANEUVER_LABELS.get(qp.get("ego_maneuver") or "", "自车直行")
    if operation == "edit_existing":
        if role == "adjacent_cut_in":
            return f"白天同向双车道{m_txt}，{e_txt}，邻道有车"[:55]
        if role == "oncoming":
            return f"白天双向{m_txt}，{e_txt}，对向有行驶来车"[:55]
        return f"白天{m_txt}，{e_txt}，前方有行驶前车"[:55]
    if role == "adjacent_cut_in":
        return f"白天同向双车道{m_txt}，{e_txt}，无物理隔离"[:55]
    if role == "oncoming":
        return f"白天双向{m_txt}，{e_txt}，无中央隔离"[:55]
    return f"白天{m_txt}，{e_txt}，视野清晰"[:55]


def _single_candidate_retrieval_envelope(t3_envelope: dict[str, Any], rank: int) -> tuple[dict[str, Any], dict[str, Any]] | None:
    res = t3_envelope.get("result") or {}
    if rank == 1:
        ref = res.get("scene_ref")
        if not isinstance(ref, dict):
            return None
        single_res = {
            **res,
            "alternatives": [],
        }
    else:
        alt = next((a for a in (res.get("alternatives") or []) if isinstance(a, dict) and a.get("rank") == rank), None)
        if not isinstance(alt, dict) or not isinstance(alt.get("scene_ref"), dict):
            return None
        ref = alt["scene_ref"]
        single_res = {
            **res,
            "video_path": alt.get("video_path") or res.get("video_path"),
            "match_score": alt.get("match_score", res.get("match_score")),
            "source_file": alt.get("source_file") or res.get("source_file"),
            "source_segment": alt.get("source_segment", res.get("source_segment")),
            "scene_ref": ref,
            "catalog_summary": alt.get("catalog_summary"),
            "alternatives": [],
        }
    return {
        "status": "success",
        "tool": t3_envelope.get("tool") or "video_retriever",
        "result": single_res,
    }, ref


def _extract_t6_metrics(t6_result: dict[str, Any], base_token: str) -> tuple[float | None, float | None, bool | None, int | None]:
    sub = t6_result.get("pdm_subscores") or {}
    scenes = sub.get("scenes") if isinstance(sub.get("scenes"), dict) else {}
    pdm_score: float | None = None
    first_vstep: float | None = None
    for key, row in scenes.items():
        if not isinstance(row, dict):
            continue
        if str(key).strip().split("-")[-1] == base_token:
            sc = row.get("score")
            vs = row.get("first_violation_step")
            pdm_score = float(sc) if isinstance(sc, (int, float)) else None
            first_vstep = float(vs) if isinstance(vs, (int, float)) else None
            break
    if pdm_score is None and isinstance(sub.get("overall_average"), dict):
        avg = sub["overall_average"]
        if isinstance(avg.get("score"), (int, float)):
            pdm_score = float(avg["score"])
        if isinstance(avg.get("first_violation_step"), (int, float)):
            first_vstep = float(avg["first_violation_step"])

    rlft_report = t6_result.get("rlft_data_report") if isinstance(t6_result.get("rlft_data_report"), dict) else {}
    solv_map = rlft_report.get("vocab_solvability") if isinstance(rlft_report.get("vocab_solvability"), dict) else {}
    sol_entry = solv_map.get(base_token)
    if not isinstance(sol_entry, dict) and len(solv_map) == 1:
        sol_entry = next(iter(solv_map.values()))
    solvable: bool | None = sol_entry.get("solvable") if isinstance(sol_entry, dict) and "solvable" in sol_entry else None
    max_safe = sol_entry.get("max_safe_vocab_count") if isinstance(sol_entry, dict) else None
    max_safe_int = int(max_safe) if isinstance(max_safe, (int, float)) else None
    return pdm_score, first_vstep, solvable, max_safe_int


def _extract_previous_valid_initial_state(t5_result: dict[str, Any] | None) -> dict[str, Any] | None:
    """Read attempt=0's verified legal object-selection spawn so refinement can reuse it."""
    if not isinstance(t5_result, dict):
        return None
    target: dict[str, Any] | None = None
    run_dir_raw = t5_result.get("run_dir")
    if isinstance(run_dir_raw, str) and run_dir_raw.strip():
        run_dir = Path(run_dir_raw)
        for rel in (
            "output/attack/object_selection/output.json",
            "attack/object_selection/output.json",
            "object_selection/output.json",
        ):
            sel_path = run_dir / rel
            if sel_path.is_file():
                try:
                    sel = json.loads(sel_path.read_text(encoding="utf-8"))
                    if isinstance(sel, dict) and sel.get("status") == "completed" and isinstance(sel.get("target"), dict):
                        target = sel["target"]
                        break
                except (OSError, json.JSONDecodeError):
                    pass
    if target is None and isinstance(t5_result.get("initial_state"), dict):
        target = {
            "operation": t5_result.get("operation") or "add_vehicle",
            "initial_state": t5_result["initial_state"],
            "initial_speed_mps": t5_result.get("initial_speed_mps"),
            "asset_id": t5_result.get("asset_id"),
            "track_id": t5_result.get("target_track"),
        }
    if not isinstance(target, dict):
        return None
    op = str(target.get("operation") or t5_result.get("operation") or "").strip()
    if op == "add_vehicle":
        init = target.get("initial_state")
        if not isinstance(init, dict):
            return None
        x_m, y_m, yaw_rad = init.get("x_m"), init.get("y_m"), init.get("yaw_rad")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (x_m, y_m, yaw_rad)):
            return None
        out: dict[str, Any] = {
            "operation": "add_vehicle",
            "x_m": round(float(x_m), 3),
            "y_m": round(float(y_m), 3),
            "yaw_rad": round(float(yaw_rad), 4),
        }
        spd = target.get("initial_speed_mps")
        if isinstance(spd, (int, float)) and not isinstance(spd, bool):
            out["initial_speed_mps"] = round(float(spd), 2)
        if target.get("asset_id"):
            out["asset_id"] = str(target["asset_id"])
        if isinstance(target.get("spawn_auto_snapped"), dict):
            out["spawn_auto_snapped"] = target["spawn_auto_snapped"]
        return out
    if op == "edit_existing":
        tid = target.get("track_id") or t5_result.get("target_track")
        if tid:
            return {"operation": "edit_existing", "track_id": str(tid)}
    return None


def _recorded_base_ego_kinematics(scene_ref: Any) -> tuple[float | None, float | None]:
    """Return `(speed_15s_mps, abs_yaw_change_4s_deg)` from base scene `frames.json` in pure Python."""
    import math
    if not isinstance(scene_ref, dict):
        return None, None
    fp_raw = scene_ref.get("frames_path")
    if not isinstance(fp_raw, str) or not fp_raw.strip():
        return None, None
    fp = Path(fp_raw)
    if not fp.is_file():
        return None, None
    try:
        frames = json.loads(fp.read_text(encoding="utf-8"))
        if not isinstance(frames, list) or len(frames) < 4:
            return None, None
        f2, f3 = frames[2], frames[3]
        p2 = f2.get("ego2global_translation") or [f2["ego2global"][0][3], f2["ego2global"][1][3]]
        p3 = f3.get("ego2global_translation") or [f3["ego2global"][0][3], f3["ego2global"][1][3]]
        dt = max(0.1, (float(f3["timestamp"]) - float(f2["timestamp"])) / 1e6)
        dist = ((float(p3[0]) - float(p2[0])) ** 2 + (float(p3[1]) - float(p2[1])) ** 2) ** 0.5
        speed_15s = round(dist / dt, 2)

        # Measure cumulative unwrapped yaw span over the first ~4.0s (frames 0..8) to detect sharp turns.
        yaws: list[float] = []
        for fr in frames[:min(9, len(frames))]:
            e2g = fr.get("ego2global")
            if isinstance(e2g, list) and len(e2g) >= 2:
                yaws.append(math.atan2(float(e2g[1][0]), float(e2g[0][0])))
        yaw_span_deg: float | None = None
        if len(yaws) >= 2:
            unwrapped = [yaws[0]]
            for y in yaws[1:]:
                dy = math.atan2(math.sin(y - unwrapped[-1]), math.cos(y - unwrapped[-1]))
                unwrapped.append(unwrapped[-1] + dy)
            yaw_span_deg = round(math.degrees(max(unwrapped) - min(unwrapped)), 1)
        return speed_15s, yaw_span_deg
    except Exception:
        return None, None


def _recorded_base_ego_speed_15s(scene_ref: Any) -> float | None:
    """Compute recorded base-scene ego speed near t=1.5s (frames 2->3) in pure Python."""
    speed_15s, _ = _recorded_base_ego_kinematics(scene_ref)
    return speed_15s


def _check_target_interaction_relevance(
    t6_result: dict[str, Any],
    *,
    operation: str | None,
    failure_driver: str | None = None,
    pdm_score: float | None = None,
    max_clearance_m: float | None = None,
) -> tuple[bool, str | None, float | None]:
    """Verify multi-vehicle closed-loop failure actually involved target contact (for hard_0) or close near-miss."""
    if failure_driver in ("departure_ego_only", "collision_non_vehicle"):
        return True, None, None
    if operation not in ("add_vehicle", "edit_existing"):
        return True, None, None
    creport = t6_result.get("collision_report") if isinstance(t6_result.get("collision_report"), dict) else None
    if not creport:
        return True, None, None
    target_hit = creport.get("target_collision_detected")
    min_clr = creport.get("min_target_clearance_m")
    clr_val = float(min_clr) if isinstance(min_clr, (int, float)) and not isinstance(min_clr, bool) else None
    if target_hit is True:
        return True, None, clr_val
    require_hit_hard0 = (os.getenv("ADAGENT_REQUIRE_TARGET_HIT_ON_HARD0") or "true").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    if target_hit is False and require_hit_hard0 and pdm_score is not None and float(pdm_score) <= 0.0:
        return False, "non_target_collision_or_offroad", clr_val
    if clr_val is None:
        return True, None, None
    if max_clearance_m is None:
        raw_lim = (os.getenv("ADAGENT_MAX_TARGET_CLEARANCE_M") or "5.0").strip()
        try:
            max_clearance_m = max(1.0, float(raw_lim))
        except ValueError:
            max_clearance_m = 5.0
    if clr_val <= max_clearance_m:
        return True, None, clr_val
    return False, "unrelated_ego_offroad", clr_val


def apply_memory_and_speed_priors_to_attack_input(
    attack_input: dict[str, Any],
    *,
    source_token: str,
    base_token: str,
    query_profile: dict[str, Any],
    t1_result: dict[str, Any],
    base_ego_speed_mps: float | None = None,
    base_ego_yaw_change_deg: float | None = None,
    memory_path: str | Path | None = None,
) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    """Apply Phase-1 soft tactical memory hints and curve-aware automatic a0 ego speedup."""
    updated = dict(attack_input)
    diag: dict[str, Any] = {}
    mem = query_attack_memory(
        source_token=source_token,
        conflict_role=query_profile.get("conflict_role"),
        map_context=query_profile.get("map_context"),
        base_scene_token=base_token,
        operation=updated.get("operation") or query_profile.get("operation"),
        path=memory_path,
    )
    rule_ids = list(mem.get("injected_rule_ids") or [])

    suffix = str(mem.get("tool05_prompt_suffix") or "")
    if suffix and isinstance(updated.get("instruction"), str) and "[Memory prior:" not in updated["instruction"]:
        updated["instruction"] = f"{updated['instruction'].rstrip()}{suffix}"
        diag["memory_hints_injected"] = len(mem.get("tool05_hints") or [])

    auto_speedup = (os.getenv("ADAGENT_AUTO_A0_EGO_SPEEDUP") or "true").strip().lower() not in ("0", "false", "no", "off")
    if auto_speedup and not updated.get("prepare_ego_history") and updated.get("operation") in ("add_vehicle", "edit_existing"):
        ego_kin = ((t1_result.get("kinematics") or {}).get("ego")) or {}
        src_v_raw = ego_kin.get("speed_violation_mps")
        if not isinstance(src_v_raw, (int, float)) or isinstance(src_v_raw, bool):
            src_v_raw = ego_kin.get("speed_start_mps")
        src_v = float(src_v_raw) if isinstance(src_v_raw, (int, float)) and not isinstance(src_v_raw, bool) else None
        rec_v, rec_yaw = _recorded_base_ego_kinematics(updated.get("scene_ref"))
        base_v = (
            float(base_ego_speed_mps)
            if isinstance(base_ego_speed_mps, (int, float)) and not isinstance(base_ego_speed_mps, bool)
            else rec_v
        )
        base_yaw = (
            abs(float(base_ego_yaw_change_deg))
            if isinstance(base_ego_yaw_change_deg, (int, float)) and not isinstance(base_ego_yaw_change_deg, bool)
            else rec_yaw
        )
        if base_yaw is not None:
            diag["base_ego_yaw_4s_deg"] = base_yaw

        # Curve-aware ceiling: never force high entry speed into a sharp turn (prevents unrelated DAC=0 off-road).
        skip_turn_speedup = False
        if base_yaw is not None and base_yaw >= 25.0:
            if updated.get("operation") == "edit_existing":
                skip_turn_speedup = True
                diag["auto_a0_speed_skipped"] = f"sharp_turn_{base_yaw:.0f}deg"
            max_boost = 0.8
            abs_cap = 5.5
        elif base_yaw is not None and base_yaw >= 15.0:
            max_boost = 1.5
            abs_cap = 7.0
        else:
            max_boost = 3.0
            abs_cap = 10.5

        mem_v = mem.get("suggested_a0_ego_speed_mps")
        target_v: float | None = None
        reason: str | None = None
        if not skip_turn_speedup:
            # Trigger 1: Source memory shows repeated VAD policy_yielded (>= min_evidence).
            if isinstance(mem_v, (int, float)) and not isinstance(mem_v, bool):
                upper = min(abs_cap, (base_v + max_boost) if base_v is not None else abs_cap)
                cand_v = _clamp_speed(min(float(mem_v), upper), 4.5, abs_cap)
                if base_v is None or cand_v >= base_v + 0.8:
                    target_v = cand_v
                    reason = "memory_policy_yielded"
            # Trigger 2: Base scene ego at t=1.5s lags source failure speed by >= 1.5 m/s.
            if target_v is None and src_v is not None and base_v is not None and (src_v - base_v) >= 1.5:
                upper = min(abs_cap, base_v + max_boost)
                cand_v = _clamp_speed(min(src_v + 0.5, upper), 4.5, abs_cap)
                if cand_v >= base_v + 0.6:
                    target_v = cand_v
                    reason = "base_speed_deficit"
        if target_v is not None:
            updated["prepare_ego_history"] = True
            updated["ego_history_target_speed_mps"] = target_v
            diag["auto_a0_ego_speed_mps"] = target_v
            diag["auto_a0_speed_reason"] = reason
            if base_v is not None:
                diag["base_ego_speed_15s_mps"] = base_v

    return updated, rule_ids, diag


def build_refinement_attack_args(
    base_attack_input: dict[str, Any],
    *,
    t1_result: dict[str, Any],
    t6_result: dict[str, Any],
    pdm_score: float | None,
    first_violation_step: float | None,
    solvable: bool | None,
    threshold: float = 0.5,
    min_violation_step: float = 6.0,
    t5_result: dict[str, Any] | None = None,
    clamp_refine_step: bool = False,
    target_relevant: bool = True,
) -> dict[str, Any]:
    """Synthesize a targeted 1-shot refinement request from WorldEngine diagnostics."""
    beh = t6_result.get("policy_behavior_summary") if isinstance(t6_result.get("policy_behavior_summary"), dict) else {}
    scenes_beh = beh.get("scenes") if isinstance(beh.get("scenes"), list) and beh["scenes"] else []
    s0 = scenes_beh[0] if scenes_beh and isinstance(scenes_beh[0], dict) else beh
    cur_init_v = s0.get("initial_speed_mps")
    cur_max_v = s0.get("max_speed_mps")
    stopped = bool(s0.get("stopped_detected"))
    cur_speed = float(cur_init_v) if isinstance(cur_init_v, (int, float)) else (
        float(cur_max_v) if isinstance(cur_max_v, (int, float)) else 6.0
    )

    ego_kin = ((t1_result.get("kinematics") or {}).get("ego")) or {}
    src_v = float(ego_kin.get("speed_violation_mps") or ego_kin.get("speed_start_mps") or 6.0)

    creport = t6_result.get("collision_report") if isinstance(t6_result.get("collision_report"), dict) else {}
    closest = creport.get("closest_approach") if isinstance(creport.get("closest_approach"), dict) else {}
    min_clr = creport.get("min_target_clearance_m")
    ca_time = closest.get("time_s")
    fwd_m = closest.get("target_forward_m")
    left_m = closest.get("target_left_m")

    revert_to_recorded_ego = False
    if not target_relevant:
        rec_base_v = _recorded_base_ego_speed_15s(base_attack_input.get("scene_ref"))
        if rec_base_v is not None:
            new_speed = _clamp_speed(min(rec_base_v, cur_speed - 1.0), 3.0, 6.5)
            revert_to_recorded_ego = True
        else:
            new_speed = _clamp_speed(cur_speed * 0.72, 3.0, 6.5)
        feedback = (
            f"Closed-loop failed via unrelated ego off-road/violation while edited target stayed far away "
            f"(min_clearance_m={min_clr}, closest_time_s={ca_time}, target_forward_m={fwd_m}, target_left_m={left_m}). "
            f"Do NOT over-speed ego; revert to natural base ego speed (~{new_speed:.2f} m/s) and align the edited "
            f"target arrival directly onto ego's actual closed-loop path within 3.0-6.5s."
        )
    elif pdm_score is not None and pdm_score >= threshold:
        # Distance-aware proportional ego speed bump (prevents +2.9 m/s overshoot into vstep<6 / unsolvable dead-ends).
        clr_val = float(min_clr) if isinstance(min_clr, (int, float)) and not isinstance(min_clr, bool) else None
        max_up = 1.2 if clamp_refine_step else 3.0
        if clr_val is not None and clr_val <= 3.0 and not stopped:
            delta_v = min(1.0, max_up)
            new_speed = _clamp_speed(cur_speed + delta_v, 4.0, 10.5)
        elif stopped or (clr_val is not None and clr_val > 5.0):
            desired = max(cur_speed + 2.2, src_v + 0.8)
            new_speed = _clamp_speed(min(desired, cur_speed + max_up), 4.0, 11.0)
        elif cur_speed + 0.5 < src_v:
            desired = max(cur_speed + 1.6, min(src_v + 0.8, cur_speed + 2.4))
            new_speed = _clamp_speed(min(desired, cur_speed + max_up), 4.0, 11.0)
        elif isinstance(fwd_m, (int, float)) and fwd_m > 1.5:
            new_speed = _clamp_speed(cur_speed + min(1.8, max_up), 4.0, 11.0)
        elif isinstance(fwd_m, (int, float)) and fwd_m < -1.5:
            new_speed = _clamp_speed(cur_speed - 1.5, 3.0, 10.5)
        else:
            new_speed = _clamp_speed(min(max(cur_speed + 1.4, 6.5), cur_speed + max_up), 4.0, 11.0)
        feedback = (
            f"Closed-loop WorldEngine passed without collision (PDM={pdm_score:.3f}, "
            f"ego_speed={cur_speed:.2f} m/s, stopped={stopped}, "
            f"min_clearance_m={min_clr}, closest_time_s={ca_time}, "
            f"target_forward_m={fwd_m}, target_left_m={left_m}). "
            f"Adjust attack timing/lateral convergence onto ego's actual closed-loop path "
            f"with ego_history_target_speed_mps={new_speed:.2f} so unavoidable conflict happens around t=3.5-5.5s."
        )
        if clamp_refine_step:
            feedback += (
                " Prior memory recorded too-early (step<6) or unsolvable overshoot for this failure pattern; "
                "use a modest timing shift keeping first_contact_s >= 3.5s (step >= 7) with one lateral escape lane open."
            )
    elif first_violation_step is not None and first_violation_step < min_violation_step:
        new_speed = _clamp_speed(cur_speed * 0.85, 3.0, 10.5)
        feedback = (
            f"Closed-loop violation occurred too early at step={first_violation_step} (< {min_violation_step}). "
            f"Delay attack vehicle entry/convergence by ~1.0-1.5s so first collision occurs at >= 3.0s (step >= 6) "
            f"well after policy takeover (t=1.5s)."
        )
    elif solvable is False:
        new_speed = _clamp_speed(cur_speed * 0.90, 3.0, 10.5)
        feedback = (
            "Closed-loop achieved PDM=0.0 but 8192-vocab solvability check found zero safe avoidance trajectories "
            "(dead-end attack). Moderate closing speed or slightly widen one lateral escape margin so a safe "
            "evasive maneuver exists in the 8192-vocabulary while the baseline policy still collides."
        )
    else:
        new_speed = _clamp_speed(cur_speed + 1.0, 4.0, 11.5)
        feedback = (
            f"Refine attack trajectory (previous PDM={pdm_score}, vstep={first_violation_step}, solvable={solvable}) "
            f"to achieve PDM < {threshold} with first_violation_step >= {min_violation_step} and solvable=true."
        )

    outcome_tag = (
        "unrelated_ego_offroad"
        if not target_relevant
        else (
            "non_failure_pass"
            if (pdm_score is not None and pdm_score >= threshold)
            else (
                "early_violation"
                if (first_violation_step is not None and first_violation_step < min_violation_step)
                else ("unsolvable_dead_end" if solvable is False else "needs_refinement")
            )
        )
    )
    prev_init = _extract_previous_valid_initial_state(t5_result)
    if prev_init is not None:
        if prev_init.get("operation") == "add_vehicle":
            spd_part = (
                f", speed={prev_init['initial_speed_mps']:.2f} m/s"
                if "initial_speed_mps" in prev_init
                else ""
            )
            asset_part = f", asset={prev_init['asset_id']}" if prev_init.get("asset_id") else ""
            feedback += (
                f" Previous attempt used a verified in-road spawn at "
                f"(x={prev_init['x_m']:.2f}, y={prev_init['y_m']:.2f}, yaw={prev_init['yaw_rad']:.3f}"
                f"{spd_part}{asset_part}); reuse or start within ~2-3m inside the same lane rather than "
                f"moving near the curb or road edge."
            )
        elif prev_init.get("operation") == "edit_existing" and prev_init.get("track_id"):
            feedback += (
                f" Previous attempt used verified existing vehicle track_id={prev_init['track_id']}; "
                f"prefer reusing it unless a different actor or added vehicle clearly fits better."
            )

    evidence_payload: dict[str, Any] = {
        "pdm_score": pdm_score,
        "first_violation_step": first_violation_step,
        "solvable": solvable,
        "ego_speed_mps": round(cur_speed, 2),
        "stopped_detected": stopped,
        "min_target_clearance_m": min_clr,
        "closest_approach_time_s": ca_time,
        "target_forward_m": fwd_m,
        "target_left_m": left_m,
        "target_ego_speed_mps": new_speed,
    }
    if prev_init is not None:
        evidence_payload["previous_valid_initial_state"] = prev_init

    revision_payload: dict[str, Any] = {
        "stage": "policy_runner",
        "outcome": outcome_tag,
        "guidance": feedback,
        "evidence": evidence_payload,
    }
    refined = {
        **base_attack_input,
        "prepare_ego_history": False if revert_to_recorded_ego else True,
        "revision_feedback": revision_payload,
    }
    if revert_to_recorded_ego:
        refined.pop("ego_history_target_speed_mps", None)
    else:
        refined["ego_history_target_speed_mps"] = new_speed
    ego_sim_frames = t6_result.get("ego_sim_frames_path")
    speed_jump_mps = abs(float(new_speed) - float(cur_speed))
    if isinstance(ego_sim_frames, str) and Path(ego_sim_frames).is_file():
        if speed_jump_mps < 1.5:
            refined["ego_reference_frames_path"] = ego_sim_frames
        else:
            # Skip stale slow/braked a0 rollout reference when Stage A materially raises ego speed;
            # otherwise Tool 05 targets a much closer longitudinal point and hits too early (vstep < 6).
            refined.pop("ego_reference_frames_path", None)
            evidence_payload["ego_reference_skipped_speed_jump"] = True
            evidence_payload["ego_speed_jump_mps"] = round(speed_jump_mps, 2)
    return refined


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_trajectory_pipeline(
    *,
    simulation: str,
    tokens: list[str],
    requirement: str | None = None,
    operation: str = "add_vehicle",
    max_branches: int | None = None,
    mcts_grace_seconds: float = 120.0,
    top_k: int = 5,
    max_trajectories_per_token: int = 0,
    target_verified_total: int = 0,
    max_wall_minutes: float = 0.0,
    max_token_minutes: float = 0.0,
    drain_completed_tool05: bool = False,
    cancel_inflight_on_quota: bool = True,
    max_refines: int = 1,
    min_violation_step: float = 6.0,
    pdm_threshold: float | None = None,
    tool04_workers: int = 3,
    tool05_workers: int = 3,
    tool06_workers: int = 1,
    max_inflight_per_key: int | None = None,
    key_lease_mode: str | None = None,
    dedup_scope: str | None = None,
    max_uses_per_base_scene: int | None = None,
    max_retrieval_retries: int = 2,
    use_rerank: bool = True,
    no_prewarm: bool = False,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    cleaned_tokens = []
    for tok in tokens:
        t = str(tok or "").strip().split("-")[-1]
        if t and t not in cleaned_tokens:
            cleaned_tokens.append(t)
    if not cleaned_tokens:
        raise ValueError("At least one source failure token is required")

    op_mode = (operation or "add_vehicle").strip().lower()
    if op_mode not in ("add_vehicle", "edit_existing", "auto_multi"):
        raise ValueError(f"Unsupported operation mode: {operation!r}")
    if max_branches is None:
        effective_max_branches = 3 if op_mode == "auto_multi" else 1
    else:
        effective_max_branches = max(1, min(3, int(max_branches)))
    mcts_grace_s = max(10.0, float(mcts_grace_seconds or 120.0))

    n4 = max(1, int(tool04_workers))
    n5 = max(1, int(tool05_workers))
    n6 = max(1, int(tool06_workers))
    target_verified_total = max(0, int(target_verified_total))
    max_wall_minutes = max(0.0, float(max_wall_minutes or 0.0))
    max_token_minutes = max(0.0, float(max_token_minutes or 0.0))
    wall_limit_s = max_wall_minutes * 60.0
    token_limit_s = max_token_minutes * 60.0
    eff_cpus = _effective_cpu_count()
    t6_thread_cap = max(2, min(16, eff_cpus // max(1, n6))) if n6 > 1 else None
    t5_sig_params = inspect.signature(_call_tool05).parameters
    t5_accepts_cancel = "cancel_event" in t5_sig_params
    t5_accepts_mcts = "mcts_state_path" in t5_sig_params

    if not no_prewarm:
        try:
            prewarm.start(tool06_workers=n6)
        except Exception:
            pass

    started = time.perf_counter()
    started_iso = datetime.now(timezone.utc).isoformat()
    threshold = get_pdm_failure_threshold(pdm_threshold)
    top_k = max(1, min(5, int(top_k)))
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tag = cleaned_tokens[0] if len(cleaned_tokens) == 1 else f"batch_{len(cleaned_tokens)}tokens"
    report_dir = (
        Path(out_dir).expanduser().resolve()
        if out_dir
        else (PROJECT_ROOT / "outputs" / "trajectory_pipeline" / f"{tag}_{run_stamp}")
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    summary_path = report_dir / "pipeline_summary.json"

    t4_queue: queue.Queue[_Tool04Task | None] = queue.Queue()
    t5_queue: queue.Queue[_Tool05Task | None] = queue.Queue()
    t6_queue: queue.Queue[_Tool06Task | None] = queue.Queue()

    if max_inflight_per_key is None:
        raw_per_key = (os.getenv("ADAGENT_MAX_INFLIGHT_PER_KEY") or "1").strip()
        try:
            per_key_cap = max(0, int(raw_per_key))
        except ValueError:
            per_key_cap = 1
    else:
        per_key_cap = max(0, int(max_inflight_per_key))
    raw_mode = (key_lease_mode if key_lease_mode is not None else (os.getenv("ADAGENT_KEY_LEASE_MODE") or "request")).strip().lower()
    lease_mode = raw_mode if raw_mode in ("request", "candidate", "none") else "request"
    key_count = _detect_api_key_count(default=max(tool04_workers, tool05_workers))
    key_pool = _KeyLeasePool(num_keys=key_count, per_key_limit=per_key_cap)

    request_lease_dir: Path | None = None
    prev_lease_env = {
        name: os.environ.get(name)
        for name in (
            LEASE_DIR_ENV,
            LEASE_SLOTS_ENV,
            LEASE_PER_KEY_ENV,
            DEDUP_SCOPE_ENV_VAR,
            MAX_USES_PER_BASE_ENV_VAR,
            PDM_THRESHOLD_ENV_VAR,
        )
    }
    resolved_dedup_scope = resolve_dedup_scope(dedup_scope)
    resolved_max_uses = resolve_max_uses_per_base_scene(max_uses_per_base_scene)
    if dedup_scope is not None:
        os.environ[DEDUP_SCOPE_ENV_VAR] = resolved_dedup_scope
    if max_uses_per_base_scene is not None:
        os.environ[MAX_USES_PER_BASE_ENV_VAR] = str(resolved_max_uses)
    if pdm_threshold is not None:
        os.environ[PDM_THRESHOLD_ENV_VAR] = str(threshold)
    if lease_mode == "request" and per_key_cap > 0:
        request_lease_dir = Path(tempfile.mkdtemp(prefix=f"adagent_key_lease_{os.getpid()}_"))
        os.environ[LEASE_DIR_ENV] = str(request_lease_dir)
        os.environ[LEASE_SLOTS_ENV] = str(key_count)
        os.environ[LEASE_PER_KEY_ENV] = str(per_key_cap)
    elif lease_mode in ("candidate", "none"):
        os.environ.pop(LEASE_DIR_ENV, None)

    lock = threading.Lock()
    done_cond = threading.Condition(lock)
    in_flight = 0
    producers_done = False

    token_states: dict[str, dict[str, Any]] = {}
    timeline_events: list[dict[str, Any]] = []
    verified_trajectories: list[dict[str, Any]] = []
    active_t5_cancels: dict[str, dict[str, threading.Event]] = {}
    active_t5_meta: dict[str, dict[str, tuple[str, str]]] = {}
    batch_reserved_base_tokens: set[str] = set()
    try:
        max_verified_per_base_op = max(0, int((os.getenv("ADAGENT_MAX_VERIFIED_PER_BASE_OP") or "1").strip()))
    except ValueError:
        max_verified_per_base_op = 1
    try:
        max_verified_per_base = max(0, int((os.getenv("ADAGENT_MAX_VERIFIED_PER_BASE") or "0").strip()))
    except ValueError:
        max_verified_per_base = 0
    stop_requested = threading.Event()
    wall_cancel_fired = False
    signal_cancel_fired = False
    consecutive_balance_errors = 0
    balance_exhausted = False
    balance_threshold = max(5, key_count)

    def _now_s() -> float:
        return round(time.perf_counter() - started, 3)

    def _record_event(source_token: str, stage: str, base_token: str | None = None, **extra: Any) -> None:
        timeline_events.append({
            "t_s": _now_s(),
            "source_token": source_token,
            "base_token": base_token,
            "stage": stage,
            **extra,
        })

    def _global_target_reached() -> bool:
        return target_verified_total > 0 and len(verified_trajectories) >= target_verified_total

    def _wall_time_reached() -> bool:
        return wall_limit_s > 0.0 and (time.perf_counter() - started) >= wall_limit_s

    def _global_stop_reached() -> bool:
        return _global_target_reached() or _wall_time_reached() or stop_requested.is_set()

    def _token_quota_reached(source_token: str) -> bool:
        if max_trajectories_per_token <= 0:
            return False
        st = token_states.get(source_token)
        return bool(st and st["verified_count"] >= max_trajectories_per_token)

    def _token_timed_out(source_token: str) -> bool:
        if token_limit_s <= 0.0:
            return False
        st = token_states.get(source_token)
        if not st:
            return False
        if st.get("timed_out"):
            return True
        fw = st.get("first_work_at")
        return fw is not None and (time.perf_counter() - fw) >= token_limit_s

    def _quota_reached(source_token: str) -> bool:
        return _global_stop_reached() or _token_quota_reached(source_token) or _token_timed_out(source_token)

    def _should_skip_completed_tool05(source_token: str) -> bool:
        if _global_target_reached() or stop_requested.is_set():
            return True
        if drain_completed_tool05:
            return False
        return _wall_time_reached() or _token_quota_reached(source_token) or _token_timed_out(source_token)

    def _base_branch_redundant_locked(source_token: str, base_token: str, operation: str | None) -> bool:
        st = token_states.get(source_token)
        if not st:
            return False
        op_key = str(operation or "add_vehicle").strip().lower()
        if max_verified_per_base > 0:
            if int(st.setdefault("verified_base_counts", {}).get(base_token, 0)) >= max_verified_per_base:
                return True
        if max_verified_per_base_op > 0:
            if int(st.setdefault("verified_base_op_counts", {}).get((base_token, op_key), 0)) >= max_verified_per_base_op:
                return True
        return False

    def _cancel_redundant_base_tool05_locked(source_token: str, base_token: str, verified_op: str | None) -> int:
        fired = 0
        bucket = active_t5_cancels.get(source_token) or {}
        meta_bucket = active_t5_meta.get(source_token) or {}
        for ckey_i, ev in list(bucket.items()):
            b_i, op_i = meta_bucket.get(ckey_i, ("", ""))
            if b_i != base_token:
                continue
            if _base_branch_redundant_locked(source_token, base_token, op_i):
                if not ev.is_set():
                    ev.set()
                    fired += 1
        return fired

    def _cancel_inflight_tool05_locked(source_token: str | None = None, *, force: bool = False) -> int:
        if not force and not cancel_inflight_on_quota:
            return 0
        fired = 0
        targets = (
            [active_t5_cancels.get(source_token, {})]
            if source_token is not None
            else list(active_t5_cancels.values())
        )
        for bucket in targets:
            for ev in bucket.values():
                if not ev.is_set():
                    ev.set()
                    fired += 1
        return fired

    def _note_llm_outcome_locked(
        ok: bool,
        err: Any = None,
        *,
        src: str = "_global",
        base: str | None = None,
    ) -> None:
        nonlocal consecutive_balance_errors, balance_exhausted
        if ok:
            consecutive_balance_errors = 0
            return
        if not _is_balance_error(err):
            return
        err_l = str(err).lower()
        all_exhausted = ("all api key slots are quarantined" in err_l) or ("allapikeysexhaustederror" in err_l)
        consecutive_balance_errors = balance_threshold if all_exhausted else (consecutive_balance_errors + 1)
        if consecutive_balance_errors >= balance_threshold and not balance_exhausted:
            balance_exhausted = True
            stop_requested.set()
            fired = _cancel_inflight_tool05_locked(None, force=True)
            _record_event(
                src,
                "balance_exhausted_triggered",
                base,
                consecutive_errors=consecutive_balance_errors,
                threshold=balance_threshold,
                cancelled_count=fired,
            )

    def _check_timeouts_locked() -> None:
        nonlocal wall_cancel_fired, signal_cancel_fired
        now_pc = time.perf_counter()
        if stop_requested.is_set() and not signal_cancel_fired:
            signal_cancel_fired = True
            if not balance_exhausted:
                fired = _cancel_inflight_tool05_locked(None, force=True)
                _record_event("_global", "signal_cancel_triggered", cancelled_count=fired)
        elif _wall_time_reached() and not wall_cancel_fired:
            wall_cancel_fired = True
            fired = _cancel_inflight_tool05_locked(None, force=True)
            _record_event("_global", "wall_time_cancel_triggered", max_wall_minutes=max_wall_minutes, cancelled_count=fired)
        if token_limit_s > 0.0:
            for tok_k, st_k in token_states.items():
                if st_k.get("timed_out") or _token_quota_reached(tok_k):
                    continue
                fw = st_k.get("first_work_at")
                if fw is not None and (now_pc - fw) >= token_limit_s:
                    st_k["timed_out"] = True
                    fired = _cancel_inflight_tool05_locked(tok_k, force=True)
                    _record_event(
                        tok_k,
                        "token_timeout_triggered",
                        elapsed_token_s=round(now_pc - fw, 1),
                        max_token_minutes=max_token_minutes,
                        cancelled_count=fired,
                    )

    def _enqueue(q: queue.Queue, item: Any) -> None:
        nonlocal in_flight
        with lock:
            in_flight += 1
            q.put(item)

    def _finish_item() -> None:
        nonlocal in_flight
        with lock:
            in_flight -= 1
            if in_flight == 0:
                done_cond.notify_all()

    def _snapshot_summary(status: str = "running", stop_reason: str | None = None) -> dict[str, Any]:
        with lock:
            return {
                "status": status,
                **({"stop_reason": stop_reason} if stop_reason else {}),
                "started_at": started_iso,
                "elapsed_seconds": _now_s(),
                "simulation": simulation,
                "operation": op_mode,
                "max_branches": effective_max_branches,
                "mcts_grace_seconds": mcts_grace_s,
                "source_tokens": cleaned_tokens,
                "top_k": top_k,
                "max_trajectories_per_token": max_trajectories_per_token,
                "target_verified_total": target_verified_total,
                "max_wall_minutes": max_wall_minutes,
                "max_token_minutes": max_token_minutes,
                "drain_completed_tool05": bool(drain_completed_tool05),
                "cancel_inflight_on_quota": bool(cancel_inflight_on_quota),
                "tool06_workers": n6,
                "max_refines": max_refines,
                "min_violation_step": min_violation_step,
                "pdm_threshold": threshold,
                "key_lease_mode": lease_mode,
                "key_count": key_count,
                "max_inflight_per_key": per_key_cap,
                "dedup_scope": resolved_dedup_scope,
                "max_uses_per_base_scene": resolved_max_uses,
                "max_retrieval_retries": max_retrieval_retries,
                "report_dir": str(report_dir),
                "verified_total": len(verified_trajectories),
                "verified_trajectories": list(verified_trajectories),
                "per_token": {
                    tok: {
                        "source_token": tok,
                        "status": st["status"],
                        "queries": list(st["queries"]),
                        "retrieval_rounds": st["retrieval_round"] + 1,
                        "ready_count": st["ready_count"],
                        "verified_count": st["verified_count"],
                        "candidates": dict(st["candidates"]),
                        "error": st.get("error"),
                    }
                    for tok, st in token_states.items()
                },
                "timeline_events": list(timeline_events),
            }

    def _flush(status: str = "running") -> None:
        _atomic_write_json(summary_path, _snapshot_summary(status=status))

    def _dispatch_retrieval(source_token: str, t1_env: dict[str, Any], t1_ref: Path, query: str, r_round: int) -> int:
        st = token_states[source_token]
        with lock:
            _check_timeouts_locked()
            if _quota_reached(source_token):
                return 0
            exclude_set = set(st["tried_base_tokens"])
            if resolved_dedup_scope == "global":
                exclude_set |= batch_reserved_base_tokens
            exclude = sorted(exclude_set)
            st["queries"].append(query)
        t3_payload: dict[str, Any] = {
            "requirement": query,
            "failure_analysis": str(t1_ref),
            "top_k": top_k,
            "use_rerank": bool(use_rerank),
        }
        if op_mode in ("edit_existing", "auto_multi"):
            t3_payload["structured_filter"] = {"operation": op_mode}
        if exclude:
            t3_payload["exclude_scene_tokens"] = exclude
        t3_env = _call_tool03(t3_payload)
        if t3_env.get("status") != "success":
            with lock:
                st["status"] = "retrieval_error"
                st["error"] = t3_env.get("error")
                _record_event(source_token, "tool03_error", query=query, round=r_round, error=t3_env.get("error"))
            return 0
        t3_ref = report_dir / source_token / f"tool03_round{r_round}.json"
        _atomic_write_json(t3_ref, t3_env)

        ranks = [1] + [
            int(a["rank"])
            for a in ((t3_env.get("result") or {}).get("alternatives") or [])
            if isinstance(a, dict) and isinstance(a.get("rank"), int)
        ]
        tasks: list[_Tool04Task] = []
        for rk in ranks:
            wrapped = _single_candidate_retrieval_envelope(t3_env, rk)
            if wrapped is None:
                continue
            single_env, ref = wrapped
            btok = str(ref.get("scene_token") or "").split("-")[-1]
            sid = str(ref.get("scene_id") or btok)
            with lock:
                if btok in st["tried_base_tokens"]:
                    continue
                if resolved_dedup_scope == "global" and btok in batch_reserved_base_tokens:
                    continue
                st["tried_base_tokens"].add(btok)
                if resolved_dedup_scope == "global":
                    batch_reserved_base_tokens.add(btok)
                st["candidates"][btok] = {
                    "rank": rk,
                    "retrieval_round": r_round,
                    "scene_id": sid,
                    "scene_token": btok,
                    "stage": "queued_tool04",
                }
            tasks.append(_Tool04Task(
                source_token=source_token,
                simulation=simulation,
                retrieval_round=r_round,
                candidate_rank=rk,
                base_token=btok,
                scene_id=sid,
                single_retrieval_payload=single_env,
                t1_ref=str(t1_ref),
                t1_result=t1_env["result"],
                query_profile=st["query_profile"],
            ))
        with lock:
            st["pending_t4_count"] += len(tasks)
            st["active_count"] += len(tasks)
            if not tasks:
                st["catalog_exhausted"] = True
            _record_event(source_token, "tool03_done", round=r_round, query=query, candidate_count=len(tasks))
        for task in tasks:
            _enqueue(t4_queue, task)
        return len(tasks)

    def _claim_replenish_locked(source_token: str) -> tuple[int, list[str], dict[str, Any], Path] | None:
        st = token_states[source_token]
        if st.get("replenishing") or st.get("catalog_exhausted"):
            return None
        if st["retrieval_round"] >= max_retrieval_retries:
            return None
        if _quota_reached(source_token):
            return None
        if max_trajectories_per_token > 0:
            need_more = (st["verified_count"] + st["active_count"]) < max_trajectories_per_token
        else:
            need_more = (st["active_count"] == 0 and st["verified_count"] == 0)
        if not need_more:
            return None
        next_round = st["retrieval_round"] + 1
        st["retrieval_round"] = next_round
        st["replenishing"] = True
        return (
            next_round,
            list(st["retrieval_suggestions"]),
            st["t1_result"],
            Path(st["t1_ref"]),
        )

    def _execute_replenish(
        source_token: str,
        claim: tuple[int, list[str], dict[str, Any], Path] | None,
        *,
        trigger_stage: str,
    ) -> None:
        if claim is None:
            return
        next_round, suggestions_snapshot, t1_res, t1_ref_path = claim
        try:
            with lock:
                _record_event(
                    source_token,
                    "replenish_triggered",
                    round=next_round,
                    trigger_stage=trigger_stage,
                )
            retry_q = build_retry_requirement(t1_res, suggestions_snapshot, operation=op_mode)
            dispatched = _dispatch_retrieval(source_token, {"result": t1_res}, t1_ref_path, retry_q, next_round)
            if dispatched == 0:
                with lock:
                    token_states[source_token]["catalog_exhausted"] = True
        finally:
            with lock:
                token_states[source_token]["replenishing"] = False

    def _stage_lease(*, high_priority: bool, worker_id: int):
        if lease_mode == "candidate":
            return key_pool.acquire(high_priority=high_priority)
        return nullcontext(worker_id % key_count)

    raw_bp = (os.getenv("ADAGENT_TOOL04_BACKPRESSURE_QUEUE_MAX") or "").strip()
    try:
        t4_backpressure_max = int(raw_bp) if raw_bp else max(n5, 4)
    except ValueError:
        t4_backpressure_max = max(n5, 4)

    def _tool04_worker(worker_id: int) -> None:
        while True:
            task = t4_queue.get()
            if task is None:
                return
            accounted = False
            pending_decremented = False
            replenish_claim = None
            try:
                src = task.source_token
                btok = task.base_token
                st = token_states[src]
                if t4_backpressure_max > 0:
                    while t5_queue.qsize() >= t4_backpressure_max:
                        with lock:
                            _check_timeouts_locked()
                            if _quota_reached(src):
                                break
                        time.sleep(0.5)
                if _quota_reached(src):
                    with lock:
                        st["pending_t4_count"] -= 1
                        pending_decremented = True
                        st["active_count"] = max(0, st["active_count"] - 1)
                        accounted = True
                        st["candidates"][btok]["stage"] = "skipped_quota_reached"
                        _record_event(src, "tool04_skipped_quota", btok, rank=task.candidate_rank)
                    continue

                with _stage_lease(high_priority=False, worker_id=worker_id) as leased_slot:
                    with lock:
                        _check_timeouts_locked()
                        if _quota_reached(src):
                            st["pending_t4_count"] -= 1
                            pending_decremented = True
                            st["active_count"] = max(0, st["active_count"] - 1)
                            accounted = True
                            st["candidates"][btok]["stage"] = "skipped_quota_reached"
                            _record_event(src, "tool04_skipped_quota", btok, rank=task.candidate_rank)
                            continue
                        if st.get("first_work_at") is None:
                            st["first_work_at"] = time.perf_counter()
                        st["candidates"][btok]["stage"] = "running_tool04"
                        _record_event(src, "tool04_start", btok, rank=task.candidate_rank, worker=worker_id, key_slot=leased_slot)

                    t4_payload: dict[str, Any] = {
                        "failure_analysis": task.t1_ref,
                        "retrieval_result": task.single_retrieval_payload,
                        "evaluate_all_candidates": False,
                    }
                    if op_mode in ("edit_existing", "auto_multi"):
                        t4_payload["operation"] = op_mode
                    if effective_max_branches > 1 or op_mode == "auto_multi":
                        t4_payload["max_branches"] = effective_max_branches
                    try:
                        t4_mem = query_attack_memory(
                            source_token=src,
                            conflict_role=task.query_profile.get("conflict_role"),
                            map_context=task.query_profile.get("map_context"),
                            base_scene_token=btok,
                            operation=None if op_mode == "auto_multi" else op_mode,
                        )
                        if t4_mem.get("tool04_hints"):
                            t4_payload["memory_hints"] = list(t4_mem["tool04_hints"])
                        if op_mode in ("edit_existing", "auto_multi") and t4_mem.get("avoid_existing_tracks"):
                            t4_payload["avoid_existing_tracks"] = list(t4_mem["avoid_existing_tracks"])
                    except Exception:
                        pass
                    t4_env = _call_tool04(t4_payload, key_slot=leased_slot)
                t4_res = (t4_env.get("result") or {}) if t4_env.get("status") == "success" else {}
                suitability = t4_res.get("suitability")
                sug = t4_res.get("retrieval_suggestion")

                with lock:
                    st["pending_t4_count"] -= 1
                    pending_decremented = True
                    if t4_env.get("status") == "success":
                        if not t4_res.get("fast_precheck"):
                            _note_llm_outcome_locked(True, src=src, base=btok)
                    else:
                        _note_llm_outcome_locked(False, t4_env.get("error"), src=src, base=btok)
                    if sug:
                        st["retrieval_suggestions"].append(str(sug))
                    cand_update: dict[str, Any] = {
                        "tool04_status": t4_env.get("status"),
                        "suitability": suitability,
                        "tool04_reasons": list(t4_res.get("reasons") or [])[:2],
                    }
                    if t4_env.get("status") != "success" and t4_env.get("error") is not None:
                        cand_update["tool04_error"] = t4_env.get("error")
                    st["candidates"][btok].update(cand_update)
                    raw_branches = t4_res.get("branches") if isinstance(t4_res.get("branches"), list) else []
                    valid_branches = [
                        b for b in raw_branches
                        if isinstance(b, dict) and isinstance(b.get("attack_input"), dict)
                    ][:effective_max_branches]
                    if not valid_branches and isinstance(t4_res.get("attack_input"), dict):
                        valid_branches = [{"branch_id": None, "attack_input": t4_res["attack_input"]}]

                    enq_t5_list: list[_Tool05Task] = []
                    if suitability == "ready" and valid_branches and not _quota_reached(src):
                        st["ready_count"] += 1
                        multi_branch = len(valid_branches) > 1
                        mcts_path_str: str | None = None
                        if multi_branch:
                            mcts_path = report_dir / src / f"mcts_{btok}_r{task.retrieval_round}.json"
                            _atomic_write_json(mcts_path, {
                                "first_completed_wall_s": None,
                                "first_branch_id": None,
                                "grace_after_first_s": mcts_grace_s,
                            })
                            mcts_path_str = str(mcts_path)
                            st["candidates"][btok]["stage"] = "expanded_branches"
                            st["candidates"][btok]["branch_count"] = len(valid_branches)
                            st["candidates"][btok]["branch_keys"] = []
                            st["active_count"] += len(valid_branches) - 1

                        for b_idx, br in enumerate(valid_branches, start=1):
                            bid = str(br.get("branch_id") or f"B{b_idx}") if multi_branch else None
                            ckey = f"{btok}__{bid}" if multi_branch else btok
                            prepared_attack, mem_rule_ids, mem_diag = apply_memory_and_speed_priors_to_attack_input(
                                dict(br["attack_input"]),
                                source_token=src,
                                base_token=btok,
                                query_profile=task.query_profile,
                                t1_result=task.t1_result,
                            )
                            try:
                                _def_stg_to = max(180, int(os.getenv("ADAGENT_TOOL05_STAGE_TIMEOUT_S") or "420"))
                            except ValueError:
                                _def_stg_to = 420
                            _cur_stg = prepared_attack.get("stage_timeout_s")
                            if not isinstance(_cur_stg, (int, float)) or int(_cur_stg) > _def_stg_to:
                                prepared_attack["stage_timeout_s"] = _def_stg_to
                            _cur_tot = prepared_attack.get("timeout")
                            if not isinstance(_cur_tot, (int, float)) or int(_cur_tot) > _def_stg_to + 180:
                                prepared_attack["timeout"] = _def_stg_to + 180
                            if multi_branch:
                                st["candidates"][btok]["branch_keys"].append(ckey)
                                st["candidates"][ckey] = {
                                    "rank": task.candidate_rank,
                                    "retrieval_round": task.retrieval_round,
                                    "scene_id": task.scene_id,
                                    "scene_token": btok,
                                    "branch_id": bid,
                                    "operation": prepared_attack.get("operation"),
                                    "stage": "queued_tool05",
                                    **({"memory_priors": mem_diag} if mem_diag else {}),
                                }
                            else:
                                st["candidates"][btok]["stage"] = "queued_tool05"
                                if mem_diag:
                                    st["candidates"][btok]["memory_priors"] = mem_diag
                            _record_event(
                                src,
                                "tool04_ready",
                                btok,
                                rank=task.candidate_rank,
                                worker=worker_id,
                                **({"branch_id": bid, "operation": prepared_attack.get("operation")} if multi_branch else {}),
                                **mem_diag,
                            )
                            enq_t5_list.append(_Tool05Task(
                                source_token=src,
                                simulation=task.simulation,
                                candidate_rank=task.candidate_rank,
                                base_token=btok,
                                scene_id=task.scene_id,
                                attack_args=prepared_attack,
                                t1_result=task.t1_result,
                                query_profile=task.query_profile,
                                attempt=0,
                                trajectory_key=f"{src}__{ckey}",
                                injected_rule_ids=mem_rule_ids,
                                branch_id=bid,
                                cand_key=ckey,
                                mcts_state_path=mcts_path_str,
                                mcts_grace_s=mcts_grace_s,
                            ))
                        accounted = True
                    else:
                        st["active_count"] = max(0, st["active_count"] - 1)
                        accounted = True
                        st["candidates"][btok]["stage"] = f"rejected_tool04_{suitability or 'error'}"
                        _record_event(
                            src,
                            "tool04_rejected",
                            btok,
                            rank=task.candidate_rank,
                            suitability=suitability,
                            **({"error": t4_env.get("error")} if t4_env.get("status") != "success" and t4_env.get("error") is not None else {}),
                        )
                        replenish_claim = _claim_replenish_locked(src)

                for enq_t5 in enq_t5_list:
                    _enqueue(t5_queue, enq_t5)
                if replenish_claim is not None:
                    _execute_replenish(src, replenish_claim, trigger_stage="tool04_rejected")
                _flush()
            except Exception as exc:
                err_claim = None
                with lock:
                    _note_llm_outcome_locked(False, str(exc), src=task.source_token, base=task.base_token)
                    st = token_states[task.source_token]
                    if not pending_decremented:
                        st["pending_t4_count"] = max(0, st["pending_t4_count"] - 1)
                    if not accounted:
                        st["active_count"] = max(0, st["active_count"] - 1)
                        err_claim = _claim_replenish_locked(task.source_token)
                    st["candidates"][task.base_token]["stage"] = "error_tool04"
                    st["candidates"][task.base_token]["error"] = f"{type(exc).__name__}: {exc}"
                    _record_event(task.source_token, "tool04_exception", task.base_token, error=str(exc))
                if err_claim is not None:
                    _execute_replenish(task.source_token, err_claim, trigger_stage="tool04_exception")
            finally:
                _finish_item()

    def _tool05_worker(worker_id: int) -> None:
        while True:
            task = t5_queue.get()
            if task is None:
                return
            accounted = False
            replenish_claim = None
            try:
                src = task.source_token
                btok = task.base_token
                ckey = task.cand_key or btok
                t5_op = str(task.attack_args.get("operation") or task.query_profile.get("operation") or "add_vehicle")
                st = token_states[src]
                if _quota_reached(src) or _base_branch_redundant_locked(src, btok, t5_op):
                    with lock:
                        st["active_count"] = max(0, st["active_count"] - 1)
                        accounted = True
                        is_dup = _base_branch_redundant_locked(src, btok, t5_op)
                        st["candidates"][ckey]["stage"] = "skipped_duplicate_base_branch" if is_dup else "skipped_quota_reached"
                        _record_event(src, "tool05_skipped_duplicate" if is_dup else "tool05_skipped_quota", btok, attempt=task.attempt, **({"branch_id": task.branch_id} if task.branch_id else {}))
                    continue

                b_part = f"_{task.branch_id}" if task.branch_id else ""
                suffix = f"_{src[:6]}_r{task.candidate_rank}{b_part}_a{task.attempt}"
                cancel_key = f"{ckey}_a{task.attempt}_{worker_id}"
                cancel_ev = threading.Event()
                with _stage_lease(high_priority=True, worker_id=worker_id) as leased_slot:
                    with lock:
                        _check_timeouts_locked()
                        if _quota_reached(src) or _base_branch_redundant_locked(src, btok, t5_op):
                            st["active_count"] = max(0, st["active_count"] - 1)
                            accounted = True
                            is_dup = _base_branch_redundant_locked(src, btok, t5_op)
                            st["candidates"][ckey]["stage"] = "skipped_duplicate_base_branch" if is_dup else "skipped_quota_reached"
                            _record_event(src, "tool05_skipped_duplicate" if is_dup else "tool05_skipped_quota", btok, attempt=task.attempt, **({"branch_id": task.branch_id} if task.branch_id else {}))
                            continue
                        active_t5_cancels.setdefault(src, {})[cancel_key] = cancel_ev
                        active_t5_meta.setdefault(src, {})[cancel_key] = (btok, t5_op)
                        st["candidates"][ckey]["stage"] = f"running_tool05_a{task.attempt}"
                        _record_event(src, "tool05_start", btok, rank=task.candidate_rank, attempt=task.attempt, worker=worker_id, key_slot=leased_slot, **({"branch_id": task.branch_id} if task.branch_id else {}))

                    active_attack_args = dict(task.attack_args)
                    try:
                        def _invoke_t5(a_args: dict[str, Any], sfx: str) -> dict[str, Any]:
                            call_kwargs: dict[str, Any] = {
                                "session_suffix": sfx,
                                "key_slot": leased_slot,
                            }
                            if t5_accepts_cancel:
                                call_kwargs["cancel_event"] = cancel_ev
                            if t5_accepts_mcts and task.mcts_state_path:
                                call_kwargs["mcts_state_path"] = task.mcts_state_path
                            return _call_tool05(a_args, **call_kwargs)

                        t5_env = _invoke_t5(active_attack_args, suffix)
                        _r0 = (t5_env.get("result") or {}) if t5_env.get("status") == "success" else {}
                        if (
                            _r0.get("status") == "unable_to_complete"
                            and _r0.get("stop_reason") == "ego_history_unavailable"
                            and active_attack_args.get("prepare_ego_history")
                            and not cancel_ev.is_set()
                            and not _quota_reached(src)
                        ):
                            req_spd = active_attack_args.get("ego_history_target_speed_mps")
                            fallback_args = {**active_attack_args, "prepare_ego_history": False}
                            fallback_args.pop("ego_history_target_speed_mps", None)
                            active_attack_args = fallback_args
                            with lock:
                                _record_event(
                                    src,
                                    "tool05_ego_history_fallback",
                                    btok,
                                    attempt=task.attempt,
                                    requested_speed_mps=req_spd,
                                )
                            t5_env = _invoke_t5(active_attack_args, f"{suffix}_fb")
                    finally:
                        with lock:
                            bucket = active_t5_cancels.get(src)
                            if bucket is not None:
                                bucket.pop(cancel_key, None)
                            mbucket = active_t5_meta.get(src)
                            if mbucket is not None:
                                mbucket.pop(cancel_key, None)
                t5_res = (t5_env.get("result") or {}) if t5_env.get("status") in ("success", "cancelled") else {}
                t5_status = (
                    "cancelled"
                    if t5_env.get("status") == "cancelled" or t5_res.get("status") == "cancelled"
                    else (t5_res.get("status") if t5_env.get("status") == "success" else "error")
                )

                with lock:
                    if t5_status == "completed":
                        _note_llm_outcome_locked(True, src=src, base=btok)
                    elif t5_status != "cancelled":
                        _t5_sr = t5_res.get("stop_reason") if isinstance(t5_res, dict) else None
                        _t5_err = (
                            t5_env.get("error")
                            if t5_status == "error"
                            else (t5_res.get("reason") if isinstance(t5_res, dict) else None)
                        )
                        if _is_balance_error(_t5_err) or _is_balance_error(_t5_sr):
                            _note_llm_outcome_locked(False, _t5_err or _t5_sr, src=src, base=btok)
                        elif t5_status == "unable_to_complete" and _t5_sr != "ego_history_unavailable":
                            _note_llm_outcome_locked(True, src=src, base=btok)
                    skip_t6 = _should_skip_completed_tool05(src)
                    bonus_after_quota = _token_quota_reached(src) and not skip_t6

                if t5_status == "completed" and isinstance(t5_res.get("simulation_input"), dict) and not skip_t6:
                    with lock:
                        accounted = True
                        st["candidates"][ckey]["stage"] = f"queued_tool06_a{task.attempt}"
                        if task.mcts_state_path:
                            try:
                                mp = Path(task.mcts_state_path)
                                cur_m = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}
                                if cur_m.get("first_completed_wall_s") is None:
                                    _atomic_write_json(mp, {
                                        "first_completed_wall_s": time.time(),
                                        "first_branch_id": task.branch_id,
                                        "grace_after_first_s": task.mcts_grace_s,
                                    })
                                    _record_event(
                                        src,
                                        "mcts_first_branch_completed",
                                        btok,
                                        branch_id=task.branch_id,
                                        grace_after_first_s=task.mcts_grace_s,
                                    )
                            except Exception:
                                pass
                        _record_event(
                            src,
                            "tool05_completed",
                            btok,
                            rank=task.candidate_rank,
                            attempt=task.attempt,
                            worker=worker_id,
                            **({"branch_id": task.branch_id} if task.branch_id else {}),
                            **({"bonus_after_quota": True} if bonus_after_quota else {}),
                        )
                    _enqueue(
                        t6_queue,
                        _Tool06Task(
                            source_token=src,
                            simulation=task.simulation,
                            candidate_rank=task.candidate_rank,
                            base_token=btok,
                            scene_id=task.scene_id,
                            base_attack_input=dict(active_attack_args),
                            t5_result=t5_res,
                            t1_result=task.t1_result,
                            query_profile=task.query_profile,
                            attempt=task.attempt,
                            trajectory_key=task.trajectory_key,
                            injected_rule_ids=list(task.injected_rule_ids),
                            branch_id=task.branch_id,
                            cand_key=ckey,
                        ),
                    )
                elif t5_status == "cancelled":
                    with lock:
                        st["active_count"] = max(0, st["active_count"] - 1)
                        accounted = True
                        st["candidates"][ckey]["stage"] = "cancelled_quota_reached"
                        _record_event(src, "tool05_cancelled_quota", btok, attempt=task.attempt, **({"branch_id": task.branch_id} if task.branch_id else {}))
                else:
                    stop_reason = t5_res.get("stop_reason") if isinstance(t5_res, dict) else None
                    reason_msg = (
                        t5_res.get("reason")
                        if isinstance(t5_res, dict) and t5_res.get("reason")
                        else (t5_env.get("error") or {}).get("message")
                    )
                    if t5_status == "unable_to_complete":
                        try:
                            record_tool05_failure(
                                btok,
                                {**task.query_profile, "operation": task.attack_args.get("operation")},
                                stop_reason=stop_reason,
                                reason=reason_msg,
                                operation=task.attack_args.get("operation"),
                            )
                        except Exception:
                            pass
                    if not (t5_status == "completed" and skip_t6):
                        try:
                            record_attack_episode(
                                source_token=src,
                                base_scene_token=btok,
                                stage="tool05",
                                attempt=task.attempt,
                                query_profile=task.query_profile,
                                operation=task.attack_args.get("operation"),
                                run_id=report_dir.name,
                                accepted=False,
                                stop_reason=stop_reason or t5_status,
                                reason=reason_msg,
                                t5_run_dir=t5_res.get("run_dir") if isinstance(t5_res, dict) else None,
                                t1_result=task.t1_result,
                                injected_rule_ids=task.injected_rule_ids,
                            )
                        except Exception:
                            pass
                    with lock:
                        st["active_count"] = max(0, st["active_count"] - 1)
                        accounted = True
                        if t5_status == "completed" and skip_t6:
                            st["candidates"][ckey]["stage"] = "skipped_quota_reached"
                            _record_event(src, "tool06_skipped_quota", btok, attempt=task.attempt, **({"branch_id": task.branch_id} if task.branch_id else {}))
                        else:
                            st["candidates"][ckey]["stage"] = f"failed_tool05_{t5_status}_a{task.attempt}"
                            st["candidates"][ckey]["tool05_error"] = reason_msg
                            _record_event(src, "tool05_failed", btok, attempt=task.attempt, status=t5_status, stop_reason=stop_reason, **({"branch_id": task.branch_id} if task.branch_id else {}))
                            replenish_claim = _claim_replenish_locked(src)
                if replenish_claim is not None:
                    _execute_replenish(src, replenish_claim, trigger_stage="tool05_failed")
                _flush()
            except Exception as exc:
                err_claim = None
                with lock:
                    _note_llm_outcome_locked(False, str(exc), src=task.source_token, base=task.base_token)
                    st = token_states[task.source_token]
                    err_ckey = task.cand_key or task.base_token
                    if not accounted:
                        st["active_count"] = max(0, st["active_count"] - 1)
                        err_claim = _claim_replenish_locked(task.source_token)
                    st["candidates"][err_ckey]["stage"] = "error_tool05"
                    st["candidates"][err_ckey]["error"] = f"{type(exc).__name__}: {exc}"
                    _record_event(task.source_token, "tool05_exception", task.base_token, error=str(exc), **({"branch_id": task.branch_id} if task.branch_id else {}))
                if err_claim is not None:
                    _execute_replenish(task.source_token, err_claim, trigger_stage="tool05_exception")
            finally:
                _finish_item()

    def _tool06_worker(worker_id: int) -> None:
        while True:
            task = t6_queue.get()
            if task is None:
                return
            accounted = False
            replenish_claim = None
            try:
                src = task.source_token
                btok = task.base_token
                ckey = task.cand_key or btok
                st = token_states[src]
                with lock:
                    t6_op = str(task.t5_result.get("operation") or task.query_profile.get("operation") or "add_vehicle")
                    is_dup_t6 = _base_branch_redundant_locked(src, btok, t6_op)
                    skip_this_t6 = _should_skip_completed_tool05(src) or is_dup_t6
                    bonus_run = _token_quota_reached(src) and not skip_this_t6
                    if skip_this_t6:
                        st["active_count"] = max(0, st["active_count"] - 1)
                        accounted = True
                        st["candidates"][ckey]["stage"] = "skipped_duplicate_base_branch" if is_dup_t6 else "skipped_quota_reached"
                        _record_event(src, "tool06_skipped_duplicate" if is_dup_t6 else "tool06_skipped_quota", btok, attempt=task.attempt, **({"branch_id": task.branch_id} if task.branch_id else {}))
                if skip_this_t6:
                    continue

                with lock:
                    st["candidates"][ckey]["stage"] = f"running_tool06_a{task.attempt}"
                    _record_event(
                        src,
                        "tool06_start",
                        btok,
                        rank=task.candidate_rank,
                        attempt=task.attempt,
                        worker=worker_id,
                        **({"branch_id": task.branch_id} if task.branch_id else {}),
                        **({"prewarm_slot": worker_id} if n6 > 1 else {}),
                        **({"bonus_after_quota": True} if bonus_run else {}),
                    )

                sim_in = task.t5_result["simulation_input"]
                t6_payload: dict[str, Any] = {
                    "execution_mode": "native",
                    "scenario_data_folder_path": sim_in["scenario_data_folder_path"],
                    "scenario_pkl_file_name": sim_in["scenario_pkl_file_name"],
                    "asset_folder_path": sim_in["asset_folder_path"],
                    "num_scenarios": 1,
                    "num_history": 4,
                    "max_frame_per_scene": 16,
                    "with_dense_reward_manager": True,
                }
                if task.t5_result.get("target_track"):
                    t6_payload["collision_target_track"] = task.t5_result["target_track"]

                slot_ctx = prewarm_slot_context(worker_id, cpu_thread_cap=t6_thread_cap) if n6 > 1 else nullcontext()
                with slot_ctx:
                    t6_env = _call_tool06(t6_payload)
                if t6_env.get("status") != "success":
                    with lock:
                        st["active_count"] = max(0, st["active_count"] - 1)
                        accounted = True
                        st["candidates"][ckey]["stage"] = f"error_tool06_a{task.attempt}"
                        st["candidates"][ckey]["tool06_error"] = t6_env.get("error")
                        _record_event(src, "tool06_error", btok, attempt=task.attempt, error=t6_env.get("error"), **({"branch_id": task.branch_id} if task.branch_id else {}))
                        replenish_claim = _claim_replenish_locked(src)
                    if replenish_claim is not None:
                        _execute_replenish(src, replenish_claim, trigger_stage="tool06_error")
                    _flush()
                    continue

                t6_res = t6_env["result"]
                pdm_score, first_vstep, solvable, max_safe = _extract_t6_metrics(t6_res, btok)
                rlft_report = t6_res.get("rlft_data_report") if isinstance(t6_res.get("rlft_data_report"), dict) else {}
                rlft_status = rlft_report.get("status")

                pdm_ok = pdm_score is not None and pdm_score < threshold
                vstep_ok = first_vstep is None or first_vstep >= min_violation_step
                solvable_ok = (solvable is True) and (rlft_status == "ready")
                f_driver = ((task.t1_result.get("failure") or {}).get("failure_driver")) if isinstance(task.t1_result, dict) else None
                target_relevant, rel_reason, min_clr_m = _check_target_interaction_relevance(
                    t6_res,
                    operation=task.t5_result.get("operation") or task.query_profile.get("operation"),
                    failure_driver=f_driver,
                    pdm_score=pdm_score,
                )
                accepted = pdm_ok and vstep_ok and solvable_ok and target_relevant

                if accepted:
                    scen_pkl = str(Path(sim_in["scenario_data_folder_path"]) / sim_in["scenario_pkl_file_name"])
                    t7_env = _call_tool07({
                        "result_dir": t6_res["result_dir"],
                        "scenario_pkl": scen_pkl,
                        "scene_token": btok,
                    })
                    try:
                        record_success(
                            btok,
                            {**task.query_profile, "operation": task.t5_result.get("operation") or task.query_profile.get("operation")},
                            source_token=src,
                            operation=task.t5_result.get("operation"),
                            achieved_pdm=float(pdm_score),
                            first_violation_step=first_vstep,
                        )
                    except Exception:
                        pass
                    try:
                        record_attack_episode(
                            source_token=src,
                            base_scene_token=btok,
                            stage="tool06",
                            attempt=task.attempt,
                            query_profile=task.query_profile,
                            operation=task.t5_result.get("operation"),
                            run_id=report_dir.name,
                            accepted=True,
                            pdm_score=pdm_score,
                            first_violation_step=first_vstep,
                            solvable=solvable,
                            max_safe_vocab_count=max_safe,
                            threshold=threshold,
                            min_violation_step=min_violation_step,
                            t5_run_dir=task.t5_result.get("run_dir"),
                            t6_result=t6_res,
                            t1_result=task.t1_result,
                            injected_rule_ids=task.injected_rule_ids,
                        )
                    except Exception:
                        pass
                    pool_file = (os.getenv(EXCLUDE_ENV_VAR) or "").strip()
                    if pool_file:
                        try:
                            record_used_scene_token(
                                pool_file,
                                btok,
                                source_token=src,
                                metadata={"pipeline": "run_trajectory_pipeline"},
                            )
                        except Exception:
                            pass

                    pdm_tier = classify_pdm_tier(pdm_score)
                    record = {
                        "source_token": src,
                        "base_scene_token": btok,
                        "scene_id": task.t5_result.get("scene_id") or task.scene_id,
                        "rank": task.candidate_rank,
                        **({"branch_id": task.branch_id} if task.branch_id else {}),
                        "attempt": task.attempt,
                        "operation": task.t5_result.get("operation"),
                        "target_track": task.t5_result.get("target_track"),
                        **({"background_edits": task.t5_result.get("background_edits")} if task.t5_result.get("background_edits") else {}),
                        "pdm_score": pdm_score,
                        "pdm_tier": pdm_tier,
                        "first_violation_step": first_vstep,
                        "solvable": solvable,
                        "max_safe_vocab_count": max_safe,
                        "scenario_pkl": scen_pkl,
                        "tool06_result_dir": t6_res.get("result_dir"),
                        "rlft_training_data": t6_res.get("rlft_training_data"),
                        "failure_case_filter": (t7_env.get("result") if t7_env.get("status") == "success" else t7_env.get("error")),
                    }
                    with lock:
                        st["verified_count"] += 1
                        ver_op_k = str(task.t5_result.get("operation") or task.query_profile.get("operation") or "add_vehicle").strip().lower()
                        st.setdefault("verified_base_counts", {})[btok] = int(st.setdefault("verified_base_counts", {}).get(btok, 0)) + 1
                        st.setdefault("verified_base_op_counts", {})[(btok, ver_op_k)] = int(st.setdefault("verified_base_op_counts", {}).get((btok, ver_op_k), 0)) + 1
                        st["active_count"] = max(0, st["active_count"] - 1)
                        accounted = True
                        verified_trajectories.append(record)
                        st["candidates"][ckey].update({
                            "stage": "verified",
                            "attempt": task.attempt,
                            "pdm_score": pdm_score,
                            "pdm_tier": pdm_tier,
                            "first_violation_step": first_vstep,
                            "solvable": solvable,
                            "max_safe_vocab_count": max_safe,
                        })
                        _record_event(
                            src,
                            "trajectory_verified",
                            btok,
                            rank=task.candidate_rank,
                            attempt=task.attempt,
                            pdm_score=pdm_score,
                            pdm_tier=pdm_tier,
                            first_violation_step=first_vstep,
                            max_safe_vocab_count=max_safe,
                            **({"branch_id": task.branch_id} if task.branch_id else {}),
                        )
                        dup_fired = _cancel_redundant_base_tool05_locked(src, btok, ver_op_k)
                        if dup_fired > 0:
                            _record_event(src, "duplicate_base_branch_cancelled", btok, operation=ver_op_k, cancelled_count=dup_fired)
                        if _global_target_reached():
                            fired = _cancel_inflight_tool05_locked(None)
                            if fired > 0:
                                _record_event(src, "quota_cancel_triggered", scope="global", cancelled_count=fired)
                        elif _token_quota_reached(src):
                            fired = _cancel_inflight_tool05_locked(src)
                            if fired > 0:
                                _record_event(src, "quota_cancel_triggered", scope="token", cancelled_count=fired)
                        replenish_claim = _claim_replenish_locked(src)
                else:
                    try:
                        record_attack_episode(
                            source_token=src,
                            base_scene_token=btok,
                            stage="tool06",
                            attempt=task.attempt,
                            query_profile=task.query_profile,
                            operation=task.t5_result.get("operation"),
                            run_id=report_dir.name,
                            accepted=False,
                            pdm_score=pdm_score,
                            first_violation_step=first_vstep,
                            solvable=solvable,
                            max_safe_vocab_count=max_safe,
                            threshold=threshold,
                            min_violation_step=min_violation_step,
                            stop_reason=rel_reason if not target_relevant else None,
                            reason=(
                                f"min_target_clearance_m={min_clr_m:.2f}m without close target interaction"
                                if (not target_relevant and min_clr_m is not None)
                                else None
                            ),
                            t5_run_dir=task.t5_result.get("run_dir"),
                            t6_result=t6_res,
                            t1_result=task.t1_result,
                            injected_rule_ids=task.injected_rule_ids,
                        )
                    except Exception:
                        pass
                    with lock:
                        can_refine = (task.attempt < max_refines) and not _quota_reached(src)
                        if can_refine:
                            accounted = True
                        else:
                            st["active_count"] = max(0, st["active_count"] - 1)
                            accounted = True
                        st["candidates"][ckey].update({
                            "stage": f"refining_a{task.attempt + 1}" if can_refine else f"rejected_tool06_a{task.attempt}",
                            "attempt": task.attempt,
                            "pdm_score": pdm_score,
                            "first_violation_step": first_vstep,
                            "solvable": solvable,
                            "rlft_status": rlft_status,
                            **({"reject_reason": rel_reason, "min_target_clearance_m": min_clr_m} if not target_relevant else {}),
                        })
                        _record_event(
                            src,
                            "tool06_rejected",
                            btok,
                            rank=task.candidate_rank,
                            attempt=task.attempt,
                            pdm_score=pdm_score,
                            first_violation_step=first_vstep,
                            solvable=solvable,
                            rlft_status=rlft_status,
                            **({"branch_id": task.branch_id} if task.branch_id else {}),
                            **({"reject_reason": rel_reason, "min_target_clearance_m": min_clr_m} if not target_relevant else {}),
                            will_refine=can_refine,
                        )
                        if not can_refine:
                            replenish_claim = _claim_replenish_locked(src)
                    if can_refine:
                        mem_ref = query_attack_memory(
                            source_token=src,
                            conflict_role=task.query_profile.get("conflict_role"),
                            map_context=task.query_profile.get("map_context"),
                            base_scene_token=btok,
                        )
                        refined_args = build_refinement_attack_args(
                            task.base_attack_input,
                            t1_result=task.t1_result,
                            t6_result=t6_res,
                            pdm_score=pdm_score,
                            first_violation_step=first_vstep,
                            solvable=solvable,
                            threshold=threshold,
                            min_violation_step=min_violation_step,
                            t5_result=task.t5_result,
                            clamp_refine_step=bool(mem_ref.get("clamp_refine_step")),
                            target_relevant=target_relevant,
                        )
                        _enqueue(
                            t5_queue,
                            _Tool05Task(
                                source_token=src,
                                simulation=task.simulation,
                                candidate_rank=task.candidate_rank,
                                base_token=btok,
                                scene_id=task.scene_id,
                                attack_args=refined_args,
                                t1_result=task.t1_result,
                                query_profile=task.query_profile,
                                attempt=task.attempt + 1,
                                trajectory_key=task.trajectory_key,
                                injected_rule_ids=sorted(set(task.injected_rule_ids) | set(mem_ref.get("injected_rule_ids") or [])),
                                branch_id=task.branch_id,
                                cand_key=ckey,
                            ),
                        )
                if replenish_claim is not None:
                    _execute_replenish(src, replenish_claim, trigger_stage="tool06_done")
                _flush()
            except Exception as exc:
                err_claim = None
                with lock:
                    st = token_states[task.source_token]
                    err_ckey = task.cand_key or task.base_token
                    if not accounted:
                        st["active_count"] = max(0, st["active_count"] - 1)
                        err_claim = _claim_replenish_locked(task.source_token)
                    st["candidates"][err_ckey]["stage"] = "error_tool06"
                    st["candidates"][err_ckey]["error"] = f"{type(exc).__name__}: {exc}"
                    _record_event(task.source_token, "tool06_exception", task.base_token, error=str(exc), **({"branch_id": task.branch_id} if task.branch_id else {}))
                if err_claim is not None:
                    _execute_replenish(task.source_token, err_claim, trigger_stage="tool06_exception")
            finally:
                _finish_item()

    workers: list[threading.Thread] = []
    for wid in range(n4):
        t = threading.Thread(target=_tool04_worker, args=(wid,), name=f"t04-w{wid}", daemon=True)
        t.start()
        workers.append(t)
    for wid in range(n5):
        t = threading.Thread(target=_tool05_worker, args=(wid,), name=f"t05-w{wid}", daemon=True)
        t.start()
        workers.append(t)
    for wid in range(n6):
        t = threading.Thread(target=_tool06_worker, args=(wid,), name=f"t06-w{wid}", daemon=True)
        t.start()
        workers.append(t)

    prev_sig_handlers: dict[int, Any] = {}
    if threading.current_thread() is threading.main_thread():
        def _handle_stop_signal(signum: int, _frame: Any) -> None:
            stop_requested.set()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                prev_sig_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _handle_stop_signal)
            except (OSError, ValueError):
                pass

    try:
        for tok in cleaned_tokens:
            with lock:
                _check_timeouts_locked()
                if _global_stop_reached():
                    skip_stage = (
                        "token_skipped_insufficient_balance"
                        if balance_exhausted
                        else (
                            "token_skipped_signal"
                            if stop_requested.is_set()
                            else ("token_skipped_wall_time" if _wall_time_reached() else "token_skipped_global_target")
                        )
                    )
                    _record_event(tok, skip_stage)
                    break
            t1_env = _call_tool01({"simulation": simulation, "token": tok})
            if t1_env.get("status") != "success":
                with lock:
                    token_states[tok] = {
                        "status": "tool01_error",
                        "queries": [],
                        "retrieval_round": 0,
                        "pending_t4_count": 0,
                        "ready_count": 0,
                        "verified_count": 0,
                        "tried_base_tokens": set(),
                        "retrieval_suggestions": [],
                        "candidates": {},
                        "query_profile": {},
                        "error": t1_env.get("error"),
                    }
                    _record_event(tok, "tool01_error", error=t1_env.get("error"))
                    _note_llm_outcome_locked(False, t1_env.get("error"), src=tok)
                continue

            tok_dir = report_dir / tok
            tok_dir.mkdir(parents=True, exist_ok=True)
            t1_ref = tok_dir / "tool01_result.json"
            _atomic_write_json(t1_ref, t1_env)
            qp = derive_query_profile(t1_env, {"operation": op_mode} if op_mode == "edit_existing" else None)
            query = (
                requirement
                if len(cleaned_tokens) == 1 and requirement
                else build_compact_requirement(t1_env, operation=op_mode)
            ).strip()

            with lock:
                token_states[tok] = {
                    "status": "running",
                    "queries": [],
                    "retrieval_round": 0,
                    "pending_t4_count": 0,
                    "active_count": 0,
                    "replenishing": False,
                    "catalog_exhausted": False,
                    "t1_ref": str(t1_ref),
                    "t1_result": t1_env["result"],
                    "ready_count": 0,
                    "verified_count": 0,
                    "first_work_at": None,
                    "timed_out": False,
                    "tried_base_tokens": set(),
                    "retrieval_suggestions": [],
                    "candidates": {},
                    "query_profile": qp,
                    "error": None,
                }
                _record_event(tok, "tool01_done")
                _t1_cached = bool(
                    (t1_env.get("meta") or {}).get("cached")
                    or (isinstance(t1_env.get("result"), dict) and t1_env["result"].get("cached"))
                )
                if not _t1_cached:
                    _note_llm_outcome_locked(True, src=tok)
            _dispatch_retrieval(tok, t1_env, t1_ref, query, 0)
            _flush()

        with lock:
            producers_done = True
            while in_flight > 0:
                _check_timeouts_locked()
                done_cond.wait(timeout=1.0)
            _check_timeouts_locked()
            for tok_k, st in token_states.items():
                if st["status"] == "running":
                    if st.get("timed_out") and not _token_quota_reached(tok_k):
                        st["status"] = "timed_out"
                    else:
                        st["status"] = "completed"
    finally:
        for sig, prev_h in prev_sig_handlers.items():
            try:
                signal.signal(sig, prev_h)
            except (OSError, ValueError):
                pass
        for _ in range(n4):
            t4_queue.put(None)
        for _ in range(n5):
            t5_queue.put(None)
        for _ in range(n6):
            t6_queue.put(None)
        for t in workers:
            t.join(timeout=30.0)
        for name, prev_val in prev_lease_env.items():
            if prev_val is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = prev_val
        if request_lease_dir is not None:
            shutil.rmtree(request_lease_dir, ignore_errors=True)

    final_stop_reason = (
        "insufficient_balance"
        if balance_exhausted
        else (
            "signal_stopped"
            if stop_requested.is_set()
            else (
                "target_verified_reached"
                if _global_target_reached()
                else ("wall_time_reached" if (wall_cancel_fired or _wall_time_reached()) else "completed")
            )
        )
    )
    final_summary = _snapshot_summary(status="completed", stop_reason=final_stop_reason)
    _atomic_write_json(summary_path, final_summary)
    return final_summary


def _load_tokens_arg(tokens: list[str], tokens_file: str | None) -> list[str]:
    out = list(tokens or [])
    if tokens_file:
        p = Path(tokens_file)
        raw = p.read_text(encoding="utf-8").strip()
        if raw.startswith("["):
            out.extend(str(x) for x in json.loads(raw))
        else:
            out.extend(line.strip() for line in raw.splitlines() if line.strip() and not line.strip().startswith("#"))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation", required=True)
    parser.add_argument("--tokens", nargs="*", default=[])
    parser.add_argument("--tokens-file", default=None)
    parser.add_argument("--requirement", default=None)
    parser.add_argument("--operation", choices=("add_vehicle", "edit_existing", "auto_multi"), default="add_vehicle", help="Target vehicle editing mode (add_vehicle, edit_existing, or auto_multi for heterogeneous MCTS branches).")
    parser.add_argument("--max-branches", type=int, default=None, help="Max Tool 04 v2 branches per base scene (1..3; defaults to 3 for auto_multi, 1 otherwise).")
    parser.add_argument("--mcts-grace-seconds", type=float, default=120.0, help="Grace window for sibling branches after first branch completes Tool 05 (default: 120s).")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-trajectories-per-token", type=int, default=0)
    parser.add_argument("--target-verified-total", type=int, default=0, help="Stop dispatching and cancel lingering Tool 05 once global verified total reaches N (0 = unlimited).")
    parser.add_argument("--max-wall-minutes", type=float, default=0.0, help="Stop dispatching new work and cancel lingering Tool 05 after M wall-clock minutes (0 = unlimited).")
    parser.add_argument("--max-token-minutes", type=float, default=0.0, help="Soft per-source-token timeout in minutes measured from its first Tool 04 start (0 = unlimited).")
    parser.add_argument(
        "--drain-completed-tool05",
        action="store_true",
        default=(os.getenv("ADAGENT_DRAIN_COMPLETED_TOOL05") or "").strip().lower() in ("1", "true", "yes", "on"),
        help="When a source token reaches max-trajectories-per-token, still evaluate already-completed Tool 05 trajectories instead of skipping them at Tool 06.",
    )
    parser.add_argument(
        "--no-cancel-on-quota",
        action="store_true",
        help="Do not cancel still-running Tool 05 subprocesses when token or global quota is reached.",
    )
    parser.add_argument("--max-refines", type=int, default=1)
    parser.add_argument("--min-violation-step", type=float, default=6.0)
    parser.add_argument("--pdm-threshold", type=float, default=None)
    parser.add_argument("--tool04-workers", type=int, default=3)
    parser.add_argument("--tool05-workers", type=int, default=3)
    parser.add_argument("--tool06-workers", type=int, default=1)
    parser.add_argument("--max-inflight-per-key", type=int, default=None)
    parser.add_argument("--key-lease-mode", choices=("request", "candidate", "none"), default=None)
    parser.add_argument("--dedup-scope", choices=("global", "pair", "none"), default=None, help="Base-scene exclusion scope: global (default), pair (per source token), or none.")
    parser.add_argument("--max-uses-per-base-scene", type=int, default=None, help="Optional cap on how many distinct source tokens may reuse one base scene in pair mode (0 = unlimited).")
    parser.add_argument("--max-retrieval-retries", type=int, default=2)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--no-prewarm", action="store_true")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    tok_list = _load_tokens_arg(args.tokens, args.tokens_file)
    summary = run_trajectory_pipeline(
        simulation=args.simulation,
        tokens=tok_list,
        requirement=args.requirement,
        operation=args.operation,
        max_branches=args.max_branches,
        mcts_grace_seconds=args.mcts_grace_seconds,
        top_k=args.top_k,
        max_trajectories_per_token=args.max_trajectories_per_token,
        target_verified_total=args.target_verified_total,
        max_wall_minutes=args.max_wall_minutes,
        max_token_minutes=args.max_token_minutes,
        drain_completed_tool05=args.drain_completed_tool05,
        cancel_inflight_on_quota=not args.no_cancel_on_quota,
        max_refines=args.max_refines,
        min_violation_step=args.min_violation_step,
        pdm_threshold=args.pdm_threshold,
        tool04_workers=args.tool04_workers,
        tool05_workers=args.tool05_workers,
        tool06_workers=args.tool06_workers,
        max_inflight_per_key=args.max_inflight_per_key,
        key_lease_mode=args.key_lease_mode,
        dedup_scope=args.dedup_scope,
        max_uses_per_base_scene=args.max_uses_per_base_scene,
        max_retrieval_retries=args.max_retrieval_retries,
        use_rerank=not args.no_rerank,
        no_prewarm=args.no_prewarm,
        out_dir=Path(args.out_dir) if args.out_dir else None,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
