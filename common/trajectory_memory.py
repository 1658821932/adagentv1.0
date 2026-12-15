"""Phase-1 deterministic RSI trajectory post-mortem memory (attack & defense).

Complements ``common/scene_experience.py`` (retrieval ranking / exclusion tags) by
recording compact, physically grounded post-mortem cards for *every* completed
trajectory outcome — verified successes, Tool 05 failures, Tool 06 rejections
(policy yielded, too-early collision, unsolvable dead-end), and defense (ego
avoidance) runs — then deterministically synthesizing three orthogonal views:

1. ``by_source_token``   — per-failure-source tactical memory (e.g. repeated VAD yielding)
2. ``by_role_geometry``  — cross-source ``(conflict_role, map_context)`` envelopes
3. ``by_base_scene``     — per-base-scene legal spawn anchors, tight curb snaps & defense priors

Safety guardrails against memory poisoning:
- Strictly bound to ``current_policy_version()`` (older policy episodes are never mixed in).
- Transient timeouts / streaming proxy errors are stored for telemetry only and never count
  toward tactical triggers.
- Evidence-gated soft guidance (``k >= ADAGENT_MEMORY_MIN_EVIDENCE``, default 2); bounded to
  at most 3 compact lines (<= 420 chars).
- Per-rule utility counters (``rule_stats``) track injection outcomes and auto-suppress
  rules with zero yield after repeated trials.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
from statistics import median
from typing import Any

from common.scene_experience import current_policy_version
from common.scene_pool import normalize_scene_token

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MEMORY_ENV_VAR = "ADAGENT_TRAJECTORY_MEMORY_FILE"
MEMORY_ENABLED_ENV_VAR = "ADAGENT_TRAJECTORY_MEMORY_ENABLED"
DEFAULT_MEMORY_PATH = PROJECT_ROOT / "outputs" / "retrieval_index" / "trajectory_memory.json"
MAX_EPISODES = 2000
MAX_VIEW_EPISODES_PER_KEY = 40

TRANSIENT_MARKERS = (
    "request_timeout",
    "timeout_exhausted",
    "streamingrequestfailure",
    "request deadline",
    "timed out",
    "connection reset",
    "quota_reached_cancelled",
)


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _rfloat(val: Any, ndigits: int = 3) -> float | None:
    if not _is_num(val):
        return None
    return round(float(val), ndigits)


def memory_enabled() -> bool:
    raw = (os.getenv(MEMORY_ENABLED_ENV_VAR) or "true").strip().lower()
    return raw not in ("0", "false", "no", "off")


def memory_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path).expanduser()
    env_p = (os.getenv(MEMORY_ENV_VAR) or "").strip()
    if env_p:
        return Path(env_p).expanduser()
    return DEFAULT_MEMORY_PATH


def _min_evidence(default: int = 2) -> int:
    raw = (os.getenv("ADAGENT_MEMORY_MIN_EVIDENCE") or "").strip()
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


def _auto_disable_min(default: int = 6) -> int:
    raw = (os.getenv("ADAGENT_MEMORY_RULE_AUTO_DISABLE_MIN") or "").strip()
    if not raw:
        return default
    try:
        return max(0, int(raw))
    except ValueError:
        return default


def _empty_store() -> dict[str, Any]:
    return {
        "version": 1,
        "policy_version": current_policy_version(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "episodes": [],
        "by_source_token": {},
        "by_role_geometry": {},
        "by_base_scene": {},
        "rule_stats": {},
    }


def load_memory(path: str | Path | None = None) -> dict[str, Any]:
    target = memory_path(path)
    if not target.is_file():
        return _empty_store()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return _empty_store()
    if not isinstance(data, dict):
        return _empty_store()
    out = _empty_store()
    out["version"] = int(data.get("version") or 1)
    out["policy_version"] = str(data.get("policy_version") or current_policy_version())
    out["updated_at"] = str(data.get("updated_at") or out["updated_at"])
    out["episodes"] = data["episodes"] if isinstance(data.get("episodes"), list) else []
    for k in ("by_source_token", "by_role_geometry", "by_base_scene", "rule_stats"):
        if isinstance(data.get(k), dict):
            out[k] = data[k]
    return out


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, target)


def _mutate_memory(mutator, *, path: str | Path | None = None) -> dict[str, Any]:
    target = memory_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_name(f"{target.name}.lock")
    with lock_path.open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            store = load_memory(target)
            mutator(store)
            rebuild_views(store)
            store["updated_at"] = datetime.now(timezone.utc).isoformat()
            _atomic_write_json(target, store)
            return store
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def classify_attack_outcome(
    *,
    stage: str,
    accepted: bool = False,
    pdm_score: float | None = None,
    collision_score: float | None = None,
    dac_score: float | None = None,
    first_violation_step: float | None = None,
    solvable: bool | None = None,
    threshold: float = 0.5,
    min_violation_step: float = 6.0,
    stop_reason: str | None = None,
    reason: str | None = None,
) -> str:
    """Assign a deterministic fine-grained post-mortem tag to an attack episode."""
    st = (stage or "").strip().lower()
    if st == "tool06":
        if accepted:
            if _is_num(collision_score) and float(collision_score) < 1.0:
                return "verified_hard_collision"
            if _is_num(dac_score) and float(dac_score) < 1.0:
                return "verified_offroad"
            if _is_num(pdm_score) and float(pdm_score) == 0.0 and collision_score is None and dac_score is None:
                return "verified_hard_failure"
            if _is_num(pdm_score) and float(pdm_score) >= 0.5:
                return "verified_policy_freeze"
            return "verified_ttc_low_progress"
        if stop_reason == "unrelated_ego_offroad":
            return "t06_unrelated_ego_offroad"
        if _is_num(pdm_score) and float(pdm_score) >= float(threshold):
            return "t06_policy_yielded"
        too_early = _is_num(first_violation_step) and float(first_violation_step) < float(min_violation_step)
        unsolvable = solvable is False
        if too_early and unsolvable:
            return "t06_early_and_unsolvable"
        if too_early:
            return "t06_too_early"
        if unsolvable:
            return "t06_unsolvable_dead_end"
        return "t06_other_reject"

    # Tool 05 failure / refusal
    blob = f"{stop_reason or ''} {reason or ''}".lower()
    if any(marker in blob for marker in TRANSIENT_MARKERS):
        return "t05_transient_timeout"
    if "unsupported_initial_state" in blob:
        return "t05_unsupported_initial_state"
    if "finished_without_object_selection" in blob:
        return "t05_asset_or_refusal"
    if "action_budget_exhausted" in blob:
        return "t05_budget_exhausted"
    if any(
        key in blob
        for key in (
            "repeated_failure",
            "no_feasible_goal",
            "object_reselection_budget_exhausted",
            "object_selection_budget_exhausted",
            "initial_footprint_not_contained",
            "required_initial_placement_rejected",
        )
    ):
        return "t05_geometry_infeasible"
    return "t05_other_failure"


def classify_defense_outcome(
    *,
    accepted: bool = False,
    failed_checks: list[str] | None = None,
    stop_reason: str | None = None,
    reason: str | None = None,
) -> str:
    if accepted:
        return "defense_verified"
    blob = f"{' '.join(failed_checks or ())} {stop_reason or ''} {reason or ''}".lower()
    if any(marker in blob for marker in TRANSIENT_MARKERS):
        return "defense_transient_timeout"
    if "comfort" in blob or "jerk" in blob or "accel" in blob:
        return "defense_comfort_fail"
    if any(k in blob for k in ("no_feasible", "corridor", "collision", "contact", "official_road")):
        return "defense_no_corridor"
    return "defense_failed"


def extract_tool05_telemetry(run_dir: str | Path | None) -> dict[str, Any]:
    """Read compact physical telemetry from an archived Tool 05 run directory (read-only)."""
    if not run_dir:
        return {}
    rp = Path(run_dir)
    if not rp.is_dir():
        return {}
    out: dict[str, Any] = {}

    # 1. Object selection spawn + auto-snap metadata
    for rel in (
        "output/attack/object_selection/output.json",
        "attack/object_selection/output.json",
    ):
        sp = rp / rel
        if sp.is_file():
            try:
                sel = json.loads(sp.read_text(encoding="utf-8"))
                tgt = sel.get("target") if isinstance(sel, dict) else None
                if isinstance(tgt, dict):
                    if tgt.get("operation"):
                        out["target_operation"] = str(tgt["operation"])
                    if tgt.get("track_id"):
                        out["target_track"] = str(tgt["track_id"])
                    if tgt.get("asset_id"):
                        out["asset_id"] = str(tgt["asset_id"])
                    if _is_num(tgt.get("initial_speed_mps")):
                        out["attack_init_speed_mps"] = _rfloat(tgt["initial_speed_mps"], 2)
                    init = tgt.get("initial_state")
                    if isinstance(init, dict) and _is_num(init.get("x_m")) and _is_num(init.get("y_m")):
                        out["spawn_xy_m"] = [_rfloat(init["x_m"], 2), _rfloat(init["y_m"], 2)]
                        if _is_num(init.get("yaw_rad")):
                            out["spawn_yaw_rad"] = _rfloat(init["yaw_rad"], 3)
                    snap = tgt.get("spawn_auto_snapped")
                    if isinstance(snap, dict):
                        out["spawn_auto_snapped"] = True
                        out["snap_shift_m"] = _rfloat(snap.get("shift_m"), 3)
                        out["snap_trigger"] = snap.get("trigger")
                        if isinstance(snap.get("requested_xy_m"), list):
                            out["snap_requested_xy_m"] = [_rfloat(v, 2) for v in snap["requested_xy_m"][:2]]
                    else:
                        out["spawn_auto_snapped"] = False
            except (OSError, json.JSONDecodeError):
                pass
            break

    # 2. Request-level prepared speed / reference kinematics
    req_p = rp / "input" / "stage_request.json"
    if req_p.is_file():
        try:
            args = (json.loads(req_p.read_text(encoding="utf-8")) or {}).get("arguments") or {}
            out["prepare_ego_history"] = bool(args.get("prepare_ego_history"))
            if _is_num(args.get("ego_history_target_speed_mps")):
                out["ego_target_speed_15s_mps"] = _rfloat(args["ego_history_target_speed_mps"], 2)
            rk = args.get("reference_kinematics") if isinstance(args.get("reference_kinematics"), dict) else {}
            r_ego = rk.get("ego") if isinstance(rk.get("ego"), dict) else {}
            r_oth = rk.get("other") if isinstance(rk.get("other"), dict) else {}
            sv = r_ego.get("speed_violation_mps") if _is_num(r_ego.get("speed_violation_mps")) else r_ego.get("speed_start_mps")
            ov = r_oth.get("speed_violation_mps") if _is_num(r_oth.get("speed_violation_mps")) else r_oth.get("speed_start_mps")
            ov_start = r_oth.get("speed_start_mps") if _is_num(r_oth.get("speed_start_mps")) else None
            if _is_num(sv):
                out["source_ego_speed_mps"] = _rfloat(sv, 2)
            if _is_num(ov):
                out["source_other_speed_mps"] = _rfloat(ov, 2)
            ov_vals = [float(x) for x in (ov_start, ov) if _is_num(x)]
            if ov_vals:
                out["source_other_peak_speed_mps"] = _rfloat(max(ov_vals), 2)
        except (OSError, json.JSONDecodeError):
            pass

    # 3. Completed result shared_history delivered takeover speed
    res_p = rp / "output" / "result.json"
    if res_p.is_file():
        try:
            rd = json.loads(res_p.read_text(encoding="utf-8"))
            sh = rd.get("shared_history") if isinstance(rd, dict) else None
            if isinstance(sh, dict):
                if _is_num(sh.get("initial_speed_mps")):
                    out["ego_recorded_init_speed_mps"] = _rfloat(sh["initial_speed_mps"], 2)
                if _is_num(sh.get("delivered_takeover_speed_mps")):
                    out["ego_delivered_speed_15s_mps"] = _rfloat(sh["delivered_takeover_speed_mps"], 2)
        except (OSError, json.JSONDecodeError):
            pass

    # 4. Trajectory editing output: post_contact_continuation & dominant failed checks
    te_p = rp / "output" / "attack" / "trajectory_editing" / "output.json"
    if te_p.is_file():
        try:
            te = json.loads(te_p.read_text(encoding="utf-8"))
            if te.get("target_track") and not out.get("target_track"):
                out["target_track"] = str(te["target_track"])
            if te.get("stop_reason") == "unsupported_initial_state":
                meas = te.get("measurements") if isinstance(te.get("measurements"), dict) else {}
                errs = meas.get("errors") if isinstance(meas.get("errors"), list) else []
                out["unsupported_initial_state_errors"] = [str(e) for e in errs[:3]]
            txt_blob = json.dumps(te, ensure_ascii=False)
            out["post_contact_continuation_used"] = "post_contact_lane_" in txt_blob
            sel_cand = te.get("selected_candidate") if isinstance(te.get("selected_candidate"), dict) else {}
            if _is_num(sel_cand.get("first_contact_time_s")):
                out["first_contact_time_s"] = _rfloat(sel_cand["first_contact_time_s"], 2)
            if isinstance(te.get("candidates"), list):
                fc: Counter[str] = Counter()
                for c in te["candidates"]:
                    if not isinstance(c, dict):
                        continue
                    for ck in (c.get("failed_checks") or c.get("task_failed_checks") or ()):
                        if isinstance(ck, str) and ck:
                            fc[ck] += 1
                if fc:
                    out["failed_checks_top"] = [k for k, _ in fc.most_common(4)]
        except (OSError, json.JSONDecodeError):
            pass

    return out


def summarize_vocab_escape_corridor(
    *,
    rollout_dir: str | Path | None = None,
    vocab_path: str | Path | None = None,
    max_safe_vocab_count: int | None = None,
) -> dict[str, Any] | None:
    """Summarize safe avoidance-trajectory directional distribution for defense editing.

    Gracefully returns ``{"safe_count": max_safe_vocab_count}`` when numpy or files are
    unavailable in the lightweight agent interpreter.
    """
    base: dict[str, Any] = {}
    if isinstance(max_safe_vocab_count, int) and max_safe_vocab_count >= 0:
        base["safe_count"] = max_safe_vocab_count
    if not rollout_dir or not vocab_path:
        return base or None
    rd = Path(rollout_dir)
    vp = Path(vocab_path)
    pkl_dir = rd / "pdms_pkl"
    if not (pkl_dir.is_dir() and vp.is_file()):
        return base or None
    try:
        import pickle
        import numpy as np  # type: ignore
    except Exception:
        return base or None

    score_files = sorted(pkl_dir.glob("*_scores.pkl"))
    if not score_files:
        return base or None
    try:
        vocab = np.load(str(vp), mmap_mode="r")
        # Expect shape (N_vocab, T, >=2) in ego-local frame (x forward, y left).
        if vocab.ndim != 3 or vocab.shape[-1] < 2:
            return base or None
        n_vocab = int(vocab.shape[0])
        end_xy = np.asarray(vocab[:, -1, :2], dtype=float)
        best_mask = None
        best_count = -1
        for sf in score_files:
            with sf.open("rb") as fh:
                data = pickle.load(fh)
            if isinstance(data, dict):
                # Support either flat {idx/key: score_arr} or {"score": array, ...}
                arr = data.get("score") if "score" in data else data.get("pdm_score")
                if arr is None:
                    for v in data.values():
                        if isinstance(v, np.ndarray) and v.shape == (n_vocab,):
                            arr = v
                            break
                        if isinstance(v, dict) and isinstance(v.get("score"), np.ndarray) and v["score"].shape == (n_vocab,):
                            arr = v["score"]
                            break
            elif isinstance(data, np.ndarray):
                arr = data
            else:
                arr = None
            if arr is None:
                continue
            arr_np = np.asarray(arr, dtype=float).reshape(-1)
            if arr_np.shape[0] != n_vocab:
                continue
            # Treat score >= 0.8 as safe/clean escape trajectories (or >= 0.5 fallback).
            mask = arr_np >= 0.8
            if not mask.any():
                mask = arr_np >= 0.5
            cnt = int(mask.sum())
            if cnt > best_count:
                best_count = cnt
                best_mask = mask
        if best_mask is None or best_count <= 0:
            return base or None
        safe_end = end_xy[best_mask]
        x_vals = safe_end[:, 0]
        y_vals = safe_end[:, 1]
        left_n = int((y_vals > 1.2).sum())
        right_n = int((y_vals < -1.2).sum())
        straight_n = int(best_count - left_n - right_n)
        brake_n = int((x_vals < 6.0).sum())
        dom_pairs = [("left", left_n), ("right", right_n), ("straight", straight_n)]
        dominant = max(dom_pairs, key=lambda kv: kv[1])[0]
        if brake_n / best_count >= 0.55 and dominant == "straight":
            dominant = "brake"
        base.update({
            "safe_count": max_safe_vocab_count if isinstance(max_safe_vocab_count, int) else best_count,
            "scored_safe_count": best_count,
            "dominant_escape": dominant,
            "left_pct": round(100.0 * left_n / best_count, 1),
            "right_pct": round(100.0 * right_n / best_count, 1),
            "straight_pct": round(100.0 * straight_n / best_count, 1),
            "brake_pct": round(100.0 * brake_n / best_count, 1),
            "median_end_x_m": round(float(np.median(x_vals)), 2),
            "median_end_y_m": round(float(np.median(y_vals)), 2),
        })
        return base
    except Exception:
        return base or None


def _build_episode_key(ep: dict[str, Any]) -> str:
    return "|".join([
        str(ep.get("role_domain") or "attack"),
        str(ep.get("run_id") or ""),
        str(ep.get("source_token") or ""),
        str(ep.get("base_scene_token") or ""),
        str(ep.get("attempt") if ep.get("attempt") is not None else 0),
        str(ep.get("stage") or ""),
    ])


def _upsert_episode(store: dict[str, Any], episode: dict[str, Any]) -> None:
    ek = _build_episode_key(episode)
    episode["episode_key"] = ek
    episodes: list[dict[str, Any]] = store["episodes"]
    for idx, old in enumerate(episodes):
        if isinstance(old, dict) and old.get("episode_key") == ek:
            episodes[idx] = episode
            break
    else:
        episodes.append(episode)
    if len(episodes) > MAX_EPISODES:
        del episodes[:-MAX_EPISODES]


def record_attack_episode(
    *,
    source_token: str,
    base_scene_token: str,
    stage: str,
    attempt: int = 0,
    query_profile: dict[str, Any] | None = None,
    operation: str | None = None,
    run_id: str | None = None,
    accepted: bool = False,
    pdm_score: float | None = None,
    collision_score: float | None = None,
    dac_score: float | None = None,
    ttc_score: float | None = None,
    ego_progress: float | None = None,
    first_violation_step: float | None = None,
    solvable: bool | None = None,
    max_safe_vocab_count: int | None = None,
    threshold: float = 0.5,
    min_violation_step: float = 6.0,
    stop_reason: str | None = None,
    reason: str | None = None,
    t5_run_dir: str | Path | None = None,
    t6_result: dict[str, Any] | None = None,
    t1_result: dict[str, Any] | None = None,
    extra_metrics: dict[str, Any] | None = None,
    injected_rule_ids: list[str] | None = None,
    timestamp: str | None = None,
    policy_version: str | None = None,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Persist a deterministic attack post-mortem card and rebuild synthesized views."""
    src = normalize_scene_token(source_token) or str(source_token or "").strip()
    btok = normalize_scene_token(base_scene_token) or str(base_scene_token or "").strip()
    qp = query_profile or {}
    pver = (policy_version or current_policy_version()).strip()

    # Extract subscores from t6_result if not explicitly passed
    if isinstance(t6_result, dict):
        sub = t6_result.get("pdm_subscores") if isinstance(t6_result.get("pdm_subscores"), dict) else {}
        scenes = sub.get("scenes") if isinstance(sub.get("scenes"), dict) else {}
        row = None
        for k, v in scenes.items():
            if isinstance(v, dict) and str(k).strip().split("-")[-1] == btok:
                row = v
                break
        if row is None and isinstance(sub.get("overall_average"), dict):
            row = sub["overall_average"]
        if isinstance(row, dict):
            if collision_score is None and _is_num(row.get("no_at_fault_collisions")):
                collision_score = float(row["no_at_fault_collisions"])
            if dac_score is None and _is_num(row.get("drivable_area_compliance")):
                dac_score = float(row["drivable_area_compliance"])
            if ttc_score is None and _is_num(row.get("time_to_collision_within_bound")):
                ttc_score = float(row["time_to_collision_within_bound"])
            if ego_progress is None and _is_num(row.get("ego_progress")):
                ego_progress = float(row["ego_progress"])

    outcome_tag = classify_attack_outcome(
        stage=stage,
        accepted=accepted,
        pdm_score=pdm_score,
        collision_score=collision_score,
        dac_score=dac_score,
        first_violation_step=first_violation_step,
        solvable=solvable,
        threshold=threshold,
        min_violation_step=min_violation_step,
        stop_reason=stop_reason,
        reason=reason,
    )

    metrics: dict[str, Any] = {}
    if t5_run_dir:
        metrics.update(extract_tool05_telemetry(t5_run_dir))

    if isinstance(t1_result, dict):
        kin = t1_result.get("kinematics") if isinstance(t1_result.get("kinematics"), dict) else {}
        r_ego = kin.get("ego") if isinstance(kin.get("ego"), dict) else {}
        r_oth = kin.get("other") if isinstance(kin.get("other"), dict) else {}
        sv = r_ego.get("speed_violation_mps") if _is_num(r_ego.get("speed_violation_mps")) else r_ego.get("speed_start_mps")
        ov = r_oth.get("speed_violation_mps") if _is_num(r_oth.get("speed_violation_mps")) else r_oth.get("speed_start_mps")
        ov_start = r_oth.get("speed_start_mps") if _is_num(r_oth.get("speed_start_mps")) else None
        if _is_num(sv) and "source_ego_speed_mps" not in metrics:
            metrics["source_ego_speed_mps"] = _rfloat(sv, 2)
        if _is_num(ov) and "source_other_speed_mps" not in metrics:
            metrics["source_other_speed_mps"] = _rfloat(ov, 2)
        ov_vals = [float(x) for x in (ov_start, ov) if _is_num(x)]
        if ov_vals and "source_other_peak_speed_mps" not in metrics:
            metrics["source_other_peak_speed_mps"] = _rfloat(max(ov_vals), 2)

    if isinstance(t6_result, dict):
        beh = t6_result.get("policy_behavior_summary") if isinstance(t6_result.get("policy_behavior_summary"), dict) else {}
        sb = beh.get("scenes") if isinstance(beh.get("scenes"), list) and beh["scenes"] else []
        s0 = sb[0] if sb and isinstance(sb[0], dict) else beh
        if _is_num(s0.get("initial_speed_mps")):
            metrics["ego_init_speed_mps"] = _rfloat(s0["initial_speed_mps"], 2)
        if _is_num(s0.get("max_speed_mps")):
            metrics["ego_max_speed_mps"] = _rfloat(s0["max_speed_mps"], 2)
        if "stopped_detected" in s0:
            metrics["ego_stopped_detected"] = bool(s0.get("stopped_detected"))
        crep = t6_result.get("collision_report") if isinstance(t6_result.get("collision_report"), dict) else {}
        ca = crep.get("closest_approach") if isinstance(crep.get("closest_approach"), dict) else {}
        if _is_num(crep.get("min_target_clearance_m")):
            metrics["min_target_clearance_m"] = _rfloat(crep["min_target_clearance_m"], 2)
        if _is_num(ca.get("time_s")):
            metrics["closest_time_s"] = _rfloat(ca["time_s"], 2)
        if _is_num(ca.get("target_forward_m")):
            metrics["target_forward_m"] = _rfloat(ca["target_forward_m"], 2)
        if _is_num(ca.get("target_left_m")):
            metrics["target_left_m"] = _rfloat(ca["target_left_m"], 2)
        rlft = t6_result.get("rlft_training_data") if isinstance(t6_result.get("rlft_training_data"), dict) else {}
        if accepted:
            esc = summarize_vocab_escape_corridor(
                rollout_dir=rlft.get("rollout_dir"),
                vocab_path=rlft.get("vocab_path"),
                max_safe_vocab_count=max_safe_vocab_count,
            )
            if esc:
                metrics["escape_corridor"] = esc

    for k, v in (
        ("pdm_score", _rfloat(pdm_score, 4)),
        ("collision_score", _rfloat(collision_score, 3)),
        ("dac_score", _rfloat(dac_score, 3)),
        ("ttc_score", _rfloat(ttc_score, 3)),
        ("ego_progress", _rfloat(ego_progress, 3)),
        ("first_violation_step", _rfloat(first_violation_step, 2)),
    ):
        if v is not None:
            metrics[k] = v
    if solvable is not None:
        metrics["solvable"] = bool(solvable)
    if isinstance(max_safe_vocab_count, int):
        metrics["max_safe_vocab_count"] = max_safe_vocab_count
    if isinstance(extra_metrics, dict):
        for ek, ev in extra_metrics.items():
            if ev is not None:
                metrics[ek] = ev

    episode: dict[str, Any] = {
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
        "policy_version": pver,
        "role_domain": "attack",
        "run_id": str(run_id or (Path(t5_run_dir).name if t5_run_dir else "")),
        "source_token": src,
        "base_scene_token": btok,
        "attempt": int(attempt),
        "stage": str(stage),
        "operation": str(operation or qp.get("operation") or "add_vehicle"),
        "conflict_role": str(qp.get("conflict_role") or "unknown"),
        "map_context": str(qp.get("map_context") or "unknown"),
        "outcome_tag": outcome_tag,
        "accepted": bool(accepted),
        "stop_reason": str(stop_reason) if stop_reason else None,
        "reason_excerpt": str(reason)[:180] if reason else None,
        "injected_rule_ids": sorted({str(r) for r in (injected_rule_ids or ()) if r}),
        "metrics": metrics,
    }

    if memory_enabled() or path is not None:
        _mutate_memory(lambda s: _upsert_episode(s, episode), path=path)
    return episode


def record_defense_episode(
    *,
    base_scene_token: str,
    source_token: str | None = None,
    conflict_role: str | None = None,
    map_context: str | None = None,
    run_id: str | None = None,
    accepted: bool = False,
    failed_checks: list[str] | None = None,
    stop_reason: str | None = None,
    reason: str | None = None,
    escape_direction: str | None = None,
    min_clearance_m: float | None = None,
    peak_accel_mps2: float | None = None,
    injected_rule_ids: list[str] | None = None,
    timestamp: str | None = None,
    policy_version: str | None = None,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Persist a deterministic defense (ego avoidance editing) post-mortem card."""
    btok = normalize_scene_token(base_scene_token) or str(base_scene_token or "").strip()
    src = normalize_scene_token(source_token) if source_token else ""
    outcome_tag = classify_defense_outcome(
        accepted=accepted,
        failed_checks=failed_checks,
        stop_reason=stop_reason,
        reason=reason,
    )
    metrics: dict[str, Any] = {}
    if escape_direction:
        metrics["escape_direction"] = str(escape_direction)
    if _is_num(min_clearance_m):
        metrics["min_clearance_m"] = _rfloat(min_clearance_m, 2)
    if _is_num(peak_accel_mps2):
        metrics["peak_accel_mps2"] = _rfloat(peak_accel_mps2, 2)
    if failed_checks:
        metrics["failed_checks_top"] = [str(c) for c in failed_checks[:4]]

    episode: dict[str, Any] = {
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
        "policy_version": (policy_version or current_policy_version()).strip(),
        "role_domain": "defense",
        "run_id": str(run_id or ""),
        "source_token": src or "",
        "base_scene_token": btok,
        "attempt": 0,
        "stage": "ego_editing",
        "operation": "defense_ego",
        "conflict_role": str(conflict_role or "unknown"),
        "map_context": str(map_context or "unknown"),
        "outcome_tag": outcome_tag,
        "accepted": bool(accepted),
        "stop_reason": str(stop_reason) if stop_reason else None,
        "reason_excerpt": str(reason)[:180] if reason else None,
        "injected_rule_ids": sorted({str(r) for r in (injected_rule_ids or ()) if r}),
        "metrics": metrics,
    }
    if memory_enabled() or path is not None:
        _mutate_memory(lambda s: _upsert_episode(s, episode), path=path)
    return episode


def _safe_median(vals: list[float], ndigits: int = 2) -> float | None:
    clean = [float(v) for v in vals if _is_num(v)]
    if not clean:
        return None
    return round(float(median(clean)), ndigits)


def rebuild_views(store: dict[str, Any], *, policy_version: str | None = None) -> dict[str, Any]:
    """Deterministically recompute all three orthogonal views + rule utility stats."""
    cur_ver = (policy_version or current_policy_version()).strip()
    min_ev = _min_evidence(2)
    disable_min = _auto_disable_min(6)

    episodes = [ep for ep in (store.get("episodes") or []) if isinstance(ep, dict)]
    active = [ep for ep in episodes if str(ep.get("policy_version") or cur_ver) == cur_ver]

    # Rule utility stats
    rstats: dict[str, dict[str, Any]] = {}
    for ep in active:
        tag = str(ep.get("outcome_tag") or "")
        if tag in ("t05_transient_timeout", "defense_transient_timeout"):
            continue
        for rid in ep.get("injected_rule_ids") or ():
            row = rstats.setdefault(rid, {
                "injected": 0,
                "t06_verified": 0,
                "t06_rejected": 0,
                "t05_failed": 0,
                "defense_verified": 0,
                "defense_failed": 0,
                "suppressed": False,
            })
            row["injected"] += 1
            if ep.get("role_domain") == "defense":
                if ep.get("accepted"):
                    row["defense_verified"] += 1
                else:
                    row["defense_failed"] += 1
            elif ep.get("stage") == "tool06":
                if ep.get("accepted"):
                    row["t06_verified"] += 1
                else:
                    row["t06_rejected"] += 1
            else:
                row["t05_failed"] += 1
    for rid, row in rstats.items():
        if disable_min > 0 and row["injected"] >= disable_min:
            if row["t06_verified"] == 0 and row["defense_verified"] == 0:
                row["suppressed"] = True

    src_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rg_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    base_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in active:
        if ep.get("source_token"):
            src_groups[str(ep["source_token"])].append(ep)
        rg_key = f"{ep.get('conflict_role') or 'unknown'}|{ep.get('map_context') or 'unknown'}"
        rg_groups[rg_key].append(ep)
        if ep.get("base_scene_token"):
            base_groups[str(ep["base_scene_token"])].append(ep)

    # 1. by_source_token (rolling window of recent episodes so long runs stay fresh and responsive)
    by_source: dict[str, Any] = {}
    for src, eps in sorted(src_groups.items()):
        atk_all = [e for e in eps if e.get("role_domain", "attack") == "attack"]
        atk = atk_all[-MAX_VIEW_EPISODES_PER_KEY:]
        counts = Counter(str(e.get("outcome_tag") or "") for e in atk)
        timeouts = counts.pop("t05_transient_timeout", 0)
        verified_eps = [e for e in atk if e.get("accepted")]
        yielded_eps = [e for e in atk if e.get("outcome_tag") == "t06_policy_yielded"]
        overshoot_eps = [
            e for e in atk
            if e.get("outcome_tag") in ("t06_too_early", "t06_early_and_unsolvable", "t06_unsolvable_dead_end")
        ]
        geom_eps = [e for e in atk if e.get("outcome_tag") == "t05_geometry_infeasible"]
        snapped_n = sum(1 for e in atk if (e.get("metrics") or {}).get("spawn_auto_snapped") is True)

        src_ego_v = _safe_median([(e.get("metrics") or {}).get("source_ego_speed_mps") for e in atk])
        src_oth_v = _safe_median([(e.get("metrics") or {}).get("source_other_speed_mps") for e in atk])
        src_oth_peak_v = _safe_median([
            (e.get("metrics") or {}).get("source_other_peak_speed_mps")
            if _is_num((e.get("metrics") or {}).get("source_other_peak_speed_mps"))
            else (e.get("metrics") or {}).get("source_other_speed_mps")
            for e in atk
        ])
        yield_ego_v = _safe_median([(e.get("metrics") or {}).get("ego_init_speed_mps") for e in yielded_eps])
        yield_clr = _safe_median([(e.get("metrics") or {}).get("min_target_clearance_m") for e in yielded_eps])
        yield_pdm = _safe_median([(e.get("metrics") or {}).get("pdm_score") for e in yielded_eps], 3)
        ver_vstep = _safe_median([(e.get("metrics") or {}).get("first_violation_step") for e in verified_eps], 1)
        ver_ego_v = _safe_median([(e.get("metrics") or {}).get("ego_init_speed_mps") for e in verified_eps])
        ver_atk_v = _safe_median([(e.get("metrics") or {}).get("attack_init_speed_mps") for e in verified_eps])

        roles = Counter(e.get("conflict_role") for e in atk if e.get("conflict_role") and e.get("conflict_role") != "unknown")
        maps = Counter(e.get("map_context") for e in atk if e.get("map_context") and e.get("map_context") != "unknown")
        primary_role = roles.most_common(1)[0][0] if roles else "unknown"
        primary_map = maps.most_common(1)[0][0] if maps else "unknown"

        t04_hints: list[dict[str, str]] = []
        t05_hints: list[dict[str, str]] = []
        rec_ego_speed: float | None = None
        clamp_refine = bool(overshoot_eps)

        if len(yielded_eps) >= min_ev:
            anchor_v = max([v for v in (src_ego_v, yield_ego_v, 5.5) if v is not None])
            rec_ego_speed = round(min(10.5, max(5.5, anchor_v + 1.2)), 2)
            slow_other = src_oth_peak_v is not None and src_oth_peak_v <= 2.0 and primary_role != "stationary"
            clr_txt = f", median clearance {yield_clr:.1f}m" if yield_clr is not None else ""
            pdm_txt = f" (median PDM={yield_pdm:.2f}{clr_txt})" if yield_pdm is not None else ""
            if slow_other:
                t05_hints.append({
                    "id": f"src_policy_yielded_slow_other:{src}",
                    "text": (
                        f"Source memory: baseline VAD braked safely in {len(yielded_eps)} prior runs{pdm_txt}. "
                        f"Do NOT creep early at {src_oth_v:.1f} m/s across ego's far sightline; "
                        f"delay entry / use higher crossing speed to converge around t=3.5-5.0s inside stopping distance."
                    ),
                })
            else:
                t05_hints.append({
                    "id": f"src_policy_yielded:{src}",
                    "text": (
                        f"Source memory: baseline VAD avoided collision in {len(yielded_eps)} prior runs{pdm_txt}. "
                        f"Converge closer in time around t=3.5-5.0s so ego cannot easily brake far ahead."
                    ),
                })

        if overshoot_eps:
            tags_txt = ",".join(sorted({str(e.get("outcome_tag")) for e in overshoot_eps}))
            t05_hints.append({
                "id": f"src_overshoot_guard:{src}",
                "text": (
                    f"Source memory: {len(overshoot_eps)} prior run(s) overshot ({tags_txt}). "
                    "Keep first_contact_s >= 3.5s (step >= 7) and preserve at least one lateral escape margin."
                ),
            })

        if len(geom_eps) >= min_ev:
            t04_hints.append({
                "id": f"src_geom_filter:{src}",
                "text": (
                    f"Prior {len(geom_eps)} edits hit geometry infeasibility; prefer wider intersection/branch "
                    "geometry well inside 3DGS road-height coverage away from narrow curbs."
                ),
            })
            t05_hints.append({
                "id": f"src_geom_spawn:{src}",
                "text": (
                    f"Source memory: {len(geom_eps)} prior runs failed geometry search (no_feasible_goal/budget). "
                    "Place spawn squarely centered in a wide lane and relocate initial pose early if goals fail."
                ),
            })

        if len(verified_eps) >= min_ev and ver_vstep is not None:
            sp_parts = []
            if ver_ego_v is not None:
                sp_parts.append(f"ego~{ver_ego_v:.1f}m/s")
            if ver_atk_v is not None:
                sp_parts.append(f"attack~{ver_atk_v:.1f}m/s")
            sp_str = f" ({', '.join(sp_parts)})" if sp_parts else ""
            t05_hints.append({
                "id": f"src_verified_envelope:{src}",
                "text": (
                    f"Source memory: {len(verified_eps)} verified failures succeeded around "
                    f"step~{ver_vstep:.1f} (t~{ver_vstep*0.5:.1f}s){sp_str}."
                ),
            })

        by_source[src] = {
            "conflict_role": primary_role,
            "map_context": primary_map,
            "episode_count": len(atk) - timeouts,
            "transient_timeouts": timeouts,
            "verified_count": len(verified_eps),
            "outcome_counts": dict(sorted(counts.items())),
            "spawn_auto_snapped_count": snapped_n,
            "source_ego_speed_mps": src_ego_v,
            "source_other_speed_mps": src_oth_v,
            "yielded_count": len(yielded_eps),
            "yielded_median_ego_speed_mps": yield_ego_v,
            "yielded_median_clearance_m": yield_clr,
            "yielded_median_pdm": yield_pdm,
            "overshoot_count": len(overshoot_eps),
            "geometry_infeasible_count": len(geom_eps),
            "verified_median_vstep": ver_vstep,
            "verified_median_ego_speed_mps": ver_ego_v,
            "verified_median_attack_speed_mps": ver_atk_v,
            "recommended_a0_ego_speed_mps": rec_ego_speed,
            "clamp_refine_step": clamp_refine,
            "tool04_hints": t04_hints[:2],
            "tool05_hints": t05_hints[:3],
        }

    # 2. by_role_geometry (rolling window per role|map bucket)
    by_rg: dict[str, Any] = {}
    for rg, eps in sorted(rg_groups.items()):
        atk = [e for e in eps if e.get("role_domain", "attack") == "attack" and e.get("outcome_tag") != "t05_transient_timeout"][-MAX_VIEW_EPISODES_PER_KEY:]
        dfn = [e for e in eps if e.get("role_domain") == "defense" and e.get("outcome_tag") != "defense_transient_timeout"][-MAX_VIEW_EPISODES_PER_KEY:]
        ver = [e for e in atk if e.get("accepted")]
        counts = Counter(str(e.get("outcome_tag") or "") for e in atk)
        escape_dom = Counter()
        for e in ver:
            ec = (e.get("metrics") or {}).get("escape_corridor")
            if isinstance(ec, dict) and ec.get("dominant_escape"):
                escape_dom[str(ec["dominant_escape"])] += 1
        overshoot_n = sum(
            counts[k] for k in ("t06_too_early", "t06_early_and_unsolvable", "t06_unsolvable_dead_end")
        )
        t05_hints_rg: list[dict[str, str]] = []
        if overshoot_n >= min_ev:
            t05_hints_rg.append({
                "id": f"rg_overshoot:{rg}",
                "text": (
                    f"Role memory ({rg}): {overshoot_n} prior overshoots (too-early/unsolvable). "
                    "Avoid aggressive speed jumps; target contact in t=3.5-5.0s with an open escape side."
                ),
            })
        ver_vsteps = [float((e.get("metrics") or {})["first_violation_step"]) for e in ver if _is_num((e.get("metrics") or {}).get("first_violation_step"))]
        if len(ver_vsteps) >= min_ev:
            t05_hints_rg.append({
                "id": f"rg_sweet_spot:{rg}",
                "text": (
                    f"Role memory ({rg}): {len(ver)} verified hits clustered at "
                    f"vstep {min(ver_vsteps):.0f}-{max(ver_vsteps):.0f} (median {median(ver_vsteps):.1f})."
                ),
            })
        by_rg[rg] = {
            "attack_episodes": len(atk),
            "verified_count": len(ver),
            "outcome_counts": dict(sorted(counts.items())),
            "verified_median_vstep": _safe_median(ver_vsteps, 1),
            "verified_median_ego_speed_mps": _safe_median([(e.get("metrics") or {}).get("ego_init_speed_mps") for e in ver]),
            "verified_median_attack_speed_mps": _safe_median([(e.get("metrics") or {}).get("attack_init_speed_mps") for e in ver]),
            "verified_median_safe_vocab": _safe_median([(e.get("metrics") or {}).get("max_safe_vocab_count") for e in ver], 0),
            "continuation_verified_count": sum(1 for e in ver if (e.get("metrics") or {}).get("post_contact_continuation_used")),
            "snap_verified_count": sum(1 for e in ver if (e.get("metrics") or {}).get("spawn_auto_snapped")),
            "overshoot_count": overshoot_n,
            "dominant_escape_modes": dict(escape_dom),
            "defense_episodes": len(dfn),
            "defense_verified_count": sum(1 for e in dfn if e.get("accepted")),
            "defense_outcomes": dict(sorted(Counter(str(e.get("outcome_tag") or "") for e in dfn).items())),
            "tool05_hints": t05_hints_rg[:2],
        }

    # 3. by_base_scene
    by_base: dict[str, Any] = {}
    for bt, eps in sorted(base_groups.items()):
        anchors: list[dict[str, Any]] = []
        snaps: list[dict[str, Any]] = []
        geom_roles: set[str] = set()
        failed_existing_tracks: set[str] = set()
        verified_existing_tracks: list[dict[str, Any]] = []
        fchecks: Counter[str] = Counter()
        def_priors: list[dict[str, Any]] = []
        for e in eps:
            m = e.get("metrics") or {}
            tag = str(e.get("outcome_tag") or "")
            if tag == "t05_transient_timeout":
                continue
            for ck in m.get("failed_checks_top") or ():
                fchecks[str(ck)] += 1
            ep_op = str(e.get("operation") or m.get("target_operation") or "")
            trk = str(m.get("target_track") or "")
            if ep_op == "edit_existing" and trk and not trk.startswith("synthetic_vehicle_"):
                if tag in ("t05_unsupported_initial_state", "t05_geometry_infeasible"):
                    failed_existing_tracks.add(trk)
                elif e.get("role_domain", "attack") == "attack" and e.get("accepted"):
                    verified_existing_tracks.append({
                        "source_token": e.get("source_token"),
                        "role": e.get("conflict_role"),
                        "track_id": trk,
                        "pdm": m.get("pdm_score"),
                        "vstep": m.get("first_violation_step"),
                    })
            if m.get("spawn_auto_snapped") and isinstance(m.get("spawn_xy_m"), list):
                snaps.append({
                    "role": e.get("conflict_role"),
                    "requested_xy_m": m.get("snap_requested_xy_m"),
                    "snapped_xy_m": m.get("spawn_xy_m"),
                    "shift_m": m.get("snap_shift_m"),
                    "trigger": m.get("snap_trigger"),
                })
            if tag == "t05_geometry_infeasible" and e.get("conflict_role"):
                geom_roles.add(str(e["conflict_role"]))
            if e.get("role_domain", "attack") == "attack" and e.get("accepted"):
                if isinstance(m.get("spawn_xy_m"), list):
                    anchors.append({
                        "source_token": e.get("source_token"),
                        "role": e.get("conflict_role"),
                        "x_m": m["spawn_xy_m"][0],
                        "y_m": m["spawn_xy_m"][1],
                        "yaw_rad": m.get("spawn_yaw_rad"),
                        "speed_mps": m.get("attack_init_speed_mps"),
                        "pdm": m.get("pdm_score"),
                        "vstep": m.get("first_violation_step"),
                        "snapped": bool(m.get("spawn_auto_snapped")),
                    })
                def_priors.append({
                    "source_token": e.get("source_token"),
                    "role": e.get("conflict_role"),
                    "vstep": m.get("first_violation_step"),
                    "first_contact_time_s": m.get("first_contact_time_s"),
                    "max_safe_vocab_count": m.get("max_safe_vocab_count"),
                    "escape_corridor": m.get("escape_corridor"),
                })
        by_base[bt] = {
            "episode_count": len(eps),
            "verified_spawn_anchors": anchors[-6:],
            "verified_existing_tracks": verified_existing_tracks[-6:],
            "failed_existing_tracks": sorted(failed_existing_tracks)[-20:],
            "tight_edge_snaps": snaps[-4:],
            "geometry_fail_roles": sorted(geom_roles),
            "failed_check_counts": dict(fchecks.most_common(5)),
            "defense_priors": def_priors[-6:],
        }

    store["policy_version"] = cur_ver
    store["by_source_token"] = by_source
    store["by_role_geometry"] = by_rg
    store["by_base_scene"] = by_base
    store["rule_stats"] = rstats
    return store


def query_attack_memory(
    *,
    source_token: str | None = None,
    conflict_role: str | None = None,
    map_context: str | None = None,
    base_scene_token: str | None = None,
    operation: str | None = None,
    path: str | Path | None = None,
    max_tool05_hints: int = 3,
    max_chars: int = 420,
    max_tool04_chars: int = 280,
) -> dict[str, Any]:
    """Return bounded soft tactical priors for Tool 04 / Tool 05 (never hard locks)."""
    empty = {
        "tool04_hints": [],
        "tool04_rule_ids": [],
        "tool05_hints": [],
        "tool05_prompt_suffix": "",
        "suggested_a0_ego_speed_mps": None,
        "clamp_refine_step": False,
        "avoid_existing_tracks": [],
        "injected_rule_ids": [],
    }
    if not memory_enabled() and path is None:
        return empty
    store = load_memory(path)
    if str(store.get("policy_version") or "") != current_policy_version():
        rebuild_views(store)

    rstats = store.get("rule_stats") or {}

    def _allowed(rid: str) -> bool:
        return not bool((rstats.get(rid) or {}).get("suppressed"))

    src = normalize_scene_token(source_token) if source_token else None
    btok = normalize_scene_token(base_scene_token) if base_scene_token else None
    rg_key = f"{conflict_role or 'unknown'}|{map_context or 'unknown'}"

    src_row = (store.get("by_source_token") or {}).get(src) if src else None
    rg_row = (store.get("by_role_geometry") or {}).get(rg_key)
    base_row = (store.get("by_base_scene") or {}).get(btok) if btok else None

    t04_hints: list[str] = []
    t04_rule_ids: list[str] = []
    t05_items: list[tuple[str, str]] = []
    suggested_speed: float | None = None
    clamp_refine = False
    is_edit_existing = (operation == "edit_existing")
    avoid_existing_tracks = (
        list(base_row.get("failed_existing_tracks") or ())
        if isinstance(base_row, dict) else []
    )

    if isinstance(src_row, dict):
        if _is_num(src_row.get("recommended_a0_ego_speed_mps")):
            suggested_speed = float(src_row["recommended_a0_ego_speed_mps"])
        clamp_refine = bool(src_row.get("clamp_refine_step"))
        for item in src_row.get("tool04_hints") or ():
            rid = str(item.get("id") or "") if isinstance(item, dict) else ""
            if isinstance(item, dict) and item.get("text") and _allowed(rid) and len(t04_hints) < 2:
                t04_hints.append(str(item["text"]))
                if rid:
                    t04_rule_ids.append(rid)
        for item in src_row.get("tool05_hints") or ():
            if len(t05_items) >= max_tool05_hints:
                break
            rid = str(item.get("id") or "") if isinstance(item, dict) else ""
            if is_edit_existing and rid.startswith("src_geom_spawn:"):
                continue
            if isinstance(item, dict) and item.get("text") and _allowed(rid):
                t05_items.append((rid, str(item["text"])))

    if isinstance(rg_row, dict):
        if int(rg_row.get("overshoot_count") or 0) >= _min_evidence(2):
            clamp_refine = True
        for item in rg_row.get("tool05_hints") or ():
            if len(t05_items) >= max_tool05_hints:
                break
            rid = str(item.get("id") or "") if isinstance(item, dict) else ""
            if isinstance(item, dict) and item.get("text") and _allowed(rid):
                # Avoid duplicating source overshoot hint if already included.
                if rid.startswith("rg_overshoot:") and any("src_overshoot_guard:" in r for r, _ in t05_items):
                    continue
                t05_items.append((rid, str(item["text"])))

    if isinstance(base_row, dict) and len(t05_items) < max_tool05_hints and not is_edit_existing:
        anchors = base_row.get("verified_spawn_anchors") or []
        same_role = [a for a in anchors if conflict_role and a.get("role") == conflict_role]
        pick = (same_role or anchors)[-1] if (same_role or anchors) else None
        if isinstance(pick, dict) and _is_num(pick.get("x_m")) and _is_num(pick.get("y_m")):
            rid = f"base_anchor:{btok}"
            if _allowed(rid):
                t05_items.append((
                    rid,
                    f"Base-scene memory: prior legal spawn near ({pick['x_m']:.1f}, {pick['y_m']:.1f}) "
                    f"(role={pick.get('role')}, vstep={pick.get('vstep')}) succeeded inside road coverage.",
                ))

    if is_edit_existing and isinstance(base_row, dict) and avoid_existing_tracks and len(t04_hints) < 2:
        t04_hints.append(
            f"该底场景曾有 {len(avoid_existing_tracks)} 辆既有车因初始运动/几何不可行失败，已自动排除，请优先选择行驶平顺的既有车。"
        )

    suffix_parts: list[str] = []
    used_len = 0
    kept_t05: list[str] = []
    kept_t05_ids: list[str] = []
    for rid, h in t05_items[:max_tool05_hints]:
        add_len = len(h) + (1 if suffix_parts else 0)
        if suffix_parts and used_len + add_len > max_chars:
            break
        suffix_parts.append(h[:max_chars])
        kept_t05.append(h)
        if rid:
            kept_t05_ids.append(rid)
        used_len += add_len

    bounded_t04: list[str] = []
    used_t04 = 0
    for h in t04_hints[:2]:
        add_len = len(h) + (1 if bounded_t04 else 0)
        if bounded_t04 and used_t04 + add_len > max_tool04_chars:
            break
        bounded_t04.append(h[:max_tool04_chars])
        used_t04 += add_len

    prompt_suffix = f" [Memory prior: {' '.join(suffix_parts)}]" if suffix_parts else ""
    return {
        "tool04_hints": bounded_t04,
        "tool04_rule_ids": sorted(set(t04_rule_ids)),
        "tool05_hints": kept_t05,
        "tool05_prompt_suffix": prompt_suffix,
        "suggested_a0_ego_speed_mps": suggested_speed,
        "clamp_refine_step": clamp_refine,
        "avoid_existing_tracks": avoid_existing_tracks,
        "injected_rule_ids": sorted(set(kept_t05_ids)),
    }


def query_defense_memory(
    base_scene_token: str,
    *,
    source_token: str | None = None,
    conflict_role: str | None = None,
    map_context: str | None = None,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Return compact avoidance-corridor priors for defense (ego) editing."""
    store = load_memory(path)
    btok = normalize_scene_token(base_scene_token) or str(base_scene_token or "").strip()
    src = normalize_scene_token(source_token) if source_token else None
    base_row = (store.get("by_base_scene") or {}).get(btok) or {}
    priors = base_row.get("defense_priors") or []
    matched = [p for p in priors if src and p.get("source_token") == src]
    pick = (matched or priors)[-1] if (matched or priors) else None
    rg_key = f"{conflict_role or 'unknown'}|{map_context or 'unknown'}"
    rg_row = (store.get("by_role_geometry") or {}).get(rg_key) or {}
    hints: list[str] = []
    if isinstance(pick, dict):
        ec = pick.get("escape_corridor")
        if isinstance(ec, dict) and ec.get("dominant_escape"):
            hints.append(
                f"8192-vocab escape prior: dominant={ec['dominant_escape']} "
                f"(left={ec.get('left_pct')}%, right={ec.get('right_pct')}%, brake={ec.get('brake_pct')}%, "
                f"safe={ec.get('safe_count')})."
            )
        elif pick.get("max_safe_vocab_count") is not None:
            hints.append(
                f"Attack violation near step={pick.get('vstep')} with {pick['max_safe_vocab_count']} safe vocab trajectories."
            )
    dom_modes = rg_row.get("dominant_escape_modes") or {}
    if dom_modes:
        top_mode = max(dom_modes.items(), key=lambda kv: kv[1])[0]
        hints.append(f"Role ({rg_key}) historical safe escape tendency: {top_mode}.")
    return {
        "base_scene_token": btok,
        "attack_prior": pick,
        "role_escape_modes": dom_modes,
        "defense_hints": hints[:2],
    }
