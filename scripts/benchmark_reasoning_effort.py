#!/usr/bin/env python3
"""Controlled A/B benchmark comparing MiniMax-M4 reasoning_effort='max' vs 'high'.

Runs Tool 04 (Dual-BEV edit planner) + Tool 05 (scene_editing trajectory generator)
WITHOUT Tool 06 WorldEngine rendering, repeated N times (default 3) across fixed real
(add_vehicle + edit_existing) cases, interleaving arms to cancel API load drift.

Usage:
  environments/agent/.venv/bin/python scripts/benchmark_reasoning_effort.py \
      --repeats 3 --out-dir outputs/benchmarks/effort_ab_20261208
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.api_key_lease import (
    LEASE_DIR_ENV,
    LEASE_PER_KEY_ENV,
    LEASE_SLOTS_ENV,
    quarantine_api_key_slot,
)

# Maps desired MiniMax-M4 API reasoning_effort -> config/env effort level in common/api_profiles.py
# (request_dialect='thinking': level 'high' -> API 'max', level 'medium' -> API 'high', 'low' -> 'low').
EFFORT_TO_ENV_LEVEL = {
    "max": "high",
    "high": "medium",
    "low": "low",
}

DEFAULT_CASES = [
    {
        "case_id": "add_oncoming_tjunc",
        "operation": "add_vehicle",
        "source_token": "2d578825c3a8565f",
        "base_token": "84966a8ba23a5d33",
    },
    {
        "case_id": "add_oncoming_straight",
        "operation": "add_vehicle",
        "source_token": "23d647e77f2d515e",
        "base_token": "429bbb65947e59c8",
    },
    {
        "case_id": "edit_ex_oncoming_tjunc",
        "operation": "edit_existing",
        "source_token": "2d578825c3a8565f",
        "base_token": "d023b77af22c51a3",
    },
    {
        "case_id": "edit_ex_lead_straight",
        "operation": "edit_existing",
        "source_token": "76a0c83f0b6453a0",
        "base_token": "691e351832a75fd6",
    },
]


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _find_cached_t01(source_token: str) -> Path:
    matches = sorted((PROJECT_ROOT / "outputs").rglob(f"{source_token}/tool01_result.json"))
    if not matches:
        raise FileNotFoundError(f"No cached tool01_result.json found for {source_token}")
    return matches[-1]


def _find_single_t03_envelope(source_token: str, base_token: str) -> dict[str, Any]:
    candidates = sorted((PROJECT_ROOT / "outputs").rglob(f"{source_token}/tool03_round*.json"))
    if not candidates:
        candidates = sorted((PROJECT_ROOT / "outputs").rglob("tool03_round*.json"))
    for p in reversed(candidates):
        try:
            env = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        res = env.get("result") or {}
        top_ref = res.get("scene_ref")
        if isinstance(top_ref, dict) and str(top_ref.get("scene_token") or "").split("-")[-1] == base_token:
            return {
                **env,
                "result": {**res, "scene_ref": top_ref, "alternatives": []},
            }
        for alt in res.get("alternatives") or []:
            if not isinstance(alt, dict):
                continue
            ref = alt.get("scene_ref")
            if isinstance(ref, dict) and str(ref.get("scene_token") or "").split("-")[-1] == base_token:
                return {
                    **env,
                    "result": {
                        **res,
                        "scene_ref": ref,
                        "source_file": alt.get("source_file") or res.get("source_file"),
                        "alternatives": [],
                    },
                }
    raise FileNotFoundError(f"No cached tool03 scene_ref found for base_token={base_token}")


def _extract_tool05_metrics(run_dir_raw: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "api_reasoning_efforts": [],
        "http_calls": 0,
        "http_ok": 0,
        "http_empty": 0,
        "http_err": 0,
        "http_avg_s": None,
        "http_ttft_avg_s": None,
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "total_reasoning_chars": 0,
        "object_turns": 0,
        "edit_turns": 0,
        "accepted_candidate_id": None,
        "reference_screen_passed": None,
        "min_ego_clearance_m": None,
        "official_road_worst_margin_m": None,
        "road_surface_max_residual_m": None,
        "max_speed_mps": None,
        "max_abs_accel_mps2": None,
        "spawn_auto_snapped": None,
        "target_track": None,
    }
    if not run_dir_raw:
        return out
    rdir = Path(run_dir_raw)
    if not rdir.is_dir():
        return out

    efforts: set[str] = set()
    elapseds: list[float] = []
    ttfts: list[float] = []
    req_root = rdir / "output" / "attack" / "requests"
    if req_root.is_dir():
        for qdir in sorted(req_root.iterdir()):
            if not qdir.is_dir():
                continue
            if qdir.name.startswith("object_"):
                out["object_turns"] += 1
            elif qdir.name.startswith("edit_"):
                out["edit_turns"] += 1
            for adir in sorted(qdir.glob("attempt_*")):
                if not adir.is_dir():
                    continue
                out["http_calls"] += 1
                req_p = adir / "request.json"
                if req_p.is_file():
                    try:
                        rp = json.loads(req_p.read_text(encoding="utf-8"))
                        eff = (rp.get("payload") or {}).get("reasoning_effort")
                        if eff:
                            efforts.add(str(eff))
                    except Exception:
                        pass
                res_p = adir / "result.json"
                err_p = adir / "error.json"
                if res_p.is_file():
                    try:
                        rj = json.loads(res_p.read_text(encoding="utf-8"))
                        if rj.get("status") == "received":
                            out["http_ok"] += 1
                            if isinstance(rj.get("elapsed_seconds"), (int, float)):
                                elapseds.append(float(rj["elapsed_seconds"]))
                            ttft = (rj.get("timing") or {}).get("first_chunk_seconds")
                            if isinstance(ttft, (int, float)):
                                ttfts.append(float(ttft))
                    except Exception:
                        pass
                elif err_p.is_file():
                    try:
                        ej = json.loads(err_p.read_text(encoding="utf-8"))
                        if ej.get("failure_kind") == "empty_stream_response":
                            out["http_empty"] += 1
                        else:
                            out["http_err"] += 1
                    except Exception:
                        out["http_err"] += 1
                resp_p = adir / "response.json"
                if resp_p.is_file():
                    try:
                        rsp = json.loads(resp_p.read_text(encoding="utf-8"))
                        usage = rsp.get("usage") or {}
                        if isinstance(usage.get("prompt_tokens"), int):
                            out["total_prompt_tokens"] += usage["prompt_tokens"]
                        if isinstance(usage.get("completion_tokens"), int):
                            out["total_completion_tokens"] += usage["completion_tokens"]
                    except Exception:
                        pass
                rtxt_p = adir / "reasoning.txt"
                if rtxt_p.is_file():
                    try:
                        out["total_reasoning_chars"] += len(rtxt_p.read_text(encoding="utf-8", errors="ignore"))
                    except Exception:
                        pass

    out["api_reasoning_efforts"] = sorted(efforts)
    if elapseds:
        out["http_avg_s"] = round(sum(elapseds) / len(elapseds), 2)
    if ttfts:
        out["http_ttft_avg_s"] = round(sum(ttfts) / len(ttfts), 2)

    obj_p = rdir / "output" / "attack" / "object_selection" / "output.json"
    if obj_p.is_file():
        try:
            oj = json.loads(obj_p.read_text(encoding="utf-8"))
            tgt = oj.get("target") or {}
            out["spawn_auto_snapped"] = bool(tgt.get("spawn_auto_snapped"))
            out["target_track"] = tgt.get("track_id")
        except Exception:
            pass

    te_dir = rdir / "output" / "attack" / "trajectory_editing"
    sub_p = te_dir / "accepted-submission.json"
    if sub_p.is_file():
        try:
            sj = json.loads(sub_p.read_text(encoding="utf-8"))
            cid = sj.get("candidate_id")
            out["accepted_candidate_id"] = cid
            if cid:
                ev_p = te_dir / "candidates" / str(cid) / "evaluation.json"
                if ev_p.is_file():
                    ev = json.loads(ev_p.read_text(encoding="utf-8"))
                    out["reference_screen_passed"] = ev.get("reference_screen_passed")
                    out["min_ego_clearance_m"] = ev.get("min_ego_clearance_m")
                    gf = ev.get("geometry_feedback") or {}
                    road_ev = gf.get("road_evidence") or {}
                    if isinstance(road_ev.get("worst_corner_margin_m"), (int, float)):
                        out["official_road_worst_margin_m"] = round(float(road_ev["worst_corner_margin_m"]), 3)
                    rs_ev = ev.get("road_surface_evidence") or gf.get("road_surface_evidence") or {}
                    if isinstance(rs_ev.get("max_corner_residual_m"), (int, float)):
                        out["road_surface_max_residual_m"] = round(float(rs_ev["max_corner_residual_m"]), 4)
                    vm = ev.get("vehicle_motion") or {}
                    if isinstance(vm.get("max_speed_mps"), (int, float)):
                        out["max_speed_mps"] = round(float(vm["max_speed_mps"]), 2)
                    if isinstance(vm.get("max_abs_acceleration_mps2"), (int, float)):
                        out["max_abs_accel_mps2"] = round(float(vm["max_abs_acceleration_mps2"]), 2)
        except Exception:
            pass
    return out


def _run_one_case_worker(
    *,
    case: dict[str, Any],
    effort_name: str,
    repeat_idx: int,
    preferred_slot: int,
    lease_dir: Path,
    scratch_exp: Path,
    scratch_mem: Path,
    case_out: Path,
) -> dict[str, Any]:
    """Run one (effort, repeat, case) in an isolated child python process with exact effort env."""
    env_level = EFFORT_TO_ENV_LEVEL[effort_name]
    case_out.parent.mkdir(parents=True, exist_ok=True)
    worker_code = r"""
import json, os, sys, time
from pathlib import Path
PROJECT_ROOT = Path(os.environ["BENCH_ROOT"])
sys.path.insert(0, str(PROJECT_ROOT))
from agent.llm_client import LLMClient
from mcp_servers.scene_editing.core.adversarial.llm_request_policy import effective_reasoning_effort
from mcp_servers.scene_editing.adapter.service import _run_single_attack_rank
from tools.registry import call_tool

spec = json.loads(Path(os.environ["BENCH_SPEC_PATH"]).read_text(encoding="utf-8"))
t0 = time.perf_counter()
client = LLMClient(component="edit_planner", key_slot=spec["preferred_slot"])
t04_eff = effective_reasoning_effort(client.request_profile)
t04_payload = {
    "failure_analysis": spec["t01_path"],
    "retrieval_result": spec["t03_envelope"],
    "operation": spec["operation"],
    "evaluate_all_candidates": False,
    "_llm_client": client,
    "_key_slot": spec["preferred_slot"],
}
t04_start = time.perf_counter()
t04_env = call_tool("edit_planner", t04_payload)
t04_elapsed = round(time.perf_counter() - t04_start, 2)
t04_usage = client.last_usage if isinstance(client.last_usage, dict) else {}
t04_metrics = dict(getattr(client, "last_request_metrics", None) or {})

rec = {
    "case_id": spec["case_id"],
    "operation": spec["operation"],
    "source_token": spec["source_token"],
    "base_token": spec["base_token"],
    "effort": spec["effort"],
    "repeat": spec["repeat"],
    "preferred_slot": spec["preferred_slot"],
    "t04_effective_effort": t04_eff,
    "t04_status": t04_env.get("status"),
    "t04_elapsed_s": t04_elapsed,
    "t04_prompt_tokens": t04_usage.get("prompt_tokens"),
    "t04_completion_tokens": t04_usage.get("completion_tokens"),
    "t04_key_slot": t04_metrics.get("key_slot"),
    "t04_suitability": None,
    "t04_target_vehicle_id": None,
    "t04_auto_snapped": 0,
    "t04_pruned_anchors": 0,
    "t04_error": None,
    "t05_status": "skipped",
    "t05_stop_reason": None,
    "t05_elapsed_s": None,
    "t05_run_dir": None,
    "t05_error": None,
}
if t04_env.get("status") == "success":
    t04_res = t04_env["result"]
    ev = t04_res.get("evidence") or {}
    rec["t04_suitability"] = t04_res.get("suitability")
    rec["t04_auto_snapped"] = int(ev.get("auto_snapped_anchor_count") or 0)
    rec["t04_pruned_anchors"] = int(ev.get("pruned_invalid_anchor_count") or 0)
    ai = t04_res.get("attack_input")
    if isinstance(ai, dict):
        rec["t04_target_vehicle_id"] = ai.get("target_track")
    if t04_res.get("suitability") == "ready" and isinstance(ai, dict):
        t05_start = time.perf_counter()
        try:
            t05_res = _run_single_attack_rank(
                ai,
                key_slot=spec["preferred_slot"],
            )
            rec["t05_elapsed_s"] = round(time.perf_counter() - t05_start, 2)
            rec["t05_status"] = t05_res.get("status")
            rec["t05_stop_reason"] = t05_res.get("stop_reason")
            rec["t05_run_dir"] = t05_res.get("run_dir")
        except Exception as exc:
            rec["t05_elapsed_s"] = round(time.perf_counter() - t05_start, 2)
            rec["t05_status"] = "error"
            rec["t05_error"] = f"{type(exc).__name__}: {str(exc)[:240]}"
            details = getattr(exc, "details", None)
            if isinstance(details, dict) and details.get("run_dir"):
                rec["t05_run_dir"] = details.get("run_dir")
                rec["t05_stop_reason"] = details.get("stop_reason")
else:
    rec["t04_error"] = str((t04_env.get("error") or {}).get("message") or "")[:240]

rec["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
Path(os.environ["BENCH_OUT_PATH"]).write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
"""
    spec_path = case_out.with_suffix(".spec.json")
    _atomic_write_json(spec_path, {
        **case,
        "effort": effort_name,
        "repeat": repeat_idx,
        "preferred_slot": preferred_slot,
    })

    env = os.environ.copy()
    env.update({
        "PYTHONUNBUFFERED": "1",
        "BENCH_ROOT": str(PROJECT_ROOT),
        "BENCH_SPEC_PATH": str(spec_path),
        "BENCH_OUT_PATH": str(case_out),
        "LLM_REASONING_EFFORT": env_level,
        "FAILURE_ANALYZER_REASONING_EFFORT": env_level,
        "SCENE_INSTANCE_GENERATOR_REASONING_EFFORT": env_level,
        "EDIT_PLANNER_REASONING_EFFORT": env_level,
        "ATTACK_EDITOR_REASONING_EFFORT": env_level,
        "EGO_EDITOR_REASONING_EFFORT": env_level,
        LEASE_DIR_ENV: str(lease_dir),
        LEASE_SLOTS_ENV: "5",
        LEASE_PER_KEY_ENV: "1",
        "ADAGENT_SCENE_EXPERIENCE_PATH": str(scratch_exp),
        "ADAGENT_TRAJECTORY_MEMORY_PATH": str(scratch_mem),
    })

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [str(PROJECT_ROOT / "environments/agent/.venv/bin/python"), "-c", worker_code],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=900,
        )
        rc = proc.returncode
        stderr_tail = (proc.stderr or "")[-400:]
    except subprocess.TimeoutExpired as exc:
        rc = -9
        stderr_tail = f"TimeoutExpired after 900s: {(exc.stderr or '')[-200:] if isinstance(exc.stderr, str) else ''}"
    if case_out.is_file():
        rec = json.loads(case_out.read_text(encoding="utf-8"))
    else:
        rec = {
            "case_id": case["case_id"],
            "operation": case["operation"],
            "source_token": case["source_token"],
            "base_token": case["base_token"],
            "effort": effort_name,
            "repeat": repeat_idx,
            "t04_status": "timeout_900s" if rc == -9 else "worker_crash",
            "t05_status": "timeout_900s" if rc == -9 else "skipped",
            "total_elapsed_s": round(time.perf_counter() - t0, 2),
            "worker_rc": rc,
            "worker_stderr": stderr_tail,
        }
    rec["t05_metrics"] = _extract_tool05_metrics(rec.get("t05_run_dir"))
    _atomic_write_json(case_out, rec)
    return rec


def _mean_or_none(vals: list[float]) -> float | None:
    return round(statistics.mean(vals), 2) if vals else None


def _med_or_none(vals: list[float]) -> float | None:
    return round(statistics.median(vals), 2) if vals else None


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_effort: dict[str, dict[str, Any]] = {}
    for eff in ("max", "high"):
        rows = [r for r in records if r.get("effort") == eff]
        if not rows:
            continue
        t4_ok = [r for r in rows if r.get("t04_suitability") == "ready"]
        t5_ok = [r for r in rows if r.get("t05_status") == "completed"]
        t4_times = [float(r["t04_elapsed_s"]) for r in rows if isinstance(r.get("t04_elapsed_s"), (int, float))]
        t5_times = [float(r["t05_elapsed_s"]) for r in rows if isinstance(r.get("t05_elapsed_s"), (int, float))]
        tot_times = [float(r["total_elapsed_s"]) for r in rows if isinstance(r.get("total_elapsed_s"), (int, float))]
        http_avgs = [float(r["t05_metrics"]["http_avg_s"]) for r in rows if isinstance((r.get("t05_metrics") or {}).get("http_avg_s"), (int, float))]
        margins = [float(r["t05_metrics"]["official_road_worst_margin_m"]) for r in t5_ok if isinstance((r.get("t05_metrics") or {}).get("official_road_worst_margin_m"), (int, float))]
        gaps = [float(r["t05_metrics"]["min_ego_clearance_m"]) for r in t5_ok if isinstance((r.get("t05_metrics") or {}).get("min_ego_clearance_m"), (int, float))]
        edit_turns = [int(r["t05_metrics"]["edit_turns"]) for r in rows if (r.get("t05_metrics") or {}).get("edit_turns", 0) > 0]
        r_chars = [int(r["t05_metrics"]["total_reasoning_chars"]) for r in rows if (r.get("t05_metrics") or {}).get("total_reasoning_chars", 0) > 0]
        comp_toks = [
            int(r.get("t04_completion_tokens") or 0) + int((r.get("t05_metrics") or {}).get("total_completion_tokens") or 0)
            for r in rows
        ]
        api_effs = sorted({
            *(str(r.get("t04_effective_effort")) for r in rows if r.get("t04_effective_effort")),
            *(e for r in rows for e in ((r.get("t05_metrics") or {}).get("api_reasoning_efforts") or [])),
        })
        by_effort[eff] = {
            "runs": len(rows),
            "verified_api_efforts": api_effs,
            "t04_ready_count": len(t4_ok),
            "t04_ready_rate_pct": round(100.0 * len(t4_ok) / len(rows), 1),
            "t05_accepted_count": len(t5_ok),
            "t05_accept_rate_of_ready_pct": round(100.0 * len(t5_ok) / len(t4_ok), 1) if t4_ok else 0.0,
            "end_to_end_accept_rate_pct": round(100.0 * len(t5_ok) / len(rows), 1),
            "t04_elapsed_avg_s": _mean_or_none(t4_times),
            "t04_elapsed_p50_s": _med_or_none(t4_times),
            "t05_elapsed_avg_s": _mean_or_none(t5_times),
            "t05_elapsed_p50_s": _med_or_none(t5_times),
            "total_elapsed_avg_s": _mean_or_none(tot_times),
            "t05_http_avg_s": _mean_or_none(http_avgs),
            "t05_edit_turns_avg": _mean_or_none([float(x) for x in edit_turns]),
            "t05_reasoning_chars_avg": _mean_or_none([float(x) for x in r_chars]),
            "completion_tokens_avg": _mean_or_none([float(x) for x in comp_toks]),
            "road_margin_avg_m": _mean_or_none(margins),
            "min_gap_avg_m": _mean_or_none(gaps),
            "http_empty_total": sum(int((r.get("t05_metrics") or {}).get("http_empty") or 0) for r in rows),
            "http_err_total": sum(int((r.get("t05_metrics") or {}).get("http_err") or 0) for r in rows),
        }
    return by_effort


def _write_markdown(out_dir: Path, summary: dict[str, Any]) -> None:
    lines = [
        f"# MiniMax-M4 思考强度对比 (`max` vs `high`, 无渲染纯生成质量与速度)",
        f"- 状态: `{summary['status']}` | 已完成: `{len(summary['runs'])}/{summary['planned_runs']}` | 更新时间: `{summary['updated_at']}`",
        "",
        "## 汇总对比",
        "| 指标 | `max` | `high` |",
        "|---|---:|---:|",
    ]
    agg = summary.get("summary_by_effort") or {}
    m = agg.get("max") or {}
    h = agg.get("high") or {}
    rows = [
        ("实测 API `reasoning_effort`", str(m.get("verified_api_efforts")), str(h.get("verified_api_efforts"))),
        ("完成样本数", m.get("runs"), h.get("runs")),
        ("Tool 04 `ready` 率", f"{m.get('t04_ready_count',0)}/{m.get('runs',0)} ({m.get('t04_ready_rate_pct',0)}%)", f"{h.get('t04_ready_count',0)}/{h.get('runs',0)} ({h.get('t04_ready_rate_pct',0)}%)"),
        ("Tool 05 通过率 (占 ready)", f"{m.get('t05_accepted_count',0)}/{m.get('t04_ready_count',0)} ({m.get('t05_accept_rate_of_ready_pct',0)}%)", f"{h.get('t05_accepted_count',0)}/{h.get('t04_ready_count',0)} ({h.get('t05_accept_rate_of_ready_pct',0)}%)"),
        ("端到端生成通过率", f"{m.get('end_to_end_accept_rate_pct',0)}%", f"{h.get('end_to_end_accept_rate_pct',0)}%"),
        ("Tool 04 均耗时 / P50 (s)", f"{m.get('t04_elapsed_avg_s')} / {m.get('t04_elapsed_p50_s')}", f"{h.get('t04_elapsed_avg_s')} / {h.get('t04_elapsed_p50_s')}"),
        ("Tool 05 均耗时 / P50 (s)", f"{m.get('t05_elapsed_avg_s')} / {m.get('t05_elapsed_p50_s')}", f"{h.get('t05_elapsed_avg_s')} / {h.get('t05_elapsed_p50_s')}"),
        ("单条总均耗时 (s)", m.get("total_elapsed_avg_s"), h.get("total_elapsed_avg_s")),
        ("Tool 05 单次 HTTP 均耗时 (s)", m.get("t05_http_avg_s"), h.get("t05_http_avg_s")),
        ("Tool 05 平均编辑轮次", m.get("t05_edit_turns_avg"), h.get("t05_edit_turns_avg")),
        ("平均思考字符数 (Tool 05)", m.get("t05_reasoning_chars_avg"), h.get("t05_reasoning_chars_avg")),
        ("单条平均输出 Tokens", m.get("completion_tokens_avg"), h.get("completion_tokens_avg")),
        ("通过样本道路余量均值 (m)", m.get("road_margin_avg_m"), h.get("road_margin_avg_m")),
        ("通过样本参考接触间隙均值 (m)", m.get("min_gap_avg_m"), h.get("min_gap_avg_m")),
        ("空流 / 报错次数", f"{m.get('http_empty_total',0)} / {m.get('http_err_total',0)}", f"{h.get('http_empty_total',0)} / {h.get('http_err_total',0)}"),
    ]
    for label, mv, hv in rows:
        lines.append(f"| {label} | {mv} | {hv} |")

    lines.extend([
        "",
        "## 逐条明细",
        "| effort | rep | case | op | T04 | T04(s) | T05 | T05(s) | turns | margin(m) | gap(m) | tokens(out) |",
        "|---|---:|---|---|---|---:|---|---:|---:|---:|---:|---:|",
    ])
    for r in summary.get("runs") or []:
        tm = r.get("t05_metrics") or {}
        toks_out = int(r.get("t04_completion_tokens") or 0) + int(tm.get("total_completion_tokens") or 0)
        lines.append(
            f"| {r.get('effort')} | {r.get('repeat')} | {r.get('case_id')} | {r.get('operation')} | "
            f"{r.get('t04_suitability') or r.get('t04_status')} | {r.get('t04_elapsed_s')} | "
            f"{r.get('t05_status')}{('/' + str(r['t05_stop_reason'])) if r.get('t05_stop_reason') else ''} | "
            f"{r.get('t05_elapsed_s')} | {tm.get('edit_turns')} | {tm.get('official_road_worst_margin_m')} | "
            f"{tm.get('min_ego_clearance_m')} | {toks_out} |"
        )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--efforts", nargs="+", default=["max", "high"], choices=("max", "high", "low"))
    parser.add_argument("--out-dir", default="outputs/benchmarks/effort_ab_20261208")
    parser.add_argument("--resume", action="store_true", help="Reuse already completed per-case JSONs in out-dir/runs.")
    parser.add_argument("--quarantine-slots", nargs="*", type=int, default=[0], help="Pre-quarantined 0-based key slots (default: [0] for depleted key#1).")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    lease_dir = out_dir / "_key_lease"
    lease_dir.mkdir(parents=True, exist_ok=True)
    for bad_slot in args.quarantine_slots:
        quarantine_api_key_slot(bad_slot, reason="pre_quarantined_low_balance", lease_dir=lease_dir)

    resolved_cases: list[dict[str, Any]] = []
    for c in DEFAULT_CASES:
        t01_path = _find_cached_t01(c["source_token"])
        t03_env = _find_single_t03_envelope(c["source_token"], c["base_token"])
        resolved_cases.append({**c, "t01_path": str(t01_path), "t03_envelope": t03_env})

    healthy_slots = [s for s in range(5) if s not in set(args.quarantine_slots)] or [0]
    planned_runs = args.repeats * len(args.efforts) * len(resolved_cases)
    started_at = datetime.now(timezone.utc).isoformat()
    t_all = time.perf_counter()
    records: list[dict[str, Any]] = []

    def _flush(status: str) -> None:
        summary = {
            "status": status,
            "started_at": started_at,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": round(time.perf_counter() - t_all, 1),
            "repeats": args.repeats,
            "efforts": list(args.efforts),
            "cases": [{k: v for k, v in c.items() if k != "t03_envelope"} for c in resolved_cases],
            "planned_runs": planned_runs,
            "completed_runs": len(records),
            "summary_by_effort": _aggregate(records),
            "runs": records,
        }
        _atomic_write_json(out_dir / "benchmark_summary.json", summary)
        _write_markdown(out_dir, summary)

    _flush("running")
    print(f"[bench] started {planned_runs} runs ({args.repeats}x {args.efforts} x {len(resolved_cases)} cases) -> {out_dir}", flush=True)

    for rep in range(1, args.repeats + 1):
        for effort in args.efforts:
            print(f"[bench] === repeat {rep}/{args.repeats} effort={effort} (env_level={EFFORT_TO_ENV_LEVEL[effort]}) ===", flush=True)
            scratch_root = out_dir / "_scratch" / f"r{rep}_{effort}"
            scratch_root.mkdir(parents=True, exist_ok=True)
            with ThreadPoolExecutor(max_workers=min(len(resolved_cases), len(healthy_slots))) as pool:
                futs = {}
                for idx, case in enumerate(resolved_cases):
                    slot = healthy_slots[(idx + rep - 1) % len(healthy_slots)]
                    case_out = out_dir / "runs" / f"r{rep}_{effort}_{case['case_id']}.json"
                    if args.resume and case_out.is_file():
                        try:
                            cached = json.loads(case_out.read_text(encoding="utf-8"))
                            if cached.get("t04_status") not in (None, "worker_crash"):
                                records.append(cached)
                                print(f"[bench] reused r{rep} {effort:<4} {case['case_id']} t04={cached.get('t04_suitability')} t05={cached.get('t05_status')}", flush=True)
                                _flush("running")
                                continue
                        except Exception:
                            pass
                    fut = pool.submit(
                        _run_one_case_worker,
                        case=case,
                        effort_name=effort,
                        repeat_idx=rep,
                        preferred_slot=slot,
                        lease_dir=lease_dir,
                        scratch_exp=scratch_root / f"exp_{case['case_id']}.json",
                        scratch_mem=scratch_root / f"mem_{case['case_id']}.json",
                        case_out=case_out,
                    )
                    futs[fut] = case["case_id"]
                for fut in as_completed(futs):
                    rec = fut.result()
                    records.append(rec)
                    tm = rec.get("t05_metrics") or {}
                    print(
                        f"[bench] done r{rep} {effort:<4} {rec['case_id']:<24} "
                        f"t04={rec.get('t04_suitability') or rec.get('t04_status')}({rec.get('t04_elapsed_s')}s) "
                        f"t05={rec.get('t05_status')}({rec.get('t05_elapsed_s')}s, turns={tm.get('edit_turns')}, margin={tm.get('official_road_worst_margin_m')}m)",
                        flush=True,
                    )
                    _flush("running")

    _flush("completed")
    print(f"[bench] COMPLETED {len(records)}/{planned_runs} runs in {time.perf_counter() - t_all:.1f}s -> {out_dir / 'report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
