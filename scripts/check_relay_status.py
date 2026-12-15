#!/usr/bin/env python3
"""Quick status viewer for detached multi-wave relay runs (zero external dependencies).

Usage:
  ./scripts/check_relay_status.py
  ./scripts/check_relay_status.py --dir outputs/scaling_loop_v2/relay_prod_20261206
  ./scripts/check_relay_status.py --watch 30
  ./scripts/check_relay_status.py --json
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCALING_DIR = PROJECT_ROOT / "outputs" / "scaling_loop_v2"
DEFAULT_MEMORY_FILE = PROJECT_ROOT / "outputs" / "retrieval_index" / "trajectory_memory.json"
DEFAULT_EDITING_RUNTIME = PROJECT_ROOT / "mcp_servers" / "scene_editing" / "runtime"

BALANCE_MARKERS = (
    "token quota is not enough",
    "remain quota",
    "insufficient_balance",
    "insufficient balance",
    "insufficient_quota",
    "insufficient quota",
    "quota exceeded",
    "exceeded your current quota",
    "arrearage",
    "out of credit",
    "credit balance",
    "payment required",
    "status code: 402",
    "status_code=402",
    "http 402",
    "error code: 402",
    "allapikeysexhaustederror",
    "all api key slots are quarantined",
    "余额不足",
    "欠费",
)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "-"
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    return f"{m}m{s:02d}s"


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def _find_latest_relay_dir(base_dir: Path) -> Path | None:
    if not base_dir.is_dir():
        return None
    candidates = [
        p
        for p in base_dir.iterdir()
        if p.is_dir() and p.name.startswith("relay_") and (p / "relay_manifest.json").is_file()
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda p: (p / "relay_manifest.json").stat().st_mtime, reverse=True)
    return candidates[0]


def _inspect_pid(pid: int | None) -> dict[str, Any]:
    if pid is None or pid <= 0:
        return {"pid": pid, "alive": False, "ppid": None, "etime": None}
    proc_dir = Path("/proc") / str(pid)
    if not proc_dir.is_dir():
        return {"pid": pid, "alive": False, "ppid": None, "etime": None}
    ppid = None
    etime = None
    try:
        stat_txt = (proc_dir / "stat").read_text(encoding="utf-8", errors="ignore")
        rp = stat_txt.rfind(")")
        if rp >= 0:
            fields = stat_txt[rp + 2 :].split()
            if len(fields) >= 2:
                if fields[0] == "Z":
                    return {"pid": pid, "alive": False, "ppid": int(fields[1]), "etime": None}
                ppid = int(fields[1])
    except (OSError, ValueError):
        return {"pid": pid, "alive": False, "ppid": None, "etime": None}
    etimes = None
    try:
        out = subprocess.check_output(
            ["ps", "-o", "etime=,etimes=", "-p", str(pid)],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip().split()
        if out:
            etime = out[0]
        if len(out) >= 2 and out[1].isdigit():
            etimes = float(out[1])
    except Exception:
        pass
    return {"pid": pid, "alive": True, "ppid": ppid, "etime": etime, "etimes": etimes}


def _count_related_procs() -> dict[str, int]:
    counts = {"relay": 0, "pipeline": 0, "editing_backend": 0, "sim_prewarm": 0, "vad_prewarm": 0}
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return counts
    my_pid = os.getpid()
    for entry in proc_root.iterdir():
        if not entry.name.isdigit() or int(entry.name) == my_pid:
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
        except OSError:
            continue
        if not cmd:
            continue
        if "scripts.run_relay_batches" in cmd:
            counts["relay"] += 1
        elif "scripts.run_trajectory_pipeline" in cmd:
            counts["pipeline"] += 1
        elif "editing_backend.py" in cmd:
            counts["editing_backend"] += 1
        elif "simulator_prewarm.py" in cmd:
            counts["sim_prewarm"] += 1
        elif "planner_prewarm.py" in cmd:
            counts["vad_prewarm"] += 1
    return counts


def _query_gpu() -> list[str]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
        lines = []
        for raw in out.strip().splitlines():
            parts = [x.strip() for x in raw.split(",")]
            if len(parts) == 4:
                lines.append(f"GPU{parts[0]}: {parts[1]}/{parts[2]} MiB ({parts[3]}% util)")
        return lines
    except Exception:
        return []


def _is_balance_text(val: Any) -> bool:
    if val is None:
        return False
    text = (val if isinstance(val, str) else json.dumps(val, ensure_ascii=False, default=str)).lower()
    return any(m in text for m in BALANCE_MARKERS)


def _summarize_numbers(vals: list[float]) -> dict[str, float | int | None]:
    if not vals:
        return {"n": 0, "avg": None, "p50": None, "min": None, "max": None}
    xs = sorted(float(v) for v in vals)
    n = len(xs)
    mid = xs[n // 2] if n % 2 == 1 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])
    return {
        "n": n,
        "avg": round(sum(xs) / n, 1),
        "p50": round(mid, 1),
        "min": round(xs[0], 1),
        "max": round(xs[-1], 1),
    }


def _collect_api_latency(
    relay_dir: Path,
    *,
    since_dt: datetime | None,
    now_utc: datetime,
    window_minutes: float = 15.0,
    max_recent: int = 6,
) -> dict[str, Any]:
    """Collect exact per-HTTP-request (Tool 05 archive) and per-stage (summary timeline) API latency."""
    since_ts = since_dt.timestamp() if since_dt is not None else 0.0
    folder_cutoff_ts = max(0.0, since_ts - 120.0)
    win_cutoff_ts = (now_utc.timestamp() - window_minutes * 60.0) if window_minutes > 0 else 0.0

    # 1. Exact per-HTTP-request timings archived by Tool 05 (scene_editing/runtime/run_*/output/attack/requests).
    http_records: list[dict[str, Any]] = []
    if DEFAULT_EDITING_RUNTIME.is_dir():
        try:
            run_entries = [p for p in DEFAULT_EDITING_RUNTIME.iterdir() if p.is_dir() and p.name.startswith("run_")]
        except OSError:
            run_entries = []
        for rdir in run_entries:
            parts = rdir.name.split("_")
            if len(parts) >= 3 and len(parts[1]) == 8 and len(parts[2]) == 6:
                try:
                    rdt = datetime.strptime(f"{parts[1]}_{parts[2]}", "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)
                    if rdt.timestamp() < folder_cutoff_ts:
                        continue
                except ValueError:
                    pass
            req_root = rdir / "output" / "attack" / "requests"
            if not req_root.is_dir():
                continue
            try:
                req_dirs = list(req_root.iterdir())
            except OSError:
                continue
            for qdir in req_dirs:
                if not qdir.is_dir():
                    continue
                label_parts = qdir.name.split("_")
                label = "_".join(label_parts[:2]) if len(label_parts) >= 2 else qdir.name[:12]
                try:
                    att_dirs = list(qdir.iterdir())
                except OSError:
                    continue
                for adir in att_dirs:
                    if not adir.is_dir() or not adir.name.startswith("attempt_"):
                        continue
                    res_p = adir / "result.json"
                    err_p = adir / "error.json"
                    data = _read_json(res_p)
                    is_ok = data is not None and data.get("status") == "received"
                    kind = "ok"
                    if not is_ok:
                        edata = _read_json(err_p)
                        if edata is None:
                            continue
                        data = edata
                        fk = str(data.get("failure_kind") or "")
                        if fk == "empty_stream_response" or (
                            data.get("error_type") == "ValueError"
                            and data.get("output_received") is False
                            and int(data.get("chunks_received") or 0) > 0
                        ):
                            kind = "empty"
                        elif fk == "no_output_timeout" or data.get("error_type") == "NoOutputTimeout":
                            kind = "timeout"
                        else:
                            kind = fk or str(data.get("error_type") or "error")
                    fin_dt = _parse_iso(data.get("finished_at"))
                    if fin_dt is None:
                        continue
                    fin_ts = fin_dt.timestamp()
                    if fin_ts < since_ts:
                        continue
                    timing = data.get("timing") if isinstance(data.get("timing"), dict) else {}
                    slot = timing.get("key_slot")
                    slot_key = f"key#{int(slot) + 1}" if isinstance(slot, int) else "key#?"
                    el = data.get("elapsed_seconds")
                    ttft = timing.get("first_chunk_seconds")
                    wait = timing.get("key_lease_wait_seconds")
                    http_records.append({
                        "ts": fin_ts,
                        "time_utc": fin_dt.strftime("%H:%M:%S"),
                        "key": slot_key,
                        "label": f"{label}/{adir.name.replace('attempt_00', 'a').replace('attempt_0', 'a')}",
                        "kind": kind,
                        "elapsed_s": round(float(el), 1) if isinstance(el, (int, float)) else None,
                        "ttft_s": round(float(ttft), 1) if isinstance(ttft, (int, float)) else None,
                        "wait_s": round(float(wait), 1) if isinstance(wait, (int, float)) else 0.0,
                    })

    def _agg_http(rows: list[dict[str, Any]]) -> dict[str, Any]:
        by_key: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_key.setdefault(r["key"], []).append(r)

        def _row_stat(items: list[dict[str, Any]]) -> dict[str, Any]:
            ok_items = [x for x in items if x["kind"] == "ok"]
            empty_cnt = sum(1 for x in items if x["kind"] == "empty")
            err_cnt = len(items) - len(ok_items) - empty_cnt
            el_st = _summarize_numbers([x["elapsed_s"] for x in ok_items if x["elapsed_s"] is not None])
            ttft_st = _summarize_numbers([x["ttft_s"] for x in ok_items if x["ttft_s"] is not None])
            wait_st = _summarize_numbers([x["wait_s"] for x in items if x["wait_s"] is not None])
            return {
                "total": len(items),
                "ok": len(ok_items),
                "empty": empty_cnt,
                "err": err_cnt,
                "empty_pct": round(100.0 * empty_cnt / len(items), 1) if items else 0.0,
                "avg_s": el_st["avg"],
                "p50_s": el_st["p50"],
                "max_s": el_st["max"],
                "ttft_avg_s": ttft_st["avg"],
                "wait_avg_s": wait_st["avg"],
            }

        return {
            "all": _row_stat(rows),
            "by_key": {k: _row_stat(by_key[k]) for k in sorted(by_key.keys())},
        }

    http_records.sort(key=lambda r: r["ts"])
    recent_http = [
        {k: r[k] for k in ("time_utc", "key", "label", "kind", "elapsed_s", "ttft_s", "wait_s")}
        for r in http_records[-max(0, max_recent) :]
    ] if max_recent > 0 else []
    win_records = [r for r in http_records if r["ts"] >= win_cutoff_ts] if window_minutes > 0 else []

    # 2. End-to-end stage timings from all wave & backup summaries inside relay_dir.
    summary_files = sorted(
        list(relay_dir.glob("pre_*_summary.json")) + list(relay_dir.glob("wave_*/pipeline_summary.json")),
        key=lambda p: str(p),
    )
    t4_all: list[float] = []
    t4_by_key: dict[str, list[float]] = {}
    t4_err_by_key: Counter[str] = Counter()
    t5_all: list[float] = []
    t6_all: list[float] = []
    t1_uncached: list[float] = []
    for sp in summary_files:
        s = _read_json(sp)
        if not s:
            continue
        evs = s.get("timeline_events") or []
        t4_st: dict[tuple[str, str], tuple[float, str]] = {}
        t5_st: dict[tuple[str, str, Any], float] = {}
        t6_st: dict[tuple[str, str, Any], float] = {}
        prev_t1 = 0.0
        for ev in evs:
            st_name = str(ev.get("stage") or "")
            ts_val = ev.get("t_s")
            if not isinstance(ts_val, (int, float)):
                continue
            src = str(ev.get("source_token") or "")
            base = str(ev.get("base_token") or "")
            att = ev.get("attempt")
            if st_name == "tool01_done":
                dt1 = float(ts_val) - prev_t1
                if dt1 >= 5.0:
                    t1_uncached.append(dt1)
                prev_t1 = float(ts_val)
            elif st_name == "tool01_error":
                prev_t1 = float(ts_val)
            elif st_name == "tool04_start":
                ks = ev.get("key_slot")
                t4_st[(src, base)] = (float(ts_val), f"key#{int(ks) + 1}" if isinstance(ks, int) else "key#?")
            elif st_name in ("tool04_ready", "tool04_rejected", "tool04_exception"):
                pair = t4_st.pop((src, base), None)
                if pair is not None:
                    dur = max(0.0, float(ts_val) - pair[0])
                    if ev.get("error") is not None or st_name == "tool04_exception":
                        t4_err_by_key[pair[1]] += 1
                    else:
                        t4_all.append(dur)
                        t4_by_key.setdefault(pair[1], []).append(dur)
            elif st_name == "tool05_start":
                t5_st[(src, base, att)] = float(ts_val)
            elif st_name == "tool05_completed":
                t0 = t5_st.pop((src, base, att), None)
                if t0 is not None:
                    t5_all.append(max(0.0, float(ts_val) - t0))
            elif st_name in ("tool05_failed", "tool05_exception", "tool05_cancelled_quota"):
                t5_st.pop((src, base, att), None)
            elif st_name == "tool06_start":
                t6_st[(src, base, att)] = float(ts_val)
            elif st_name in ("trajectory_verified", "tool06_rejected", "tool06_error"):
                t0 = t6_st.pop((src, base, att), None)
                if t0 is not None:
                    t6_all.append(max(0.0, float(ts_val) - t0))

    # Count empty-response retries printed into active wave_*.log files.
    t4_retry_count = 0
    for wlog in relay_dir.glob("wave_*.log"):
        try:
            txt = wlog.read_text(encoding="utf-8", errors="ignore")
            t4_retry_count += txt.count("LLM RuntimeError; retry ")
        except OSError:
            pass

    return {
        "window_minutes": window_minutes,
        "http_tool05_all": _agg_http(http_records),
        "http_tool05_window": _agg_http(win_records),
        "http_tool05_recent": recent_http,
        "stage_tool01_cold": _summarize_numbers(t1_uncached),
        "stage_tool04_ok": _summarize_numbers(t4_all),
        "stage_tool04_by_key": {
            k: {**_summarize_numbers(t4_by_key.get(k, [])), "err": int(t4_err_by_key.get(k, 0))}
            for k in sorted(set(t4_by_key.keys()) | set(t4_err_by_key.keys()))
        },
        "stage_tool04_retries_logged": t4_retry_count,
        "stage_tool05_completed": _summarize_numbers(t5_all),
        "stage_tool06_all": _summarize_numbers(t6_all),
    }


def collect_status(
    relay_dir: Path,
    *,
    max_events: int = 10,
    api_window_minutes: float = 15.0,
    api_recent: int = 6,
) -> dict[str, Any]:
    manifest = _read_json(relay_dir / "relay_manifest.json") or {}
    pid_file = relay_dir / "relay.pid"
    pid_val: int | None = None
    if pid_file.is_file():
        try:
            pid_val = int(pid_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            pid_val = None
    pid_info = _inspect_pid(pid_val)
    proc_counts = _count_related_procs()

    now_utc = datetime.now(timezone.utc)
    started_dt = _parse_iso(manifest.get("started_at"))
    wall_limit_min = float(manifest.get("max_wall_minutes") or 0.0)
    manifest_elapsed = float(manifest.get("elapsed_seconds") or 0.0)
    if pid_info["alive"] and pid_info.get("etimes") is not None:
        session_elapsed = float(pid_info["etimes"])
        live_elapsed = manifest_elapsed + session_elapsed if manifest.get("waves") else session_elapsed
    elif pid_info["alive"] and started_dt is not None:
        session_elapsed = (now_utc - started_dt).total_seconds()
        live_elapsed = max(manifest_elapsed, session_elapsed)
    else:
        session_elapsed = manifest_elapsed
        live_elapsed = manifest_elapsed
    remaining_s = max(0.0, wall_limit_min * 60.0 - session_elapsed) if wall_limit_min > 0 else None

    # Deduplicate verified trajectories across manifest and all wave summaries (includes in-progress wave).
    def _tier(rec: dict[str, Any]) -> str:
        t = rec.get("pdm_tier")
        if t:
            return str(t)
        sc = rec.get("pdm_score")
        if sc is None:
            return "unknown"
        v = float(sc)
        if v <= 0.0:
            return "hard_0"
        if v < 0.5:
            return "nearmiss_lt05"
        if v < 0.75:
            return "freeze_lt075"
        return "yield_ge075"

    verified_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in manifest.get("verified_trajectories") or []:
        if isinstance(rec, dict):
            verified_by_key[(str(rec.get("source_token") or ""), str(rec.get("base_scene_token") or ""))] = rec

    manifest_waves_by_idx = {
        int(w["wave_index"]): w
        for w in (manifest.get("waves") or [])
        if isinstance(w, dict) and w.get("wave_index") is not None
    }

    wave_dirs = sorted(
        [p for p in relay_dir.iterdir() if p.is_dir() and p.name.startswith("wave_")],
        key=lambda p: p.name,
    )
    waves_info: list[dict[str, Any]] = []
    active_wave_summary: dict[str, Any] | None = None
    active_wave_name: str | None = None
    for wdir in wave_dirs:
        try:
            widx = int(wdir.name.split("_", 1)[1])
        except (IndexError, ValueError):
            widx = 0
        wsum = _read_json(wdir / "pipeline_summary.json")
        mrec = manifest_waves_by_idx.get(widx)
        w_ver = 0
        if wsum:
            for rec in wsum.get("verified_trajectories") or []:
                if isinstance(rec, dict):
                    verified_by_key[(str(rec.get("source_token") or ""), str(rec.get("base_scene_token") or ""))] = rec
            w_ver = int(wsum.get("verified_total") or 0)
            is_live_wave = wsum.get("status") == "running" and pid_info["alive"]
            if is_live_wave:
                w_status = "running (resumed)" if mrec else "running"
                w_stop = None
                ws_dt = _parse_iso(wsum.get("started_at"))
                w_elapsed = max(
                    float(wsum.get("elapsed_seconds") or 0.0),
                    (now_utc - ws_dt).total_seconds() if ws_dt is not None else 0.0,
                )
            else:
                w_status = mrec.get("status") if mrec else wsum.get("status", "running")
                w_stop = (mrec or {}).get("stop_reason") or wsum.get("stop_reason")
                w_elapsed = float((mrec or {}).get("elapsed_seconds") or wsum.get("elapsed_seconds") or 0.0)
            active_wave_summary = wsum
            active_wave_name = wdir.name
        else:
            w_status = mrec.get("status") if mrec else "starting"
            w_stop = (mrec or {}).get("stop_reason")
            w_elapsed = float((mrec or {}).get("elapsed_seconds") or 0.0)
            if mrec:
                w_ver = int(mrec.get("verified_added") or 0)
        w_op = (mrec or {}).get("operation") or (wsum or {}).get("operation")
        waves_info.append({
            "wave": wdir.name,
            "operation": w_op,
            "status": w_status,
            "stop_reason": w_stop,
            "verified": w_ver,
            "elapsed_seconds": round(w_elapsed, 1),
        })

    live_verified_total = len(verified_by_key)
    tier_counts = dict(Counter(_tier(r) for r in verified_by_key.values()))
    op_counts = dict(Counter(str(r.get("operation") or "add_vehicle") for r in verified_by_key.values()))
    min_per_traj = round((live_elapsed / 60.0) / live_verified_total, 2) if live_verified_total > 0 else None

    # Active wave details: per-token table, active tasks with key_slot, recent events, balance-error count.
    per_token_rows: list[dict[str, Any]] = []
    running_tasks: list[dict[str, Any]] = []
    stage_totals: Counter[str] = Counter()
    recent_events: list[dict[str, Any]] = []
    balance_error_events = 0
    balance_triggered = False

    if active_wave_summary:
        events = active_wave_summary.get("timeline_events") or []
        wave_started_dt = _parse_iso(active_wave_summary.get("started_at"))
        wave_now_s = (
            max(float(active_wave_summary.get("elapsed_seconds") or 0.0), (now_utc - wave_started_dt).total_seconds())
            if (active_wave_summary.get("status") == "running" and pid_info["alive"] and wave_started_dt)
            else float(active_wave_summary.get("elapsed_seconds") or 0.0)
        )
        # Track latest start event per (source_token, base_token) to display key_slot & running age.
        latest_start: dict[tuple[str, str], dict[str, Any]] = {}
        for ev in events:
            st_name = str(ev.get("stage") or "")
            if st_name == "balance_exhausted_triggered":
                balance_triggered = True
            if _is_balance_text(ev.get("error")):
                balance_error_events += 1
            if st_name in ("tool04_start", "tool05_start", "tool06_start"):
                src_k = str(ev.get("source_token") or "")
                base_k = str(ev.get("base_token") or "")
                if src_k and base_k:
                    latest_start[(src_k, base_k)] = ev

        source_tokens = active_wave_summary.get("source_tokens") or list((active_wave_summary.get("per_token") or {}).keys())
        per_token = active_wave_summary.get("per_token") or {}
        for tok in source_tokens:
            info = per_token.get(tok)
            if not info:
                per_token_rows.append({
                    "token": tok,
                    "status": "pending_t01",
                    "rounds": 0,
                    "ready": 0,
                    "verified": 0,
                    "r_t4": 0,
                    "r_t5": 0,
                    "r_t6": 0,
                    "q": 0,
                    "fail": 0,
                })
                continue
            r_t4 = r_t5 = r_t6 = q_cnt = fail_cnt = 0
            for btok, cinfo in (info.get("candidates") or {}).items():
                stage = str(cinfo.get("stage") or "")
                stage_totals[stage] += 1
                if stage == "running_tool04":
                    r_t4 += 1
                elif stage.startswith("running_tool05"):
                    r_t5 += 1
                elif stage.startswith("running_tool06"):
                    r_t6 += 1
                elif stage.startswith("queued_"):
                    q_cnt += 1
                elif stage.startswith(("rejected_", "failed_", "error_")):
                    fail_cnt += 1
                if stage.startswith("running_"):
                    ev = latest_start.get((tok, btok)) or {}
                    age_s = max(0.0, wave_now_s - float(ev["t_s"])) if "t_s" in ev else None
                    running_tasks.append({
                        "stage": stage,
                        "key_slot": ev.get("key_slot"),
                        "worker": ev.get("worker"),
                        "source": tok[:8],
                        "base": btok[:8],
                        "age_s": round(age_s, 1) if age_s is not None else None,
                    })
            per_token_rows.append({
                "token": tok,
                "status": info.get("status") or "?",
                "rounds": int(info.get("retrieval_rounds") or 0),
                "ready": int(info.get("ready_count") or 0),
                "verified": int(info.get("verified_count") or 0),
                "r_t4": r_t4,
                "r_t5": r_t5,
                "r_t6": r_t6,
                "q": q_cnt,
                "fail": fail_cnt,
            })
        running_tasks.sort(key=lambda x: (x["stage"], x["key_slot"] if x["key_slot"] is not None else 99, -(x["age_s"] or 0)))
        recent_events = events[-max(1, max_events) :]

    # Pool & memory counters.
    exclude_path = Path(manifest.get("exclude_file") or (DEFAULT_SCALING_DIR / "used_base_scenes.json"))
    used_data = _read_json(exclude_path)
    used_count = (
        len(
            used_data.get("used_scene_tokens")
            or used_data.get("used_tokens")
            or used_data.get("tokens")
            or []
        )
        if used_data
        else None
    )
    mem_data = _read_json(DEFAULT_MEMORY_FILE)
    mem_count = len(mem_data.get("episodes") or []) if mem_data else None

    master_log_path = relay_dir / "relay_master.log"
    master_log_tail: list[str] = []
    if master_log_path.is_file():
        try:
            master_log_tail = master_log_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-8:]
        except OSError:
            pass

    api_latency = _collect_api_latency(
        relay_dir,
        since_dt=started_dt,
        now_utc=now_utc,
        window_minutes=api_window_minutes,
        max_recent=api_recent,
    )

    return {
        "checked_at_utc": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "relay_dir": str(relay_dir),
        "status": manifest.get("status") or "unknown",
        "pid": pid_info,
        "processes": proc_counts,
        "elapsed_seconds": round(live_elapsed, 1),
        "session_elapsed_seconds": round(session_elapsed, 1),
        "max_wall_minutes": wall_limit_min,
        "remaining_seconds": round(remaining_s, 1) if remaining_s is not None else None,
        "target_verified_total": int(manifest.get("target_verified_total") or 0),
        "pdm_threshold": manifest.get("pdm_threshold") or (active_wave_summary or {}).get("pdm_threshold"),
        "verified_total_live": live_verified_total,
        "verified_total_manifest": int(manifest.get("verified_total") or 0),
        "pdm_tier_counts": tier_counts,
        "operation_counts": op_counts,
        "operation_mode": manifest.get("operation"),
        "operation_schedule": manifest.get("operation_schedule"),
        "minutes_per_trajectory": min_per_traj,
        "planned_wave_count": int(manifest.get("planned_wave_count") or 0),
        "waves_completed": sum(1 for w in (manifest.get("waves") or []) if w.get("status") == "completed"),
        "used_base_scenes": used_count,
        "memory_episodes": mem_count,
        "gpu": _query_gpu(),
        "waves": waves_info,
        "active_wave": active_wave_name,
        "active_wave_status": (active_wave_summary or {}).get("status"),
        "active_wave_stop_reason": (active_wave_summary or {}).get("stop_reason"),
        "per_token": per_token_rows,
        "running_tasks": running_tasks,
        "stage_totals": dict(stage_totals),
        "balance_error_events": balance_error_events,
        "balance_triggered": balance_triggered,
        "api_latency": api_latency,
        "recent_events": recent_events,
        "master_log_tail": master_log_tail,
    }


def render_report(st: dict[str, Any]) -> str:
    lines: list[str] = []
    pid_info = st["pid"]
    alive_tag = f"ALIVE (pid={pid_info['pid']}, ppid={pid_info['ppid']}, etime={pid_info['etime'] or '-'})" if pid_info["alive"] else f"STOPPED (pid={pid_info['pid'] or '-'})"
    sess_s = st.get("session_elapsed_seconds", st["elapsed_seconds"])
    cum_note = f" | 累计 {_fmt_duration(st['elapsed_seconds'])}" if abs(st["elapsed_seconds"] - sess_s) > 10 else ""
    wall_str = (
        f"本轮 {_fmt_duration(sess_s)} / {st['max_wall_minutes']:.0f}m (剩余 {_fmt_duration(st['remaining_seconds'])}{cum_note})"
        if st["max_wall_minutes"] > 0
        else f"本轮 {_fmt_duration(sess_s)} / 无上限{cum_note}"
    )
    target_str = str(st["target_verified_total"]) if st["target_verified_total"] > 0 else "无上限(限时)"
    pace_str = f"{st['minutes_per_trajectory']:.2f} m/条" if st["minutes_per_trajectory"] is not None else "-"
    pc = st["processes"]

    lines.append("=" * 78)
    lines.append(f"AdaAgent Relay 状态  |  {st['checked_at_utc']}")
    lines.append(f"目录: {st['relay_dir']}")
    lines.append(f"状态: {st['status']}  |  主进程: {alive_tag}")
    lines.append(
        f"进程: relay={pc['relay']}  pipeline={pc['pipeline']}  edit_backend={pc['editing_backend']}  "
        f"sim_prewarm={pc['sim_prewarm']}  vad_prewarm={pc['vad_prewarm']}"
    )
    lines.append(f"时间: {wall_str}")
    tc = st.get("pdm_tier_counts") or {}
    tier_order = ("hard_0", "nearmiss_lt05", "freeze_lt075", "yield_ge075")
    tier_bits = [f"{k}={tc[k]}" for k in tier_order if tc.get(k)]
    tier_str = f" [{', '.join(tier_bits)}]" if tier_bits else ""
    oc = st.get("operation_counts") or {}
    op_bits = [f"{k}={oc[k]}" for k in sorted(oc.keys()) if oc.get(k)]
    op_str = f" ({', '.join(op_bits)})" if op_bits else ""
    pdm_thr = st.get("pdm_threshold")
    pdm_str = f" | PDM<{float(pdm_thr):g}" if pdm_thr is not None else ""
    lines.append(
        f"产出: {st['verified_total_live']} 条{tier_str}{op_str} (目标: {target_str}{pdm_str} | 均速: {pace_str})  |  "
        f"波次: {st['waves_completed']}/{st['planned_wave_count']} 完成"
    )
    pool_bits = []
    if st["used_base_scenes"] is not None:
        pool_bits.append(f"已用底图={st['used_base_scenes']}")
    if st["memory_episodes"] is not None:
        pool_bits.append(f"RSI记忆={st['memory_episodes']}条")
    if st["gpu"]:
        pool_bits.extend(st["gpu"])
    if pool_bits:
        lines.append("资源: " + "  |  ".join(pool_bits))
    if st["balance_triggered"] or st["balance_error_events"] > 0:
        flag = "已触发熔断!" if st["balance_triggered"] else "未触发熔断(低于连续5次阈值)"
        lines.append(f"[!] 余额告警: 当前波次检测到 {st['balance_error_events']} 次余额/402错误 ({flag})")

    if st["waves"]:
        lines.append("-" * 78)
        lines.append("波次进度:")
        for w in st["waves"]:
            sr = f" ({w['stop_reason']})" if w.get("stop_reason") else ""
            op_tag = f"op={w['operation']:<13}  " if w.get("operation") else ""
            lines.append(
                f"  {w['wave']:<8}  {op_tag}status={w['status']:<27}  verified={w['verified']:<3}  "
                f"elapsed={_fmt_duration(w['elapsed_seconds'])}{sr}"
            )

    if st["active_wave"]:
        lines.append("-" * 78)
        lines.append(f"当前波次 ({st['active_wave']}) 各 Token 进度:")
        lines.append(f"  {'token':<18} {'status':<11} {'rnd':>3} {'rdy':>3} {'ver':>3} {'T04':>3} {'T05':>3} {'T06':>3} {'que':>3} {'rej':>3}")
        for r in st["per_token"]:
            lines.append(
                f"  {r['token']:<18} {r['status']:<11} {r['rounds']:>3} {r['ready']:>3} "
                f"{r['verified']:>3} {r['r_t4']:>3} {r['r_t5']:>3} {r['r_t6']:>3} {r['q']:>3} {r['fail']:>3}"
            )

        if st["running_tasks"]:
            lines.append("-" * 78)
            lines.append(f"正在执行的候选 ({len(st['running_tasks'])}):")
            for t in st["running_tasks"]:
                ks = f"key#{int(t['key_slot']) + 1}" if t["key_slot"] is not None else "local"
                wk = f"w{t['worker']}" if t["worker"] is not None else "-"
                lines.append(
                    f"  {t['stage']:<18}  {ks:<6} ({wk:<2})  src={t['source']}  base={t['base']}  "
                    f"已跑 {_fmt_duration(t['age_s'])}"
                )

    api = st.get("api_latency") or {}
    h_all = (api.get("http_tool05_all") or {})
    h_win = (api.get("http_tool05_window") or {})
    h_all_tot = h_all.get("all") or {}
    h_win_tot = h_win.get("all") or {}
    t4_ok = api.get("stage_tool04_ok") or {}
    t4_bk = api.get("stage_tool04_by_key") or {}
    t5_ok = api.get("stage_tool05_completed") or {}
    t6_all_s = api.get("stage_tool06_all") or {}
    t1_cold = api.get("stage_tool01_cold") or {}
    win_m = api.get("window_minutes", 15)

    def _fs(v: Any) -> str:
        return f"{float(v):5.1f}s" if isinstance(v, (int, float)) else "    -"

    if h_all_tot.get("total", 0) > 0 or t4_ok.get("n", 0) > 0:
        lines.append("-" * 78)
        win_note = (
            f" | 近{int(win_m)}m: ok={h_win_tot.get('ok', 0)} empty={h_win_tot.get('empty', 0)} avg={_fs(h_win_tot.get('avg_s')).strip()} ttft={_fs(h_win_tot.get('ttft_avg_s')).strip()}"
            if win_m and h_win_tot.get("total", 0) > 0
            else ""
        )
        lines.append(f"单次 API 响应耗时 (Tool 05 实测 HTTP, 自Relay启动{win_note}):")
        if h_all_tot.get("total", 0) > 0:
            lines.append(
                f"  {'slot':<6} {'ok':>4} {'empty':>5} {'err':>3} {'空流率':>6} {'avg':>7} {'p50':>7} {'max':>7} {'ttft':>7} {'wait':>7} {'近' + str(int(win_m)) + 'm':>7}"
            )
            win_bk = h_win.get("by_key") or {}
            rows_to_print = [("ALL", h_all_tot, h_win_tot)] + [
                (k, v, win_bk.get(k) or {}) for k, v in (h_all.get("by_key") or {}).items()
            ]
            for label, r, rw in rows_to_print:
                lines.append(
                    f"  {label:<6} {r['ok']:>4} {r['empty']:>5} {r['err']:>3} {r['empty_pct']:>5.1f}% "
                    f"{_fs(r['avg_s']):>7} {_fs(r['p50_s']):>7} {_fs(r['max_s']):>7} "
                    f"{_fs(r['ttft_avg_s']):>7} {_fs(r['wait_avg_s']):>7} {_fs(rw.get('avg_s')):>7}"
                )
        stage_bits = []
        if t1_cold.get("n", 0) > 0:
            stage_bits.append(f"T01冷启(n={t1_cold['n']}) avg={t1_cold['avg']}s")
        if t4_ok.get("n", 0) > 0:
            r_cnt = api.get("stage_tool04_retries_logged", 0)
            r_note = f",重试={r_cnt}" if r_cnt else ""
            stage_bits.append(f"T04(n={t4_ok['n']}{r_note}) avg={t4_ok['avg']}s p50={t4_ok['p50']}s max={t4_ok['max']}s")
        if t5_ok.get("n", 0) > 0:
            stage_bits.append(f"T05整条(n={t5_ok['n']}) avg={t5_ok['avg']}s")
        if t6_all_s.get("n", 0) > 0:
            stage_bits.append(f"T06仿真(n={t6_all_s['n']}) avg={t6_all_s['avg']}s")
        if stage_bits:
            lines.append("各阶段端到端耗时: " + "  |  ".join(stage_bits))
        if t4_bk:
            t4_parts = [
                f"{k}:{v['avg']}s(ok={v['n']},err={v['err']})" if v["avg"] is not None else f"{k}:-(ok=0,err={v['err']})"
                for k, v in t4_bk.items()
            ]
            lines.append("  T04 逐Key: " + "  ".join(t4_parts))
        rec_http = api.get("http_tool05_recent") or []
        if rec_http:
            lines.append(f"  最近 {len(rec_http)} 次单条 API (Tool 05):")
            for r in rec_http:
                lines.append(
                    f"    [{r['time_utc']}] {r['key']:<5} {r['label']:<13} {r['kind']:<7} "
                    f"resp={_fs(r['elapsed_s']).strip():<6} ttft={_fs(r['ttft_s']).strip():<6} wait={_fs(r['wait_s']).strip()}"
                )

    if st["active_wave"]:

        if st["recent_events"]:
            lines.append("-" * 78)
            lines.append(f"最近事件 ({len(st['recent_events'])}):")
            for ev in st["recent_events"]:
                t_s = _fmt_duration(ev.get("t_s"))
                src = str(ev.get("source_token") or "")[:8]
                base = str(ev.get("base_token") or "-")[:8]
                stage = str(ev.get("stage") or "")
                extra_bits = []
                if ev.get("key_slot") is not None:
                    extra_bits.append(f"key#{int(ev['key_slot']) + 1}")
                if ev.get("pdm_score") is not None:
                    extra_bits.append(f"pdm={ev['pdm_score']}")
                if ev.get("suitability") is not None:
                    extra_bits.append(str(ev["suitability"]))
                if ev.get("stop_reason"):
                    extra_bits.append(str(ev["stop_reason"]))
                if ev.get("error"):
                    err = ev["error"]
                    msg = err.get("message") if isinstance(err, dict) else str(err)
                    if msg:
                        extra_bits.append(f"err={str(msg)[:48]}")
                extra = ("  " + " ".join(extra_bits)) if extra_bits else ""
                lines.append(f"  [{t_s:>8}] {stage:<26} src={src:<8} base={base:<8}{extra}")

    if st["master_log_tail"]:
        lines.append("-" * 78)
        lines.append("relay_master.log:")
        for line in st["master_log_tail"]:
            lines.append(f"  {line}")

    lines.append("=" * 78)
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="View live status of a detached AdaAgent relay run.")
    parser.add_argument(
        "--dir",
        default=None,
        help="Relay output directory (default: latest relay_* under outputs/scaling_loop_v2).",
    )
    parser.add_argument(
        "--watch",
        nargs="?",
        const=30,
        type=int,
        default=0,
        help="Refresh every N seconds (default 30 when flag is passed without a number).",
    )
    parser.add_argument("--events", type=int, default=10, help="Number of recent timeline events to show.")
    parser.add_argument("--api-window", type=float, default=15.0, help="Recent window (minutes) for API latency trend (0 to disable).")
    parser.add_argument("--api-recent", type=int, default=6, help="Number of most recent individual Tool 05 API calls to print.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON instead of table.")
    args = parser.parse_args()

    relay_dir = Path(args.dir).expanduser().resolve() if args.dir else _find_latest_relay_dir(DEFAULT_SCALING_DIR)
    if relay_dir is None or not relay_dir.is_dir():
        print(f"未找到 relay 运行目录 (默认搜索: {DEFAULT_SCALING_DIR})", file=sys.stderr)
        return 1

    try:
        while True:
            st = collect_status(
                relay_dir,
                max_events=args.events,
                api_window_minutes=args.api_window,
                api_recent=args.api_recent,
            )
            if args.watch > 0 and not args.json:
                sys.stdout.write("\033[2J\033[H")
            if args.json:
                print(json.dumps(st, ensure_ascii=False, indent=2))
            else:
                print(render_report(st))
            sys.stdout.flush()
            if args.watch <= 0:
                break
            time.sleep(max(1, args.watch))
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
