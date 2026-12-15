#!/usr/bin/env python3
"""Automatic multi-wave relay launcher for large-scale adversarial trajectory generation (e.g. 100 trajectories).

Splits a curated failure-token list into waves of ``--wave-size`` (default 5, recommended 4-6),
executes ``scripts.run_trajectory_pipeline`` in a fresh child process per wave with shared
cross-batch base-scene exclusion (``used_base_scenes.json``) and scene experience store,
passes the remaining global target via ``--target-verified-total``, reaps only orphan
``editing_backend.py`` processes (``ppid == 1``, never touching WorldEngine prewarm daemons)
between waves, and atomically writes a cumulative ``relay_manifest.json`` supporting resume.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.scene_pool import EXCLUDE_ENV_VAR, PDM_THRESHOLD_ENV_VAR, get_pdm_failure_threshold
from scripts.run_trajectory_pipeline import _is_balance_error, _load_tokens_arg, classify_pdm_tier


def _summarize_wave_latency(w_sum: dict[str, Any]) -> dict[str, Any]:
    evs = w_sum.get("timeline_events") or []
    t4_st: dict[tuple[str, str], tuple[float, str]] = {}
    t5_st: dict[tuple[str, str, Any], float] = {}
    t6_st: dict[tuple[str, str, Any], float] = {}
    t4_ok: list[float] = []
    t4_bk: dict[str, list[float]] = {}
    t5_ok: list[float] = []
    t6_all: list[float] = []
    for ev in evs:
        st_name = str(ev.get("stage") or "")
        ts = ev.get("t_s")
        if not isinstance(ts, (int, float)):
            continue
        src = str(ev.get("source_token") or "")
        base = str(ev.get("base_token") or "")
        att = ev.get("attempt")
        if st_name == "tool04_start":
            ks = ev.get("key_slot")
            t4_st[(src, base)] = (float(ts), f"key#{int(ks) + 1}" if isinstance(ks, int) else "key#?")
        elif st_name in ("tool04_ready", "tool04_rejected", "tool04_exception"):
            pair = t4_st.pop((src, base), None)
            if pair is not None and ev.get("error") is None and st_name != "tool04_exception":
                dur = max(0.0, float(ts) - pair[0])
                t4_ok.append(dur)
                t4_bk.setdefault(pair[1], []).append(dur)
        elif st_name == "tool05_start":
            t5_st[(src, base, att)] = float(ts)
        elif st_name == "tool05_completed":
            t0 = t5_st.pop((src, base, att), None)
            if t0 is not None:
                t5_ok.append(max(0.0, float(ts) - t0))
        elif st_name in ("tool05_failed", "tool05_exception", "tool05_cancelled_quota"):
            t5_st.pop((src, base, att), None)
        elif st_name == "tool06_start":
            t6_st[(src, base, att)] = float(ts)
        elif st_name in ("trajectory_verified", "tool06_rejected", "tool06_error"):
            t0 = t6_st.pop((src, base, att), None)
            if t0 is not None:
                t6_all.append(max(0.0, float(ts) - t0))
    _avg = lambda xs: round(sum(xs) / len(xs), 1) if xs else None
    out: dict[str, Any] = {}
    if t4_ok:
        out["tool04_avg_s"] = _avg(t4_ok)
        out["tool04_by_key_avg_s"] = {k: _avg(v) for k, v in sorted(t4_bk.items())}
    if t5_ok:
        out["tool05_avg_s"] = _avg(t5_ok)
    if t6_all:
        out["tool06_avg_s"] = _avg(t6_all)
    return out


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def partition_waves(tokens: list[str], wave_size: int, *, cycles: int = 1) -> list[list[str]]:
    cleaned: list[str] = []
    for raw in tokens:
        t = str(raw or "").strip().split("-")[-1]
        if t and t not in cleaned:
            cleaned.append(t)
    w = max(1, int(wave_size))
    c = max(1, int(cycles))
    waves: list[list[str]] = []
    for _ in range(c):
        for i in range(0, len(cleaned), w):
            waves.append(cleaned[i : i + w])
    return waves


def reap_orphan_editing_backends(*, dry_run: bool = False) -> list[int]:
    """Terminate only orphaned editing_backend.py workers (ppid == 1); never touch prewarm daemons."""
    killed: list[int] = []
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return killed
    my_pid = os.getpid()
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == my_pid:
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
            if "editing_backend.py" not in cmdline:
                continue
            if "prewarm" in cmdline:
                continue
            stat_text = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
            rparen = stat_text.rfind(")")
            if rparen < 0:
                continue
            fields = stat_text[rparen + 2 :].split()
            if len(fields) < 2:
                continue
            state_ch, ppid = fields[0], int(fields[1])
            if state_ch == "Z" or ppid != 1:
                continue
        except (OSError, ValueError):
            continue
        if not dry_run:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                continue
        killed.append(pid)
    if killed and not dry_run:
        time.sleep(1.5)
        for pid in killed:
            try:
                os.kill(pid, 0)
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    return killed


def stop_prewarm_daemons() -> list[int]:
    """Terminate WorldEngine planner/simulator prewarm daemons on full relay exit to free GPU VRAM."""
    stopped: list[int] = []
    my_pid = os.getpid()
    try:
        my_pgid = os.getpgid(my_pid)
    except OSError:
        my_pgid = -1
    logs_dir = PROJECT_ROOT / "logs"
    if not logs_dir.is_dir():
        return stopped
    for p in list(logs_dir.glob(".planner_prewarm*.json")) + list(logs_dir.glob(".simulator_prewarm*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            pid = int(data.get("pid") or data.get("server_pid") or 0)
            if pid <= 1 or pid == my_pid:
                continue
            try:
                pg = os.getpgid(pid)
                if pg > 1 and pg != my_pgid:
                    os.killpg(pg, signal.SIGTERM)
                else:
                    os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                continue
            except PermissionError:
                os.kill(pid, signal.SIGTERM)
            stopped.append(pid)
        except Exception:
            continue
    return stopped


def _resolve_wave_operation(wave_index: int, operation: str, schedule: list[str] | None) -> str:
    if schedule:
        return schedule[(wave_index - 1) % len(schedule)]
    if operation == "mixed":
        return "add_vehicle" if (wave_index % 2 == 1) else "edit_existing"
    return operation if operation in ("add_vehicle", "edit_existing", "auto_multi") else "add_vehicle"


def build_wave_command(
    *,
    python_exe: str,
    simulation: str,
    wave_tokens: list[str],
    out_dir: Path,
    operation: str = "add_vehicle",
    max_branches: int | None = None,
    mcts_grace_seconds: float | None = None,
    top_k: int,
    max_trajectories_per_token: int,
    remaining_target: int,
    max_wall_minutes: float = 0.0,
    max_token_minutes: float = 0.0,
    max_retrieval_retries: int,
    max_refines: int,
    min_violation_step: float,
    pdm_threshold: float | None,
    key_lease_mode: str,
    max_inflight_per_key: int,
    tool04_workers: int,
    tool05_workers: int,
    tool06_workers: int,
    drain_completed_tool05: bool,
    cancel_inflight_on_quota: bool,
    dedup_scope: str | None = None,
    max_uses_per_base_scene: int | None = None,
    no_rerank: bool = False,
    no_prewarm: bool = False,
) -> list[str]:
    cmd = [
        python_exe,
        "-m",
        "scripts.run_trajectory_pipeline",
        "--simulation",
        simulation,
        "--tokens",
        *wave_tokens,
        "--top-k",
        str(top_k),
        "--max-trajectories-per-token",
        str(max_trajectories_per_token),
        "--max-retrieval-retries",
        str(max_retrieval_retries),
        "--max-refines",
        str(max_refines),
        "--min-violation-step",
        str(min_violation_step),
        "--key-lease-mode",
        key_lease_mode,
        "--max-inflight-per-key",
        str(max_inflight_per_key),
        "--tool04-workers",
        str(tool04_workers),
        "--tool05-workers",
        str(tool05_workers),
        "--tool06-workers",
        str(tool06_workers),
        "--out-dir",
        str(out_dir),
    ]
    if remaining_target > 0:
        cmd.extend(["--target-verified-total", str(remaining_target)])
    if max_wall_minutes > 0:
        cmd.extend(["--max-wall-minutes", f"{float(max_wall_minutes):.2f}"])
    if max_token_minutes > 0:
        cmd.extend(["--max-token-minutes", f"{float(max_token_minutes):.2f}"])
    if pdm_threshold is not None:
        cmd.extend(["--pdm-threshold", str(pdm_threshold)])
    if operation and operation != "add_vehicle":
        cmd.extend(["--operation", str(operation)])
    if max_branches is not None:
        cmd.extend(["--max-branches", str(max(1, min(3, int(max_branches))))])
    if mcts_grace_seconds is not None:
        cmd.extend(["--mcts-grace-seconds", f"{float(mcts_grace_seconds):.1f}"])
    if drain_completed_tool05:
        cmd.append("--drain-completed-tool05")
    if not cancel_inflight_on_quota:
        cmd.append("--no-cancel-on-quota")
    if dedup_scope is not None:
        cmd.extend(["--dedup-scope", str(dedup_scope)])
    if max_uses_per_base_scene is not None:
        cmd.extend(["--max-uses-per-base-scene", str(max(0, int(max_uses_per_base_scene)))])
    if no_rerank:
        cmd.append("--no-rerank")
    if no_prewarm:
        cmd.append("--no-prewarm")
    return cmd


_ACTIVE_WAVE_PROC: subprocess.Popen[bytes] | None = None


def _run_wave_subprocess(cmd: list[str], *, env: dict[str, str], log_path: Path, cwd: Path) -> int:
    global _ACTIVE_WAVE_PROC
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as fh:
        proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=fh, stderr=subprocess.STDOUT)
        _ACTIVE_WAVE_PROC = proc
        try:
            return int(proc.wait())
        finally:
            _ACTIVE_WAVE_PROC = None


def run_relay_batches(
    *,
    simulation: str,
    tokens: list[str],
    operation: str = "add_vehicle",
    operation_schedule: list[str] | None = None,
    max_branches: int | None = None,
    mcts_grace_seconds: float | None = None,
    wave_size: int = 5,
    cycles: int = 1,
    target_verified_total: int = 100,
    max_wall_minutes: float = 0.0,
    max_token_minutes: float = 0.0,
    top_k: int = 5,
    max_trajectories_per_token: int = 5,
    max_retrieval_retries: int = 2,
    max_refines: int = 1,
    min_violation_step: float = 6.0,
    pdm_threshold: float | None = None,
    key_lease_mode: str = "request",
    max_inflight_per_key: int = 1,
    tool04_workers: int = 5,
    tool05_workers: int = 6,
    tool06_workers: int = 2,
    drain_completed_tool05: bool = True,
    cancel_inflight_on_quota: bool = True,
    dedup_scope: str | None = None,
    max_uses_per_base_scene: int | None = None,
    exclude_file: Path | None = None,
    out_dir: Path | None = None,
    resume_dir: Path | None = None,
    pause_seconds: float = 2.0,
    no_rerank: bool = False,
    no_prewarm: bool = False,
    export_gallery: bool = False,
    cleanup_prewarm_on_exit: bool = False,
    dry_run: bool = False,
    python_exe: str | None = None,
) -> dict[str, Any]:
    waves = partition_waves(tokens, wave_size, cycles=cycles)
    if not waves:
        raise ValueError("At least one source failure token is required")
    clean_schedule = [
        s.strip().lower()
        for s in (operation_schedule or [])
        if s and s.strip().lower() in ("add_vehicle", "edit_existing", "auto_multi")
    ] or None

    target_total = max(0, int(target_verified_total))
    wall_limit_min = max(0.0, float(max_wall_minutes or 0.0))
    token_limit_min = max(0.0, float(max_token_minutes or 0.0))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if resume_dir is not None:
        relay_dir = Path(resume_dir).expanduser().resolve()
    elif out_dir is not None:
        relay_dir = Path(out_dir).expanduser().resolve()
    else:
        relay_dir = PROJECT_ROOT / "outputs" / "scaling_loop_v2" / f"relay_{stamp}"
    relay_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = relay_dir / "relay_manifest.json"

    prev_waves: list[dict[str, Any]] = []
    verified_trajectories: list[dict[str, Any]] = []
    seen_verified_keys: set[tuple[str, str, str]] = set()
    completed_wave_indices: set[int] = set()
    started_at = datetime.now(timezone.utc).isoformat()
    prev_elapsed = 0.0

    if manifest_path.is_file() and resume_dir is not None:
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        started_at = old.get("started_at") or started_at
        prev_elapsed = float(old.get("elapsed_seconds") or 0.0)
        for wr in old.get("waves") or []:
            if isinstance(wr, dict):
                prev_waves.append(wr)
                if wr.get("status") == "completed":
                    completed_wave_indices.add(int(wr["wave_index"]))
        for rec in old.get("verified_trajectories") or []:
            if isinstance(rec, dict):
                k = (str(rec.get("source_token") or ""), str(rec.get("base_scene_token") or ""), str(rec.get("branch_id") or ""))
                if k not in seen_verified_keys:
                    seen_verified_keys.add(k)
                    verified_trajectories.append(rec)

    resolved_exclude = (
        Path(exclude_file).expanduser().resolve()
        if exclude_file is not None
        else (PROJECT_ROOT / "outputs" / "scaling_loop_v2" / "used_base_scenes.json")
    )
    resolved_py = python_exe or sys.executable
    t0 = time.monotonic()

    def _build_manifest(status: str) -> dict[str, Any]:
        total_elapsed = round(prev_elapsed + (time.monotonic() - t0), 3)
        n_ver = len(verified_trajectories)
        tier_counts: dict[str, int] = {}
        op_counts: dict[str, int] = {}
        for rec in verified_trajectories:
            t_lbl = rec.get("pdm_tier") or classify_pdm_tier(rec.get("pdm_score"))
            tier_counts[t_lbl] = tier_counts.get(t_lbl, 0) + 1
            op_lbl = str(rec.get("operation") or "add_vehicle")
            op_counts[op_lbl] = op_counts.get(op_lbl, 0) + 1
        return {
            "status": status,
            "started_at": started_at,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": total_elapsed,
            "amortized_minutes_per_trajectory": round((total_elapsed / 60.0) / n_ver, 2) if n_ver > 0 else None,
            "relay_dir": str(relay_dir),
            "simulation": simulation,
            "operation": operation,
            **({"operation_schedule": clean_schedule} if clean_schedule else {}),
            "exclude_file": str(resolved_exclude),
            "target_verified_total": target_total,
            "pdm_threshold": get_pdm_failure_threshold(pdm_threshold),
            "max_wall_minutes": wall_limit_min,
            "max_token_minutes": token_limit_min,
            "wave_size": max(1, int(wave_size)),
            "cycles": max(1, int(cycles)),
            "planned_wave_count": len(waves),
            "max_trajectories_per_token": max_trajectories_per_token,
            "tool04_workers": tool04_workers,
            "tool05_workers": tool05_workers,
            "tool06_workers": tool06_workers,
            "drain_completed_tool05": bool(drain_completed_tool05),
            "cancel_inflight_on_quota": bool(cancel_inflight_on_quota),
            "dedup_scope": dedup_scope,
            "max_uses_per_base_scene": max_uses_per_base_scene,
            "verified_total": n_ver,
            "pdm_tier_counts": tier_counts,
            "operation_counts": op_counts,
            "waves": list(prev_waves),
            "rlft_manifests": [
                (r.get("rlft_training_data") or {}).get("manifest_path")
                for r in verified_trajectories
                if isinstance(r.get("rlft_training_data"), dict) and (r.get("rlft_training_data") or {}).get("manifest_path")
            ],
            "verified_trajectories": list(verified_trajectories),
        }

    if dry_run:
        plan = {
            **_build_manifest("dry_run"),
            "planned_waves": [
                {
                    "wave_index": idx,
                    "operation": _resolve_wave_operation(idx, operation, clean_schedule),
                    "tokens": wt,
                    "already_completed": idx in completed_wave_indices,
                }
                for idx, wt in enumerate(waves, start=1)
            ],
        }
        _atomic_write_json(manifest_path, plan)
        return plan

    pid_path = relay_dir / "relay.pid"
    pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")
    stop_flag = {"requested": False}
    prev_sigs: dict[int, Any] = {}
    import threading as _threading
    if _threading.current_thread() is _threading.main_thread():
        def _on_stop(signum: int, _frame: Any) -> None:
            stop_flag["requested"] = True
            child = _ACTIVE_WAVE_PROC
            if child is not None and child.poll() is None:
                try:
                    child.send_signal(signal.SIGTERM)
                except OSError:
                    pass
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                prev_sigs[sig] = signal.getsignal(sig)
                signal.signal(sig, _on_stop)
            except (OSError, ValueError):
                pass
        if hasattr(signal, "SIGHUP"):
            try:
                prev_sigs[signal.SIGHUP] = signal.getsignal(signal.SIGHUP)
                signal.signal(signal.SIGHUP, signal.SIG_IGN)
            except (OSError, ValueError):
                pass

    wall_reached = False
    balance_stopped = False
    resolved_pdm_threshold = get_pdm_failure_threshold(pdm_threshold)
    print(
        f"[relay] started pid={os.getpid()} relay_dir={relay_dir} waves={len(waves)} "
        f"target={target_total or 'inf'} pdm_lt={resolved_pdm_threshold:g} "
        f"max_wall_min={wall_limit_min or 'inf'} "
        f"max_token_min={token_limit_min or 'inf'} dedup={dedup_scope or 'global'}",
        flush=True,
    )
    _atomic_write_json(manifest_path, _build_manifest("running"))

    try:
        for idx, wave_tokens in enumerate(waves, start=1):
            if idx in completed_wave_indices:
                continue
            if stop_flag["requested"]:
                break
            if target_total > 0 and len(verified_trajectories) >= target_total:
                break
            rem_wall_min = 0.0
            if wall_limit_min > 0.0:
                rem_wall_min = wall_limit_min - (time.monotonic() - t0) / 60.0
                if rem_wall_min <= 0.5:
                    wall_reached = True
                    break

            remaining = max(0, target_total - len(verified_trajectories)) if target_total > 0 else 0
            wave_op = _resolve_wave_operation(idx, operation, clean_schedule)
            wave_dir = relay_dir / f"wave_{idx:02d}"
            wave_log = relay_dir / f"wave_{idx:02d}.log"
            cmd = build_wave_command(
                python_exe=resolved_py,
                simulation=simulation,
                wave_tokens=wave_tokens,
                out_dir=wave_dir,
                operation=wave_op,
                max_branches=max_branches,
                mcts_grace_seconds=mcts_grace_seconds,
                top_k=top_k,
                max_trajectories_per_token=max_trajectories_per_token,
                remaining_target=remaining,
                max_wall_minutes=rem_wall_min,
                max_token_minutes=token_limit_min,
                max_retrieval_retries=max_retrieval_retries,
                max_refines=max_refines,
                min_violation_step=min_violation_step,
                pdm_threshold=pdm_threshold,
                key_lease_mode=key_lease_mode,
                max_inflight_per_key=max_inflight_per_key,
                tool04_workers=tool04_workers,
                tool05_workers=tool05_workers,
                tool06_workers=tool06_workers,
                drain_completed_tool05=drain_completed_tool05,
                cancel_inflight_on_quota=cancel_inflight_on_quota,
                dedup_scope=dedup_scope,
                max_uses_per_base_scene=max_uses_per_base_scene,
                no_rerank=no_rerank,
                no_prewarm=no_prewarm,
            )
            child_env = dict(os.environ)
            child_env["PYTHONUNBUFFERED"] = "1"
            child_env[EXCLUDE_ENV_VAR] = str(resolved_exclude)
            if pdm_threshold is not None:
                child_env[PDM_THRESHOLD_ENV_VAR] = str(resolved_pdm_threshold)

            w_started = time.monotonic()
            w_started_iso = datetime.now(timezone.utc).isoformat()
            rc = _run_wave_subprocess(cmd, env=child_env, log_path=wave_log, cwd=PROJECT_ROOT)
            w_elapsed = round(time.monotonic() - w_started, 3)

            reaped = reap_orphan_editing_backends()

            added = 0
            wave_stop_reason = None
            wave_latency: dict[str, Any] = {}
            summary_file = wave_dir / "pipeline_summary.json"
            if summary_file.is_file():
                try:
                    w_sum = json.loads(summary_file.read_text(encoding="utf-8"))
                    wave_stop_reason = w_sum.get("stop_reason")
                    wave_latency = _summarize_wave_latency(w_sum)
                    for rec in w_sum.get("verified_trajectories") or []:
                        if not isinstance(rec, dict):
                            continue
                        k = (str(rec.get("source_token") or ""), str(rec.get("base_scene_token") or ""), str(rec.get("branch_id") or ""))
                        if k not in seen_verified_keys:
                            seen_verified_keys.add(k)
                            verified_trajectories.append({**rec, "wave_index": idx})
                            added += 1
                except (OSError, json.JSONDecodeError):
                    pass

            log_balance_hit = False
            if rc != 0 and added == 0 and wave_log.is_file():
                try:
                    raw = wave_log.read_bytes()[-16384:].decode("utf-8", errors="ignore")
                    log_balance_hit = _is_balance_error(raw)
                except OSError:
                    pass

            if wave_stop_reason == "insufficient_balance" or log_balance_hit:
                w_status = "stopped_insufficient_balance"
                balance_stopped = True
            elif stop_flag["requested"] or wave_stop_reason == "signal_stopped":
                w_status = "stopped_by_signal"
            elif wave_stop_reason == "wall_time_reached":
                w_status = "partial_wall_time"
                wall_reached = True
            elif rc == 0:
                w_status = "completed"
            else:
                w_status = "failed"

            wave_rec = {
                "wave_index": idx,
                "operation": wave_op,
                "tokens": wave_tokens,
                "started_at": w_started_iso,
                "elapsed_seconds": w_elapsed,
                "returncode": rc,
                "status": w_status,
                **({"stop_reason": wave_stop_reason} if wave_stop_reason else {}),
                "verified_added": added,
                "verified_cumulative": len(verified_trajectories),
                **({"stage_latency_s": wave_latency} if wave_latency else {}),
                "reaped_orphan_pids": reaped,
                "wave_dir": str(wave_dir),
                "summary_path": str(summary_file),
                "log_path": str(wave_log),
            }
            prev_waves.append(wave_rec)
            _atomic_write_json(manifest_path, _build_manifest("running"))
            if export_gallery and added > 0:
                gal_py = PROJECT_ROOT / "environments" / "scene_editing" / "bin" / "python"
                gal_script = PROJECT_ROOT / "scripts" / "export_relay_gallery_html.py"
                if gal_py.is_file() and gal_script.is_file():
                    try:
                        subprocess.run(
                            [str(gal_py), str(gal_script), "--relay-dir", str(relay_dir)],
                            cwd=str(PROJECT_ROOT),
                            capture_output=True,
                            text=True,
                            timeout=600,
                        )
                    except Exception:
                        pass
            lat_bits = []
            if wave_latency.get("tool04_avg_s") is not None:
                lat_bits.append(f"t04_avg={wave_latency['tool04_avg_s']}s")
            if wave_latency.get("tool05_avg_s") is not None:
                lat_bits.append(f"t05_avg={wave_latency['tool05_avg_s']}s")
            if wave_latency.get("tool06_avg_s") is not None:
                lat_bits.append(f"t06_avg={wave_latency['tool06_avg_s']}s")
            lat_str = (" " + " ".join(lat_bits)) if lat_bits else ""
            print(
                f"[relay] wave {idx:02d}/{len(waves):02d} op={wave_op} status={wave_rec['status']} "
                f"added={added} total={len(verified_trajectories)}/{target_total or 'inf'} "
                f"elapsed={w_elapsed:.1f}s{lat_str} reaped={reaped}",
                flush=True,
            )

            if stop_flag["requested"] or wall_reached or balance_stopped:
                break
            if target_total > 0 and len(verified_trajectories) >= target_total:
                break
            if wall_limit_min > 0.0 and (time.monotonic() - t0) / 60.0 >= wall_limit_min - 0.5:
                wall_reached = True
                break
            if pause_seconds > 0 and idx < len(waves):
                time.sleep(pause_seconds)
    finally:
        if cleanup_prewarm_on_exit and not no_prewarm:
            stopped_pw = stop_prewarm_daemons()
            if stopped_pw:
                print(f"[relay] cleaned up prewarm daemons: {stopped_pw}", flush=True)
        for sig, prev_h in prev_sigs.items():
            try:
                signal.signal(sig, prev_h)
            except (OSError, ValueError):
                pass
        try:
            if pid_path.is_file():
                pid_path.unlink()
        except OSError:
            pass

    final_status = (
        "stopped_insufficient_balance"
        if balance_stopped
        else (
            "stopped_by_signal"
            if stop_flag["requested"]
            else (
                "target_reached"
                if (target_total > 0 and len(verified_trajectories) >= target_total)
                else ("wall_time_reached" if wall_reached else "completed")
            )
        )
    )
    final_manifest = _build_manifest(final_status)
    _atomic_write_json(manifest_path, final_manifest)
    if export_gallery and verified_trajectories:
        gal_py = PROJECT_ROOT / "environments" / "scene_editing" / "bin" / "python"
        gal_script = PROJECT_ROOT / "scripts" / "export_relay_gallery_html.py"
        if gal_py.is_file() and gal_script.is_file():
            try:
                gp = subprocess.run(
                    [str(gal_py), str(gal_script), "--relay-dir", str(relay_dir)],
                    cwd=str(PROJECT_ROOT),
                    capture_output=True,
                    text=True,
                    timeout=1800,
                )
                print(f"[relay] gallery export rc={gp.returncode}: {(gp.stdout or gp.stderr or '').strip()[-240:]}", flush=True)
            except Exception as exc:
                print(f"[relay] gallery export skipped ({type(exc).__name__}: {exc})", flush=True)
    return final_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation", default="e2e_vadv2_50pct_fullR_bev/navtest_failures_R_complete")
    parser.add_argument("--tokens", nargs="*", default=[])
    parser.add_argument("--tokens-file", default=str(PROJECT_ROOT / "outputs" / "scaling_loop_v2" / "collision_tokens_whitelist.txt"))
    parser.add_argument("--operation", choices=("add_vehicle", "edit_existing", "mixed", "auto_multi"), default="add_vehicle", help="Per-wave operation mode (mixed alternates add_vehicle/edit_existing; auto_multi runs heterogeneous MCTS branches).")
    parser.add_argument("--operation-schedule", default=None, help="Optional comma-separated repeating per-wave schedule, e.g. 'add_vehicle,add_vehicle,edit_existing'.")
    parser.add_argument("--max-branches", type=int, default=None, help="Max Tool 04 v2 branches per base scene (1..3).")
    parser.add_argument("--mcts-grace-seconds", type=float, default=None, help="MCTS grace window after first completed branch in seconds.")
    parser.add_argument("--wave-size", type=int, default=5)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--target-verified-total", type=int, default=100)
    parser.add_argument("--max-wall-minutes", type=float, default=0.0, help="Graceful wall-clock time cap for this invocation in minutes (0 = unlimited; resets cleanly on --resume-dir).")
    parser.add_argument("--max-token-minutes", type=float, default=0.0, help="Soft per-source-token timeout in minutes forwarded to each wave (0 = unlimited).")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-trajectories-per-token", type=int, default=5)
    parser.add_argument("--max-retrieval-retries", type=int, default=2)
    parser.add_argument("--max-refines", type=int, default=1)
    parser.add_argument("--min-violation-step", type=float, default=6.0)
    parser.add_argument("--pdm-threshold", type=float, default=None)
    parser.add_argument("--key-lease-mode", choices=("request", "candidate", "none"), default="request")
    parser.add_argument("--max-inflight-per-key", type=int, default=1)
    parser.add_argument("--tool04-workers", type=int, default=5)
    parser.add_argument("--tool05-workers", type=int, default=6)
    parser.add_argument("--tool06-workers", type=int, default=2)
    parser.add_argument("--no-drain-completed-tool05", action="store_true")
    parser.add_argument("--no-cancel-on-quota", action="store_true")
    parser.add_argument("--dedup-scope", choices=("global", "pair", "none"), default=None)
    parser.add_argument("--max-uses-per-base-scene", type=int, default=None)
    parser.add_argument("--exclude-file", default=str(PROJECT_ROOT / "outputs" / "scaling_loop_v2" / "used_base_scenes.json"))
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--resume-dir", default=None)
    parser.add_argument("--pause-seconds", type=float, default=2.0)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--no-prewarm", action="store_true")
    parser.add_argument("--no-cleanup-prewarm", action="store_true", help="Keep WorldEngine prewarm daemons alive after relay exit.")
    parser.add_argument("--export-gallery", action="store_true", help="Automatically export interactive HTML gallery on relay exit.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    tok_file = args.tokens_file if not args.tokens else None
    toks = _load_tokens_arg(args.tokens, tok_file)
    op_sched = [x.strip() for x in str(args.operation_schedule).split(",") if x.strip()] if args.operation_schedule else None
    manifest = run_relay_batches(
        simulation=args.simulation,
        tokens=toks,
        operation=args.operation,
        operation_schedule=op_sched,
        max_branches=args.max_branches,
        mcts_grace_seconds=args.mcts_grace_seconds,
        wave_size=args.wave_size,
        cycles=args.cycles,
        target_verified_total=args.target_verified_total,
        max_wall_minutes=args.max_wall_minutes,
        max_token_minutes=args.max_token_minutes,
        top_k=args.top_k,
        max_trajectories_per_token=args.max_trajectories_per_token,
        max_retrieval_retries=args.max_retrieval_retries,
        max_refines=args.max_refines,
        min_violation_step=args.min_violation_step,
        pdm_threshold=args.pdm_threshold,
        key_lease_mode=args.key_lease_mode,
        max_inflight_per_key=args.max_inflight_per_key,
        tool04_workers=args.tool04_workers,
        tool05_workers=args.tool05_workers,
        tool06_workers=args.tool06_workers,
        drain_completed_tool05=not args.no_drain_completed_tool05,
        cancel_inflight_on_quota=not args.no_cancel_on_quota,
        dedup_scope=args.dedup_scope,
        max_uses_per_base_scene=args.max_uses_per_base_scene,
        exclude_file=Path(args.exclude_file) if args.exclude_file else None,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        resume_dir=Path(args.resume_dir) if args.resume_dir else None,
        pause_seconds=args.pause_seconds,
        no_rerank=args.no_rerank,
        no_prewarm=args.no_prewarm,
        export_gallery=args.export_gallery,
        cleanup_prewarm_on_exit=not args.no_cleanup_prewarm,
        dry_run=args.dry_run,
    )
    print(json.dumps({
        "status": manifest["status"],
        "relay_dir": manifest["relay_dir"],
        "verified_total": manifest["verified_total"],
        "target_verified_total": manifest["target_verified_total"],
        "planned_wave_count": manifest["planned_wave_count"],
        "elapsed_seconds": manifest["elapsed_seconds"],
        "amortized_minutes_per_trajectory": manifest["amortized_minutes_per_trajectory"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
