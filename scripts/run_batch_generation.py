#!/usr/bin/env python3
"""Two-round, 3-bucket batch synthetic scenario generator.

Strategy:
  - Configurable failure threshold: --pdm-threshold (default 0.5, via ADAGENT_PDM_FAILURE_THRESHOLD)
  - Round 1: run every source failure token once (Tool 05 hard-capped at --tool05-timeout, default 900s = 15 min)
      * Class 1 (class_1_success): Tool 06 passes closed-loop audit -> kept & base scene recorded in exclusion pool
      * Class 2 (class_2_retry_speed): Tool 06 ran, but PDM >= threshold (or violation too early < 6) -> retry queue (priority 1)
      * Class 3 (class_3_no_result): No Tool 06 score (Tool 05 timed out > 15m / unable_to_complete / error) -> retry queue (priority 2)
  - Round 2: process Class 2 FIRST, then Class 3, sharing the same used_base_scenes.json exclusion pool.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
import fcntl
import hashlib
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.scene_pool import (
    EXCLUDE_ENV_VAR,
    PDM_THRESHOLD_ENV_VAR,
    classify_run_result,
    get_pdm_failure_threshold,
    normalize_scene_token,
    record_used_scene_token,
)


def load_source_tokens(tokens_file: str | None, tokens_cli: list[str] | None) -> list[str]:
    tokens: list[str] = []
    if tokens_cli:
        tokens.extend(tokens_cli)
    if tokens_file:
        p = Path(tokens_file)
        raw = p.read_text(encoding="utf-8").strip()
        if p.suffix.lower() == ".json":
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                for item in parsed:
                    tokens.append(item["token"] if isinstance(item, dict) else str(item))
            elif isinstance(parsed, dict):
                for key in ("tokens", "scene_tokens", "failures"):
                    if isinstance(parsed.get(key), list):
                        tokens.extend(str(x) for x in parsed[key])
                        break
        elif p.suffix.lower() == ".csv":
            with p.open(encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    tok = row.get("token") or row.get("scene_token")
                    if tok:
                        tokens.append(tok)
        else:
            for line in raw.splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    tokens.append(line.split()[0])
    seen: set[str] = set()
    ordered: list[str] = []
    for tok in tokens:
        norm = normalize_scene_token(tok)
        if norm and norm not in seen:
            seen.add(norm)
            ordered.append(norm)
    return ordered


@contextmanager
def _state_file_lock(state_path: Path):
    """Fail-closed POSIX flock guarding batch_state.json across concurrent controller processes."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = state_path.with_name(state_path.name + ".lock")
    fd = None
    try:
        fd = open(lock_path, "a+", encoding="utf-8")
        fcntl.flock(fd.fileno(), fcntl.LOCK_EX)
    except OSError as exc:
        if fd is not None:
            try:
                fd.close()
            except OSError:
                pass
        raise RuntimeError(f"Failed to acquire batch state lock {lock_path}: {exc}") from exc
    try:
        yield
    finally:
        try:
            fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
        finally:
            fd.close()


def _checkpoint_fingerprint(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    resolved = path.expanduser().resolve()
    info: dict[str, Any] = {"path": str(resolved)}
    if resolved.is_file():
        st = resolved.stat()
        info["size_bytes"] = int(st.st_size)
        info["mtime_ns"] = int(st.st_mtime_ns)
        # Streaming SHA-256 detects in-place checkpoint replacement at the exact same path (even with equal size/mtime)
        h = hashlib.sha256()
        with resolved.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        info["sha256"] = h.hexdigest()
    return info


def _save_state(state_path: Path, state: dict[str, Any]) -> None:
    with _state_file_lock(state_path):
        tmp = state_path.with_name(f"{state_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, state_path)


def _commit_item_result(state_path: Path, state: dict[str, Any], tok: str, rkey: str, res: dict[str, Any]) -> dict[str, int]:
    """Atomically read-merge-write a single item's round result under inter-process flock."""
    with _state_file_lock(state_path):
        if state_path.is_file():
            disk = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(disk.get("items"), dict):
                for k, v in disk["items"].items():
                    state["items"].setdefault(k, {}).update(v if isinstance(v, dict) else {})
        state["items"].setdefault(tok, {})[rkey] = res
        tmp = state_path.with_name(f"{state_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, state_path)
        return summarize_state(state)


def _verify_checkpoint_unchanged(prev_ckpt: Any, cur_ckpt: dict[str, Any] | None) -> None:
    if not isinstance(prev_ckpt, dict) or cur_ckpt is None:
        return
    if prev_ckpt.get("path") != cur_ckpt.get("path"):
        raise ValueError(
            f"Policy checkpoint mismatch on resume: state recorded {prev_ckpt.get('path')!r}, "
            f"current resolution is {cur_ckpt.get('path')!r}. Pass matching --policy-checkpoint or start a new experiment."
        )
    for field in ("sha256", "size_bytes", "mtime_ns"):
        if prev_ckpt.get(field) is not None and cur_ckpt.get(field) is not None and prev_ckpt.get(field) != cur_ckpt.get(field):
            raise ValueError(
                f"Policy checkpoint replaced at same path ({cur_ckpt.get('path')!r}): "
                f"{field} changed from {prev_ckpt.get(field)!r} to {cur_ckpt.get(field)!r}."
            )


def _load_state(
    state_path: Path,
    *,
    simulation: str,
    pdm_threshold: float,
    tool05_timeout_s: int,
    pool_file: Path,
    policy_checkpoint: Path | None = None,
    baseline_cache_dir: Path | None = None,
) -> dict[str, Any]:
    ckpt_fp = _checkpoint_fingerprint(policy_checkpoint)
    if state_path.is_file():
        data = json.loads(state_path.read_text(encoding="utf-8"))
        _verify_checkpoint_unchanged(data.get("policy_checkpoint"), ckpt_fp)
        data["pdm_threshold"] = pdm_threshold
        data["tool05_timeout_s"] = tool05_timeout_s
        data["exclusion_pool_file"] = str(pool_file)
        if ckpt_fp is not None:
            data["policy_checkpoint"] = ckpt_fp
        if baseline_cache_dir is not None:
            data["baseline_cache_dir"] = str(baseline_cache_dir.resolve())
        return data
    return {
        "simulation": simulation,
        "pdm_threshold": pdm_threshold,
        "tool05_timeout_s": tool05_timeout_s,
        "exclusion_pool_file": str(pool_file),
        "policy_checkpoint": ckpt_fp,
        "baseline_cache_dir": str(baseline_cache_dir.resolve()) if baseline_cache_dir is not None else None,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "items": {},
    }


def _load_and_init_state(
    state_path: Path,
    tokens: list[str],
    *,
    simulation: str,
    pdm_threshold: float,
    tool05_timeout_s: int,
    pool_file: Path,
    policy_checkpoint: Path | None = None,
    baseline_cache_dir: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Atomically load, verify checkpoint, merge tokens, and persist batch_state.json under a single inter-process lock (no TOCTOU)."""
    if dry_run:
        st = _load_state(
            state_path,
            simulation=simulation,
            pdm_threshold=pdm_threshold,
            tool05_timeout_s=tool05_timeout_s,
            pool_file=pool_file,
            policy_checkpoint=policy_checkpoint,
            baseline_cache_dir=baseline_cache_dir,
        )
        for tok in tokens:
            st["items"].setdefault(tok, {})
        return st
    with _state_file_lock(state_path):
        st = _load_state(
            state_path,
            simulation=simulation,
            pdm_threshold=pdm_threshold,
            tool05_timeout_s=tool05_timeout_s,
            pool_file=pool_file,
            policy_checkpoint=policy_checkpoint,
            baseline_cache_dir=baseline_cache_dir,
        )
        for tok in tokens:
            st["items"].setdefault(tok, {})
        tmp = state_path.with_name(f"{state_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(json.dumps(st, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, state_path)
        return st


_API_ERROR_MARKERS = (
    "DashScope embedding error",
    "APIConnectionError",
    "APITimeoutError",
    "NoOutputTimeout",
    "ReadTimeout",
    "RemoteProtocolError",
    "Connection error",
    "RateLimitError",
    "InternalServerError",
    "status=400",
    "status=429",
    "status=502",
    "status=503",
    "status=504",
    "embedding 后端不可用",
    "检索后端不可用",
)
_STRUCTURED_API_ERROR_TYPES = {
    "APIConnectionError",
    "APITimeoutError",
    "NoOutputTimeout",
    "ReadTimeout",
    "RemoteProtocolError",
    "RateLimitError",
    "InternalServerError",
}


def _is_api_failure(r1: dict[str, Any]) -> bool:
    """Detect whether a non-success item failed due to upstream API/transport errors or timeouts."""
    reason = str(r1.get("reason") or "")
    if any(m in reason for m in _API_ERROR_MARKERS):
        return True
    run_dir_raw = r1.get("run_dir")
    if not run_dir_raw:
        return False
    run_dir = Path(str(run_dir_raw))
    if not run_dir.is_dir():
        return False
    # Case 1: structured error metadata in final_state.json
    fs_path = run_dir / "final_state.json"
    if fs_path.is_file():
        try:
            fs = json.loads(fs_path.read_text(encoding="utf-8"))
            err_type = str(fs.get("error_type") or "")
            if err_type in _STRUCTURED_API_ERROR_TYPES:
                return True
        except (OSError, json.JSONDecodeError):
            pass
    # Case 2: explicit API error marker in run logs
    for fname in ("final_state.json", "REPORT.md", "agent.jsonl"):
        fp = run_dir / fname
        if fp.is_file():
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            if any(m in txt for m in _API_ERROR_MARKERS):
                return True
    # Case 2: outer timeout before even completing step 0 (hung on LLM API connection)
    if r1.get("timed_out"):
        tools_dir = run_dir / "tools"
        if not tools_dir.is_dir() or not any(tools_dir.iterdir()):
            return True
    return False


def round2_queue(state: dict[str, Any], tokens: list[str]) -> list[tuple[str, str]]:
    """Return Round 2 execution order:
    1. API-error / API-timeout failures first (class_3_no_result)
    2. PDM == 1.0 items (pdm_score >= 0.9999)
    3. Remaining non-API class_3_no_result & early-violation items (first_violation_step < 6)
    4. Remaining class_2 items with PDM < 1.0 (already usable under PDM < 1.0)
    """
    api_retry: list[tuple[str, str]] = []
    pdm_eq_one: list[tuple[str, str]] = []
    rest_unresolved: list[tuple[str, str]] = []
    rest_sub_one: list[tuple[str, str]] = []
    items = state.get("items") or {}
    for tok in tokens:
        rec = items.get(tok) or {}
        if rec.get("round2"):
            continue
        r1 = rec.get("round1") or {}
        bucket = r1.get("bucket")
        if bucket not in ("class_2_retry_speed", "class_3_no_result"):
            continue
        if bucket == "class_3_no_result" and _is_api_failure(r1):
            api_retry.append((tok, bucket))
            continue
        pdm = r1.get("pdm_score")
        if isinstance(pdm, (int, float)) and float(pdm) >= 0.9999:
            pdm_eq_one.append((tok, bucket))
            continue
        fvs = r1.get("first_violation_step")
        early_viol = isinstance(fvs, (int, float)) and float(fvs) < 6
        if bucket == "class_3_no_result" or early_viol:
            rest_unresolved.append((tok, bucket))
        else:
            rest_sub_one.append((tok, bucket))
    return api_retry + pdm_eq_one + rest_unresolved + rest_sub_one


def _run_dir_for_process(logs_root: Path, before_dirs: set[str], pid: int) -> Path | None:
    matches = []
    for metadata_path in logs_root.glob("run_*/run.json"):
        if metadata_path.parent.name in before_dirs:
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if metadata.get("owner_pid") == pid:
            matches.append(metadata_path.parent)
    if len(matches) > 1:
        raise RuntimeError(f"Multiple new Agent runs recorded for process {pid}")
    return matches[0] if matches else None


def _build_task_prompt(simulation: str, token: str, round_idx: int, prev_bucket: str | None, pdm_threshold: float) -> str:
    base = (
        f"请分析仿真批次 {simulation} 中的失败场景 {token}，"
        f"从本地数据集检索合适底场景并构造同类失败合成场景，"
        f"通过 policy_runner (tool06) 进行闭环评估（硬门禁：PDM < {pdm_threshold}、严格同类违规即 collision 须 NC<1.0 且 road_departure 须 DAC<1.0、first_violation_step 必须 >= 6 不可为 null、自车初速贴近源场景且在 3DGS 覆盖区内、可解 solvable=true；全部满足后才可 finish）。"
    )
    if round_idx >= 2 and prev_bucket == "class_2_retry_speed":
        base += f" 这是第{round_idx}轮二类补救任务：上一轮已测出高分未失败或过早违规，请优先调整自车历史初速或更换更合适的底场景与攻击策略。"
    elif round_idx >= 2 and prev_bucket == "class_3_no_result":
        base += f" 这是第{round_idx}轮三类补救任务：上一轮未能产出有效闭环仿真结果（超时或无解），请换用其他候选方案或新底场景重新构造。"
    return base


def _run_single_scene(
    *,
    python_bin: str,
    simulation: str,
    token: str,
    round_idx: int,
    prev_bucket: str | None,
    pdm_threshold: float,
    tool05_timeout_s: int,
    run_timeout_s: int,
    pool_file: Path,
    logs_root: Path,
    exp_dir: Path | None = None,
    policy_checkpoint: Path | None = None,
    baseline_cache_dir: Path | None = None,
    gpu_id: str | None = None,
    api_key_index: int | None = None,
    worker_log_path: Path | None = None,
) -> dict[str, Any]:
    before = {p.name for p in logs_root.iterdir() if p.is_dir()} if logs_root.is_dir() else set()
    env = os.environ.copy()
    env[PDM_THRESHOLD_ENV_VAR] = str(pdm_threshold)
    env["ADAGENT_TOOL05_TIMEOUT_S"] = str(tool05_timeout_s)
    env[EXCLUDE_ENV_VAR] = str(pool_file)
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    if api_key_index is not None:
        env["ADAGENT_API_KEY_INDEX"] = str(api_key_index)
    # Decoupled resolution: explicit policy_checkpoint/baseline_cache_dir > env > exp_dir (NEVER pool_file.parent!)
    if policy_checkpoint is not None:
        env["WORLDENGINE_POLICY_CHECKPOINT"] = str(policy_checkpoint.expanduser().resolve())
    elif not env.get("WORLDENGINE_POLICY_CHECKPOINT") and exp_dir is not None and (exp_dir / "checkpoint.pth").exists():
        env["WORLDENGINE_POLICY_CHECKPOINT"] = str((exp_dir / "checkpoint.pth").resolve())
    if baseline_cache_dir is not None:
        env["ADAGENT_VAD_BASELINE_CACHE_DIR"] = str(baseline_cache_dir.expanduser().resolve())
    elif not env.get("ADAGENT_VAD_BASELINE_CACHE_DIR") and exp_dir is not None and (exp_dir / "base_sim_cache").is_dir():
        env["ADAGENT_VAD_BASELINE_CACHE_DIR"] = str((exp_dir / "base_sim_cache").resolve())

    prompt = _build_task_prompt(simulation, token, round_idx, prev_bucket, pdm_threshold)
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [python_bin, "-u", "-m", "agent.main", "--completion-target", "closed_loop", "--", prompt]
    t0 = time.monotonic()
    timed_out = False
    log_fh = None
    try:
        if worker_log_path is not None:
            worker_log_path.parent.mkdir(parents=True, exist_ok=True)
            log_fh = worker_log_path.open("a", encoding="utf-8")
            log_fh.write(f"\n===== [{datetime.now(timezone.utc).isoformat()}] R{round_idx} token={token} gpu={gpu_id} key={api_key_index} =====\n")
            log_fh.flush()
        with subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=log_fh if log_fh is not None else None,
            stderr=subprocess.STDOUT if log_fh is not None else None,
            start_new_session=True,
        ) as proc:
            try:
                returncode = proc.wait(timeout=run_timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                # Cleanly terminate the entire child process group so no GPU/sim descendants are orphaned
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    returncode = proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        proc.kill()
                    returncode = proc.wait()
    finally:
        if log_fh is not None:
            log_fh.close()
    elapsed_s = round(time.monotonic() - t0, 1)

    run_dir = _run_dir_for_process(logs_root, before, proc.pid)
    if run_dir is not None:
        verdict = classify_run_result(run_dir, pdm_threshold=pdm_threshold)
    else:
        verdict = {
            "bucket": "class_3_no_result",
            "pdm_score": None,
            "first_violation_step": None,
            "base_scene_token": None,
            "tool05_status": "timeout" if timed_out else "error",
            "threshold": pdm_threshold,
            "reason": "run_timeout_no_dir" if timed_out else "no_run_dir",
        }
    state = {}
    if run_dir is not None and (run_dir / "final_state.json").is_file():
        state = json.loads((run_dir / "final_state.json").read_text(encoding="utf-8"))
    if timed_out or returncode != 0 or (verdict["bucket"] == "class_1_success" and state.get("status") != "finished"):
        if timed_out:
            failure = f"outer_run_timeout>{run_timeout_s}s"
        elif returncode != 0:
            failure = f"agent_exit_{returncode}"
        else:
            failure = f"agent_final_status={state.get('status')}"
        detail = state.get("error") or verdict["reason"]
        verdict.update(bucket="class_3_no_result", reason=f"{failure}: {detail}")

    # Ensure actually-used base scene is recorded if Class 1 succeeded (fail closed on lost ownership)
    if verdict["bucket"] == "class_1_success" and verdict.get("base_scene_token"):
        try:
            record_used_scene_token(
                pool_file,
                verdict["base_scene_token"],
                source_token=token,
                run_id=run_dir.name if run_dir else None,
                metadata={"round": round_idx, "pdm_score": verdict["pdm_score"], "run_dir": str(run_dir) if run_dir else None},
            )
        except RuntimeError as exc:
            verdict.update(bucket="class_3_no_result", reason=f"scene_pool_ownership_lost: {exc}")

    out = {
        **verdict,
        "round": round_idx,
        "elapsed_s": elapsed_s,
        "returncode": returncode,
        "timed_out": timed_out,
        "run_dir": str(run_dir) if run_dir else None,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    if gpu_id is not None:
        out["gpu_id"] = str(gpu_id)
    if api_key_index is not None:
        out["api_key_index"] = int(api_key_index)
    return out


def _latest_attempt(rec: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
    best_r = 0
    best_v = None
    for k, v in rec.items():
        if k.startswith("round") and isinstance(v, dict):
            try:
                rn = int(k[5:])
            except ValueError:
                continue
            if rn > best_r:
                best_r = rn
                best_v = v
    return best_r, best_v


def summarize_state(state: dict[str, Any]) -> dict[str, int]:
    counts = {"class_1_success": 0, "class_2_retry_speed": 0, "class_3_no_result": 0, "pending": 0}
    for rec in (state.get("items") or {}).values():
        _, latest = _latest_attempt(rec)
        if not latest:
            counts["pending"] += 1
        else:
            b = latest.get("bucket", "class_3_no_result")
            counts[b] = counts.get(b, 0) + 1
    return counts


def retry_queue(state: dict[str, Any], tokens: list[str], *, target_round: int) -> list[tuple[str, str]]:
    """Return prioritized retry list for round N >= 2 for any token not yet class_1_success."""
    api_retry: list[tuple[str, str]] = []
    pdm_eq_one: list[tuple[str, str]] = []
    rest_unresolved: list[tuple[str, str]] = []
    rest_sub_one: list[tuple[str, str]] = []
    items = state.get("items") or {}
    rkey = f"round{target_round}"
    for tok in tokens:
        rec = items.get(tok) or {}
        if rec.get(rkey):
            continue
        _, prev = _latest_attempt(rec)
        if not prev:
            continue
        bucket = prev.get("bucket")
        if bucket not in ("class_2_retry_speed", "class_3_no_result"):
            continue
        if bucket == "class_3_no_result" and _is_api_failure(prev):
            api_retry.append((tok, bucket))
            continue
        pdm = prev.get("pdm_score")
        if isinstance(pdm, (int, float)) and float(pdm) >= 0.9999:
            pdm_eq_one.append((tok, bucket))
            continue
        fvs = prev.get("first_violation_step")
        early_viol = isinstance(fvs, (int, float)) and float(fvs) < 6
        if bucket == "class_3_no_result" or early_viol:
            rest_unresolved.append((tok, bucket))
        else:
            rest_sub_one.append((tok, bucket))
    return api_retry + pdm_eq_one + rest_unresolved + rest_sub_one


def main() -> int:
    parser = argparse.ArgumentParser(description="Two-round 3-bucket batch synthetic scenario generator.")
    parser.add_argument("--simulation", required=True, help="WorldEngine simulation archive path for Tool 01")
    parser.add_argument("--tokens-file", help="Path to txt/csv/json file listing source failure tokens")
    parser.add_argument("--tokens", nargs="*", help="Explicit source failure tokens")
    parser.add_argument("--experiment", required=True, help="Experiment ID under outputs/experiments/<exp_id>")
    parser.add_argument("--pdm-threshold", type=float, default=None, help="PDM failure threshold (default: env ADAGENT_PDM_FAILURE_THRESHOLD or 0.5)")
    parser.add_argument("--tool05-timeout", type=int, default=900, help="Hard timeout in seconds for Tool 05 (default: 900 = 15 min)")
    parser.add_argument("--run-timeout", type=int, default=2400, help="Outer per-scene timeout in seconds (default: 2400 = 40 min)")
    parser.add_argument("--round", choices=("1", "2", "retry", "all"), default="all", help="Which round(s) to execute (retry runs next round N for unfinished items)")
    parser.add_argument("--max-rounds", type=int, default=2, help="Max rounds when --round=all (default: 2; set >2 to auto-retry until convergence)")
    parser.add_argument("--gpus", default=None, help="Comma-separated GPU IDs for parallel dynamic worker pool, e.g. 0,1,2,3")
    parser.add_argument("--api-key-indices", default=None, help="Comma-separated ADAGENT_API_KEY_INDEX values matching --gpus, e.g. 0,1,2,3")
    parser.add_argument("--pool-file", default=None, help="Optional shared used_base_scenes.json path (defaults to exp_dir/used_base_scenes.json)")
    parser.add_argument("--policy-checkpoint", default=None, help="Explicit WorldEngine policy checkpoint path (decoupled from --pool-file)")
    parser.add_argument("--baseline-cache-dir", default=None, help="Explicit baseline simulation cache directory (decoupled from --pool-file)")
    parser.add_argument("--stagger-s", type=float, default=4.0, help="Initial per-worker launch stagger in seconds when running parallel GPUs (default: 4.0)")
    parser.add_argument("--python", default=str(PROJECT_ROOT / "environments/agent/.venv/bin/python"), help="Agent Python interpreter")
    parser.add_argument("--dry-run", action="store_true", help="Print planned queues without executing")
    args = parser.parse_args()
    _sim_p = Path(args.simulation).expanduser()
    if _sim_p.exists():
        args.simulation = str(_sim_p.resolve())
        if not (_sim_p.resolve() / "scene_index.csv").is_file():
            print(f"Error: simulation archive is missing scene_index.csv: {args.simulation}", file=sys.stderr)
            return 2

    pdm_threshold = get_pdm_failure_threshold(args.pdm_threshold)
    tokens = load_source_tokens(args.tokens_file, args.tokens)
    if not tokens:
        print("Error: no source tokens provided via --tokens-file or --tokens", file=sys.stderr)
        return 2

    if args.max_rounds < 1:
        print(f"Error: --max-rounds must be >= 1, got {args.max_rounds}", file=sys.stderr)
        return 2
    exp_dir = PROJECT_ROOT / "outputs" / "experiments" / args.experiment
    if not args.dry_run:
        exp_dir.mkdir(parents=True, exist_ok=True)
    pool_file = Path(args.pool_file).expanduser().resolve() if args.pool_file else (exp_dir / "used_base_scenes.json")
    # Resolve checkpoint & baseline cache strictly from CLI > env > exp_dir (NEVER pool_file.parent)
    policy_ckpt: Path | None = None
    if args.policy_checkpoint:
        policy_ckpt = Path(args.policy_checkpoint).expanduser().resolve()
    elif os.environ.get("WORLDENGINE_POLICY_CHECKPOINT"):
        policy_ckpt = Path(os.environ["WORLDENGINE_POLICY_CHECKPOINT"]).expanduser().resolve()
    elif (exp_dir / "checkpoint.pth").exists():
        policy_ckpt = (exp_dir / "checkpoint.pth").resolve()

    baseline_cache: Path | None = None
    if args.baseline_cache_dir:
        baseline_cache = Path(args.baseline_cache_dir).expanduser().resolve()
    elif os.environ.get("ADAGENT_VAD_BASELINE_CACHE_DIR"):
        baseline_cache = Path(os.environ["ADAGENT_VAD_BASELINE_CACHE_DIR"]).expanduser().resolve()
    elif (exp_dir / "base_sim_cache").is_dir():
        baseline_cache = (exp_dir / "base_sim_cache").resolve()

    state_path = exp_dir / "batch_state.json"
    from agent.config import AgentConfig

    logs_root = AgentConfig.load().logs_root

    gpu_list: list[str | None] = [g.strip() for g in args.gpus.split(",") if g.strip()] if args.gpus else [None]
    if args.api_key_indices:
        key_list: list[int | None] = [int(k.strip()) for k in args.api_key_indices.split(",") if k.strip()]
        if len(key_list) != len(gpu_list):
            print("Error: --api-key-indices count must match --gpus count", file=sys.stderr)
            return 2
    elif args.gpus:
        key_list = list(range(len(gpu_list)))
    else:
        key_list = [None]

    worker_slots = list(zip(gpu_list, key_list))
    parallel_mode = len(worker_slots) > 1
    state_lock = threading.Lock()

    state = _load_and_init_state(
        state_path,
        tokens,
        simulation=args.simulation,
        pdm_threshold=pdm_threshold,
        tool05_timeout_s=args.tool05_timeout,
        pool_file=pool_file,
        policy_checkpoint=policy_ckpt,
        baseline_cache_dir=baseline_cache,
        dry_run=args.dry_run,
    )

    def _execute_round(round_idx: int, work_items: list[tuple[str, str | None]]) -> None:
        if not work_items:
            return
        total = len(work_items)
        if args.dry_run:
            for idx, (tok, pb) in enumerate(work_items, 1):
                suffix = f" (from {pb})" if pb else ""
                print(f"  [DRY-RUN R{round_idx} {idx}/{total}] token={tok}{suffix}")
            return

        rkey = f"round{round_idx}"
        if not parallel_mode:
            gpu_id, key_idx = worker_slots[0]
            for idx, (tok, pb) in enumerate(work_items, 1):
                suffix = f" (from {pb})" if pb else ""
                print(f"[R{round_idx} {idx}/{total}] running {tok}{suffix} ...", flush=True)
                res = _run_single_scene(
                    python_bin=args.python,
                    simulation=args.simulation,
                    token=tok,
                    round_idx=round_idx,
                    prev_bucket=pb,
                    pdm_threshold=pdm_threshold,
                    tool05_timeout_s=args.tool05_timeout,
                    run_timeout_s=args.run_timeout,
                    pool_file=pool_file,
                    logs_root=logs_root,
                    exp_dir=exp_dir,
                    policy_checkpoint=policy_ckpt,
                    baseline_cache_dir=baseline_cache,
                    gpu_id=gpu_id,
                    api_key_index=key_idx,
                )
                _commit_item_result(state_path, state, tok, rkey, res)
                print(
                    f"  -> {res['bucket']} (base={res.get('base_scene_token')}, pdm={res.get('pdm_score')}, "
                    f"{res['reason']}, {res['elapsed_s']}s)",
                    flush=True,
                )
            return

        work_q: queue.Queue[tuple[int, str, str | None]] = queue.Queue()
        for idx, (tok, pb) in enumerate(work_items, 1):
            work_q.put((idx, tok, pb))
        done_counter = [0]

        def _worker(slot_idx: int, gpu_id: str | None, key_idx: int | None) -> None:
            if slot_idx > 0 and args.stagger_s > 0:
                time.sleep(slot_idx * args.stagger_s)
            wlog = exp_dir / "worker_logs" / f"worker_{slot_idx}_gpu{gpu_id}_key{key_idx}.log"
            while True:
                try:
                    item_idx, tok, pb = work_q.get_nowait()
                except queue.Empty:
                    return
                try:
                    suffix = f" (from {pb})" if pb else ""
                    print(f"[W{slot_idx} gpu={gpu_id} key={key_idx}][R{round_idx} {item_idx}/{total}] START {tok}{suffix}", flush=True)
                    res = _run_single_scene(
                        python_bin=args.python,
                        simulation=args.simulation,
                        token=tok,
                        round_idx=round_idx,
                        prev_bucket=pb,
                        pdm_threshold=pdm_threshold,
                        tool05_timeout_s=args.tool05_timeout,
                        run_timeout_s=args.run_timeout,
                        pool_file=pool_file,
                        logs_root=logs_root,
                        exp_dir=exp_dir,
                        policy_checkpoint=policy_ckpt,
                        baseline_cache_dir=baseline_cache,
                        gpu_id=gpu_id,
                        api_key_index=key_idx,
                        worker_log_path=wlog,
                    )
                    with state_lock:
                        cur_sum = _commit_item_result(state_path, state, tok, rkey, res)
                        done_counter[0] += 1
                        cur_done = done_counter[0]
                    print(
                        f"[W{slot_idx} gpu={gpu_id} key={key_idx}][R{round_idx} {cur_done}/{total}] DONE {tok} -> "
                        f"{res['bucket']} (base={res.get('base_scene_token')}, pdm={res.get('pdm_score')}, "
                        f"fvs={res.get('first_violation_step')}, {res['elapsed_s']}s, {res['reason']}) | totals={cur_sum}",
                        flush=True,
                    )
                finally:
                    work_q.task_done()

        with ThreadPoolExecutor(max_workers=len(worker_slots)) as pool:
            futs = [pool.submit(_worker, s, g, k) for s, (g, k) in enumerate(worker_slots)]
            for fut in futs:
                fut.result()

    if args.round in ("1", "all"):
        r1_pending = [(tok, None) for tok in tokens if not state["items"][tok].get("round1")]
        print(f"[Round 1] pending={len(r1_pending)}/{len(tokens)}, workers={worker_slots}, pdm_threshold={pdm_threshold}, tool05_timeout={args.tool05_timeout}s", flush=True)
        _execute_round(1, r1_pending)

    if args.round == "2":
        r2_list = round2_queue(state, tokens)
        n_c2 = sum(1 for _, b in r2_list if b == "class_2_retry_speed")
        n_c3 = sum(1 for _, b in r2_list if b == "class_3_no_result")
        print(f"[Round 2] total={len(r2_list)} (Class 2 first: {n_c2}, then Class 3: {n_c3}), workers={worker_slots}, pdm_threshold={pdm_threshold}", flush=True)
        _execute_round(2, r2_list)
    elif args.round == "all":
        for r_idx in range(2, args.max_rounds + 1):
            r_list = round2_queue(state, tokens) if r_idx == 2 else retry_queue(state, tokens, target_round=r_idx)
            if not r_list:
                cur_totals = summarize_state(state)
                unfinished = cur_totals["class_2_retry_speed"] + cur_totals["class_3_no_result"] + cur_totals["pending"]
                if unfinished == 0:
                    print(f"[Round {r_idx}] 0 unfinished items remaining — all converged!", flush=True)
                    break
                print(f"[Round {r_idx}] already completed for all items ({unfinished} still unfinished); advancing to Round {r_idx + 1}.", flush=True)
                continue
            n_c2 = sum(1 for _, b in r_list if b == "class_2_retry_speed")
            n_c3 = sum(1 for _, b in r_list if b == "class_3_no_result")
            print(f"[Round {r_idx}] total={len(r_list)} (Class 2: {n_c2}, Class 3: {n_c3}), workers={worker_slots}, pdm_threshold={pdm_threshold}", flush=True)
            _execute_round(r_idx, r_list)
    elif args.round == "retry":
        max_existing = max((_latest_attempt(state["items"][t])[0] for t in tokens), default=1)
        next_r = max(2, max_existing + 1)
        r_list = retry_queue(state, tokens, target_round=next_r)
        print(f"[Retry Round {next_r}] total={len(r_list)}, workers={worker_slots}, pdm_threshold={pdm_threshold}", flush=True)
        _execute_round(next_r, r_list)

    print("Summary:", json.dumps(summarize_state(state), ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
