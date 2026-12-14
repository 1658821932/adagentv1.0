"""Audit edited policy rollouts and exclude verified base scenes from batch retrieval."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import socket
from typing import Any
import uuid

EXCLUDE_ENV_VAR = "ADAGENT_EXCLUDE_SCENE_TOKENS_FILE"
PDM_THRESHOLD_ENV_VAR = "ADAGENT_PDM_FAILURE_THRESHOLD"
CLAIM_TTL_ENV_VAR = "ADAGENT_SCENE_CLAIM_TTL_S"
DEFAULT_PDM_FAILURE_THRESHOLD = 0.5
DEFAULT_CLAIM_TTL_S = 3600.0


def get_pdm_failure_threshold(override: float | None = None) -> float:
    """Return configurable PDM failure threshold (default 0.5, overridable via ADAGENT_PDM_FAILURE_THRESHOLD)."""
    if override is not None:
        val = float(override)
        if not (0.0 < val <= 1.0):
            raise ValueError(f"pdm_threshold must be in (0, 1], got {val}")
        return val
    raw = (os.getenv(PDM_THRESHOLD_ENV_VAR) or "").strip()
    if raw:
        try:
            val = float(raw)
            if 0.0 < val <= 1.0:
                return val
        except ValueError:
            pass
    return DEFAULT_PDM_FAILURE_THRESHOLD


def get_claim_ttl_seconds(override: float | None = None) -> float:
    if override is not None:
        val = float(override)
        if val <= 0:
            raise ValueError(f"ttl_s must be > 0, got {val}")
        return val
    raw = (os.getenv(CLAIM_TTL_ENV_VAR) or "").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return DEFAULT_CLAIM_TTL_S


def normalize_scene_token(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text.split("-")[-1]


def _current_host() -> str:
    return socket.gethostname()


def _pid_start_ticks(pid: Any) -> int | None:
    """Read Linux /proc/<pid>/stat starttime (field 22) to detect PID reuse on the same host."""
    if not isinstance(pid, int) or pid <= 0:
        return None
    stat_path = Path(f"/proc/{pid}/stat")
    if not stat_path.is_file():
        return None
    try:
        raw = stat_path.read_text(encoding="utf-8")
        rparen = raw.rfind(")")
        if rparen < 0:
            return None
        fields = raw[rparen + 2 :].split()
        # Field 22 in /proc/pid/stat is index 19 after comm ')' (fields[0] is field 3 'state')
        return int(fields[19]) if len(fields) > 19 else None
    except (OSError, ValueError, IndexError):
        return None


def _pid_alive(pid: Any, expected_start_ticks: int | None = None) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    if expected_start_ticks is not None:
        cur_ticks = _pid_start_ticks(pid)
        if cur_ticks is not None and cur_ticks != expected_start_ticks:
            return False
    return True


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.strip())
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _is_claim_live(info: dict[str, Any], *, now: datetime | None = None, local_host: str | None = None) -> bool:
    if not isinstance(info, dict):
        return False
    now_dt = now or datetime.now(timezone.utc)
    expires_at = _parse_iso_utc(info.get("expires_at"))
    if expires_at is not None and now_dt >= expires_at:
        return False
    claim_host = str(info.get("host") or "").strip()
    cur_host = local_host or _current_host()
    if claim_host and claim_host != cur_host:
        # Foreign host on shared filesystem: NEVER probe foreign PID with local os.kill; rely on expires_at TTL.
        if expires_at is None:
            # Legacy foreign claim without expires_at: bound by claimed_at + default TTL
            claimed_at = _parse_iso_utc(info.get("claimed_at"))
            if claimed_at is not None and (now_dt - claimed_at).total_seconds() >= get_claim_ttl_seconds():
                return False
        return True
    return _pid_alive(info.get("owner_pid"), expected_start_ticks=info.get("pid_start_ticks"))


def _prune_dead_claims(
    claims: dict[str, Any],
    *,
    now: datetime | None = None,
    local_host: str | None = None,
) -> dict[str, dict[str, Any]]:
    live: dict[str, dict[str, Any]] = {}
    if not isinstance(claims, dict):
        return live
    now_dt = now or datetime.now(timezone.utc)
    cur_host = local_host or _current_host()
    for raw_tok, info in claims.items():
        tok = normalize_scene_token(raw_tok)
        if not tok or not isinstance(info, dict):
            continue
        if _is_claim_live(info, now=now_dt, local_host=cur_host):
            live[tok] = dict(info)
    return live


def _same_claim_owner(
    info: dict[str, Any],
    *,
    owner_pid: int | None = None,
    run_id: str | None = None,
    host: str | None = None,
    lease_id: str | None = None,
) -> bool:
    if not isinstance(info, dict):
        return False
    if lease_id and info.get("lease_id"):
        return str(info.get("lease_id")) == str(lease_id)
    req_host = host or _current_host()
    claim_host = str(info.get("host") or "").strip()
    if claim_host and claim_host != req_host:
        return False
    if run_id:
        if str(info.get("run_id") or "") != str(run_id):
            return False
        if owner_pid is not None and info.get("owner_pid") is not None and int(info["owner_pid"]) != int(owner_pid):
            return False
        return True
    if owner_pid is not None:
        if info.get("owner_pid") != int(owner_pid):
            return False
        if info.get("pid_start_ticks") is not None:
            cur_ticks = _pid_start_ticks(int(owner_pid))
            if cur_ticks is not None and cur_ticks != info.get("pid_start_ticks"):
                return False
        return True
    return False


@contextmanager
def _pool_lock(file_path: Path, *, shared: bool = False):
    """Acquire an advisory POSIX flock on the pool lockfile; ALWAYS fail closed on locking errors."""
    import fcntl

    file_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = file_path.with_name(file_path.name + ".lock")
    lock_fd = None
    try:
        lock_fd = open(lock_path, "a+", encoding="utf-8")
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
    except OSError as exc:
        if lock_fd is not None:
            try:
                lock_fd.close()
            except OSError:
                pass
        raise RuntimeError(f"Failed to acquire scene pool lock {lock_path}: {exc}") from exc
    try:
        yield
    finally:
        try:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fd.close()


def _read_pool_state_unlocked(file_path: Path) -> tuple[set[str], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    used: set[str] = set()
    records: list[dict[str, Any]] = []
    claims: dict[str, dict[str, Any]] = {}
    if not file_path.is_file():
        return used, records, claims
    raw = file_path.read_text(encoding="utf-8").strip()
    if not raw:
        return used, records, claims
    is_json_file = file_path.suffix.lower() == ".json" or raw.startswith(("{", "["))
    if is_json_file:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupt scene pool JSON in {file_path}: {exc}") from exc
        if isinstance(parsed, list):
            for item in parsed:
                if (tok := normalize_scene_token(item)):
                    used.add(tok)
        elif isinstance(parsed, dict):
            for key in ("used_scene_tokens", "exclude_scene_tokens", "excluded_scene_tokens", "tokens"):
                val = parsed.get(key)
                if isinstance(val, list):
                    for item in val:
                        if (tok := normalize_scene_token(item)):
                            used.add(tok)
                    break
            if isinstance(parsed.get("records"), list):
                records = list(parsed["records"])
            claims = _prune_dead_claims(parsed.get("active_claims") or {})
        else:
            raise ValueError(f"Unexpected JSON root type in scene pool {file_path}: {type(parsed).__name__}")
        return used, records, claims

    for line in raw.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            if (tok := normalize_scene_token(line)):
                used.add(tok)
    return used, records, claims


def _write_pool_state_unlocked(
    file_path: Path,
    used: set[str],
    records: list[dict[str, Any]],
    claims: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "used_scene_tokens": sorted(used),
        "records": records,
    }
    if claims:
        payload["active_claims"] = claims
    tmp = file_path.with_name(f"{file_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, file_path)
    return payload


def load_excluded_scene_tokens(
    path: str | Path | None,
    *,
    ignore_run_id: str | None = None,
    ignore_owner_pid: int | None = None,
    ignore_host: str | None = None,
) -> list[str]:
    if not path:
        return []
    file_path = Path(path).resolve()
    if not file_path.is_file():
        return []
    with _pool_lock(file_path, shared=True):
        used, _, claims = _read_pool_state_unlocked(file_path)
    excluded = set(used)
    for tok, info in claims.items():
        if (ignore_run_id or ignore_owner_pid is not None) and _same_claim_owner(
            info, owner_pid=ignore_owner_pid, run_id=ignore_run_id, host=ignore_host
        ):
            continue
        excluded.add(tok)
    return sorted(excluded)


def claim_scene_token(
    path: str | Path,
    scene_token: str,
    *,
    owner_pid: int,
    run_id: str,
    host: str | None = None,
    ttl_s: float | None = None,
) -> tuple[bool, str | None]:
    """Atomically claim or renew a base scene token lease for an active worker."""
    token = normalize_scene_token(scene_token)
    if not token:
        raise ValueError("scene_token must be a non-empty string")
    file_path = Path(path).resolve()
    claim_host = host or _current_host()
    eff_ttl = get_claim_ttl_seconds(ttl_s)
    now_dt = datetime.now(timezone.utc)
    expires_dt = now_dt + timedelta(seconds=eff_ttl)
    start_ticks = _pid_start_ticks(int(owner_pid)) if claim_host == _current_host() else None
    with _pool_lock(file_path):
        used, records, claims = _read_pool_state_unlocked(file_path)
        if token in used:
            return False, "already_used"
        existing = claims.get(token)
        lease_id = uuid.uuid4().hex
        if existing is not None:
            if not _same_claim_owner(existing, owner_pid=owner_pid, run_id=run_id, host=claim_host):
                holder_host = existing.get("host") or "unknown"
                holder_run = existing.get("run_id") or f"pid={existing.get('owner_pid')}"
                return False, f"claimed_by:{holder_host}:{holder_run}"
            # Same owner renewing existing lease
            lease_id = str(existing.get("lease_id") or lease_id)
        # Release any prior claim held by this exact same (host, run_id) when switching base scenes.
        for prev_tok in [
            t for t, info in claims.items()
            if t != token and _same_claim_owner(info, owner_pid=owner_pid, run_id=run_id, host=claim_host)
        ]:
            claims.pop(prev_tok, None)
        claims[token] = {
            "host": claim_host,
            "owner_pid": int(owner_pid),
            "pid_start_ticks": start_ticks,
            "run_id": str(run_id),
            "lease_id": lease_id,
            "claimed_at": now_dt.isoformat(),
            "expires_at": expires_dt.isoformat(),
        }
        _write_pool_state_unlocked(file_path, used, records, claims)
        return True, None


def renew_scene_claim(
    path: str | Path,
    scene_token: str,
    *,
    owner_pid: int,
    run_id: str,
    host: str | None = None,
    ttl_s: float | None = None,
) -> tuple[bool, str | None]:
    """Extend an active claim's expires_at TTL if still held by the same owner."""
    return claim_scene_token(path, scene_token, owner_pid=owner_pid, run_id=run_id, host=host, ttl_s=ttl_s)


def release_scene_claims(
    path: str | Path | None,
    *,
    owner_pid: int | None = None,
    run_id: str | None = None,
    host: str | None = None,
    lease_id: str | None = None,
) -> list[str]:
    """Atomically release active base-scene claims owned strictly by this caller (host + run_id / lease_id / pid)."""
    if not path:
        return []
    file_path = Path(path).resolve()
    if not file_path.is_file():
        return []
    if owner_pid is None and not run_id and not lease_id:
        return []
    req_host = host or _current_host()
    with _pool_lock(file_path):
        used, records, claims = _read_pool_state_unlocked(file_path)
        released: list[str] = []
        for tok in list(claims.keys()):
            info = claims[tok]
            if _same_claim_owner(info, owner_pid=owner_pid, run_id=run_id, host=req_host, lease_id=lease_id):
                claims.pop(tok, None)
                released.append(tok)
        _write_pool_state_unlocked(file_path, used, records, claims)
        return sorted(released)


def record_used_scene_token(
    path: str | Path,
    scene_token: str,
    *,
    source_token: str | None = None,
    metadata: dict[str, Any] | None = None,
    owner_pid: int | None = None,
    run_id: str | None = None,
    host: str | None = None,
    expected_lease_id: str | None = None,
    require_claim: bool = False,
    force: bool = False,
) -> list[str]:
    token = normalize_scene_token(scene_token)
    if not token:
        raise ValueError("scene_token must be a non-empty string")
    file_path = Path(path).resolve()
    req_host = host or _current_host()
    eff_run_id = run_id
    if not eff_run_id and isinstance(metadata, dict) and metadata.get("run_dir"):
        eff_run_id = Path(str(metadata["run_dir"])).name
    run_dir_str = str(metadata.get("run_dir")) if (isinstance(metadata, dict) and metadata.get("run_dir")) else None
    with _pool_lock(file_path):
        used, records, claims = _read_pool_state_unlocked(file_path)
        existing_claim = claims.get(token)
        if not force:
            if expected_lease_id is not None:
                if existing_claim is None or str(existing_claim.get("lease_id") or "") != str(expected_lease_id):
                    raise RuntimeError(
                        f"Cannot record scene {token} as used: lease {expected_lease_id!r} expired, missing, or taken over"
                    )
            elif existing_claim is not None:
                same = _same_claim_owner(
                    existing_claim, owner_pid=owner_pid, run_id=eff_run_id, host=req_host
                )
                if not same:
                    holder_host = existing_claim.get("host") or "unknown"
                    holder_run = existing_claim.get("run_id") or f"pid={existing_claim.get('owner_pid')}"
                    raise RuntimeError(
                        f"Cannot record scene {token} as used: actively claimed by another live owner ({holder_host}:{holder_run})"
                    )
            elif require_claim:
                raise RuntimeError(
                    f"Cannot record scene {token} as used: active claim missing or expired"
                )
            # Prevent expired/stale owner from double-committing a scene already committed by another run/source!
            if token in used:
                prior_recs = [r for r in records if normalize_scene_token(r.get("scene_token")) == token]
                same_existing = False
                for pr in prior_recs:
                    pr_run_dir = str(pr.get("run_dir") or "")
                    pr_run_id = str(pr.get("run_id") or "")
                    pr_src = str(pr.get("source_token") or "")
                    if run_dir_str and pr_run_dir:
                        if pr_run_dir == run_dir_str:
                            same_existing = True
                            break
                        continue
                    if eff_run_id and pr_run_id:
                        if pr_run_id == str(eff_run_id):
                            same_existing = True
                            break
                        continue
                    if source_token and pr_src:
                        if pr_src == str(source_token):
                            same_existing = True
                            break
                        continue
                    if not run_dir_str and not eff_run_id and not source_token and not pr_run_dir and not pr_run_id and not pr_src:
                        same_existing = True
                        break
                if prior_recs and not same_existing:
                    holder = (
                        prior_recs[-1].get("run_dir")
                        or prior_recs[-1].get("run_id")
                        or prior_recs[-1].get("source_token")
                        or "another run"
                    )
                    raise RuntimeError(
                        f"Cannot record scene {token} as used: already committed by {holder}"
                    )
        used.add(token)
        claims.pop(token, None)
        entry: dict[str, Any] = {"scene_token": token}
        if source_token:
            entry["source_token"] = str(source_token)
        if eff_run_id:
            entry["run_id"] = str(eff_run_id)
        if host:
            entry["host"] = str(host)
        if metadata:
            entry.update(metadata)
        run_dir = entry.get("run_dir")
        updated = False
        if run_dir:
            for idx, prev in enumerate(records):
                if prev.get("scene_token") == token and prev.get("run_dir") == run_dir:
                    merged = dict(prev)
                    merged.update(entry)
                    records[idx] = merged
                    updated = True
                    break
        if not updated:
            records.append(entry)
        payload = _write_pool_state_unlocked(file_path, used, records, claims)
        return payload["used_scene_tokens"]


def _extract_pdm_metrics(res: dict) -> dict:
    sub = res.get("pdm_subscores") or res.get("metrics") or {}
    if not isinstance(sub, dict):
        return {}
    if isinstance(sub.get("score"), (int, float)):
        return sub
    avg = sub.get("overall_average")
    if isinstance(avg, dict) and isinstance(avg.get("score"), (int, float)):
        return avg
    scenes = sub.get("scenes")
    if isinstance(scenes, dict):
        for v in scenes.values():
            if isinstance(v, dict) and isinstance(v.get("score"), (int, float)):
                return v
    return sub



def _read_source_failure_info(outputs: list[Path], *, before: Path) -> tuple[str, float | None]:
    """Read the latest successful source analysis preceding this evaluation."""
    for path in outputs:
        if _step_number(path.parent) >= _step_number(before):
            continue
        envelope = _read_step_object(path)
        if envelope.get("status") != "success":
            continue
        result = envelope["result"]
        failure = result.get("failure") or {}
        outcome = str(failure.get("outcome") or failure.get("violation_type") or "").strip().lower()
        v0 = ((result.get("kinematics") or {}).get("ego") or {}).get("speed_start_mps")
        return outcome, float(v0) if _finite_number(v0) else None
    return "", None


def _read_sim_ego_v0(res: dict) -> float | None:
    """Compute simulated ego t=0 speed (m/s) from ego_sim_frames_path if available."""
    sim_p = res.get("ego_sim_frames_path")
    if not sim_p:
        return None
    p = Path(str(sim_p))
    if not p.is_file():
        return None
    try:
        frs = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(frs, list) and len(frs) >= 2:
            m0, m1 = frs[0].get("ego2global"), frs[1].get("ego2global")
            t0, t1 = frs[0].get("timestamp"), frs[1].get("timestamp")
            if m0 and m1 and t0 is not None and t1 is not None:
                dt = (float(t1) - float(t0)) / 1e6
                if dt > 0:
                    return round(math.hypot(float(m1[0][3]) - float(m0[0][3]), float(m1[1][3]) - float(m0[1][3])) / dt, 2)
    except Exception:
        return None
    return None


def _finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def evaluate_violation_gate(
    res_or_metrics: dict[str, Any] | None = None,
    *,
    score: Any = None,
    nc: Any = None,
    dac: Any = None,
    fvs: Any = None,
    target_failure_mode: str | None = None,
    threshold: float | None = None,
    min_violation_step: int = 6,
) -> dict[str, Any]:
    """Single canonical safety-violation gate shared identically by Tool 05 and Tool 06."""
    eff_threshold = get_pdm_failure_threshold(threshold)
    sub = _extract_pdm_metrics(res_or_metrics) if isinstance(res_or_metrics, dict) else {}
    if score is None:
        score = sub.get("score")
    if nc is None:
        nc = sub.get("no_at_fault_collisions")
    if dac is None:
        dac = sub.get("drivable_area_compliance")
    if fvs is None:
        fvs = sub.get("first_violation_step")

    failures: list[str] = []
    if not _finite_number(score) or not 0.0 <= float(score) <= 1.0:
        failures.append("PDM score must be a finite number between 0 and 1")
    elif float(score) >= eff_threshold:
        failures.append(f"PDM score {float(score):.4f} >= threshold {eff_threshold}")

    if nc is not None and (not _finite_number(nc) or not 0.0 <= float(nc) <= 1.0):
        failures.append(f"no_at_fault_collisions must be a finite number between 0 and 1 (got {nc!r})")
    if dac is not None and (not _finite_number(dac) or not 0.0 <= float(dac) <= 1.0):
        failures.append(f"drivable_area_compliance must be a finite number between 0 and 1 (got {dac!r})")

    fvs_is_int = bool(_finite_number(fvs) and float(fvs).is_integer())
    early_violation = bool(fvs_is_int and float(fvs) < float(min_violation_step))
    if not fvs_is_int:
        failures.append(f"first_violation_step must be a finite integer (no real safety violation; NC={nc}, DAC={dac})")
    elif float(fvs) < float(min_violation_step):
        failures.append(f"early violation at step {float(fvs):.1f} < {min_violation_step} (must be >= {min_violation_step})")

    mode = str(target_failure_mode or "").strip().lower()
    if "collision" in mode:
        mode_match = bool(_finite_number(nc) and 0.0 <= float(nc) < 1.0)
        if not mode_match:
            failures.append(
                f"failure-mode mismatch: source is collision (requires NC < 1.0), but rollout has NC={nc}, DAC={dac}"
            )
    elif any(w in mode for w in ("road_departure", "offroad", "drivable", "departure")):
        mode_match = bool(_finite_number(dac) and 0.0 <= float(dac) < 1.0)
        if not mode_match:
            failures.append(
                f"failure-mode mismatch: source is road_departure (requires DAC < 1.0), but rollout has NC={nc}, DAC={dac}"
            )
    else:
        mode_match = False
        failures.append(f"missing or unsupported source failure type: {mode!r}")

    metrics_valid = bool(
        _finite_number(score) and 0.0 <= float(score) <= 1.0
        and _finite_number(nc) and 0.0 <= float(nc) <= 1.0
        and _finite_number(dac) and 0.0 <= float(dac) <= 1.0
    )
    return {
        "pdm_score": score,
        "no_at_fault_collisions": nc,
        "drivable_area_compliance": dac,
        "ego_progress": sub.get("ego_progress"),
        "time_to_collision_within_bound": sub.get("time_to_collision_within_bound"),
        "first_violation_step": fvs,
        "pdm_threshold": eff_threshold,
        "target_failure_mode": mode or None,
        "metrics_valid": metrics_valid,
        "early_violation": early_violation,
        "mode_match": mode_match,
        "triggered_failure": bool(metrics_valid and len(failures) == 0),
        "reasons": failures,
    }


def audit_tool06_result(
    res: dict,
    *,
    src_outcome: str,
    src_v0: float | None,
    threshold: float,
    min_violation_step: int = 6,
) -> tuple[bool, list[str], dict]:
    """Strict hard-gate audit for a single Tool 06 policy_runner result (extends evaluate_violation_gate)."""
    sub = _extract_pdm_metrics(res)
    gate = evaluate_violation_gate(
        res,
        target_failure_mode=src_outcome,
        threshold=threshold,
        min_violation_step=min_violation_step,
    )
    score = gate["pdm_score"]
    nc = gate["no_at_fault_collisions"]
    dac = gate["drivable_area_compliance"]
    fvs = gate["first_violation_step"]
    rep = res.get("rlft_data_report") or {}
    sim_v0 = _read_sim_ego_v0(res)

    failures: list[str] = list(gate["reasons"])

    eligible = rep.get("eligible_scene_count") if isinstance(rep, dict) else None
    if not isinstance(rep, dict) or rep.get("status") != "ready" or type(eligible) is not int or eligible < 1:
        failures.append("RLFT data report must be ready with at least one eligible scene")

    if src_v0 is not None and src_v0 >= 3.0:
        if not _finite_number(sim_v0):
            failures.append("missing valid simulated ego speed for source speed comparison")
        elif sim_v0 < 0.4 * src_v0 or sim_v0 > 2.2 * src_v0:
            failures.append(
                f"speed distortion too large: source ego v0={src_v0:.2f} m/s vs rollout sim_v0={sim_v0:.2f} m/s (keep within 0.4x..2.2x)"
            )

    info = {
        "pdm_score": float(score) if _finite_number(score) else None,
        "nc": nc,
        "dac": dac,
        "first_violation_step": float(fvs) if _finite_number(fvs) else None,
        "src_outcome": src_outcome,
        "src_v0": src_v0,
        "sim_v0": sim_v0,
        "rlft_status": rep.get("status") if isinstance(rep, dict) else None,
    }
    return (len(failures) == 0), failures, info


def _read_step_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _completed_edit_token(result: dict) -> str | None:
    if result.get("status") != "completed":
        return None
    return normalize_scene_token(result.get("scene_token"))


def _evaluated_edit(
    edit_outputs: list[Path], inputs: dict, *, before: Path
) -> tuple[str | None, Path | None]:
    if inputs.get("batch_scenario_pkls"):
        return None, None

    ref = inputs.get("attack_result")
    direct_ref = None
    edit = None
    if isinstance(ref, str):
        from common.artifacts import load_tool_result

        edit = load_tool_result(ref, "attack_vehicle_editor")
        direct_ref = Path(ref).expanduser().resolve()
    elif isinstance(ref, dict) and "result" in ref:
        if ref.get("tool") != "attack_vehicle_editor" or ref.get("status") != "success":
            raise ValueError("Expected a successful Tool 05 result envelope")
        edit = ref["result"]
    elif ref is not None:
        edit = ref

    if ref is not None:
        if not isinstance(edit, dict):
            raise ValueError("Expected a Tool 05 result object")
        simulation = edit.get("simulation_input") or {}
        for field in ("scenario_data_folder_path", "scenario_pkl_file_name"):
            if inputs.get(field) and inputs[field] != simulation.get(field):
                return None, None
        if direct_ref is not None:
            return _completed_edit_token(edit), direct_ref
        folder, name = (simulation.get(k) for k in ("scenario_data_folder_path", "scenario_pkl_file_name"))
    else:
        folder, name = (inputs.get(k) for k in ("scenario_data_folder_path", "scenario_pkl_file_name"))
    if not folder or not name:
        return _completed_edit_token(edit) if edit is not None else None, None

    scenario = (Path(folder) / name).resolve()
    matches = []
    for output in edit_outputs:
        if _step_number(output.parent) >= _step_number(before):
            continue
        envelope = _read_step_object(output)
        result = envelope.get("result")
        if envelope.get("status") != "success" or not isinstance(result, dict):
            continue
        simulation = result.get("simulation_input") or {}
        edit_folder = simulation.get("scenario_data_folder_path")
        edit_name = simulation.get("scenario_pkl_file_name")
        if edit_folder and edit_name and (Path(edit_folder) / edit_name).resolve() == scenario:
            token = _completed_edit_token(result)
            if token and (edit is None or result == edit):
                matches.append((token, output))
    tokens = {token for token, _ in matches}
    token = next(iter(tokens)) if len(tokens) == 1 else None
    if edit is not None:
        token = _completed_edit_token(edit)
    return token, matches[0][1] if len(matches) == 1 else None


def _step_number(path: Path) -> int:
    return int(path.name.split("_", 2)[1])


def _tool_outputs(run_dir: Path, tool: str, inherited: list[dict]) -> list[Path]:
    outputs = set((run_dir / "tools").glob(f"step_*_{tool}/output.json"))
    outputs.update(Path(entry["result_ref"]) for entry in inherited
                   if entry.get("tool") == tool and entry.get("result_ref"))
    return sorted(outputs, key=lambda path: _step_number(path.parent), reverse=True)


def audit_run_for_finish(
    run_dir: str | Path,
    *,
    pdm_threshold: float | None = None,
    min_violation_step: int = 6,
    policy_result_ref: str | Path | None = None,
) -> dict[str, Any]:
    """Audit the specified rollout, or find a passing edited rollout in the run."""
    threshold = get_pdm_failure_threshold(pdm_threshold)
    run_dir = Path(run_dir)
    initial = run_dir / "initial_state.json"
    inherited = _read_step_object(initial).get("history", []) if initial.is_file() else []
    source_outputs = _tool_outputs(run_dir, "failure_analyzer", inherited)
    edit_outputs = _tool_outputs(run_dir, "attack_vehicle_editor", inherited)
    outputs = ([Path(policy_result_ref)] if policy_result_ref is not None else
               _tool_outputs(run_dir, "policy_runner", inherited))
    latest_reasons: list[str] = []
    latest_info: dict = {}
    for output in outputs:
        envelope = _read_step_object(output)
        if envelope.get("status") != "success":
            continue
        inputs = _read_step_object(output.with_name("input.json"))
        if inputs.get("base_scene_ref") and not (inputs.get("attack_result") or inputs.get("scenario_data_folder_path")):
            continue
        res = envelope.get("result")
        if not isinstance(res, dict):
            raise ValueError(f"Expected Tool 06 result object: {output}")
        src_outcome, src_v0 = _read_source_failure_info(source_outputs, before=output.parent)
        ok, reasons, info = audit_tool06_result(
            res, src_outcome=src_outcome, src_v0=src_v0,
            threshold=threshold, min_violation_step=min_violation_step,
        )
        info["policy_result_ref"] = str(output)
        base_token, edit_ref = _evaluated_edit(edit_outputs, inputs, before=output.parent)
        if base_token:
            info["base_token"] = base_token
        if edit_ref is not None:
            info["edit_result_ref"] = str(edit_ref)
        if ok:
            if base_token:
                return {"passed": True, "reasons": [], "info": info}
            reasons = ["Tool 06 result cannot be linked to the evaluated Tool 05 scene"]
        if not latest_reasons:
            latest_reasons, latest_info = reasons, info
    return {
        "passed": False,
        "reasons": latest_reasons or ["no successful edited policy_runner rollout"],
        "info": latest_info,
    }


def extract_succeeded_base_scene_token(
    run_dir: str | Path, *, max_pdm_score: float | None = None, min_violation_step: int = 6
) -> str | None:
    """Return the base scene identified by a passing Tool 06 rollout."""
    audit = audit_run_for_finish(run_dir, pdm_threshold=max_pdm_score, min_violation_step=min_violation_step)
    return audit["info"]["base_token"] if audit["passed"] else None


def record_run_if_configured(run_dir: str | Path, *, run_id: str | None = None) -> str | None:
    """If ADAGENT_EXCLUDE_SCENE_TOKENS_FILE is set and run produced a verified failure scene, record its base token."""
    pool_path = (os.getenv(EXCLUDE_ENV_VAR) or "").strip()
    if not pool_path:
        return None
    base_token = extract_succeeded_base_scene_token(run_dir)
    if not base_token:
        return None
    meta = {"run_dir": str(Path(run_dir).resolve())}
    if run_id:
        meta["run_id"] = str(run_id)
    record_used_scene_token(pool_path, base_token, metadata=meta)
    return base_token


def classify_run_result(
    run_dir: str | Path,
    *,
    pdm_threshold: float | None = None,
    min_violation_step: int = 6,
) -> dict[str, Any]:
    """Classify a completed/terminated agent run into the 3-bucket batch strategy.

    - class_1_success: Tool 06 produced PDM < pdm_threshold AND first_violation_step >= min_violation_step.
    - class_2_retry_speed: Tool 06 produced a valid numeric PDM score, but PDM >= pdm_threshold (or violated too early < min_violation_step).
    - class_3_no_result: No valid Tool 06 score (e.g. Tool 05 timed out >15m, unable_to_complete, or upstream error).
    """
    threshold = get_pdm_failure_threshold(pdm_threshold)
    rdir = Path(run_dir)
    tools_dir = rdir / "tools"
    if not tools_dir.is_dir():
        return {
            "bucket": "class_3_no_result",
            "pdm_score": None,
            "first_violation_step": None,
            "base_scene_token": None,
            "tool05_status": None,
            "threshold": threshold,
            "reason": "no_tools_output",
        }

    # Inspect latest Tool 05 status and base scene token
    tool05_status = None
    last_base_token = None
    for step_dir in reversed(sorted(tools_dir.glob("step_*_attack_vehicle_editor"))):
        out_p = step_dir / "output.json"
        if out_p.is_file():
            try:
                out = json.loads(out_p.read_text(encoding="utf-8"))
                if out.get("status") == "success":
                    tool05_status = str((out.get("result") or {}).get("status") or "unknown")
                else:
                    err = out.get("error") or {}
                    err_msg = str(err.get("message") or err.get("type") or out.get("status") or "error")
                    tool05_status = "timeout" if "timeout" in err_msg.lower() else "error"
            except (OSError, json.JSONDecodeError):
                tool05_status = "error"
        in_p = step_dir / "input.json"
        if in_p.is_file():
            try:
                inp = json.loads(in_p.read_text(encoding="utf-8"))
                ref = inp.get("scene_ref")
                if isinstance(ref, dict):
                    last_base_token = normalize_scene_token(ref.get("scene_token") or ref.get("scene_id"))
            except (OSError, json.JSONDecodeError):
                pass
        break

    audit = audit_run_for_finish(rdir, pdm_threshold=threshold, min_violation_step=min_violation_step)
    info = audit["info"]
    score = info.get("pdm_score")
    if audit["passed"]:
        return {
            "bucket": "class_1_success",
            "pdm_score": score,
            "first_violation_step": info["first_violation_step"],
            "base_scene_token": info["base_token"],
            "tool05_status": "completed",
            "threshold": threshold,
            "reason": f"pdm={score:.4f} < {threshold} (mode={info['src_outcome']}, RL-ready)",
        }
    if score is not None:
        return {
            "bucket": "class_2_retry_speed",
            "pdm_score": score,
            "first_violation_step": info["first_violation_step"],
            "base_scene_token": None,
            "tool05_status": tool05_status,
            "threshold": threshold,
            "reason": "; ".join(audit["reasons"]),
        }

    return {
        "bucket": "class_3_no_result",
        "pdm_score": None,
        "first_violation_step": None,
        "base_scene_token": last_base_token,
        "tool05_status": tool05_status,
        "threshold": threshold,
        "reason": f"no_tool06_score (tool05_status={tool05_status})",
    }
