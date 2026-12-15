"""Batch-scoped base-scene exclusion pool for Tool 03 (video_retriever).

Only base scenes that produced a verified successful edit (Tool 05 completed) are
recorded into a batch exclusion file; Tool 04 unsuitable verdicts or Tool 05 failures
remain scoped to the single run via adapter/client.py.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

EXCLUDE_ENV_VAR = "ADAGENT_EXCLUDE_SCENE_TOKENS_FILE"
DEDUP_SCOPE_ENV_VAR = "ADAGENT_DEDUP_SCOPE"
MAX_USES_PER_BASE_ENV_VAR = "ADAGENT_MAX_USES_PER_BASE_SCENE"
PDM_THRESHOLD_ENV_VAR = "ADAGENT_PDM_FAILURE_THRESHOLD"
DEFAULT_PDM_FAILURE_THRESHOLD = 0.5


def resolve_dedup_scope(override: str | None = None) -> str:
    raw = (override if override is not None else (os.getenv(DEDUP_SCOPE_ENV_VAR) or "global")).strip().lower()
    return raw if raw in ("global", "pair", "none") else "global"


def resolve_max_uses_per_base_scene(override: int | None = None) -> int:
    if override is not None:
        return max(0, int(override))
    raw = (os.getenv(MAX_USES_PER_BASE_ENV_VAR) or "").strip()
    if not raw:
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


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


def normalize_scene_token(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    return text.split("-")[-1]


def load_excluded_scene_tokens(
    path: str | Path | None,
    *,
    source_token: str | None = None,
    dedup_scope: str | None = None,
    max_uses_per_base_scene: int | None = None,
) -> list[str]:
    if not path:
        return []
    scope = resolve_dedup_scope(dedup_scope)
    if scope == "none":
        return []
    file_path = Path(path)
    if not file_path.is_file():
        return []
    raw = file_path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    max_uses = resolve_max_uses_per_base_scene(max_uses_per_base_scene)
    src_norm = normalize_scene_token(source_token) if source_token else None
    tokens: list[Any] = []
    parsed: Any = None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            tokens = parsed
        elif isinstance(parsed, dict):
            for key in ("used_scene_tokens", "exclude_scene_tokens", "excluded_scene_tokens", "tokens"):
                val = parsed.get(key)
                if isinstance(val, list):
                    tokens = val
                    break
    except json.JSONDecodeError:
        tokens = [line.strip() for line in raw.splitlines() if line.strip() and not line.strip().startswith("#")]

    if scope == "pair" and src_norm is not None and isinstance(parsed, dict) and isinstance(parsed.get("records"), list):
        excluded: set[str] = set()
        use_counts: dict[str, int] = {}
        seen_pairs: set[tuple[str, str]] = set()
        for rec in parsed["records"]:
            if not isinstance(rec, dict):
                continue
            bt = normalize_scene_token(rec.get("scene_token") or rec.get("base_scene_token") or rec.get("token"))
            if not bt:
                continue
            st = normalize_scene_token(rec.get("source_token")) or ""
            pair = (st, bt)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                use_counts[bt] = use_counts.get(bt, 0) + 1
            if st == src_norm:
                excluded.add(bt)
        if max_uses > 0:
            for bt, cnt in use_counts.items():
                if cnt >= max_uses:
                    excluded.add(bt)
            if max_uses == 1:
                for item in tokens:
                    if (tok := normalize_scene_token(item)) and tok not in use_counts:
                        excluded.add(tok)
        return sorted(excluded)

    normalized = {tok for item in tokens if (tok := normalize_scene_token(item))}
    return sorted(normalized)


def record_used_scene_token(
    path: str | Path,
    scene_token: str,
    *,
    source_token: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> list[str]:
    """Atomically record a successfully used base scene token into the batch exclusion file."""
    token = normalize_scene_token(scene_token)
    if not token:
        raise ValueError("scene_token must be a non-empty string")
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    lock_path = file_path.with_name(file_path.name + ".lock")
    lock_fd = None
    try:
        try:
            import fcntl
            lock_fd = open(lock_path, "a+", encoding="utf-8")
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
        except OSError:
            lock_fd = None

        existing_tokens = set(load_excluded_scene_tokens(file_path))
        records: list[dict[str, Any]] = []
        if file_path.is_file():
            try:
                parsed = json.loads(file_path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict) and isinstance(parsed.get("records"), list):
                    records = list(parsed["records"])
            except json.JSONDecodeError:
                pass

        existing_tokens.add(token)
        entry: dict[str, Any] = {"scene_token": token}
        if source_token:
            entry["source_token"] = str(source_token)
        if metadata:
            entry.update(metadata)
        records.append(entry)

        payload = {
            "used_scene_tokens": sorted(existing_tokens),
            "records": records,
        }
        tmp = file_path.with_name(f"{file_path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, file_path)
        return payload["used_scene_tokens"]
    finally:
        if lock_fd is not None:
            try:
                import fcntl
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            lock_fd.close()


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


def _extract_tool05_tokens(step_dir: Path) -> list[str]:
    out_path = step_dir / "output.json"
    if not out_path.is_file():
        return []
    try:
        output = json.loads(out_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if output.get("status") != "success":
        return []
    result = output.get("result") or {}
    tokens: list[str] = []
    batch_rows = result.get("batch_results")
    if isinstance(batch_rows, list) and batch_rows:
        for item in batch_rows:
            if not isinstance(item, dict) or item.get("status") != "completed":
                continue
            tok = normalize_scene_token(item.get("scene_token") or item.get("scene_id"))
            if tok and tok not in tokens:
                tokens.append(tok)
    if result.get("status") == "completed":
        in_path = step_dir / "input.json"
        single_tok = None
        if in_path.is_file():
            try:
                inp = json.loads(in_path.read_text(encoding="utf-8"))
                ref = inp.get("scene_ref")
                if isinstance(ref, dict):
                    single_tok = normalize_scene_token(ref.get("scene_token") or ref.get("scene_id"))
            except (OSError, json.JSONDecodeError):
                pass
        if not single_tok:
            single_tok = normalize_scene_token(result.get("scene_token") or result.get("scene_id"))
        if single_tok and single_tok not in tokens:
            tokens.append(single_tok)
    return tokens


def _passing_tool06_rows(
    res: dict[str, Any],
    *,
    threshold: float,
    min_violation_step: int,
) -> tuple[list[tuple[str | None, float, float | None]], dict[str, Any] | None]:
    """Return (passing [(token, score, fvs)], first_numeric_candidate_if_any) from a Tool 06 result."""
    passing: list[tuple[str | None, float, float | None]] = []
    best_fail: dict[str, Any] | None = None

    batch_rows = res.get("batch_results")
    scenes_map = (res.get("pdm_subscores") or {}).get("scenes") if isinstance(res.get("pdm_subscores"), dict) else None
    row_items: list[tuple[str | None, dict[str, Any]]] = []
    if isinstance(batch_rows, dict) and batch_rows:
        for k, row in batch_rows.items():
            if isinstance(row, dict):
                tok = normalize_scene_token(row.get("token") or row.get("scene_token") or row.get("scene_id") or k)
                row_items.append((tok, row))
    elif isinstance(scenes_map, dict) and len(scenes_map) > 1:
        for k, row in scenes_map.items():
            if isinstance(row, dict):
                tok = normalize_scene_token(row.get("token") or row.get("scene_token") or row.get("scene_id") or k)
                row_items.append((tok, row))

    if row_items:
        for tok, row in row_items:
            score = row.get("score")
            if not isinstance(score, (int, float)):
                continue
            fvs = row.get("first_violation_step")
            step_ok = (fvs is None) or (isinstance(fvs, (int, float)) and float(fvs) >= min_violation_step)
            if float(score) < threshold and step_ok:
                passing.append((tok, float(score), float(fvs) if isinstance(fvs, (int, float)) else None))
            elif best_fail is None:
                best_fail = {
                    "score": float(score),
                    "first_violation_step": float(fvs) if isinstance(fvs, (int, float)) else None,
                }
        return passing, best_fail

    sub = _extract_pdm_metrics(res)
    score = sub.get("score")
    if isinstance(score, (int, float)):
        fvs = sub.get("first_violation_step")
        step_ok = (fvs is None) or (isinstance(fvs, (int, float)) and float(fvs) >= min_violation_step)
        tok = normalize_scene_token(res.get("scene_token") or res.get("scene_id"))
        if float(score) < threshold and step_ok:
            passing.append((tok, float(score), float(fvs) if isinstance(fvs, (int, float)) else None))
        else:
            best_fail = {
                "score": float(score),
                "first_violation_step": float(fvs) if isinstance(fvs, (int, float)) else None,
            }
    return passing, best_fail


def extract_succeeded_base_scene_tokens(
    run_dir: str | Path,
    *,
    max_pdm_score: float | None = None,
    min_violation_step: int = 6,
) -> list[str]:
    """Return all base scene tokens with completed Tool 05 AND (if Tool 06 ran) PDM < max_pdm_score and fvs >= min_violation_step."""
    threshold = get_pdm_failure_threshold(max_pdm_score)
    tools_dir = Path(run_dir) / "tools"
    if not tools_dir.is_dir():
        return []

    t05_dirs = sorted(tools_dir.glob("step_*_attack_vehicle_editor"))
    t06_dirs = sorted(tools_dir.glob("step_*_policy_runner"))
    if t06_dirs:
        tokens: list[str] = []
        for t06_dir in reversed(t06_dirs):
            out_p = t06_dir / "output.json"
            if not out_p.is_file():
                continue
            try:
                out = json.loads(out_p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if out.get("status") != "success":
                continue
            res = out.get("result") or {}
            passing, _ = _passing_tool06_rows(res, threshold=threshold, min_violation_step=min_violation_step)
            if not passing:
                continue
            for row_tok, _, _ in passing:
                if row_tok and row_tok not in tokens:
                    tokens.append(row_tok)
            if any(row_tok is None for row_tok, _, _ in passing):
                # Fallback for single-scene Tool 06 outputs that omit scene_token
                prior_t05 = [d for d in t05_dirs if d.name <= t06_dir.name] or t05_dirs
                for step_dir in reversed(prior_t05):
                    t5_toks = _extract_tool05_tokens(step_dir)
                    if t5_toks:
                        for tok in t5_toks:
                            if tok not in tokens:
                                tokens.append(tok)
                        break
        return tokens

    for step_dir in reversed(t05_dirs):
        t5_toks = _extract_tool05_tokens(step_dir)
        if t5_toks:
            return t5_toks
    return []


def extract_succeeded_base_scene_token(run_dir: str | Path, *, max_pdm_score: float | None = None, min_violation_step: int = 6) -> str | None:
    """Return the first base scene_token ONLY if Tool 05 succeeded AND (if Tool 06 ran) closed-loop PDM < max_pdm_score."""
    tokens = extract_succeeded_base_scene_tokens(
        run_dir,
        max_pdm_score=max_pdm_score,
        min_violation_step=min_violation_step,
    )
    return tokens[0] if tokens else None


def record_run_if_configured(run_dir: str | Path, *, run_id: str | None = None) -> str | None:
    """If ADAGENT_EXCLUDE_SCENE_TOKENS_FILE is set and run produced verified failure scene(s), record all base tokens."""
    pool_path = (os.getenv(EXCLUDE_ENV_VAR) or "").strip()
    if not pool_path:
        return None
    tokens = extract_succeeded_base_scene_tokens(run_dir)
    if not tokens:
        return None
    meta = {"run_dir": str(Path(run_dir).resolve())}
    if run_id:
        meta["run_id"] = str(run_id)
    for tok in tokens:
        record_used_scene_token(pool_path, tok, metadata=meta)
    return tokens[0] if len(tokens) == 1 else ",".join(tokens)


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

    # Inspect Tool 06 runs (prefer any passing class_1 run; else latest numeric score -> class_2)
    best_class2 = None
    for t06_dir in reversed(sorted(tools_dir.glob("step_*_policy_runner"))):
        out_p = t06_dir / "output.json"
        if not out_p.is_file():
            continue
        try:
            out = json.loads(out_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if out.get("status") != "success":
            continue
        res = out.get("result") or {}
        passing, best_fail = _passing_tool06_rows(res, threshold=threshold, min_violation_step=min_violation_step)
        if passing:
            best_tok, best_score, best_fvs = min(passing, key=lambda item: item[1])
            return {
                "bucket": "class_1_success",
                "pdm_score": best_score,
                "first_violation_step": best_fvs,
                "base_scene_token": best_tok or extract_succeeded_base_scene_token(rdir, max_pdm_score=threshold, min_violation_step=min_violation_step) or last_base_token,
                "tool05_status": tool05_status,
                "threshold": threshold,
                "reason": f"pdm={best_score:.4f} < {threshold}",
            }
        if best_class2 is None and best_fail is not None:
            score = best_fail["score"]
            fvs = best_fail["first_violation_step"]
            reason = (
                f"pdm={score:.4f} >= {threshold}"
                if score >= threshold
                else f"pdm={score:.4f} < {threshold} but first_violation_step={fvs} < {min_violation_step}"
            )
            best_class2 = {
                "bucket": "class_2_retry_speed",
                "pdm_score": score,
                "first_violation_step": fvs,
                "base_scene_token": last_base_token,
                "tool05_status": tool05_status,
                "threshold": threshold,
                "reason": reason,
            }

    if best_class2 is not None:
        return best_class2

    return {
        "bucket": "class_3_no_result",
        "pdm_score": None,
        "first_violation_step": None,
        "base_scene_token": last_base_token,
        "tool05_status": tool05_status,
        "threshold": threshold,
        "reason": f"no_tool06_score (tool05_status={tool05_status})",
    }
