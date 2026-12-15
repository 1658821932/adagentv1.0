"""Cross-run positive/negative scene experience tags and case-based memory.

Supports multi-tag per scene (一景多标): one base scene can accumulate multiple
verified_success pattern tags and distinct structural verified_failures tags.
"""
from __future__ import annotations

import fcntl
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common.scene_catalog import derive_query_profile, find_sibling_scenes
from common.scene_pool import get_pdm_failure_threshold, normalize_scene_token

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIENCE_ENV_VAR = "ADAGENT_SCENE_EXPERIENCE_FILE"
DEFAULT_EXPERIENCE_PATH = PROJECT_ROOT / "outputs" / "retrieval_index" / "scene_experience.json"
DEFAULT_EXPERIENCE_POLICY_VERSION = "v2.24f"
MAX_FAILURE_KEYS_PER_SCENE = 12
MAX_SUCCESS_KEYS_PER_SCENE = 12
MAX_RECOMMENDED_KEYS_PER_SCENE = 8


def _prune_by_last_updated(
    bucket: dict[str, Any],
    limit: int,
    *,
    preserve_key: str | None = None,
    keep_structural: bool = False,
) -> None:
    """Keep per-scene tag maps bounded over multi-hour runs by evicting oldest entries first."""
    if not isinstance(bucket, dict) or len(bucket) <= limit:
        return
    def _rank(item: tuple[str, Any]) -> tuple[int, int, str]:
        k, v = item
        is_keep = 1 if (preserve_key and k == preserve_key) else 0
        is_struct = 1 if (keep_structural and isinstance(v, dict) and v.get("structural_reject")) else 0
        ts = str(v.get("last_updated") or "") if isinstance(v, dict) else ""
        return (is_keep, is_struct, ts)
    ordered = sorted(bucket.items(), key=_rank, reverse=True)[:limit]
    bucket.clear()
    bucket.update(ordered)


def current_policy_version() -> str:
    raw = (os.getenv("ADAGENT_EXPERIENCE_POLICY_VERSION") or DEFAULT_EXPERIENCE_POLICY_VERSION).strip()
    return raw or DEFAULT_EXPERIENCE_POLICY_VERSION


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def _env_float(name: str, default: float, *, minimum: float = 0.0, maximum: float = 1.0) -> float:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return max(minimum, min(maximum, float(raw)))
    except ValueError:
        return default


def experience_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path).expanduser()
    env_path = (os.getenv(EXPERIENCE_ENV_VAR) or "").strip()
    if env_path:
        return Path(env_path).expanduser()
    return DEFAULT_EXPERIENCE_PATH


def pattern_key(query_profile: dict[str, Any] | None) -> str:
    qp = query_profile or {}
    mc = str(qp.get("map_context") or "any")
    role = str(qp.get("conflict_role") or qp.get("failure_driver") or "any")
    man = str(qp.get("ego_maneuver") or "any")
    return f"{mc}:{role}:{man}"


def _role_key(query_profile: dict[str, Any] | None) -> str:
    qp = query_profile or {}
    role = qp.get("conflict_role")
    if role:
        return f"role:{role}"
    return f"driver:{qp.get('failure_driver') or 'any'}"


def _empty_store() -> dict[str, Any]:
    return {"version": 1, "scenes": {}, "cases": []}


def load_experience(path: str | Path | None = None) -> dict[str, Any]:
    target = experience_path(path)
    if not target.is_file():
        return _empty_store()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return _empty_store()
    if not isinstance(data, dict):
        return _empty_store()
    scenes = data.get("scenes") if isinstance(data.get("scenes"), dict) else {}
    cases = data.get("cases") if isinstance(data.get("cases"), list) else []
    return {"version": int(data.get("version") or 1), "scenes": scenes, "cases": cases}


def _mutate_experience(mutator, *, path: str | Path | None = None) -> dict[str, Any]:
    target = experience_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_name(target.name + ".lock")
    lock_fd = None
    try:
        try:
            lock_fd = open(lock_path, "a+", encoding="utf-8")
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
        except OSError:
            lock_fd = None

        store = load_experience(target)
        mutator(store)
        tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(store, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, target)
        return store
    finally:
        if lock_fd is not None:
            try:
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
                lock_fd.close()
            except OSError:
                pass


def record_unsuitable(
    scene_token: str,
    query_profile: dict[str, Any] | None,
    *,
    checks: dict[str, Any] | None = None,
    reasons: list[str] | None = None,
    fast_precheck: bool = False,
    path: str | Path | None = None,
) -> bool:
    """Record a Tool 04 unsuitable verdict. Marks structural_reject=True on road/lanes failures."""
    tok = normalize_scene_token(scene_token)
    if not tok:
        return False
    checks_dict = checks if isinstance(checks, dict) else {}
    qp = query_profile or {}
    op = str(qp.get("operation") or "add_vehicle")
    edit_existing_no_veh = (
        op == "edit_existing"
        and checks_dict.get("space") == "fail"
        and checks_dict.get("road") != "fail"
        and checks_dict.get("lanes") != "fail"
    )
    structural = (not edit_existing_no_veh) and bool(
        fast_precheck
        or checks_dict.get("road") == "fail"
        or checks_dict.get("lanes") == "fail"
    )
    space_only_fail = (not structural) and (checks_dict.get("space") == "fail")
    key = _role_key(qp)
    pkey = pattern_key(qp)
    stamp = datetime.now(timezone.utc).isoformat()
    clean_reasons = [str(r)[:200] for r in (reasons or []) if r][:4]

    def _apply(store: dict[str, Any]) -> None:
        scene = store["scenes"].setdefault(tok, {"verified_success": {}, "verified_failures": {}})
        fails = scene.setdefault("verified_failures", {})
        if edit_existing_no_veh:
            entry_key = f"edit_existing_no_veh:{pkey}"
        else:
            entry_key = key if structural else pkey
        cur = fails.get(entry_key) or {
            "count": 0,
            "structural_reject": False,
            "reasons": [],
            "last_updated": stamp,
        }
        cur["count"] = int(cur.get("count") or 0) + 1
        cur["structural_reject"] = bool(cur.get("structural_reject") or structural)
        cur["fast_precheck"] = bool(cur.get("fast_precheck") or fast_precheck)
        cur["policy_version"] = current_policy_version()
        cur["operation"] = op
        cur["failure_type"] = (
            "no_editable_existing_vehicle"
            if edit_existing_no_veh
            else ("structural" if structural else ("space_crowded" if space_only_fail else "unsuitable"))
        )
        existing_reasons = list(cur.get("reasons") or [])
        for r in clean_reasons:
            if r not in existing_reasons:
                existing_reasons.append(r)
        cur["reasons"] = existing_reasons[-5:]
        cur["last_updated"] = stamp
        fails[entry_key] = cur
        _prune_by_last_updated(fails, MAX_FAILURE_KEYS_PER_SCENE, preserve_key=entry_key, keep_structural=True)

        if (
            space_only_fail
            and checks_dict.get("road") == "pass"
            and checks_dict.get("lanes") == "pass"
            and op == "add_vehicle"
        ):
            recs = scene.setdefault("recommended_patterns", {})
            rec_key = f"op:edit_existing:{key}"
            rec = recs.get(rec_key) or {
                "count": 0,
                "operation": "edit_existing",
                "conflict_role": qp.get("conflict_role"),
                "map_context": qp.get("map_context"),
                "reason": "road_and_lanes_pass_crowded_for_add_vehicle",
                "last_updated": stamp,
            }
            rec["count"] = int(rec.get("count") or 0) + 1
            rec["last_updated"] = stamp
            recs[rec_key] = rec
            _prune_by_last_updated(recs, MAX_RECOMMENDED_KEYS_PER_SCENE, preserve_key=rec_key)

    _mutate_experience(_apply, path=path)
    return structural


_TRANSIENT_TOOL05_STOPS = frozenset({
    "request_timeout_exhausted",
    "cumulative_attack_api_budget_exhausted",
    "request_or_execution_failed",
})


def record_tool05_failure(
    scene_token: str,
    query_profile: dict[str, Any] | None,
    *,
    stop_reason: str | None = None,
    reason: str | None = None,
    operation: str | None = None,
    path: str | Path | None = None,
) -> bool:
    """Record non-transient Tool 05 edit failure so repeated failures are downweighted/filtered."""
    tok = normalize_scene_token(scene_token)
    if not tok or stop_reason in _TRANSIENT_TOOL05_STOPS:
        return False
    qp = query_profile or {}
    pkey = pattern_key(qp)
    stamp = datetime.now(timezone.utc).isoformat()
    op = operation or str(qp.get("operation") or "add_vehicle")
    reason_text = str(reason or stop_reason or "unable_to_complete")[:200]
    ftype = "tool05_road_height_gap" if "road height" in reason_text.lower() else "tool05_edit_failure"

    def _apply(store: dict[str, Any]) -> None:
        scene = store["scenes"].setdefault(tok, {"verified_success": {}, "verified_failures": {}})
        fails = scene.setdefault("verified_failures", {})
        entry_key = f"edit_fail:{pkey}" if op == "add_vehicle" else f"edit_fail:{op}:{pkey}"
        cur = fails.get(entry_key) or {
            "count": 0,
            "structural_reject": False,
            "failure_type": ftype,
            "operation": op,
            "stop_reasons": [],
            "reasons": [],
            "last_updated": stamp,
        }
        cur["count"] = int(cur.get("count") or 0) + 1
        cur["failure_type"] = ftype
        cur["policy_version"] = current_policy_version()
        cur["operation"] = op
        stops = list(cur.get("stop_reasons") or [])
        if stop_reason and stop_reason not in stops:
            stops.append(str(stop_reason))
        cur["stop_reasons"] = stops[-5:]
        existing_reasons = list(cur.get("reasons") or [])
        if reason_text and reason_text not in existing_reasons:
            existing_reasons.append(reason_text)
        cur["reasons"] = existing_reasons[-5:]
        cur["last_updated"] = stamp
        fails[entry_key] = cur
        _prune_by_last_updated(fails, MAX_FAILURE_KEYS_PER_SCENE, preserve_key=entry_key, keep_structural=True)

    _mutate_experience(_apply, path=path)
    return True


def record_success(
    scene_token: str,
    query_profile: dict[str, Any] | None,
    *,
    source_token: str | None = None,
    operation: str | None = None,
    achieved_pdm: float = 0.0,
    first_violation_step: float | int | None = None,
    path: str | Path | None = None,
) -> None:
    """Record a verified successful base-scene + source-failure pairing."""
    tok = normalize_scene_token(scene_token)
    if not tok:
        return
    qp = query_profile or {}
    pkey = pattern_key(qp)
    stamp = datetime.now(timezone.utc).isoformat()
    op = operation or qp.get("operation") or "add_vehicle"
    src_tok = normalize_scene_token(source_token or qp.get("source_token"))
    pdm_val = round(float(achieved_pdm), 4)
    vstep = float(first_violation_step) if isinstance(first_violation_step, (int, float)) else None

    def _apply(store: dict[str, Any]) -> None:
        scene = store["scenes"].setdefault(tok, {"verified_success": {}, "verified_failures": {}})
        succ = scene.setdefault("verified_success", {})
        cur = succ.get(pkey) or {
            "count": 0,
            "best_pdm": pdm_val,
            "avg_violation_step": vstep,
            "operations": [],
            "conflict_role": qp.get("conflict_role"),
            "map_context": qp.get("map_context"),
            "ego_maneuver": qp.get("ego_maneuver"),
            "last_updated": stamp,
        }
        prev_cnt = int(cur.get("count") or 0)
        cur["count"] = prev_cnt + 1
        cur["best_pdm"] = min(float(cur.get("best_pdm", pdm_val)), pdm_val)
        if vstep is not None:
            prev_avg = cur.get("avg_violation_step")
            if isinstance(prev_avg, (int, float)) and prev_cnt > 0:
                cur["avg_violation_step"] = round((float(prev_avg) * prev_cnt + vstep) / (prev_cnt + 1), 2)
            else:
                cur["avg_violation_step"] = vstep
        ops = list(cur.get("operations") or [])
        if op and op not in ops:
            ops.append(op)
        cur["operations"] = ops
        cur["last_updated"] = stamp
        succ[pkey] = cur
        _prune_by_last_updated(succ, MAX_SUCCESS_KEYS_PER_SCENE, preserve_key=pkey)

        cases = store.setdefault("cases", [])
        case_entry = {
            "source_token": src_tok,
            "map_context": qp.get("map_context"),
            "failure_driver": qp.get("failure_driver"),
            "conflict_role": qp.get("conflict_role"),
            "ego_maneuver": qp.get("ego_maneuver"),
            "source_speed_15s_mps": qp.get("source_speed_15s_mps"),
            "keywords": list(qp.get("keywords") or []),
            "base_scene_token": tok,
            "operation": op,
            "achieved_pdm": pdm_val,
            "first_violation_step": vstep,
            "recorded_at": stamp,
        }
        cases[:] = [
            c for c in cases
            if not (
                c.get("source_token") == src_tok
                and c.get("base_scene_token") == tok
                and c.get("conflict_role") == qp.get("conflict_role")
            )
        ]
        cases.append(case_entry)
        if len(cases) > 2000:
            cases[:] = cases[-2000:]

    _mutate_experience(_apply, path=path)


def _case_similarity(case: dict[str, Any], qp: dict[str, Any]) -> float:
    score = 0.0
    if qp.get("conflict_role") and case.get("conflict_role") == qp.get("conflict_role"):
        score += 0.35
    elif not qp.get("conflict_role") and not case.get("conflict_role"):
        score += 0.25
    if qp.get("failure_driver") and case.get("failure_driver") == qp.get("failure_driver"):
        score += 0.20
    if qp.get("map_context") and case.get("map_context") == qp.get("map_context"):
        score += 0.20
    if qp.get("ego_maneuver") and case.get("ego_maneuver") == qp.get("ego_maneuver"):
        score += 0.15
    v_c, v_q = case.get("source_speed_15s_mps"), qp.get("source_speed_15s_mps")
    if isinstance(v_c, (int, float)) and isinstance(v_q, (int, float)):
        score += 0.10 * max(0.0, 1.0 - abs(float(v_c) - float(v_q)) / 6.0)
    return round(min(1.0, score), 4)


def query_experience(
    query_profile: dict[str, Any] | None,
    catalog: dict[str, dict[str, Any]] | None = None,
    *,
    excluded_tokens: set[str] | tuple[str, ...] | list[str] = (),
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Return hard-excluded structural rejections, positive/sibling boosts, and compact tag summaries."""
    store = load_experience(path)
    qp = query_profile or {}
    pkey = pattern_key(qp)
    rkey = _role_key(qp)
    excluded_norm = {t for item in excluded_tokens if (t := normalize_scene_token(item))}
    cur_ver = current_policy_version()
    vlm_struct_hard_n = _env_int("ADAGENT_VLM_STRUCTURAL_HARD_EXCLUDE_COUNT", 2)
    t05_hard_n = _env_int("ADAGENT_TOOL05_HARD_EXCLUDE_COUNT", 3)
    max_boost = _env_float("ADAGENT_EXPERIENCE_MAX_BOOST", 0.70, minimum=0.0, maximum=1.0)

    hard_excluded: set[str] = set()
    boosts: dict[str, float] = {}
    penalties: dict[str, float] = {}
    tags_summary: dict[str, dict[str, Any]] = {}
    op = str(qp.get("operation") or "add_vehicle")
    q_role = qp.get("conflict_role")

    for tok, info in store["scenes"].items():
        if not isinstance(info, dict):
            continue
        succ = info.get("verified_success") or {}
        has_role_success = bool(
            pkey in succ
            or (
                q_role
                and any(
                    isinstance(se, dict) and se.get("conflict_role") == q_role
                    for se in succ.values()
                )
            )
        )
        fails = info.get("verified_failures") or {}
        for k in (rkey, pkey):
            f_entry = fails.get(k)
            if isinstance(f_entry, dict) and f_entry.get("structural_reject"):
                is_det_precheck = bool(f_entry.get("fast_precheck"))
                cnt = int(f_entry.get("count") or 1)
                if (is_det_precheck or cnt >= vlm_struct_hard_n) and not has_role_success:
                    hard_excluded.add(tok)
                    break
                penalties[tok] = max(penalties.get(tok, 0.0), 0.15 if has_role_success else 0.35)

        if tok not in hard_excluded and op == "add_vehicle":
            f_pat = fails.get(pkey)
            if isinstance(f_pat, dict) and not f_pat.get("structural_reject"):
                is_space_fail = (
                    f_pat.get("failure_type") == "space_crowded"
                    or any(w in " ".join(f_pat.get("reasons") or []) for w in ("空间", "拥堵", "密集", "占用"))
                )
                if is_space_fail:
                    if int(f_pat.get("count") or 0) >= 2 and not has_role_success:
                        hard_excluded.add(tok)
                    else:
                        penalties[tok] = max(penalties.get(tok, 0.0), 0.15 if has_role_success else 0.35)

        if tok not in hard_excluded and op == "edit_existing":
            f_nov = fails.get(f"edit_existing_no_veh:{pkey}")
            if isinstance(f_nov, dict):
                if (bool(f_nov.get("fast_precheck")) or int(f_nov.get("count") or 0) >= 2) and not has_role_success:
                    hard_excluded.add(tok)
                else:
                    penalties[tok] = max(penalties.get(tok, 0.0), 0.35)

        if tok not in hard_excluded:
            ef = fails.get(f"edit_fail:{pkey}") if op == "add_vehicle" else fails.get(f"edit_fail:{op}:{pkey}")
            if isinstance(ef, dict):
                ef_ver = ef.get("policy_version")
                # Ignore stale Tool 05 failures produced under older pre-fix policy versions.
                if ef_ver is not None and ef_ver != cur_ver:
                    ef = None
            if isinstance(ef, dict):
                cnt = int(ef.get("count") or 0)
                if cnt >= t05_hard_n and not has_role_success:
                    hard_excluded.add(tok)
                elif cnt >= 2:
                    penalties[tok] = max(penalties.get(tok, 0.0), 0.15 if has_role_success else 0.40)
                elif cnt >= 1:
                    penalties[tok] = max(penalties.get(tok, 0.0), 0.10 if has_role_success else 0.25)

        recs = info.get("recommended_patterns") or {}
        direct_boost = 0.0
        matched_patterns: list[str] = []
        if pkey in succ:
            cnt = int((succ[pkey] or {}).get("count") or 1)
            direct_boost = min(1.0, 0.70 + 0.10 * min(3, cnt))
            matched_patterns.append(pkey)
        else:
            role = qp.get("conflict_role")
            mc = qp.get("map_context")
            for k, s_entry in succ.items():
                if not isinstance(s_entry, dict):
                    continue
                if role and s_entry.get("conflict_role") == role:
                    direct_boost = max(direct_boost, 0.50)
                    matched_patterns.append(k)
                elif mc and s_entry.get("map_context") == mc:
                    direct_boost = max(direct_boost, 0.35)
                    matched_patterns.append(k)
        if op == "edit_existing" and isinstance(recs, dict):
            role = qp.get("conflict_role")
            mc = qp.get("map_context")
            for rk, rec in recs.items():
                if isinstance(rec, dict) and rec.get("operation") == "edit_existing":
                    if (role and rec.get("conflict_role") == role) or (mc and rec.get("map_context") == mc):
                        direct_boost = max(direct_boost, 0.45)
                        matched_patterns.append(rk)
        if direct_boost > 0.0 and tok not in hard_excluded and max_boost > 0.0:
            boosts[tok] = round(min(max_boost, direct_boost), 4)
        if succ or fails or recs:
            tags_summary[tok] = {
                "success_patterns": sorted(succ.keys())[:6],
                "matched_patterns": matched_patterns[:4],
                "structural_rejects": sorted(
                    k for k, v in fails.items() if isinstance(v, dict) and v.get("structural_reject")
                )[:6],
                "recommended_patterns": sorted(recs.keys())[:4] if isinstance(recs, dict) else [],
                "penalty": round(penalties[tok], 4) if tok in penalties else 0.0,
            }

    # Case-based memory + sibling transfer when matched base scene is excluded in this batch
    seed_tokens: list[str] = []
    for case in store["cases"]:
        if not isinstance(case, dict):
            continue
        sim = _case_similarity(case, qp)
        if sim < 0.55:
            continue
        btok = normalize_scene_token(case.get("base_scene_token"))
        if not btok or btok in hard_excluded:
            continue
        if btok in excluded_norm:
            if btok not in seed_tokens:
                seed_tokens.append(btok)
        elif max_boost > 0.0:
            boosts[btok] = round(min(max_boost, max(boosts.get(btok, 0.0), sim)), 4)

    if seed_tokens and catalog and max_boost > 0.0:
        siblings = find_sibling_scenes(
            catalog,
            seed_tokens,
            excluded=excluded_norm | hard_excluded,
            query_profile=qp,
            limit=12,
        )
        for sib_tok, sib_score in siblings.items():
            transferred = min(max_boost, round(0.75 * sib_score, 4))
            boosts[sib_tok] = round(max(boosts.get(sib_tok, 0.0), transferred), 4)

    return {
        "hard_excluded": hard_excluded,
        "boosts": boosts,
        "penalties": penalties,
        "tags_summary": tags_summary,
    }


def prune_stale_failures(
    cutoff_iso: str,
    *,
    path: str | Path | None = None,
    backup_path: str | Path | None = None,
    only_tool05: bool = False,
) -> dict[str, Any]:
    """Backup and drop verified_failures entries last updated before ``cutoff_iso``.

    Preserves all ``verified_success``, ``recommended_patterns``, and ``cases`` entries intact.
    """
    target = experience_path(path)
    removed = 0
    kept_failures = 0
    backup_written: str | None = None
    if target.is_file() and backup_path is not None:
        bp = Path(backup_path)
        bp.parent.mkdir(parents=True, exist_ok=True)
        bp.write_text(target.read_text(encoding="utf-8"), encoding="utf-8")
        backup_written = str(bp)

    def _apply(store: dict[str, Any]) -> None:
        nonlocal removed, kept_failures
        for info in (store.get("scenes") or {}).values():
            if not isinstance(info, dict):
                continue
            fails = info.get("verified_failures")
            if not isinstance(fails, dict):
                continue
            drop_keys = []
            for ek, fv in fails.items():
                if not isinstance(fv, dict):
                    continue
                is_t5 = ek.startswith("edit_fail:") or str(fv.get("failure_type") or "").startswith("tool05")
                if only_tool05 and not is_t5:
                    kept_failures += 1
                    continue
                lu = str(fv.get("last_updated") or "")
                if lu and lu < cutoff_iso:
                    drop_keys.append(ek)
                else:
                    if not fv.get("policy_version"):
                        fv["policy_version"] = current_policy_version()
                    kept_failures += 1
            for dk in drop_keys:
                fails.pop(dk, None)
                removed += 1

    if target.is_file():
        _mutate_experience(_apply, path=target)
    return {
        "path": str(target),
        "backup_path": backup_written,
        "cutoff_iso": cutoff_iso,
        "removed_failure_entries": removed,
        "kept_failure_entries": kept_failures,
        "policy_version": current_policy_version(),
    }


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _collect_lineage_run_dirs(run_path: Path, *, max_depth: int = 10) -> list[Path]:
    """Return [oldest_parent, ..., run_path] by following run.json parent_run_id."""
    chain: list[Path] = []
    seen: set[Path] = set()
    cur: Path | None = run_path
    logs_root = run_path.parent
    for _ in range(max_depth):
        if cur is None or not cur.is_dir():
            break
        resolved = cur.resolve()
        if resolved in seen:
            break
        seen.add(resolved)
        chain.append(cur)
        meta = _read_json(cur / "run.json") or {}
        parent_id = meta.get("parent_run_id")
        if isinstance(parent_id, str) and parent_id.strip():
            cur = logs_root / parent_id.strip()
        else:
            break
    chain.reverse()
    return chain


def _collect_t5_operations(t5_dirs: list[Path]) -> tuple[dict[str, str], str | None, str | None]:
    """Return ({scene_token: operation}, latest_single_tok, latest_single_op)."""
    op_by_tok: dict[str, str] = {}
    latest_tok, latest_op = None, None
    for p in t5_dirs:
        out = _read_json(p / "output.json")
        if not out or out.get("status") != "success":
            continue
        res = out.get("result") or {}
        if isinstance(res.get("batch_results"), list):
            for item in res["batch_results"]:
                if isinstance(item, dict) and item.get("status") == "completed":
                    btok = normalize_scene_token(item.get("scene_token") or item.get("scene_id"))
                    if btok and item.get("operation"):
                        op_by_tok[btok] = item["operation"]
        if res.get("status") != "completed":
            continue
        tok = normalize_scene_token(res.get("scene_token") or res.get("scene_id"))
        op = res.get("operation")
        if not tok:
            inp = _read_json(p / "input.json") or {}
            ref = inp.get("scene_ref")
            if isinstance(ref, dict):
                tok = normalize_scene_token(ref.get("scene_token") or ref.get("scene_id"))
        if tok:
            if op:
                op_by_tok.setdefault(tok, op)
                op_by_tok[tok] = op
            latest_tok, latest_op = tok, op
    return op_by_tok, latest_tok, latest_op


def _resolve_tool05_item_token(item: dict[str, Any], step_dir: Path) -> str | None:
    tok = normalize_scene_token(item.get("scene_token") or item.get("scene_id"))
    if tok:
        return tok
    item_rdir = item.get("run_dir")
    if isinstance(item_rdir, str) and item_rdir.strip():
        sreq = _read_json(Path(item_rdir) / "input" / "stage_request.json")
        if sreq:
            ref = (sreq.get("arguments") or {}).get("scene_ref")
            if isinstance(ref, dict):
                tok = normalize_scene_token(ref.get("scene_token") or ref.get("scene_id"))
                if tok:
                    return tok
    inp = _read_json(step_dir / "input.json") or {}
    ref = inp.get("scene_ref")
    if isinstance(ref, dict):
        return normalize_scene_token(ref.get("scene_token") or ref.get("scene_id"))
    return None


def _record_current_run_tool05_failures(cur_tools_dir: Path, t1_out: dict[str, Any], *, path: str | Path | None = None) -> None:
    if not cur_tools_dir.is_dir():
        return
    qp = derive_query_profile(t1_out)
    for p in sorted(cur_tools_dir.glob("step_*_attack_vehicle_editor")):
        out = _read_json(p / "output.json")
        if not out or out.get("status") != "success":
            continue
        res = out.get("result") or {}
        batch_rows = res.get("batch_results")
        if not isinstance(batch_rows, list):
            batch_rows = (res.get("detail") or {}).get("batch_results") if isinstance(res.get("detail"), dict) else None
        if isinstance(batch_rows, list) and batch_rows:
            for item in batch_rows:
                if not isinstance(item, dict) or item.get("status") != "unable_to_complete":
                    continue
                btok = _resolve_tool05_item_token(item, p)
                if btok:
                    record_tool05_failure(
                        btok,
                        qp,
                        stop_reason=item.get("stop_reason"),
                        reason=item.get("reason"),
                        path=path,
                    )
        elif res.get("status") == "unable_to_complete":
            btok = _resolve_tool05_item_token(res, p)
            if btok:
                record_tool05_failure(
                    btok,
                    qp,
                    stop_reason=res.get("stop_reason"),
                    reason=res.get("reason"),
                    path=path,
                )


def record_run_experience_if_configured(
    run_dir: str | Path,
    *,
    pdm_threshold: float | None = None,
    path: str | Path | None = None,
) -> str | None:
    """Inspect an Agent run_dir (and parent lineage) to record Tool 05 failure tags & Tool 06 verified successes."""
    run_path = Path(run_dir)
    lineage = _collect_lineage_run_dirs(run_path)
    tools_dirs = [r / "tools" for r in lineage if (r / "tools").is_dir()]
    if not tools_dirs:
        return None

    threshold = get_pdm_failure_threshold(pdm_threshold)
    t1_out = None
    for tdir in tools_dirs:
        for p in sorted(tdir.glob("step_*_failure_analyzer/output.json")):
            obj = _read_json(p)
            if obj and obj.get("status") == "success":
                t1_out = obj
    if t1_out is None:
        return None

    _record_current_run_tool05_failures(run_path / "tools", t1_out, path=path)

    t6_dirs = [p for tdir in tools_dirs for p in sorted(tdir.glob("step_*_policy_runner"))]
    t5_dirs = [p for tdir in tools_dirs for p in sorted(tdir.glob("step_*_attack_vehicle_editor"))]
    op_by_tok, latest_tok, latest_op = _collect_t5_operations(t5_dirs)

    for p in reversed(t6_dirs):
        out = _read_json(p / "output.json")
        if not out or out.get("status") != "success":
            continue
        res = out.get("result") or {}
        batch_rows = res.get("batch_results")
        if isinstance(batch_rows, dict) and batch_rows:
            recorded: list[str] = []
            for key, row in batch_rows.items():
                if not isinstance(row, dict):
                    continue
                score = row.get("score")
                vstep = row.get("first_violation_step")
                if not (isinstance(score, (int, float)) and float(score) < threshold):
                    continue
                if vstep is not None and not (isinstance(vstep, (int, float)) and float(vstep) >= 6.0):
                    continue
                btok = normalize_scene_token(row.get("token") or key)
                if not btok:
                    continue
                op = op_by_tok.get(btok)
                qp = derive_query_profile(t1_out, {"operation": op} if op else None)
                record_success(
                    btok,
                    qp,
                    source_token=qp.get("source_token"),
                    operation=op,
                    achieved_pdm=float(score),
                    first_violation_step=float(vstep) if isinstance(vstep, (int, float)) else None,
                    path=path,
                )
                recorded.append(btok)
            if recorded:
                return recorded[0] if len(recorded) == 1 else ",".join(recorded)
            continue

        sub = res.get("pdm_subscores") or {}
        overall = sub.get("overall_average") if isinstance(sub.get("overall_average"), dict) else sub
        score = overall.get("score") if isinstance(overall, dict) else None
        vstep = overall.get("first_violation_step") if isinstance(overall, dict) else None
        if isinstance(score, (int, float)) and float(score) < threshold:
            if vstep is None or (isinstance(vstep, (int, float)) and float(vstep) >= 6.0):
                base_tok = latest_tok
                if not base_tok:
                    return None
                op = op_by_tok.get(base_tok) or latest_op
                qp = derive_query_profile(t1_out, {"operation": op} if op else None)
                record_success(
                    base_tok,
                    qp,
                    source_token=qp.get("source_token"),
                    operation=op,
                    achieved_pdm=float(score),
                    first_violation_step=float(vstep) if isinstance(vstep, (int, float)) else None,
                    path=path,
                )
                return base_tok
    return None
