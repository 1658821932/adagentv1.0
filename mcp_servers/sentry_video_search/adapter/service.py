"""Stable AdAgent entry points; native retrieval remains framework-independent."""
from mcp_servers.runtime import runtime_task, current_run
from api_config import get_profile
from common.llm_audit import audited_json_call
from ..core.api_settings import bind_profiles

def retrieve_video(input_data: dict) -> dict:
    from .client import retrieve_video as call
    return call(input_data)

@runtime_task("sentry_video_search", "search_local")
def search_local(
    requirement,
    config=None,
    *,
    excluded_scene_tokens=(),
    query_profile=None,
    top_k=1,
    use_rerank=True,
):
    from common.scene_catalog import load_scene_catalog, score_scene
    from common.scene_experience import query_experience
    from ..core.config import SearchConfig
    from ..core.service import search_local as search
    from ..core.workspace import bind_run
    from .scene_binding import bind_scene, source_scene_token

    config = config or SearchConfig()
    excluded = {str(t).strip().split("-")[-1] for t in excluded_scene_tokens if str(t).strip()}
    catalog = load_scene_catalog()
    eligible_scores: dict[str, dict] = {}
    retrieval_meta: dict | None = None

    if query_profile and catalog:
        exp = query_experience(query_profile, catalog, excluded_tokens=excluded)
        hard_excluded = excluded | exp["hard_excluded"]
        role_fallback = False
        for strict in (True, False):
            eligible_scores.clear()
            for tok, entry in catalog.items():
                if tok in hard_excluded:
                    continue
                ok, s_score, reasons = score_scene(entry, query_profile, strict_role=strict)
                if ok:
                    eligible_scores[tok] = {
                        "structural_score": s_score,
                        "experience_boost": float(exp["boosts"].get(tok, 0.0)),
                        "experience_penalty": float((exp.get("penalties") or {}).get(tok, 0.0)),
                        "reasons": reasons,
                        "tags": exp["tags_summary"].get(tok),
                    }
            if eligible_scores:
                role_fallback = not strict
                break
        retrieval_meta = {
            "hybrid_enabled": True,
            "catalog_size": len(catalog),
            "eligible_pool_size": len(eligible_scores),
            "experience_hard_excluded": len(exp["hard_excluded"]),
            "experience_boosted_count": len(exp["boosts"]),
            "experience_penalized_count": len(exp.get("penalties") or {}),
            "role_filter_fallback": role_fallback,
            "query_profile": {
                k: query_profile.get(k)
                for k in ("map_context", "failure_driver", "conflict_role", "conflict_side", "ego_maneuver", "source_speed_15s_mps", "operation")
                if query_profile.get(k) is not None
            },
        }

    def eligible(source):
        try:
            tok = source_scene_token(source)
        except (FileNotFoundError, ValueError, KeyError, TypeError, AttributeError):
            return False
        if tok in excluded:
            return False
        if eligible_scores:
            return tok in eligible_scores
        if query_profile and catalog:
            return False
        return True

    def _drive_log_keys(tok_key):
        entry = catalog.get(tok_key) if catalog else None
        sid = str((entry or {}).get("scene_id") or "")
        log_prefix = sid.split("_veh-")[0] if "_veh-" in sid else sid[:19]
        day_prefix = log_prefix[:10] if len(log_prefix) >= 10 else log_prefix
        return log_prefix, day_prefix

    used_log_counts: dict[str, int] = {}
    used_day_counts: dict[str, int] = {}
    if catalog and excluded:
        for ex_tok in excluded:
            lp, dp = _drive_log_keys(ex_tok)
            if lp:
                used_log_counts[lp] = used_log_counts.get(lp, 0) + 1
            if dp:
                used_day_counts[dp] = used_day_counts.get(dp, 0) + 1

    def hit_scorer(hits):
        scored = []
        for hit in hits:
            try:
                tok = source_scene_token(hit["source_file"])
            except Exception:
                continue
            info = eligible_scores.get(tok)
            if info is None:
                continue
            visual = float(hit["similarity_score"])
            struct_s = float(info["structural_score"])
            exp_b = float(info["experience_boost"])
            exp_pen = float(info.get("experience_penalty") or 0.0)
            lp, dp = _drive_log_keys(tok)
            log_pen = 0.06 * min(used_log_counts.get(lp, 0), 4) + 0.015 * min(used_day_counts.get(dp, 0), 6)
            final = max(0.0, 0.45 * visual + 0.40 * struct_s + 0.15 * exp_b - 0.25 * exp_pen - log_pen)
            scored.append({
                **hit,
                "_drive_log": lp,
                "_drive_day": dp,
                "visual_similarity_score": round(visual, 6),
                "structural_score": round(struct_s, 4),
                "experience_boost": round(exp_b, 4),
                "experience_penalty": round(exp_pen, 4),
                "diversity_penalty": round(log_pen, 4),
                "similarity_score": round(final, 6),
            })
        scored.sort(key=lambda item: item["similarity_score"], reverse=True)
        # Round-robin interleave unique drive logs so top_k avoids returning duplicate slices of the same street.
        buckets: list[tuple[str, list[dict]]] = []
        by_log: dict[str, list[dict]] = {}
        for item in scored:
            lp = item.pop("_drive_log", "") or str(item.get("source_file") or "")
            item.pop("_drive_day", None)
            if lp not in by_log:
                by_log[lp] = []
                buckets.append((lp, by_log[lp]))
            by_log[lp].append(item)
        diversified: list[dict] = []
        while buckets:
            next_buckets = []
            for lp, grp in buckets:
                diversified.append(grp.pop(0))
                if grp:
                    next_buckets.append((lp, grp))
            buckets = next_buckets
        return diversified

    def scene_summary(token):
        tok = str(token or "").strip().split("-")[-1]
        entry = catalog.get(tok) if catalog else None
        if not entry:
            return None
        info = eligible_scores.get(tok) or {}
        return {
            "ego_speed_15s_mps": entry.get("ego_speed_15s_mps"),
            "ego_maneuver": entry.get("ego_maneuver"),
            "available_roles": entry.get("available_roles"),
            "adjacent_sides": entry.get("adjacent_sides"),
            "oncoming_unseparated": entry.get("oncoming_unseparated"),
            "map_contexts": entry.get("map_contexts"),
            "ahead_vehicle_count": entry.get("ahead_vehicle_count"),
            "baseline_pdm": entry.get("baseline_pdm"),
            "structural_score": info.get("structural_score"),
            "experience_boost": info.get("experience_boost"),
            "experience_tags": info.get("tags"),
        }

    run = current_run("sentry_video_search")
    with bind_run(run), bind_profiles(get_profile, request_audit=audited_json_call):
        return search(
            requirement, config,
            bind_source=lambda source: bind_scene(source, run.output),
            bind_alternative=lambda source, rank: bind_scene(source, run.output / f"alt_rank_{rank:02d}"),
            source_filter=eligible if (excluded or (query_profile and catalog)) else None,
            hit_scorer=hit_scorer if (query_profile and catalog and eligible_scores) else None,
            scene_summary_fn=scene_summary if catalog else None,
            extra_search_results=len(excluded) * config.search_results,
            search_n_results=max(60, len(catalog)) if (query_profile and catalog) else None,
            top_k=max(1, int(top_k)),
            use_rerank=bool(use_rerank),
            retrieval_meta=retrieval_meta,
        )

@runtime_task("sentry_video_search", "index_local")
def index_local(path, config=None):
    from ..core.config import SearchConfig
    from ..core.service import index_local as index
    from ..core.workspace import bind_run
    with bind_run(current_run("sentry_video_search")), bind_profiles(get_profile, request_audit=audited_json_call):
        return index(path, config or SearchConfig())

@runtime_task("sentry_video_search", "search_internet")
def search_internet(requirement, config=None):
    from ..core.config import SearchConfig
    from ..core.service import search_internet as search
    from ..core.workspace import bind_run
    with bind_run(current_run("sentry_video_search")), bind_profiles(get_profile, request_audit=audited_json_call):
        return search(requirement, config or SearchConfig())
