"""Core retrieval service.

The public entry point is ``retrieve_video(requirement, config=None)``.
CLI and agent callers should use this module instead of orchestrating pipeline
stages themselves.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import SearchConfig
from .workspace import runtime_task, current_run
from .pipeline.common import safe_name
from .pipeline.downloader import DownloadConfig, download_candidates
from .pipeline.indexer import IndexConfig, index_segments
from .pipeline.postfilter import PostFilterConfig, filter_one, import_source_video
from .pipeline.prefilter import PrecheckConfig, precheck_candidates
from .pipeline.retrieval import RetrievalConfig, retrieve_from_plan
from .pipeline.scene_segmenter import SceneConfig, split_scenes
from .pipeline.search_query import generate_search_plan
from .first_person_detector import iter_videos


SEARCH_PLAN_LOG = "01_search_query.json"
RETRIEVAL_LOG = "02_retrieval.json"
PREFILTER_LOG = "03_prefilter.jsonl"
DOWNLOAD_LOG = "04_download.jsonl"
POSTFILTER_LOG = "05_postfilter.jsonl"
SCENE_LOG = "06_scene_segmenter.jsonl"
INDEX_LOG = "07_indexer.jsonl"
SEARCH_RESULTS_LOG = "08_search_results.json"
RERANK_LOG = "09_rerank.json"
RESULT_LOG = "result.json"


from .schemas import VideoSearchResult

def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")


def _new_run_dir(config: SearchConfig) -> Path:
    return current_run("sentry_video_search").logs


def _candidate_count(retrieval: dict[str, Any]) -> int:
    results = retrieval.get("results") or {}
    return sum(
        1
        for rows in results.values()
        for row in rows
        if isinstance(row, dict) and row.get("type") != "error" and row.get("url")
    )


def _search_index(
    query: str,
    config: SearchConfig,
    *,
    source_files: list[str] | None = None,
    timings: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Search the Qwen SentrySearch index, optionally restricted to source files.

    ``timings`` 传入时会被填入分阶段耗时（store_init / embedding / vector_query），
    便于定位是“加载库”还是“真检索”慢。
    """
    marks: dict[str, float] = {}

    def mark(key: str) -> None:
        if timings is not None and key in marks:
            timings[key] = round(time.perf_counter() - marks[key], 3)

    db_path = config.runtime_home / ".sentrysearch" / "db"
    if not db_path.exists():
        return []

    from .vendor.sentrysearch.embedder import get_embedder, reset_embedder
    from .vendor.sentrysearch.store import SentryStore

    marks["store_init_seconds"] = time.perf_counter()
    store = SentryStore(db_path=db_path, backend="qwen_api")
    total = store.collection.count()
    mark("store_init_seconds")
    if total <= 0:
        return []

    allowed: list[str] | None = None
    if source_files:
        allowed = sorted({str(Path(path).expanduser().resolve()) for path in source_files})

    try:
        marks["embedding_seconds"] = time.perf_counter()
        embedding = get_embedder("qwen_api").embed_query(query)
        mark("embedding_seconds")
        kwargs: dict[str, Any] = {
            "query_embeddings": [embedding],
            "n_results": min(config.search_results, total),
            "include": ["metadatas", "distances"],
        }
        if allowed:
            if len(allowed) == 1:
                kwargs["where"] = {"source_file": allowed[0]}
            else:
                kwargs["where"] = {"source_file": {"$in": allowed}}

        marks["vector_query_seconds"] = time.perf_counter()
        raw = store.collection.query(**kwargs)
        metadatas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        hits: list[dict[str, Any]] = []
        for metadata, distance in zip(metadatas, distances):
            hits.append(
                {
                    "source_file": str(metadata["source_file"]),
                    "start_time": float(metadata["start_time"]),
                    "end_time": float(metadata["end_time"]),
                    "similarity_score": 1.0 - float(distance),
                }
            )
        hits.sort(key=lambda item: item["similarity_score"], reverse=True)
        mark("vector_query_seconds")
        return hits
    finally:
        reset_embedder()


def _trim_hit(
    hit: dict[str, Any],
    requirement: str,
    config: SearchConfig,
    *,
    label: str = "",
    crf: int = 0,
) -> Path:
    from .vendor.sentrysearch.chunker import _get_video_duration
    from .vendor.sentrysearch.trimmer import trim_clip

    duration = _get_video_duration(str(hit["source_file"]))
    clip_length = min(10.0, duration)
    start = min(max(0.0, float(hit["start_time"])), duration - clip_length)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    suffix = f"_{label}" if label else ""
    prefix = safe_name(requirement, limit=80).encode("utf-8")[:96].decode("utf-8", errors="ignore")
    output = config.output_dir / f"{prefix}_{stamp}{suffix}.mp4"
    trim_clip(
        source_file=str(hit["source_file"]),
        start_time=start,
        end_time=start + clip_length,
        output_path=str(output),
        padding=0.0,
        accurate=True,
        crf=crf,
    )
    return output.resolve()


def _export_reranked_hits(
    details: dict[str, Any], requirement: str, config: SearchConfig, run_dir: Path,
) -> Path:
    output_config = replace(config, output_dir=current_run("sentry_video_search").output)
    candidates = {item["candidate_index"]: item for item in details["candidates"]}
    ranked = sorted(details["ranked_results"], key=lambda item: item["relevance_score"], reverse=True)

    def export(job: tuple[int, dict[str, Any]]) -> None:
        rank, result = job
        score = float(result["relevance_score"])
        label = f"rank{rank:02d}_score{score:.6f}"
        hit = candidates[result["candidate_index"]]
        result["video_path"] = str(_trim_hit(
            hit, requirement, output_config,
            label=f"{label}_compressed", crf=28,
        ))
        if rank == 1:
            result["lossless_video_path"] = str(_trim_hit(
                hit, requirement, output_config,
                label=f"{label}_lossless",
            ))

    # 各排名候选导出互不依赖，并行执行
    with ThreadPoolExecutor(max_workers=max(1, len(ranked))) as pool:
        list(pool.map(export, list(enumerate(ranked, start=1))))

    details["ranked_results"] = ranked
    return Path(ranked[0]["lossless_video_path"])


def _finish(
    *,
    requirement: str,
    run_dir: Path,
    mode: str,
    hit: dict[str, Any],
    video_path: Path,
    timings: dict[str, float],
    total_start: float,
    scene_ref: dict[str, Any] | None = None,
    alternatives: list[dict[str, Any]] | None = None,
    catalog_summary: dict[str, Any] | None = None,
    retrieval_meta: dict[str, Any] | None = None,
) -> VideoSearchResult:
    timings["total_seconds"] = round(time.perf_counter() - total_start, 3)
    result = VideoSearchResult(
        requirement=requirement,
        video_path=str(video_path),
        run_dir=str(current_run("sentry_video_search").root),
        mode=mode,
        match_score=round(float(hit["similarity_score"]), 6),
        timings=timings,
        source_file=hit.get("source_file"),
        source_segment={key: float(hit[key]) for key in ("start_time", "end_time") if key in hit},
        scene_ref=scene_ref,
        alternatives=list(alternatives or []),
        catalog_summary=catalog_summary,
        retrieval_meta=retrieval_meta,
    )
    _write_json(current_run("sentry_video_search").output / RESULT_LOG, {"status": "success", **result.to_dict()})
    return result



def _ensure_dashscope_key() -> None:
    """Validate the active retrieval API profile before using the index."""
    from .api_settings import get_profile
    get_profile("retrieval", require_key=True)


@runtime_task("sentry_video_search", "index_local")
def index_local(
    path: str | Path,
    config: SearchConfig | None = None,
) -> dict[str, Any]:
    """Import local videos into this component and add them to the local index."""
    _ensure_dashscope_key()
    config = config or SearchConfig()
    config = replace(config, input_dir=current_run("sentry_video_search").input, output_dir=current_run("sentry_video_search").output)
    config.validate()

    source = Path(path).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"Path not found: {source}")

    videos = iter_videos(source)
    if not videos:
        raise RuntimeError(f"No videos found: {source}")

    processed: list[str] = []
    newly_indexed: list[str] = []
    total_seconds = 0.0

    for video in videos:
        local_video = video.resolve()
        if config.import_source_videos:
            local_video, _ = import_source_video(video, library_dir=config.library_dir)
        indexed, seconds = index_segments(
            [{"segment_video": str(local_video)}],
            IndexConfig(
                runtime_home=config.runtime_home,
                chunk_duration=config.chunk_duration,
                preprocess_chunks=config.preprocess_index_chunks,
            ),
        )
        processed.append(str(local_video))
        newly_indexed.extend(indexed)
        total_seconds += seconds

    return {
        "source": str(source),
        "processed_files": processed,
        "newly_indexed_files": newly_indexed,
        "indexed_file_count": len(newly_indexed),
        "db_path": str(config.runtime_home / ".sentrysearch" / "db"),
        "seconds": round(total_seconds, 3),
    }


@runtime_task("sentry_video_search", "search_local")
def search_local(
    requirement: str,
    config: SearchConfig | None = None,
    *,
    bind_source: Callable[[str], dict[str, Any]] | None = None,
    bind_alternative: Callable[[str, int], dict[str, Any]] | None = None,
    source_filter: Callable[[str], bool] | None = None,
    hit_scorer: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
    scene_summary_fn: Callable[[str], dict[str, Any] | None] | None = None,
    extra_search_results: int = 0,
    search_n_results: int | None = None,
    top_k: int = 1,
    use_rerank: bool = True,
    retrieval_meta: dict[str, Any] | None = None,
) -> VideoSearchResult:
    """Search the local index, optionally filtering, scoring, and binding source videos."""
    requirement = requirement.strip()
    if not requirement:
        raise ValueError("requirement must not be empty")
    _ensure_dashscope_key()

    config = config or SearchConfig()
    config = replace(config, input_dir=current_run("sentry_video_search").input, output_dir=current_run("sentry_video_search").output)
    config.validate()
    run_dir = _new_run_dir(config)
    total_start = time.perf_counter()
    timings: dict[str, float] = {}

    try:
        stage_start = time.perf_counter()
        n_res = search_n_results if search_n_results is not None else (config.search_results + extra_search_results)
        index_config = replace(config, search_results=n_res)
        hits = _search_index(requirement, index_config, timings=timings)
        if source_filter is not None:
            hits = [hit for hit in hits if source_filter(hit["source_file"])]
            if hit_scorer is None:
                hits = hits[: max(config.search_results, top_k)]
        if hit_scorer is not None:
            hits = hit_scorer(hits)[: max(config.search_results, top_k)]
        elif source_filter is None:
            hits = hits[: max(config.search_results, top_k)]
        timings["local_search_seconds"] = round(time.perf_counter() - stage_start, 3)
        _write_json(
            run_dir / "local_search.json",
            {
                "threshold": config.match_threshold,
                "hits": hits,
            },
        )

        if not hits:
            if source_filter is not None or hit_scorer is not None:
                raise RuntimeError("No eligible local matches after excluding used or rejected scenes")
            raise RuntimeError("Local index is empty or contains no matching video")

        if float(hits[0]["similarity_score"]) < config.match_threshold:
            raise RuntimeError(
                "Best local match score "
                f"{float(hits[0]['similarity_score']):.3f} is below "
                f"threshold {config.match_threshold:.3f}"
            )

        if use_rerank:
            from .reranker import rerank_hits

            stage_start = time.perf_counter()
            best, rerank_details = rerank_hits(requirement, hits, run_dir=run_dir, max_candidates=max(4, int(top_k)))
            timings["rerank_seconds"] = round(time.perf_counter() - stage_start, 3)
            timings.update(rerank_details.get("timings") or {})
            mode_label = "local_hit_reranked"
        else:
            candidates = [{**h, "candidate_index": i} for i, h in enumerate(hits[: max(top_k, 5)])]
            ranked = [
                {"candidate_index": i, "relevance_score": float(c["similarity_score"])}
                for i, c in enumerate(candidates)
            ]
            rerank_details = {
                "model": "hybrid_catalog_embedding",
                "candidate_count": len(candidates),
                "candidates": candidates,
                "ranked_results": ranked,
            }
            best = dict(candidates[0])
            mode_label = "local_hit_hybrid"

        scene_ref = None
        alternatives: list[dict[str, Any]] = []
        primary_summary: dict[str, Any] | None = None
        if bind_source is not None:
            stage_start = time.perf_counter()
            candidates = {item["candidate_index"]: item for item in rerank_details["candidates"]}
            ranked = sorted(rerank_details["ranked_results"], key=lambda item: item["relevance_score"], reverse=True)
            if len(ranked) < max(1, int(top_k)):
                seen_sources = {item.get("source_file") for item in candidates.values()}
                next_idx = max(candidates.keys(), default=-1) + 1
                min_score = float(ranked[-1]["relevance_score"]) if ranked else 0.5
                tail_offset = 0
                for tail_hit in hits:
                    if len(ranked) >= max(1, int(top_k)):
                        break
                    src = tail_hit.get("source_file")
                    if src in seen_sources:
                        continue
                    seen_sources.add(src)
                    tail_offset += 1
                    candidates[next_idx] = {**tail_hit, "candidate_index": next_idx}
                    ranked.append({"candidate_index": next_idx, "relevance_score": max(0.0, min_score - 1e-4 * tail_offset)})
                    next_idx += 1
            rejected = []
            bound_matches: list[dict[str, Any]] = []
            bound_refs: list[dict[str, Any]] = []
            seen_tokens: set[str] = set()
            for match in ranked:
                candidate = candidates[match["candidate_index"]]
                source = candidate["source_file"]
                try:
                    if not bound_matches:
                        cand_ref = bind_source(source)
                    else:
                        if len(bound_matches) >= max(1, int(top_k)):
                            break
                        binder = bind_alternative or (lambda src, _r: bind_source(src))
                        cand_ref = binder(source, len(bound_matches) + 1)
                except (FileNotFoundError, ValueError, KeyError, TypeError, AttributeError) as exc:
                    if not bound_matches:
                        rejected.append({**match, "source_file": source, "reason": str(exc)})
                    continue
                tok = str((cand_ref or {}).get("scene_token") or source)
                if tok in seen_tokens:
                    continue
                seen_tokens.add(tok)
                bound_matches.append(match)
                bound_refs.append(cand_ref)
                if len(bound_matches) >= max(1, int(top_k)):
                    break

            timings["scene_binding_seconds"] = round(time.perf_counter() - stage_start, 3)
            rerank_details["scene_binding_rejections"] = rejected
            if not bound_matches:
                _write_json(run_dir / RERANK_LOG, rerank_details)
                reason = f"; first rejection: {rejected[0]['reason']}" if rejected else ""
                raise ValueError(f"No scene binding could be resolved for the {len(ranked)} reranked local matches{reason}")

            winner_match = bound_matches[0]
            winner_cand = candidates[winner_match["candidate_index"]]
            best = {**winner_cand, "similarity_score": winner_match["relevance_score"]}
            scene_ref = bound_refs[0]
            if scene_summary_fn is not None and isinstance(scene_ref, dict):
                primary_summary = scene_summary_fn(str(scene_ref.get("scene_token") or ""))
            rerank_details["ranked_results"] = bound_matches

        stage_start = time.perf_counter()
        video_path = _export_reranked_hits(rerank_details, requirement, config, run_dir)
        timings["export_seconds"] = round(time.perf_counter() - stage_start, 3)

        if bind_source is not None and len(rerank_details["ranked_results"]) > 1:
            candidates = {item["candidate_index"]: item for item in rerank_details["candidates"]}
            for alt_rank, (match, alt_ref) in enumerate(zip(rerank_details["ranked_results"][1:], bound_refs[1:]), start=2):
                cand = candidates[match["candidate_index"]]
                alt_entry: dict[str, Any] = {
                    "rank": alt_rank,
                    "video_path": str(match.get("video_path") or video_path),
                    "match_score": round(float(match["relevance_score"]), 6),
                    "source_file": str(cand["source_file"]),
                    "source_segment": {key: float(cand[key]) for key in ("start_time", "end_time") if key in cand},
                    "scene_ref": alt_ref,
                }
                if scene_summary_fn is not None and isinstance(alt_ref, dict):
                    alt_summary = scene_summary_fn(str(alt_ref.get("scene_token") or ""))
                    if alt_summary is not None:
                        alt_entry["catalog_summary"] = alt_summary
                alternatives.append(alt_entry)

        _write_json(run_dir / RERANK_LOG, rerank_details)
        return _finish(
            requirement=requirement,
            run_dir=run_dir,
            mode=mode_label,
            hit=best,
            video_path=video_path,
            timings=timings,
            total_start=total_start,
            scene_ref=scene_ref,
            alternatives=alternatives,
            catalog_summary=primary_summary,
            retrieval_meta=retrieval_meta,
        )
    except Exception as exc:
        timings["total_seconds"] = round(time.perf_counter() - total_start, 3)
        _write_json(
            run_dir / RESULT_LOG,
            {
                "status": "error",
                "requirement": requirement,
                "run_dir": str(run_dir),
                "error": {
                    "type": exc.__class__.__name__,
                    "message": str(exc),
                },
                "timings": timings,
            },
        )
        raise


@runtime_task("sentry_video_search", "search_internet")
def search_internet(
    requirement: str,
    config: SearchConfig | None = None,
) -> VideoSearchResult:
    """Run internet retrieval explicitly, without searching the local index first."""
    config = config or SearchConfig()
    config = replace(config, input_dir=current_run("sentry_video_search").input, output_dir=current_run("sentry_video_search").output)
    return retrieve_video(requirement, replace(config, local_first=False))

@runtime_task("sentry_video_search", "retrieve_video")
def retrieve_video(
    requirement: str,
    config: SearchConfig | None = None,
) -> VideoSearchResult:
    """Retrieve one video clip matching a natural-language requirement.

    The service first searches the existing local index when ``local_first`` is
    enabled. If there is no confident local match, it performs internet
    retrieval, filtering, scene splitting and indexing, then searches only the
    scenes produced by the current run.
    """
    requirement = requirement.strip()
    if not requirement:
        raise ValueError("requirement must not be empty")
    _ensure_dashscope_key()

    config = config or SearchConfig()
    config = replace(config, input_dir=current_run("sentry_video_search").input, output_dir=current_run("sentry_video_search").output)
    config.validate()
    run_dir = _new_run_dir(config)
    timings: dict[str, float] = {}
    total_start = time.perf_counter()

    try:
        if config.local_first:
            stage_start = time.perf_counter()
            local_hits = _search_index(requirement, config)
            timings["00_local_search_seconds"] = round(
                time.perf_counter() - stage_start, 3
            )
            _write_json(
                run_dir / "00_local_search.json",
                {
                    "threshold": config.match_threshold,
                    "hits": local_hits,
                },
            )
            if (
                local_hits
                and float(local_hits[0]["similarity_score"]) >= config.match_threshold
            ):
                video_path = _trim_hit(local_hits[0], requirement, config)
                return _finish(
                    requirement=requirement,
                    run_dir=run_dir,
                    mode="local_hit",
                    hit=local_hits[0],
                    video_path=video_path,
                    timings=timings,
                    total_start=total_start,
                )

        stage_start = time.perf_counter()
        plan = generate_search_plan(requirement)
        timings["01_search_query_seconds"] = round(
            time.perf_counter() - stage_start, 3
        )
        _write_json(
            run_dir / SEARCH_PLAN_LOG,
            {"requirement": requirement, "search_plan": plan},
        )

        stage_start = time.perf_counter()
        retrieval = retrieve_from_plan(
            requirement,
            plan,
            RetrievalConfig(
                platform=config.platform,
                per_query=config.per_query,
                max_results=config.max_results,
                cookies_browser=config.cookies_browser,
            ),
        )
        timings["02_retrieval_seconds"] = round(
            time.perf_counter() - stage_start, 3
        )
        _write_json(
            run_dir / RETRIEVAL_LOG,
            {
                "requirement": requirement,
                "created_at": retrieval.get("created_at"),
                "search_plan": plan,
                "results": retrieval.get("results", {}),
            },
        )
        if _candidate_count(retrieval) == 0:
            raise RuntimeError("No video candidates were retrieved")

        stage_start = time.perf_counter()
        prefilter_rows = precheck_candidates(
            run_dir / RETRIEVAL_LOG,
            PrecheckConfig(
                platform=config.platform,
                limit=config.precheck_limit,
                sample_clips=config.sample_clips,
                cookies_browser=config.cookies_browser,
                preview_clip_dir=run_dir / "03_prefilter_clips",
                preview_frame_dir=run_dir / "03_prefilter_frames",
            ),
        )
        timings["03_prefilter_seconds"] = round(
            time.perf_counter() - stage_start, 3
        )
        _write_jsonl(run_dir / PREFILTER_LOG, prefilter_rows)
        if not any(row.get("accepted") for row in prefilter_rows):
            raise RuntimeError("No candidate passed the preview filter")

        stage_start = time.perf_counter()
        download_rows = download_candidates(
            run_dir / PREFILTER_LOG,
            DownloadConfig(
                output_dir=current_run("sentry_video_search").input / "downloads",
                limit=config.download_limit,
                cookies_browser=config.cookies_browser,
            ),
        )
        timings["04_download_seconds"] = round(
            time.perf_counter() - stage_start, 3
        )
        _write_jsonl(run_dir / DOWNLOAD_LOG, download_rows)
        downloaded = [
            Path(str(row["video_path"])).expanduser().resolve()
            for row in download_rows
            if row.get("downloaded") and row.get("video_path")
        ]
        if not downloaded:
            raise RuntimeError("All candidate video downloads failed")

        postfilter_rows: list[dict[str, Any]] = []
        scene_rows: list[dict[str, Any]] = []
        index_rows: list[dict[str, Any]] = []
        postfilter_seconds = 0.0
        scene_seconds = 0.0
        index_seconds = 0.0

        for video in downloaded:
            stage_start = time.perf_counter()
            source_video, postfilter_row = filter_one(
                video,
                PostFilterConfig(
                    library_dir=config.library_dir,
                    frames=config.frames,
                    min_confidence=config.min_confidence,
                    import_local=True,
                ),
            )
            postfilter_seconds += time.perf_counter() - stage_start
            postfilter_rows.append(postfilter_row)
            if not postfilter_row.get("accepted"):
                continue

            stage_start = time.perf_counter()
            scenes = split_scenes(
                source_video,
                SceneConfig(
                    output_dir=current_run("sentry_video_search").input / "downloads",
                    threshold=config.scene_threshold,
                ),
            )
            scene_seconds += time.perf_counter() - stage_start
            scene_rows.extend(scenes)

            stage_start = time.perf_counter()
            newly_indexed, elapsed_seconds = index_segments(
                scenes,
                IndexConfig(
                    runtime_home=config.runtime_home,
                    chunk_duration=config.chunk_duration,
                ),
            )
            index_seconds += time.perf_counter() - stage_start
            index_rows.append(
                {
                    "source_video": str(source_video),
                    "scene_count": len(scenes),
                    "newly_indexed_segments": newly_indexed,
                    "reported_index_seconds": elapsed_seconds,
                }
            )

        timings["05_postfilter_seconds"] = round(postfilter_seconds, 3)
        timings["06_scene_segmenter_seconds"] = round(scene_seconds, 3)
        timings["07_indexer_seconds"] = round(index_seconds, 3)
        _write_jsonl(run_dir / POSTFILTER_LOG, postfilter_rows)
        _write_jsonl(run_dir / SCENE_LOG, scene_rows)
        _write_jsonl(run_dir / INDEX_LOG, index_rows)

        current_scene_files = [
            str(Path(str(row["segment_video"])).expanduser().resolve())
            for row in scene_rows
            if row.get("segment_video")
        ]
        if not current_scene_files:
            raise RuntimeError("No downloaded video passed the full-video filter")

        stage_start = time.perf_counter()
        hits = _search_index(
            requirement,
            config,
            source_files=current_scene_files,
        )
        timings["08_search_results_seconds"] = round(
            time.perf_counter() - stage_start, 3
        )
        _write_json(
            run_dir / SEARCH_RESULTS_LOG,
            {
                "threshold": config.match_threshold,
                "source_files": current_scene_files,
                "hits": hits,
            },
        )
        if not hits:
            raise RuntimeError("No indexed scene matched the requirement")
        if float(hits[0]["similarity_score"]) < config.match_threshold:
            raise RuntimeError(
                "Best scene match score "
                f"{float(hits[0]['similarity_score']):.3f} is below "
                f"threshold {config.match_threshold:.3f}"
            )

        video_path = _trim_hit(hits[0], requirement, config)
        return _finish(
            requirement=requirement,
            run_dir=run_dir,
            mode="internet_retrieval",
            hit=hits[0],
            video_path=video_path,
            timings=timings,
            total_start=total_start,
        )
    except Exception as exc:
        timings["total_seconds"] = round(time.perf_counter() - total_start, 3)
        _write_json(
            run_dir / RESULT_LOG,
            {
                "status": "error",
                "requirement": requirement,
                "run_dir": str(run_dir),
                "error": {
                    "type": exc.__class__.__name__,
                    "message": str(exc),
                },
                "timings": timings,
            },
        )
        raise
