#!/usr/bin/env python3
"""Read-only backfill & inspection CLI for Phase-1 deterministic trajectory memory.

Scans archived ``outputs/trajectory_pipeline/<batch>/pipeline_summary.json`` directories
(plus matching Tool 05 runtime runs for spawn / auto-snap / delivered speed / continuation
telemetry) and populates ``outputs/retrieval_index/trajectory_memory.json`` idempotently.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.scene_catalog import derive_query_profile
from common.scene_experience import current_policy_version
from common.trajectory_memory import (
    DEFAULT_MEMORY_PATH,
    load_memory,
    record_attack_episode,
    summarize_vocab_escape_corridor,
)


def _index_tool05_runs(runtime_root: Path, *, min_prefix: str = "run_20261205_17") -> dict[tuple[str, str], list[Path]]:
    """Index Tool 05 run dirs by (base_scene_token, scenario_pkl_or_empty) without broad rglob."""
    by_base: dict[tuple[str, str], list[Path]] = {}
    if not runtime_root.is_dir():
        return by_base
    for name in sorted(os.listdir(runtime_root)):
        if not name.startswith("run_") or name < min_prefix:
            continue
        rp = runtime_root / name
        req_p = rp / "input" / "stage_request.json"
        if not req_p.is_file():
            continue
        try:
            args = (json.loads(req_p.read_text(encoding="utf-8")) or {}).get("arguments") or {}
            btok = str((args.get("scene_ref") or {}).get("scene_token") or "").strip().split("-")[-1]
            if not btok:
                continue
            is_refine = "1" if isinstance(args.get("revision_feedback"), dict) else "0"
            by_base.setdefault((btok, is_refine), []).append(rp)
        except (OSError, json.JSONDecodeError):
            continue
    return by_base


def _pick_t5_run_dir(
    index: dict[tuple[str, str], list[Path]],
    base_token: str,
    attempt: int,
    *,
    scenario_pkl: str | None = None,
    event_epoch: float | None = None,
) -> Path | None:
    if scenario_pkl:
        sp = Path(scenario_pkl)
        # .../mcp_servers/scene_editing/runtime/run_xxx/output/native_attack/all_scenarios.pkl
        for parent in sp.parents:
            if parent.name.startswith("run_") and (parent / "input" / "stage_request.json").is_file():
                return parent
    cands = index.get((base_token, "1" if attempt > 0 else "0")) or []
    if not cands:
        return None
    if event_epoch is None or len(cands) == 1:
        return cands[-1]
    best = None
    best_diff = float("inf")
    for rp in cands:
        resp = rp / "logs" / "stage_response.json"
        ref = resp if resp.is_file() else (rp / "input" / "stage_request.json")
        try:
            diff = abs(ref.stat().st_mtime - event_epoch)
        except OSError:
            continue
        if diff < best_diff:
            best_diff = diff
            best = rp
    return best if best_diff <= 1800.0 else None


def _parse_iso_epoch(raw: str | None) -> float | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return dt.timestamp()
    except ValueError:
        return None


def backfill_batch(
    batch_dir: Path,
    *,
    t5_index: dict[tuple[str, str], list[Path]],
    out_path: Path,
    policy_version: str,
    compute_escape_corridor: bool = True,
) -> int:
    sp = batch_dir / "pipeline_summary.json"
    if not sp.is_file():
        return 0
    summary = json.loads(sp.read_text(encoding="utf-8"))
    batch_id = batch_dir.name
    started_epoch = _parse_iso_epoch(summary.get("started_at"))
    threshold = float(summary.get("pdm_threshold") or 0.5)
    min_vstep = float(summary.get("min_violation_step") or 6.0)

    # Load per-source Tool 01 results & query profiles
    t1_map: dict[str, dict[str, Any]] = {}
    qp_map: dict[str, dict[str, Any]] = {}
    for tok in summary.get("source_tokens") or ():
        t1_p = batch_dir / tok / "tool01_result.json"
        if t1_p.is_file():
            try:
                t1_env = json.loads(t1_p.read_text(encoding="utf-8"))
                t1_map[tok] = t1_env.get("result") or {}
                qp_map[tok] = derive_query_profile(t1_env)
            except (OSError, json.JSONDecodeError, ValueError):
                pass

    verified_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    for rec in summary.get("verified_trajectories") or ():
        if isinstance(rec, dict):
            verified_by_key[(
                str(rec.get("source_token") or ""),
                str(rec.get("base_scene_token") or ""),
                int(rec.get("attempt") or 0),
            )] = rec

    written = 0
    for ev in summary.get("timeline_events") or ():
        if not isinstance(ev, dict):
            continue
        stg = ev.get("stage")
        if stg not in ("trajectory_verified", "tool06_rejected", "tool05_failed"):
            continue
        src = str(ev.get("source_token") or "")
        btok = str(ev.get("base_token") or "")
        if not src or not btok:
            continue
        att = int(ev.get("attempt") or 0)
        t_s = float(ev.get("t_s") or 0.0)
        ev_epoch = (started_epoch + t_s) if started_epoch is not None else None
        ev_iso = (
            datetime.fromtimestamp(ev_epoch, tz=timezone.utc).isoformat()
            if ev_epoch is not None
            else summary.get("started_at")
        )
        t1_res = t1_map.get(src)
        qp = qp_map.get(src) or {}
        cand_info = ((summary.get("per_token") or {}).get(src) or {}).get("candidates", {}).get(btok) or {}

        if stg == "trajectory_verified":
            vrec = verified_by_key.get((src, btok, att)) or {}
            t5_dir = _pick_t5_run_dir(t5_index, btok, att, scenario_pkl=vrec.get("scenario_pkl"), event_epoch=ev_epoch)
            extra: dict[str, Any] = {}
            rlft = vrec.get("rlft_training_data") if isinstance(vrec.get("rlft_training_data"), dict) else {}
            if compute_escape_corridor and rlft:
                esc = summarize_vocab_escape_corridor(
                    rollout_dir=rlft.get("rollout_dir"),
                    vocab_path=rlft.get("vocab_path"),
                    max_safe_vocab_count=vrec.get("max_safe_vocab_count"),
                )
                if esc:
                    extra["escape_corridor"] = esc
            # Read official subscores from Tool 06 CSV if available
            coll_s = dac_s = ttc_s = prog_s = None
            t6_dir = vrec.get("tool06_result_dir")
            if isinstance(t6_dir, str) and Path(t6_dir).is_dir():
                for csv_p in sorted((Path(t6_dir) / "WE_output" / "openscene_format").glob("all_scenes_pdm_averages_*.csv")):
                    try:
                        import csv
                        with csv_p.open(newline="", encoding="utf-8") as fh:
                            for row in csv.DictReader(fh):
                                if str(row.get("token") or "").split("-")[-1] == btok:
                                    coll_s = float(row["no_at_fault_collisions"]) if row.get("no_at_fault_collisions") else None
                                    dac_s = float(row["drivable_area_compliance"]) if row.get("drivable_area_compliance") else None
                                    ttc_s = float(row["time_to_collision_within_bound"]) if row.get("time_to_collision_within_bound") else None
                                    prog_s = float(row["ego_progress"]) if row.get("ego_progress") else None
                                    break
                    except (OSError, ValueError):
                        pass
            record_attack_episode(
                source_token=src,
                base_scene_token=btok,
                stage="tool06",
                attempt=att,
                query_profile=qp,
                operation=vrec.get("operation"),
                run_id=batch_id,
                accepted=True,
                pdm_score=ev.get("pdm_score"),
                collision_score=coll_s,
                dac_score=dac_s,
                ttc_score=ttc_s,
                ego_progress=prog_s,
                first_violation_step=ev.get("first_violation_step"),
                solvable=True,
                max_safe_vocab_count=ev.get("max_safe_vocab_count"),
                threshold=threshold,
                min_violation_step=min_vstep,
                t5_run_dir=t5_dir,
                t1_result=t1_res,
                extra_metrics=extra,
                timestamp=ev_iso,
                policy_version=policy_version,
                path=out_path,
            )
            written += 1
        elif stg == "tool06_rejected":
            t5_dir = _pick_t5_run_dir(t5_index, btok, att, event_epoch=ev_epoch)
            # Recover revision evidence (ego_speed_mps, min_target_clearance_m) from attempt+1 request if present!
            extra_r: dict[str, Any] = {}
            next_t5 = _pick_t5_run_dir(t5_index, btok, att + 1, event_epoch=ev_epoch)
            if next_t5 is not None and (next_t5 / "input" / "stage_request.json").is_file():
                try:
                    nargs = (json.loads((next_t5 / "input" / "stage_request.json").read_text(encoding="utf-8")) or {}).get("arguments") or {}
                    rev_ev = ((nargs.get("revision_feedback") or {}).get("evidence")) or {}
                    if rev_ev.get("pdm_score") is not None and ev.get("pdm_score") is not None:
                        if abs(float(rev_ev["pdm_score"]) - float(ev["pdm_score"])) < 1e-3:
                            for ek_src, ek_dst in (
                                ("ego_speed_mps", "ego_init_speed_mps"),
                                ("min_target_clearance_m", "min_target_clearance_m"),
                                ("closest_approach_time_s", "closest_time_s"),
                                ("target_forward_m", "target_forward_m"),
                                ("target_left_m", "target_left_m"),
                                ("stopped_detected", "ego_stopped_detected"),
                            ):
                                if rev_ev.get(ek_src) is not None:
                                    extra_r[ek_dst] = rev_ev[ek_src]
                except (OSError, json.JSONDecodeError, ValueError):
                    pass
            record_attack_episode(
                source_token=src,
                base_scene_token=btok,
                stage="tool06",
                attempt=att,
                query_profile=qp,
                run_id=batch_id,
                accepted=False,
                pdm_score=ev.get("pdm_score"),
                first_violation_step=ev.get("first_violation_step"),
                solvable=ev.get("solvable"),
                threshold=threshold,
                min_violation_step=min_vstep,
                t5_run_dir=t5_dir,
                t1_result=t1_res,
                extra_metrics=extra_r,
                timestamp=ev_iso,
                policy_version=policy_version,
                path=out_path,
            )
            written += 1
        else:
            t5_dir = _pick_t5_run_dir(t5_index, btok, att, event_epoch=ev_epoch)
            record_attack_episode(
                source_token=src,
                base_scene_token=btok,
                stage="tool05",
                attempt=att,
                query_profile=qp,
                run_id=batch_id,
                accepted=False,
                stop_reason=ev.get("stop_reason"),
                reason=cand_info.get("tool05_error"),
                t5_run_dir=t5_dir,
                t1_result=t1_res,
                timestamp=ev_iso,
                policy_version=policy_version,
                path=out_path,
            )
            written += 1
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batches",
        nargs="*",
        default=[
            "outputs/trajectory_pipeline/batch_2tokens_20261205T170712Z",
            "outputs/trajectory_pipeline/batch_2tokens_20261206T034056Z",
            "outputs/trajectory_pipeline/batch_4tokens_stage11_20261206T0556Z",
        ],
    )
    parser.add_argument("--out", default=str(DEFAULT_MEMORY_PATH))
    parser.add_argument("--policy-version", default=current_policy_version())
    parser.add_argument("--no-escape-corridor", action="store_true")
    parser.add_argument("--reset", action="store_true", help="Remove existing output memory file before backfilling.")
    args = parser.parse_args()

    out_path = Path(args.out).expanduser()
    if args.reset and out_path.is_file():
        out_path.unlink()
    t5_index = _index_tool05_runs(PROJECT_ROOT / "mcp_servers" / "scene_editing" / "runtime")
    total_written = 0
    for raw in args.batches:
        bdir = Path(raw)
        if not bdir.is_absolute():
            bdir = PROJECT_ROOT / bdir
        n = backfill_batch(
            bdir,
            t5_index=t5_index,
            out_path=out_path,
            policy_version=args.policy_version,
            compute_escape_corridor=not args.no_escape_corridor,
        )
        print(f"[backfill] {bdir.name}: {n} episodes")
        total_written += n

    mem = load_memory(out_path)
    print(json.dumps({
        "out": str(out_path),
        "policy_version": mem["policy_version"],
        "total_episodes": len(mem["episodes"]),
        "sources": len(mem["by_source_token"]),
        "role_geometries": len(mem["by_role_geometry"]),
        "base_scenes": len(mem["by_base_scene"]),
        "by_source_summary": {
            k: {
                "role": v["conflict_role"],
                "map": v["map_context"],
                "verified": v["verified_count"],
                "episodes": v["episode_count"],
                "timeouts": v["transient_timeouts"],
                "outcomes": v["outcome_counts"],
                "rec_a0_ego_v": v["recommended_a0_ego_speed_mps"],
                "clamp_refine": v["clamp_refine_step"],
                "t04_hints": [h["text"] for h in v["tool04_hints"]],
                "t05_hints": [h["text"] for h in v["tool05_hints"]],
            }
            for k, v in mem["by_source_token"].items()
        },
        "by_role_geometry_summary": {
            k: {
                "verified": v["verified_count"],
                "episodes": v["attack_episodes"],
                "median_vstep": v["verified_median_vstep"],
                "median_safe_vocab": v["verified_median_safe_vocab"],
                "escape_modes": v["dominant_escape_modes"],
                "overshoot": v["overshoot_count"],
                "snap_verified": v["snap_verified_count"],
                "cont_verified": v["continuation_verified_count"],
            }
            for k, v in mem["by_role_geometry"].items()
        },
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
