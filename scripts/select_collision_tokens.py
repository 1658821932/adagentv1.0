#!/usr/bin/env python3
"""Deterministic (zero-LLM) pre-screener & balanced ordering of failure source tokens.

Reads official WorldEngine PDM metrics (``all_scenes_pdm_averages_*.csv``), excludes
pure ego-only road departures (``drivable_area_compliance < 1`` with no collision) and
early collisions (``first_violation_step < min_violation_step``), optionally enriches
each candidate with deterministic ``failure_facts`` (target class, collision driver,
relative heading bucket, ego maneuver, map location) to drop non-vehicle targets, and
interleaves tokens round-robin across ``(conflict_bucket, map_location)`` so every wave
has diverse cities and road/interaction types without fighting over the same base scenes.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.pdm_scores import score_file as resolve_score_file
from common.scene_catalog import infer_conflict_role
from mcp_servers.worldengine_failure_analysis.adapter.service import (
    failure_facts,
    resolve_simulation,
)

VEHICLE_CLASSES = frozenset({
    "car",
    "vehicle",
    "bus",
    "truck",
    "van",
    "trailer",
    "construction_vehicle",
    "emergency_vehicle",
    "large_vehicle",
    "suv",
    "pickup",
    "czone_sign",  # excluded below unless explicitly listed; kept out via explicit non-vehicle set
}) - {"czone_sign"}


def _safe_float(raw: Any, default: float | None = None) -> float | None:
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def load_map_lookup(scenes_csv: Path | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if scenes_csv is None or not scenes_csv.is_file():
        return out
    with scenes_csv.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            sid = (row.get("scene_id") or row.get("token") or "").strip()
            if not sid:
                continue
            tok = sid.split("-")[-1]
            mp = (row.get("map") or row.get("map_location") or "").strip()
            if mp:
                out[tok] = mp
    return out


def classify_target_is_vehicle(target_class: str | None, failure_driver: str | None) -> bool:
    drv = (failure_driver or "").strip().lower()
    cls = (target_class or "").strip().lower()
    if drv == "collision_with_vehicle":
        return True
    if drv and drv not in ("", "unknown") and "vehicle" not in drv and cls not in VEHICLE_CLASSES:
        return False
    if not cls or cls == "unknown":
        return True
    if cls in VEHICLE_CLASSES:
        return True
    if any(k in cls for k in ("car", "bus", "truck", "van", "vehicle")):
        return True
    return False


def interleave_balanced(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Round-robin interleave across (conflict_role, map_location) buckets for wave diversity.

    Prioritizes larger maps/roles evenly while avoiding placing consecutive tokens from the
    same (conflict_role, map_location) or same map_location back-to-back whenever possible.
    """
    if len(entries) <= 1:
        return list(entries)

    buckets: dict[tuple[str, str], deque[dict[str, Any]]] = defaultdict(deque)
    # Deterministic inner sort: prefer mid-horizon collisions (vstep ~ 7-9), then lower score, then token.
    ordered = sorted(
        entries,
        key=lambda e: (
            abs((e.get("first_violation_step") if e.get("first_violation_step") is not None else 8.0) - 8.0),
            float(e.get("score") if e.get("score") is not None else 1.0),
            str(e.get("token") or ""),
        ),
    )
    for item in ordered:
        key = (
            str(item.get("conflict_role") or "unknown"),
            str(item.get("map_location") or "unknown"),
        )
        buckets[key].append(item)

    result: list[dict[str, Any]] = []
    last_role: str | None = None
    last_map: str | None = None
    while True:
        non_empty = [k for k, dq in buckets.items() if dq]
        if not non_empty:
            break
        # Prefer differing in BOTH role and map, then differing in role, then map, then largest remaining bucket.
        non_empty.sort(
            key=lambda k: (
                0 if (k[0] != last_role and k[1] != last_map) else (
                    1 if k[0] != last_role else (2 if k[1] != last_map else 3)
                ),
                -len(buckets[k]),
                k[0],
                k[1],
            )
        )
        chosen = non_empty[0]
        item = buckets[chosen].popleft()
        result.append(item)
        last_role, last_map = chosen
    return result


def _pick_primary_nearby_vehicle(facts: dict[str, Any]) -> dict[str, Any]:
    nearby = facts.get("nearby_vehicles")
    if not isinstance(nearby, list) or not nearby:
        return {}
    valid = [item for item in nearby if isinstance(item, dict)]
    if not valid:
        return {}
    return min(
        valid,
        key=lambda item: (
            float(item["violation_distance_m"]) if isinstance(item.get("violation_distance_m"), (int, float)) else float("inf"),
            float(item["min_distance_m"]) if isinstance(item.get("min_distance_m"), (int, float)) else float("inf"),
        ),
    )


def _unlink_temp_fact_artifact(raw_path: Any) -> None:
    if not raw_path:
        return
    try:
        p = Path(str(raw_path))
        if p.name.startswith("tool01-") and p.is_file():
            p.unlink()
    except OSError:
        pass


def _extract_fact_metadata(facts: dict[str, Any], sfacts: dict[str, Any] | None = None) -> dict[str, Any]:
    sf = sfacts if isinstance(sfacts, dict) else {}
    primary_nearby = _pick_primary_nearby_vehicle(facts) or _pick_primary_nearby_vehicle(sf)
    target_obj = (
        facts.get("collision_target")
        or facts.get("selected_vehicle")
        or sf.get("collision_target")
        or sf.get("other")
        or facts.get("other")
        or primary_nearby
        or {}
    )
    if not isinstance(target_obj, dict):
        target_obj = {}
    target_class = (
        facts.get("target_class")
        or (facts.get("collision") or {}).get("target_class")
        or target_obj.get("class")
        or target_obj.get("label")
        or target_obj.get("category")
        or (facts.get("failure") or {}).get("target_class")
        or primary_nearby.get("label")
    )
    size_m = target_obj.get("size_m") or primary_nearby.get("size_m")
    if (not target_class or str(target_class).strip().lower() == "vehicle") and isinstance(size_m, list) and size_m:
        try:
            target_class = "bus" if float(size_m[0]) >= 6.5 else "car"
        except (TypeError, ValueError):
            pass
    failure_driver = (
        facts.get("failure_driver")
        or (facts.get("failure") or {}).get("failure_driver")
        or sf.get("failure_driver")
    )
    if not failure_driver and target_class:
        failure_driver = (
            "collision_with_vehicle"
            if classify_target_is_vehicle(str(target_class), None)
            else "collision_non_vehicle"
        )
    outcome = facts.get("outcome") or (facts.get("failure") or {}).get("outcome") or facts.get("failure_type")
    map_ctx = facts.get("map_context") or sf.get("map_context") or (facts.get("failure") or {}).get("map_context")
    map_loc = facts.get("map_location") or sf.get("map_location")
    kin = facts.get("kinematics") if isinstance(facts.get("kinematics"), dict) else {}
    other_kin: dict[str, Any] = {}
    if isinstance(kin.get("other"), dict):
        other_kin = dict(kin["other"])
    elif isinstance(sf.get("other"), dict):
        other_kin = dict(sf["other"])
    elif isinstance(facts.get("other"), dict):
        other_kin = dict(facts["other"])
    elif primary_nearby:
        if isinstance(primary_nearby.get("kinematics"), dict):
            other_kin.update(primary_nearby["kinematics"])
        for rel_key in (
            "relative_heading_at_violation_deg",
            "rel_lon_at_start_m",
            "rel_lat_at_start_m",
            "rel_lon_at_violation_m",
            "rel_lat_at_violation_m",
            "violation_distance_m",
            "min_distance_m",
            "size_m",
        ):
            if primary_nearby.get(rel_key) is not None and rel_key not in other_kin:
                other_kin[rel_key] = primary_nearby[rel_key]
    ego_kin = (
        kin.get("ego")
        if isinstance(kin.get("ego"), dict)
        else (
            facts.get("ego_kinematics")
            if isinstance(facts.get("ego_kinematics"), dict)
            else (
                sf.get("ego_kinematics")
                if isinstance(sf.get("ego_kinematics"), dict)
                else (sf.get("ego") if isinstance(sf.get("ego"), dict) else (facts.get("ego") if isinstance(facts.get("ego"), dict) else {}))
            )
        )
    )
    if "relative_heading_at_violation_deg" not in other_kin and sf.get("relative_heading_deg") is not None:
        other_kin = {**other_kin, "relative_heading_at_violation_deg": sf.get("relative_heading_deg")}

    synth_t1 = {
        "failure": {
            "outcome": outcome or "collision",
            "failure_driver": failure_driver or "collision_with_vehicle",
            "target_class": target_class or "car",
            "map_context": map_ctx or "",
            "summary": str(facts.get("summary") or sf.get("summary") or ""),
            "other_behavior": str(facts.get("other_behavior") or sf.get("relation") or ""),
        },
        "kinematics": {
            "ego": ego_kin or {},
            "other": other_kin or {},
        },
    }
    role = infer_conflict_role(synth_t1) or str(sf.get("interaction_type") or sf.get("relation") or "collision")
    return {
        "target_class": str(target_class).strip() if target_class else None,
        "failure_driver": str(failure_driver).strip() if failure_driver else None,
        "outcome": str(outcome).strip() if outcome else None,
        "map_context": str(map_ctx).strip() if map_ctx else None,
        "map_location_fact": str(map_loc).strip() if map_loc else None,
        "conflict_role": role,
        "other_is_stationary": other_kin.get("is_stationary") if isinstance(other_kin, dict) else None,
        "rel_heading_deg": other_kin.get("relative_heading_at_violation_deg") if isinstance(other_kin, dict) else None,
        "target_size_m": list(size_m) if isinstance(size_m, list) else None,
        "target_violation_distance_m": (
            primary_nearby.get("violation_distance_m")
            if primary_nearby
            else other_kin.get("violation_distance_m")
        ),
    }


def select_collision_tokens(
    *,
    simulation: str,
    scores_csv: Path | None = None,
    scenes_csv: Path | None = None,
    pdm_threshold: float = 0.5,
    min_violation_step: float = 6.0,
    include_ttc_failures: bool = False,
    include_non_vehicle: bool = False,
    inspect_facts: bool = True,
    max_workers: int = 6,
    exclude_source_tokens: set[str] | None = None,
) -> dict[str, Any]:
    archive_dir: Path | None = None
    if scores_csv is None:
        archive_dir = resolve_simulation(simulation)
        csv_path = resolve_score_file(archive_dir)
    else:
        csv_path = Path(scores_csv).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"PDM scores CSV not found: {csv_path}")

    default_scenes = PROJECT_ROOT / "data" / "navtest_failures" / "scenes.csv"
    map_lookup = load_map_lookup(scenes_csv if scenes_csv is not None else default_scenes)
    excluded_src = {t.strip().split("-")[-1] for t in (exclude_source_tokens or set()) if t and t.strip()}

    raw_rows: list[dict[str, str]] = []
    with csv_path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            tok_full = (row.get("token") or "").strip()
            if not tok_full or tok_full == "overall_average":
                continue
            raw_rows.append(row)

    candidates: list[dict[str, Any]] = []
    filtered_out: list[dict[str, Any]] = []
    for row in raw_rows:
        tok_full = row["token"].strip()
        tok = tok_full.split("-")[-1]
        score = _safe_float(row.get("score"))
        coll = _safe_float(row.get("no_at_fault_collisions"), 1.0)
        dac = _safe_float(row.get("drivable_area_compliance"), 1.0)
        ttc = _safe_float(row.get("time_to_collision_within_bound"), 1.0)
        prog = _safe_float(row.get("ego_progress"))
        vstep = _safe_float(row.get("first_violation_step"))
        mp = map_lookup.get(tok, "unknown")

        base_entry = {
            "token": tok,
            "full_token": tok_full,
            "score": score,
            "no_at_fault_collisions": coll,
            "drivable_area_compliance": dac,
            "time_to_collision_within_bound": ttc,
            "ego_progress": prog,
            "first_violation_step": vstep,
            "map_location": mp,
            "conflict_role": "collision" if (coll is not None and coll < 1.0) else "ttc_near_miss",
        }
        if tok in excluded_src:
            filtered_out.append({**base_entry, "drop_reason": "explicitly_excluded"})
            continue
        if score is None or score >= pdm_threshold:
            continue
        is_coll = coll is not None and coll < 1.0
        is_ttc = include_ttc_failures and (ttc is not None and ttc < 1.0) and (dac is None or dac >= 1.0)
        if not (is_coll or is_ttc):
            reason = "ego_only_offroad" if (dac is not None and dac < 1.0) else "non_collision_low_score"
            filtered_out.append({**base_entry, "drop_reason": reason})
            continue
        if is_coll and vstep is not None and vstep < min_violation_step:
            filtered_out.append({
                **base_entry,
                "drop_reason": f"early_violation_step_{vstep:g}_lt_{min_violation_step:g}",
            })
            continue
        candidates.append(base_entry)

    if inspect_facts and candidates:
        def _probe(entry: dict[str, Any]) -> tuple[str, dict[str, Any] | None, str | None]:
            try:
                facts = failure_facts(entry["token"], simulation)
                if isinstance(facts, dict):
                    _unlink_temp_fact_artifact(facts.get("trajectories_path"))
                    _unlink_temp_fact_artifact(facts.get("bev_image"))
                return entry["token"], facts, None
            except Exception as exc:
                return entry["token"], None, f"{type(exc).__name__}: {str(exc)[:180]}"

        fact_map: dict[str, tuple[dict[str, Any] | None, str | None]] = {}
        with ThreadPoolExecutor(max_workers=max(1, min(int(max_workers), len(candidates)))) as pool:
            futs = [pool.submit(_probe, entry) for entry in candidates]
            for fut in as_completed(futs):
                tok, facts, err = fut.result()
                fact_map[tok] = (facts, err)

        kept_after_facts: list[dict[str, Any]] = []
        for entry in candidates:
            facts, err = fact_map.get(entry["token"], (None, None))
            if facts is None:
                entry["fact_probe_error"] = err
                kept_after_facts.append(entry)
                continue
            meta = _extract_fact_metadata(facts)
            if meta.get("map_location_fact") and entry["map_location"] == "unknown":
                entry["map_location"] = meta["map_location_fact"]
            entry.update({k: v for k, v in meta.items() if k != "map_location_fact"})
            is_veh = classify_target_is_vehicle(meta.get("target_class"), meta.get("failure_driver"))
            vdist = meta.get("target_violation_distance_m")
            if not include_non_vehicle and isinstance(vdist, (int, float)) and float(vdist) > 2.0:
                filtered_out.append({
                    **entry,
                    "drop_reason": "non_vehicle_target:no_nearby_vehicle_at_violation",
                })
                continue
            if not include_non_vehicle and not is_veh:
                filtered_out.append({
                    **entry,
                    "drop_reason": f"non_vehicle_target:{meta.get('target_class') or meta.get('failure_driver')}",
                })
                continue
            kept_after_facts.append(entry)
        candidates = kept_after_facts

    balanced = interleave_balanced(candidates)

    role_counts: dict[str, int] = defaultdict(int)
    map_counts: dict[str, int] = defaultdict(int)
    class_counts: dict[str, int] = defaultdict(int)
    drop_counts: dict[str, int] = defaultdict(int)
    for item in balanced:
        role_counts[str(item.get("conflict_role") or "unknown")] += 1
        map_counts[str(item.get("map_location") or "unknown")] += 1
        class_counts[str(item.get("target_class") or "unknown")] += 1
    for item in filtered_out:
        drop_counts[str(item.get("drop_reason") or "unknown")] += 1

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "simulation": simulation,
        "scores_csv": str(csv_path),
        "pdm_threshold": pdm_threshold,
        "min_violation_step": min_violation_step,
        "include_ttc_failures": include_ttc_failures,
        "include_non_vehicle": include_non_vehicle,
        "total_archive_scenes": len(raw_rows),
        "selected_count": len(balanced),
        "filtered_out_pdm_failures": len(filtered_out),
        "counts_by_role": dict(sorted(role_counts.items())),
        "counts_by_map": dict(sorted(map_counts.items())),
        "counts_by_target_class": dict(sorted(class_counts.items())),
        "drop_reasons": dict(sorted(drop_counts.items())),
        "tokens": [item["token"] for item in balanced],
        "selected": balanced,
        "filtered_out": filtered_out,
    }


def write_whitelist_outputs(report: dict[str, Any], *, out_txt: Path, out_json: Path | None = None) -> None:
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Collision source token whitelist generated at {report['generated_at']}",
        f"# simulation={report['simulation']} selected={report['selected_count']} pdm<{report['pdm_threshold']} vstep>={report['min_violation_step']}",
        f"# roles={json.dumps(report['counts_by_role'], ensure_ascii=False)} maps={json.dumps(report['counts_by_map'], ensure_ascii=False)}",
    ]
    for idx, item in enumerate(report["selected"], start=1):
        vstep = item.get("first_violation_step")
        vstr = f"{vstep:g}" if vstep is not None else "-"
        lines.append(
            f"# {idx:02d}. role={item.get('conflict_role') or '?'} class={item.get('target_class') or '?'} "
            f"map={item.get('map_location') or '?'} score={item.get('score')} coll={item.get('no_at_fault_collisions')} vstep={vstr}"
        )
        lines.append(item["token"])
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation", default="e2e_vadv2_50pct_fullR_bev/navtest_failures_R_complete")
    parser.add_argument("--scores-csv", default=None)
    parser.add_argument("--scenes-csv", default=None)
    parser.add_argument("--pdm-threshold", type=float, default=0.5)
    parser.add_argument("--min-violation-step", type=float, default=6.0)
    parser.add_argument("--include-ttc-failures", action="store_true")
    parser.add_argument("--include-non-vehicle", action="store_true")
    parser.add_argument("--no-facts", action="store_true", help="Skip deterministic failure_facts pickle inspection.")
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--exclude-tokens", nargs="*", default=[])
    parser.add_argument(
        "--out-txt",
        default=str(PROJECT_ROOT / "outputs" / "scaling_loop_v2" / "collision_tokens_whitelist.txt"),
    )
    parser.add_argument(
        "--out-json",
        default=str(PROJECT_ROOT / "outputs" / "scaling_loop_v2" / "collision_tokens_whitelist.json"),
    )
    args = parser.parse_args()

    report = select_collision_tokens(
        simulation=args.simulation,
        scores_csv=Path(args.scores_csv) if args.scores_csv else None,
        scenes_csv=Path(args.scenes_csv) if args.scenes_csv else None,
        pdm_threshold=args.pdm_threshold,
        min_violation_step=args.min_violation_step,
        include_ttc_failures=args.include_ttc_failures,
        include_non_vehicle=args.include_non_vehicle,
        inspect_facts=not args.no_facts,
        max_workers=args.max_workers,
        exclude_source_tokens=set(args.exclude_tokens),
    )
    out_txt = Path(args.out_txt)
    out_json = Path(args.out_json) if args.out_json else None
    write_whitelist_outputs(report, out_txt=out_txt, out_json=out_json)
    print(json.dumps({
        "selected_count": report["selected_count"],
        "filtered_out_pdm_failures": report["filtered_out_pdm_failures"],
        "counts_by_role": report["counts_by_role"],
        "counts_by_map": report["counts_by_map"],
        "counts_by_target_class": report["counts_by_target_class"],
        "drop_reasons": report["drop_reasons"],
        "out_txt": str(out_txt),
        "out_json": str(out_json) if out_json else None,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
