#!/usr/bin/env python3
"""Zero-token Tool 06/07 recovery for completed Tool 05 runtime runs whose wave hit error_tool06.

Deterministically joins completed `mcp_servers/scene_editing/runtime/run_*` directories back to
their `(wave_index, source_token, base_token, branch_id, rank)` entry in `wave_XX/pipeline_summary.json`,
executes WorldEngine Tool 06 + Tool 07 without spending any LLM API tokens, atomically updates
`wave_XX/pipeline_summary.json`, `relay_manifest.json`, `trajectory_memory.json`, and `used_base_scenes.json`,
and incrementally exports the H.264 HTML gallery (`gallery/index.html`).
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

from common.scene_experience import derive_query_profile, record_success
from common.scene_pool import get_pdm_failure_threshold, record_used_scene_token
from common.trajectory_memory import record_attack_episode
from scripts.run_trajectory_pipeline import (
    _atomic_write_json,
    _call_tool06,
    _call_tool07,
    _check_target_interaction_relevance,
    _extract_t6_metrics,
    classify_pdm_tier,
    prewarm,
)


def _parse_iso_ts(val: str | None) -> float | None:
    if not val:
        return None
    try:
        return datetime.fromisoformat(val.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def discover_recoverable_items(relay_dir: Path) -> list[dict[str, Any]]:
    manifest_p = relay_dir / "relay_manifest.json"
    try:
        prewarm.start(tool06_workers=1)
    except Exception:
        pass
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    t_relay_start = (_parse_iso_ts(manifest.get("started_at")) or 0.0) - 5.0

    # Map retrieval manifest_path -> (wave_idx, source_token) from wave_XX/<src>/tool03_round*.json
    manifest_to_src: dict[str, tuple[int, str]] = {}
    wave_error_slots: list[dict[str, Any]] = []

    for wdir in sorted(relay_dir.glob("wave_*")):
        if not wdir.is_dir():
            continue
        try:
            w_idx = int(wdir.name.split("_")[-1])
        except ValueError:
            continue
        sum_p = wdir / "pipeline_summary.json"
        if not sum_p.is_file():
            continue
        w_sum = json.loads(sum_p.read_text(encoding="utf-8"))
        w_start_ts = _parse_iso_ts(w_sum.get("started_at")) or t_relay_start

        # Index tool03 scene_binding manifest paths for exact source_token attribution
        for t3_file in sorted(wdir.glob("*/tool03_round*.json")):
            src_tok = t3_file.parent.name
            try:
                t3_d = json.loads(t3_file.read_text(encoding="utf-8"))
                res = t3_d.get("result") or {}
                refs = [res.get("scene_ref")] + [a.get("scene_ref") for a in (res.get("alternatives") or []) if isinstance(a, dict)]
                for ref in refs:
                    if isinstance(ref, dict) and ref.get("manifest_path"):
                        manifest_to_src[str(ref["manifest_path"])] = (w_idx, src_tok)
            except Exception:
                pass

        # Collect tool05_completed timestamps per (src, base, branch_id)
        ev_ts_map: dict[tuple[str, str, str], float] = {}
        for ev in w_sum.get("timeline_events") or []:
            if ev.get("stage") == "tool05_completed":
                k = (str(ev.get("source_token") or ""), str(ev.get("base_token") or ""), str(ev.get("branch_id") or ""))
                if isinstance(ev.get("t_s"), (int, float)):
                    ev_ts_map[k] = w_start_ts + float(ev["t_s"])

        for src, ptok in (w_sum.get("per_token") or {}).items():
            t1_p = wdir / src / "tool01_result.json"
            t1_res = {}
            if t1_p.is_file():
                try:
                    t1_env = json.loads(t1_p.read_text(encoding="utf-8"))
                    t1_res = t1_env.get("result") if isinstance(t1_env.get("result"), dict) else t1_env
                except Exception:
                    pass
            for ckey, cinfo in (ptok.get("candidates") or {}).items():
                st = str(cinfo.get("stage") or "")
                if not st.startswith("error_tool06"):
                    continue
                btok = str(cinfo.get("scene_token") or ckey.split("__")[0])
                bid = str(cinfo.get("branch_id") or "")
                wave_error_slots.append({
                    "wave_index": w_idx,
                    "wave_dir": wdir,
                    "source_token": src,
                    "cand_key": ckey,
                    "base_token": btok,
                    "scene_id": str(cinfo.get("scene_id") or ""),
                    "branch_id": bid,
                    "rank": cinfo.get("rank"),
                    "operation": str(cinfo.get("operation") or ""),
                    "expected_finish_ts": ev_ts_map.get((src, btok, bid)),
                    "t1_result": t1_res,
                    "matched_run": None,
                })

    # Scan runtime directories finished after relay start
    rt_root = PROJECT_ROOT / "mcp_servers/scene_editing/runtime"
    runtime_runs: list[dict[str, Any]] = []
    for rdir in sorted(rt_root.glob("run_*")):
        if not rdir.is_dir() or rdir.stat().st_mtime < t_relay_start:
            continue
        res_p = rdir / "output/result.json"
        man_p = rdir / "manifest.json"
        if not res_p.is_file():
            continue
        try:
            res_d = json.loads(res_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if res_d.get("status") != "completed" or not isinstance(res_d.get("simulation_input"), dict):
            continue
        sim_in = res_d["simulation_input"]
        pkl_p = Path(str(sim_in.get("scenario_data_folder_path") or "")) / str(sim_in.get("scenario_pkl_file_name") or "all_scenarios.pkl")
        if not pkl_p.is_file():
            continue
        fin_ts = None
        if man_p.is_file():
            try:
                fin_ts = _parse_iso_ts(json.loads(man_p.read_text(encoding="utf-8")).get("finished_at"))
            except Exception:
                pass
        if fin_ts is None:
            fin_ts = res_p.stat().st_mtime
        if fin_ts < t_relay_start:
            continue
        ref_man = str(((res_d.get("source_scene_ref") or {}).get("manifest_path")) or "")
        w_src = manifest_to_src.get(ref_man)
        runtime_runs.append({
            "run_dir": rdir,
            "t5_result": res_d,
            "scene_token": str(res_d.get("scene_token") or ""),
            "operation": str(res_d.get("operation") or ""),
            "finished_ts": fin_ts,
            "wave_src_hint": w_src,
            "used": False,
        })

    # Match each wave_error_slot to its exact runtime_run (by scene_token + wave_src_hint + closest finished_ts)
    matched: list[dict[str, Any]] = []
    for slot in wave_error_slots:
        cands = [
            rr for rr in runtime_runs
            if (not rr["used"])
            and rr["scene_token"] == slot["base_token"]
            and (rr["wave_src_hint"] is None or rr["wave_src_hint"] == (slot["wave_index"], slot["source_token"]))
        ]
        if not cands:
            cands = [rr for rr in runtime_runs if (not rr["used"]) and rr["scene_token"] == slot["base_token"]]
        if not cands:
            continue
        # Prefer operation match + minimal timestamp delta
        exp_ts = slot["expected_finish_ts"]
        cands.sort(key=lambda rr: (
            0 if rr["operation"] == slot["operation"] else 1,
            abs((rr["finished_ts"] or 0.0) - exp_ts) if exp_ts is not None else 0.0,
        ))
        best = cands[0]
        best["used"] = True
        slot["matched_run"] = best
        matched.append(slot)
    return matched


def run_recovery(
    relay_dir: Path,
    *,
    limit: int = 0,
    min_violation_step: float = 6.0,
    pdm_threshold: float | None = None,
    export_gallery: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    if hasattr(signal, "SIGHUP"):
        try:
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
        except (OSError, ValueError):
            pass

    items = discover_recoverable_items(relay_dir)
    threshold = get_pdm_failure_threshold(pdm_threshold)
    print(f"[recover] discovered {len(items)} recoverable Tool 05 scenarios in {relay_dir} (pdm_lt={threshold:g})", flush=True)

    if dry_run:
        ops: dict[str, int] = {}
        bg_count = 0
        for idx, it in enumerate(items, start=1):
            t5 = it["matched_run"]["t5_result"]
            op = t5.get("operation") or it["operation"]
            ops[op] = ops.get(op, 0) + 1
            bg = bool(t5.get("background_edits"))
            if bg:
                bg_count += 1
            print(
                f"  [{idx:02d}/{len(items):02d}] w{it['wave_index']} {it['source_token'][:8]}/{it['base_token'][:8]} "
                f"branch={it['branch_id'] or '-'} op={op} bg_edit={bg} run={it['matched_run']['run_dir'].name}",
                flush=True,
            )
        return {"status": "dry_run", "recoverable_count": len(items), "operation_counts": ops, "background_edit_count": bg_count}

    manifest_p = relay_dir / "relay_manifest.json"
    try:
        prewarm.start(tool06_workers=1)
    except Exception:
        pass
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    exclude_file = manifest.get("exclude_file") or str(PROJECT_ROOT / "outputs/scaling_loop_v2/used_base_scenes.json")
    verified_list: list[dict[str, Any]] = list(manifest.get("verified_trajectories") or [])
    seen_keys = {
        (str(r.get("source_token") or ""), str(r.get("base_scene_token") or ""), str(r.get("branch_id") or ""))
        for r in verified_list if isinstance(r, dict)
    }

    to_run = items[:limit] if limit > 0 else items
    accepted_new = 0
    rejected_new = 0
    errored_new = 0

    for idx, it in enumerate(to_run, start=1):
        w_idx = it["wave_index"]
        wdir: Path = it["wave_dir"]
        src = it["source_token"]
        btok = it["base_token"]
        bid = it["branch_id"]
        ckey = it["cand_key"]
        t1_res = it["t1_result"]
        t5_res = it["matched_run"]["t5_result"]
        op = str(t5_res.get("operation") or it["operation"] or "add_vehicle")
        qp = derive_query_profile(t1_res, {"operation": op} if op == "edit_existing" else None)

        sim_in = t5_res["simulation_input"]
        t6_payload: dict[str, Any] = {
            "execution_mode": "native",
            "scenario_data_folder_path": sim_in["scenario_data_folder_path"],
            "scenario_pkl_file_name": sim_in["scenario_pkl_file_name"],
            "asset_folder_path": sim_in["asset_folder_path"],
            "num_scenarios": 1,
            "num_history": 4,
            "max_frame_per_scene": 16,
            "with_dense_reward_manager": True,
        }
        if t5_res.get("target_track"):
            t6_payload["collision_target_track"] = t5_res["target_track"]

        t_s0 = time.monotonic()
        print(
            f"[recover {idx:02d}/{len(to_run):02d}] running Tool 06 for w{w_idx} {src[:8]}/{btok[:8]} "
            f"branch={bid or '-'} op={op} ({it['matched_run']['run_dir'].name}) ...",
            flush=True,
        )
        t6_env = _call_tool06(t6_payload)
        dt = round(time.monotonic() - t_s0, 1)

        sum_p = wdir / "pipeline_summary.json"
        w_sum = json.loads(sum_p.read_text(encoding="utf-8"))
        cand_entry = (((w_sum.get("per_token") or {}).get(src) or {}).get("candidates") or {}).get(ckey)

        if t6_env.get("status") != "success":
            errored_new += 1
            print(f"  -> ERROR in {dt}s: {str(t6_env.get('error'))[:200]}", flush=True)
            if isinstance(cand_entry, dict):
                cand_entry["stage"] = "error_tool06_recover"
                cand_entry["tool06_error"] = t6_env.get("error")
                _atomic_write_json(sum_p, w_sum)
            continue

        t6_res = t6_env["result"]
        pdm_score, first_vstep, solvable, max_safe = _extract_t6_metrics(t6_res, btok)
        rlft_report = t6_res.get("rlft_data_report") if isinstance(t6_res.get("rlft_data_report"), dict) else {}
        rlft_status = rlft_report.get("status")
        pdm_ok = pdm_score is not None and pdm_score < threshold
        vstep_ok = first_vstep is None or first_vstep >= min_violation_step
        solvable_ok = (solvable is True) and (rlft_status == "ready")
        f_driver = ((t1_res.get("failure") or {}).get("failure_driver")) if isinstance(t1_res, dict) else None
        target_relevant, rel_reason, min_clr_m = _check_target_interaction_relevance(
            t6_res,
            operation=op,
            failure_driver=f_driver,
            pdm_score=pdm_score,
        )
        accepted = pdm_ok and vstep_ok and solvable_ok and target_relevant

        if accepted:
            scen_pkl = str(Path(sim_in["scenario_data_folder_path"]) / sim_in["scenario_pkl_file_name"])
            t7_env = _call_tool07({
                "result_dir": t6_res["result_dir"],
                "scenario_pkl": scen_pkl,
                "scene_token": btok,
            })
            try:
                record_success(
                    btok,
                    {**qp, "operation": op},
                    source_token=src,
                    operation=op,
                    achieved_pdm=float(pdm_score),
                    first_violation_step=first_vstep,
                )
            except Exception:
                pass
            try:
                record_attack_episode(
                    source_token=src,
                    base_scene_token=btok,
                    stage="tool06",
                    attempt=0,
                    query_profile=qp,
                    operation=op,
                    run_id=wdir.name,
                    accepted=True,
                    pdm_score=pdm_score,
                    first_violation_step=first_vstep,
                    solvable=solvable,
                    max_safe_vocab_count=max_safe,
                    threshold=threshold,
                    min_violation_step=min_violation_step,
                    t5_run_dir=t5_res.get("run_dir"),
                    t6_result=t6_res,
                    t1_result=t1_res,
                )
            except Exception:
                pass
            if exclude_file:
                try:
                    record_used_scene_token(
                        exclude_file,
                        btok,
                        source_token=src,
                        metadata={"pipeline": "recover_relay_tool06"},
                    )
                except Exception:
                    pass

            pdm_tier = classify_pdm_tier(pdm_score)
            rec = {
                "source_token": src,
                "base_scene_token": btok,
                "scene_id": t5_res.get("scene_id") or it["scene_id"],
                "rank": it["rank"],
                **({"branch_id": bid} if bid else {}),
                "attempt": 0,
                "operation": op,
                "target_track": t5_res.get("target_track"),
                **({"background_edits": t5_res.get("background_edits")} if t5_res.get("background_edits") else {}),
                "pdm_score": pdm_score,
                "pdm_tier": pdm_tier,
                "first_violation_step": first_vstep,
                "solvable": solvable,
                "max_safe_vocab_count": max_safe,
                "scenario_pkl": scen_pkl,
                "tool06_result_dir": t6_res.get("result_dir"),
                "rlft_training_data": t6_res.get("rlft_training_data"),
                "failure_case_filter": (t7_env.get("result") if t7_env.get("status") == "success" else t7_env.get("error")),
                "wave_index": w_idx,
            }
            if isinstance(cand_entry, dict):
                cand_entry.pop("error", None)
                cand_entry.update({
                    "stage": "verified",
                    "attempt": 0,
                    "pdm_score": pdm_score,
                    "pdm_tier": pdm_tier,
                    "first_violation_step": first_vstep,
                    "solvable": solvable,
                    "max_safe_vocab_count": max_safe,
                })
            w_ver = list(w_sum.get("verified_trajectories") or [])
            w_ver.append({k: v for k, v in rec.items() if k != "wave_index"})
            w_sum["verified_trajectories"] = w_ver
            w_sum["verified_total"] = len(w_ver)
            pt_entry = (w_sum.get("per_token") or {}).get(src)
            if isinstance(pt_entry, dict):
                pt_entry["verified_count"] = int(pt_entry.get("verified_count") or 0) + 1
            _atomic_write_json(sum_p, w_sum)

            dedup_k = (src, btok, bid)
            if dedup_k not in seen_keys:
                seen_keys.add(dedup_k)
                verified_list.append(rec)
                accepted_new += 1

            # Update relay_manifest.json atomically
            tier_counts: dict[str, int] = {}
            op_counts: dict[str, int] = {}
            rlft_mans: list[str] = []
            for vr in verified_list:
                tl = vr.get("pdm_tier") or classify_pdm_tier(vr.get("pdm_score"))
                tier_counts[tl] = tier_counts.get(tl, 0) + 1
                ol = str(vr.get("operation") or "add_vehicle")
                op_counts[ol] = op_counts.get(ol, 0) + 1
                mp = ((vr.get("rlft_training_data") or {}).get("manifest_path"))
                if mp:
                    rlft_mans.append(str(mp))
            manifest["verified_trajectories"] = verified_list
            manifest["verified_total"] = len(verified_list)
            manifest["pdm_tier_counts"] = tier_counts
            manifest["operation_counts"] = op_counts
            manifest["rlft_manifests"] = rlft_mans
            manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
            for wr in manifest.get("waves") or []:
                if isinstance(wr, dict) and wr.get("wave_index") == w_idx:
                    wr["verified_added"] = int(wr.get("verified_added") or 0) + 1
            cum = 0
            for wr in manifest.get("waves") or []:
                if isinstance(wr, dict):
                    cum += int(wr.get("verified_added") or 0)
                    wr["verified_cumulative"] = cum
            _atomic_write_json(manifest_p, manifest)

            print(
                f"  -> VERIFIED in {dt}s! pdm={pdm_score} ({pdm_tier}) vstep={first_vstep} "
                f"safe_vocab={max_safe} total_verified={len(verified_list)}",
                flush=True,
            )
            if export_gallery:
                gal_py = PROJECT_ROOT / "environments/scene_editing/bin/python"
                gal_script = PROJECT_ROOT / "scripts/export_relay_gallery_html.py"
                if gal_py.is_file() and gal_script.is_file():
                    subprocess.run(
                        [str(gal_py), str(gal_script), "--relay-dir", str(relay_dir)],
                        cwd=str(PROJECT_ROOT),
                        capture_output=True,
                        text=True,
                        timeout=600,
                    )
        else:
            rejected_new += 1
            rej_why = (
                rel_reason if not target_relevant
                else ("pdm_ge_threshold" if not pdm_ok else ("too_early" if not vstep_ok else "unsolvable"))
            )
            try:
                record_attack_episode(
                    source_token=src,
                    base_scene_token=btok,
                    stage="tool06",
                    attempt=0,
                    query_profile=qp,
                    operation=op,
                    run_id=wdir.name,
                    accepted=False,
                    pdm_score=pdm_score,
                    first_violation_step=first_vstep,
                    solvable=solvable,
                    max_safe_vocab_count=max_safe,
                    threshold=threshold,
                    min_violation_step=min_violation_step,
                    stop_reason=rej_why,
                    t5_run_dir=t5_res.get("run_dir"),
                    t6_result=t6_res,
                    t1_result=t1_res,
                )
            except Exception:
                pass
            if isinstance(cand_entry, dict):
                cand_entry.pop("error", None)
                cand_entry.update({
                    "stage": f"rejected_tool06_{rej_why}",
                    "pdm_score": pdm_score,
                    "first_violation_step": first_vstep,
                    "solvable": solvable,
                    "max_safe_vocab_count": max_safe,
                    **({"min_target_clearance_m": min_clr_m} if min_clr_m is not None else {}),
                })
                _atomic_write_json(sum_p, w_sum)
            print(
                f"  -> rejected ({rej_why}) in {dt}s: pdm={pdm_score} vstep={first_vstep} "
                f"solvable={solvable} clr={min_clr_m}",
                flush=True,
            )

    return {
        "status": "completed",
        "processed": len(to_run),
        "accepted_new": accepted_new,
        "rejected_new": rejected_new,
        "errored_new": errored_new,
        "verified_total": len(verified_list),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relay-dir", required=True, help="Relay directory to recover.")
    parser.add_argument("--limit", type=int, default=0, help="Optional max items to process (0 = all).")
    parser.add_argument("--min-violation-step", type=float, default=6.0)
    parser.add_argument("--pdm-threshold", type=float, default=None)
    parser.add_argument("--no-export-gallery", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    res = run_recovery(
        Path(args.relay_dir).expanduser().resolve(),
        limit=args.limit,
        min_violation_step=args.min_violation_step,
        pdm_threshold=args.pdm_threshold,
        export_gallery=not args.no_export_gallery,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
