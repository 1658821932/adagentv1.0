#!/usr/bin/env python3
"""1->N parallel synthetic scenario production from a single source failure.

Pipeline (zero redundant Tool 02 LLM calls):
  Tool 01 (cached) -> Tool 03 (hybrid Top-K) -> Tool 04 (parallel evaluate_all_candidates)
  -> parallel Tool 05 across ready_plans -> batched Tool 06 (batch_scenario_pkls)
  -> automatic positive/negative experience tagging + optional batch pool write-back.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.scene_catalog import derive_query_profile
from common.scene_experience import record_success
from common.scene_pool import EXCLUDE_ENV_VAR, get_pdm_failure_threshold, record_used_scene_token
from tools.registry import call_tool

MAP_LABELS = {
    "straight_road": "城市直路",
    "curve": "弯道",
    "t_junction": "丁字路口",
    "cross_intersection": "十字路口",
    "merge": "汇流道路",
    "roundabout": "环岛路口",
}
MANEUVER_LABELS = {
    "straight": "自车直行",
    "left_turn": "自车左转",
    "right_turn": "自车右转",
    "curve_left": "自车左弯行驶",
    "curve_right": "自车右弯行驶",
    "stopped": "自车缓行",
}


def build_compact_requirement(failure_analysis: dict[str, Any]) -> str:
    qp = derive_query_profile(failure_analysis)
    fa = failure_analysis.get("result") if isinstance(failure_analysis.get("result"), dict) else failure_analysis
    weather = (fa.get("environment") or {}).get("weather")
    w_txt = {"clear": "晴天", "cloudy": "多云", "rainy": "雨天", "foggy": "雾天", "snowy": "雪天"}.get(weather, "白天")
    m_txt = MAP_LABELS.get(qp.get("map_context") or "", "城市道路")
    e_txt = MANEUVER_LABELS.get(qp.get("ego_maneuver") or "", "自车行驶")
    space_txt = "前方车道空旷" if qp.get("need_clear_space") else "视野清晰"
    query = f"{w_txt}{m_txt}，{e_txt}，{space_txt}"
    return query[:48]


def _extract_scene_scores(t6_result: dict[str, Any]) -> dict[str, tuple[float | None, float | None]]:
    sub = t6_result.get("pdm_subscores") or {}
    scenes = sub.get("scenes") if isinstance(sub.get("scenes"), dict) else {}
    parsed: dict[str, tuple[float | None, float | None]] = {}
    for key, row in scenes.items():
        if not isinstance(row, dict):
            continue
        short = str(key).strip().split("-")[-1]
        sc = row.get("score")
        vs = row.get("first_violation_step")
        parsed[short] = (
            float(sc) if isinstance(sc, (int, float)) else None,
            float(vs) if isinstance(vs, (int, float)) else None,
        )
    return parsed


def run_fanout(
    *,
    simulation: str,
    token: str,
    requirement: str | None = None,
    top_k: int = 3,
    max_workers: int = 3,
    use_rerank: bool = True,
    dry_run_plan: bool = False,
    pdm_threshold: float | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    threshold = get_pdm_failure_threshold(pdm_threshold)
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_dir = out_dir or (PROJECT_ROOT / "outputs" / "parallel_fanout" / f"{token.split('-')[-1]}_{run_stamp}")
    report_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tool 01 (cached)
    t1 = call_tool("failure_analyzer", {"simulation": simulation, "token": token})
    if t1.get("status") != "success":
        return {"status": "error", "stage": "failure_analyzer", "error": t1.get("error")}
    t1_ref = report_dir / "tool01_result.json"
    t1_ref.write_text(json.dumps(t1, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    query = (requirement or build_compact_requirement(t1)).strip()
    qp = derive_query_profile(t1)

    # 2. Tool 03 (hybrid static catalog + experience + Top-K)
    t3 = call_tool("video_retriever", {
        "requirement": query,
        "failure_analysis": str(t1_ref),
        "top_k": max(1, min(5, int(top_k))),
        "use_rerank": bool(use_rerank),
    })
    if t3.get("status") != "success":
        return {"status": "error", "stage": "video_retriever", "query": query, "error": t3.get("error")}
    t3_ref = report_dir / "tool03_result.json"
    t3_ref.write_text(json.dumps(t3, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 3. Tool 04 (zero-LLM direct handoff + parallel Top-K evaluation)
    t4 = call_tool("edit_planner", {
        "failure_analysis": str(t1_ref),
        "retrieval_result": str(t3_ref),
        "evaluate_all_candidates": True,
    })
    if t4.get("status") != "success":
        return {"status": "error", "stage": "edit_planner", "query": query, "error": t4.get("error")}
    t4_ref = report_dir / "tool04_result.json"
    t4_ref.write_text(json.dumps(t4, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    t4_res = t4["result"]
    ready_plans = list(t4_res.get("ready_plans") or [])
    if not ready_plans and t4_res.get("suitability") == "ready" and t4_res.get("attack_input"):
        ready_plans = [{
            "rank": 1,
            "scene_id": t4_res["scene_id"],
            "scene_token": t4_res["scene_token"],
            "attack_input": t4_res["attack_input"],
        }]

    summary: dict[str, Any] = {
        "status": "planned" if dry_run_plan else "completed",
        "source_token": token,
        "simulation": simulation,
        "query": query,
        "query_profile": qp,
        "candidate_evaluations": t4_res.get("candidate_evaluations"),
        "ready_count": len(ready_plans),
        "report_dir": str(report_dir),
    }

    if dry_run_plan or not ready_plans:
        summary["elapsed_seconds"] = round(time.perf_counter() - started, 2)
        (report_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return summary

    # 4. Parallel Tool 05 across all ready plans
    def _run_t5(plan: dict[str, Any]) -> dict[str, Any]:
        attack_args = dict(plan["attack_input"])
        res = call_tool("attack_vehicle_editor", attack_args)
        return {"rank": plan.get("rank"), "scene_token": plan.get("scene_token"), "envelope": res}

    t5_outputs: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(ready_plans)))) as pool:
        t5_outputs = list(pool.map(_run_t5, ready_plans))

    completed_t5: list[dict[str, Any]] = []
    batch_pkls: list[str] = []
    for item in t5_outputs:
        env = item["envelope"]
        res = env.get("result") or {}
        if env.get("status") == "success" and res.get("status") == "completed" and res.get("simulation_input"):
            sim_in = res["simulation_input"]
            pkl = str(Path(sim_in["scenario_data_folder_path"]) / sim_in["scenario_pkl_file_name"])
            batch_pkls.append(pkl)
            completed_t5.append({
                "rank": item["rank"],
                "scene_token": item["scene_token"],
                "operation": res.get("operation"),
                "target_track": res.get("target_track"),
                "asset_folder_path": sim_in["asset_folder_path"],
                "pkl_path": pkl,
                "frozen_scene_path": res.get("frozen_scene_path"),
            })

    summary["tool05_completed_count"] = len(completed_t5)
    summary["tool05_results"] = completed_t5

    if not batch_pkls:
        summary["elapsed_seconds"] = round(time.perf_counter() - started, 2)
        (report_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return summary

    # 5. Single batched Tool 06 evaluation across all generated scenes
    first = completed_t5[0]
    t6 = call_tool("policy_runner", {
        "execution_mode": "native",
        "scenario_data_folder_path": str(Path(first["pkl_path"]).parent),
        "scenario_pkl_file_name": Path(first["pkl_path"]).name,
        "asset_folder_path": first["asset_folder_path"],
        "batch_scenario_pkls": batch_pkls,
        "num_scenarios": len(batch_pkls),
        "num_history": 4,
        "max_frame_per_scene": 16,
        "with_dense_reward_manager": True,
    })
    summary["tool06_status"] = t6.get("status")
    verified_tokens: list[str] = []
    if t6.get("status") == "success":
        t6_res = t6["result"]
        score_map = _extract_scene_scores(t6_res)
        pool_file = os.getenv(EXCLUDE_ENV_VAR)
        for item in completed_t5:
            btok = str(item["scene_token"]).split("-")[-1]
            sc, vs = score_map.get(btok, (None, None))
            item["pdm_score"] = sc
            item["first_violation_step"] = vs
            valid_failure = (
                isinstance(sc, (int, float))
                and sc < threshold
                and (vs is None or vs >= 6.0)
            )
            item["verified_failure"] = valid_failure
            if valid_failure:
                verified_tokens.append(btok)
                record_success(
                    btok,
                    {**qp, "operation": item.get("operation") or qp.get("operation")},
                    source_token=token,
                    operation=item.get("operation"),
                    achieved_pdm=float(sc),
                    first_violation_step=vs,
                )
                if pool_file:
                    record_used_scene_token(pool_file, btok, source_token=token)
        summary["tool06_result_dir"] = t6_res.get("result_dir")
        summary["rlft_data_report"] = t6_res.get("rlft_data_report")
    else:
        summary["tool06_error"] = t6.get("error")

    summary["verified_failure_tokens"] = verified_tokens
    summary["elapsed_seconds"] = round(time.perf_counter() - started, 2)
    (report_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation", required=True)
    parser.add_argument("--token", required=True)
    parser.add_argument("--requirement", default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--dry-run-plan", action="store_true")
    parser.add_argument("--pdm-threshold", type=float, default=None)
    args = parser.parse_args()
    summary = run_fanout(
        simulation=args.simulation,
        token=args.token,
        requirement=args.requirement,
        top_k=args.top_k,
        max_workers=args.max_workers,
        use_rerank=not args.no_rerank,
        dry_run_plan=args.dry_run_plan,
        pdm_threshold=args.pdm_threshold,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary.get("status") in ("planned", "completed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
