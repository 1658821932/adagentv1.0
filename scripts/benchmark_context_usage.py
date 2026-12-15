#!/usr/bin/env python3
"""Measure Main Agent static + dynamic context usage (and optional live gpt-6.2-sol prompt_tokens)."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.orchestrator import Orchestrator
from agent.state import AgentState
from agent.tool_descriptions import get_function_tools


def est_tokens(chars: int) -> int:
    return int(round(chars / 3.5))


def _fake_scene_ref(token: str) -> dict:
    return {
        "scene_id": f"log-{token}",
        "scene_token": token,
        "sample_root": f"/data/{token}",
        "dataset": "navtrain_ep_per1",
        "matched_camera": "CAM_F0",
        "frame_count": 24,
        "fps": 2.0,
        "frames_path": f"/data/{token}/frames.json",
        "cameras_path": f"/data/{token}/cameras.json",
        "manifest_path": f"/data/{token}/binding.json",
        "images_complete": True,
        "cameras": {f"CAM_{i}": {"frames": [{"t": k} for k in range(24)]} for i in range(8)},
    }


def _record(state: AgentState, root: Path, step: int, tool: str, args: dict, result: dict) -> str:
    d = root / f"step_{step:02d}_{tool}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "input.json").write_text(json.dumps(args, ensure_ascii=False))
    env = {"status": "success", "tool": tool, "result": result}
    out = d / "output.json"
    out.write_text(json.dumps(env, ensure_ascii=False))
    state.set_step(step)
    state.add_decision(step, {"action": "call_tool", "tool_name": tool, "arguments": args, "reason": "advance"})
    state.add_tool_result(tool, env, str(out))
    return str(out)


def _build_scenario(mode: str, root: Path) -> AgentState:
    state = AgentState("分析失败场景 4abb45d9ee1a5c5c 并合成高难训练数据、闭环评测后做 RLFT")
    t1_ref = _record(state, root, 0, "failure_analyzer", {"token": "4abb45d9ee1a5c5c", "simulation": "exp/b"}, {
        "token": "2021.09.16-4abb45d9ee1a5c5c", "violation_step": 8, "simulation": "exp/b", "map_location": "pittsburgh",
        "evidence_dir": "/ev", "bev_image": "/bev.png",
        "failure": {"outcome": "collision", "failure_driver": "collision_with_vehicle", "map_context": "cross_intersection",
                    "target_track": "tr1", "target_class": "car", "ego_behavior": "straight", "other_behavior": "oncoming", "summary": "sum"},
        "kinematics": {"ego": {"speed_start_mps": 7.5}, "other": {"size_m": [4.5, 2.0, 1.6]}, "trajectory_ref": "/traj.json"},
        "environment": {"time": "2021", "weather": "clear", "extra": ""}, "verification": {"sample_frames": [8], "notes": []},
    })

    step = 1
    if mode == "heavy_retry":
        for i in range(4):
            tok = f"bad_{i}"
            t3_ref = _record(state, root, step, "video_retriever", {
                "requirement": "晴天十字路口自车直行", "failure_analysis": t1_ref, "top_k": 3,
            }, {
                "video_path": "/v.mp4", "match_score": 0.78, "mode": "local_hit_hybrid", "source_file": "/s.mp4",
                "scene_ref": _fake_scene_ref(tok),
            })
            step += 1
            _record(state, root, step, "edit_planner", {
                "failure_analysis": t1_ref, "retrieval_result": t3_ref, "evaluate_all_candidates": True,
            }, {
                "suitability": "unsuitable", "reasons": ["no oncoming lane"], "checks": {"road": "pass", "lanes": "fail", "space": "unknown"},
                "scene_id": f"log-{tok}", "scene_token": tok, "candidate_id": "direct_1", "target_scene": "sum",
                "failure_context": {"outcome": "collision", "failure_driver": "collision_with_vehicle", "map_context": "cross_intersection"},
                "retrieval_suggestion": "晴天双向十字路口",
            })
            step += 1

    t3_ref = _record(state, root, step, "video_retriever", {
        "requirement": "晴天双向十字路口", "failure_analysis": t1_ref, "top_k": 3,
    }, {
        "video_path": "/v1.mp4", "match_score": 0.91, "mode": "local_hit_reranked", "source_file": "/s1.mp4",
        "scene_ref": _fake_scene_ref("ok_1"),
        "alternatives": [
            {"rank": 2, "video_path": "/v2.mp4", "match_score": 0.87, "source_file": "/s2.mp4", "scene_ref": _fake_scene_ref("ok_2")},
            {"rank": 3, "video_path": "/v3.mp4", "match_score": 0.84, "source_file": "/s3.mp4", "scene_ref": _fake_scene_ref("ok_3")},
        ],
    })
    step += 1

    fanout_n = 3 if mode == "fanout_3" else 1
    _record(state, root, step, "edit_planner", {
        "failure_analysis": t1_ref, "retrieval_result": t3_ref, "evaluate_all_candidates": True,
    }, {
        "suitability": "ready", "reasons": ["geometry ok"], "checks": {"road": "pass", "lanes": "pass", "space": "pass"},
        "target_window_s": [3.0, 5.5], "adapted_plan": {"conflict_role": "oncoming", "attack_edit_strategy": "oncoming"},
        "scene_id": "log-ok_1", "scene_token": "ok_1", "candidate_id": "direct_1", "target_scene": "sum",
        "failure_context": {"outcome": "collision", "failure_driver": "collision_with_vehicle", "map_context": "cross_intersection"},
        "attack_input": {"scene_ref": _fake_scene_ref("ok_1"), "operation": "add_vehicle"},
        "ready_plans": [
            {"rank": k, "scene_id": f"log-ok_{k}", "scene_token": f"ok_{k}",
             "attack_input": {"scene_ref": _fake_scene_ref(f"ok_{k}"), "operation": "add_vehicle"}}
            for k in range(1, fanout_n + 1)
        ],
    })
    step += 1

    for k in range(1, fanout_n + 1):
        t5_ref = _record(state, root, step, "attack_vehicle_editor", {
            "scene_ref": t3_ref if k == 1 else _fake_scene_ref(f"ok_{k}"),
            "operation": "add_vehicle", "instruction": "attack",
        }, {
            "status": "completed", "scene_id": f"log-ok_{k}", "scene_token": f"ok_{k}",
            "operation": "add_vehicle", "target_track": "added_1",
            "frozen_scene_path": f"/out/ok_{k}", "frames_path": f"/out/ok_{k}/frames.json",
            "trajectory_path": f"/out/ok_{k}/traj.json", "provenance_path": f"/out/ok_{k}/prov.json",
            "submission_path": f"/out/ok_{k}/sub.json",
            "simulation_input": {"scenario_data_folder_path": f"/out/ok_{k}", "scenario_pkl_file_name": "all_scenarios.pkl", "asset_folder_path": "/assets"},
        })
        step += 1
        _record(state, root, step, "policy_runner", {
            "execution_mode": "native", "attack_result": t5_ref, "with_dense_reward_manager": True,
        }, {
            "result_dir": f"/sim/ok_{k}",
            "pdm_subscores": {"overall_average": {"score": 0.0, "first_violation_step": 8.0}},
            "rlft_data_report": {"status": "ready"},
            "rlft_training_data": {"rollout_dir": "/r", "token_file": "/t", "vocab_path": "/v", "manifest_path": "/m"},
        })
        step += 1
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Run one real gpt-6.2-sol call to measure API prompt_tokens.")
    args = parser.parse_args()

    prompt_text = (PROJECT_ROOT / "agent/prompt.md").read_text(encoding="utf-8")
    tools = get_function_tools()
    tools_chars = len(json.dumps(tools, ensure_ascii=False))
    static_chars = len(prompt_text) + tools_chars

    print("=== Static Context Budget ===")
    print(f"prompt.md : {len(prompt_text):6d} chars (~{est_tokens(len(prompt_text))} tokens) [baseline was 19,809 chars]")
    print(f"tools JSON: {tools_chars:6d} chars (~{est_tokens(tools_chars)} tokens) [baseline was 54,101 chars]")
    print(f"static sum: {static_chars:6d} chars (~{est_tokens(static_chars)} tokens) [baseline was 73,910 chars; saved {73910 - static_chars:,} chars]")
    for t in tools:
        fn = t["function"]
        print(f"  - {fn['name']:26s}: {len(json.dumps(t, ensure_ascii=False)):5d} chars")

    print("\n=== Dynamic State Budget Across Scenarios ===")
    with tempfile.TemporaryDirectory() as td:
        for mode in ("single", "heavy_retry", "fanout_3"):
            st = _build_scenario(mode, Path(td) / mode)
            full_chars = len(json.dumps(st.to_dict(), ensure_ascii=False))
            comp_chars = len(json.dumps(st.to_orchestrator_dict(), ensure_ascii=False))
            total_chars = static_chars + comp_chars
            print(
                f"  {mode:12s}: full_state={full_chars:6d} -> compact_state={comp_chars:6d} chars "
                f"| total_prompt+tools+state={total_chars:6d} chars (~{est_tokens(total_chars)} tokens)"
            )

        if args.live:
            st = _build_scenario("heavy_retry", Path(td) / "live_heavy")
            orch = Orchestrator()
            decision = orch.decide(st.task, st.to_orchestrator_dict())
            usage = getattr(orch.llm_client, "last_usage", None)
            print("\n=== Live gpt-6.2-sol API Usage (heavy_retry scenario) ===")
            print("decision:", decision.get("action"), decision.get("tool_name"))
            print("usage:", json.dumps(usage, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
