"""Context footprint and compaction budget tests for Main Agent."""
from __future__ import annotations

import json
from pathlib import Path

from agent.state import AgentState
from agent.tool_descriptions import get_function_tools


def _resolve_refs(tool_fn: dict) -> None:
    root = tool_fn["function"]["parameters"]
    defs = root.get("$defs") or {}
    referenced: set[str] = set()

    def visit(node):
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                name = ref.removeprefix("#/$defs/").split("/", 1)[0]
                assert name in defs, f"Missing $def {name} in {tool_fn['function']['name']}"
                referenced.add(name)
            for v in node.values():
                visit(v)
        elif isinstance(node, list):
            for v in node:
                visit(v)

    visit(root)
    assert set(defs) == referenced, f"Unused $defs in {tool_fn['function']['name']}: {set(defs) - referenced}"


def test_static_prompt_and_tool_schemas_stay_within_budget():
    prompt = Path(__file__).resolve().parents[1].joinpath("agent/prompt.md").read_text(encoding="utf-8")
    tools = get_function_tools()
    for tool_fn in tools:
        _resolve_refs(tool_fn)
    tools_chars = len(json.dumps(tools, ensure_ascii=False))
    total_static = len(prompt) + tools_chars
    # Baseline before optimization was 19,809 (prompt) + 54,101 (tools) = 73,910 chars.
    assert len(prompt) < 10_000
    assert tools_chars < 51_000
    assert total_static < 60_000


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
        "cameras": {f"CAM_{i}": {"frames": list(range(24))} for i in range(8)},
    }


def _add_step(state: AgentState, root: Path, step: int, tool: str, args: dict, result: dict) -> str:
    d = root / f"step_{step:02d}_{tool}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "input.json").write_text(json.dumps(args, ensure_ascii=False))
    env = {"status": "success", "tool": tool, "result": result}
    out_p = d / "output.json"
    out_p.write_text(json.dumps(env, ensure_ascii=False))
    state.set_step(step)
    state.add_decision(step, {"action": "call_tool", "tool_name": tool, "arguments": args, "reason": f"step {step}"})
    state.add_tool_result(tool, env, str(out_p))
    return str(out_p)


def test_superseded_retry_steps_collapse_and_keep_context_bounded(tmp_path):
    state = AgentState("对失败场景 tok_src 检索并生成多组对抗训练样本")
    t1_ref = _add_step(state, tmp_path, 0, "failure_analyzer", {"token": "tok_src", "simulation": "exp/b"}, {
        "token": "tok_src", "violation_step": 7, "simulation": "exp/b", "map_location": "boston",
        "evidence_dir": "/ev", "bev_image": "/bev.png",
        "failure": {"outcome": "collision", "failure_driver": "collision_with_vehicle", "map_context": "cross_intersection",
                    "target_track": "tr1", "target_class": "car", "ego_behavior": "straight", "other_behavior": "oncoming", "summary": "sum"},
        "kinematics": {"ego": {"speed_start_mps": 7.0}, "other": {"size_m": [4.5, 2.0, 1.6]}, "trajectory_ref": "/traj.json"},
        "environment": {"time": "2021", "weather": "clear", "extra": ""}, "verification": {"sample_frames": [7], "notes": []},
    })

    # Simulate 4 retrieval + unsuitable edit_planner retries followed by a final ready parallel batch
    for i in range(4):
        tok = f"tok_bad_{i}"
        t3_ref = _add_step(state, tmp_path, 1 + 2 * i, "video_retriever", {
            "requirement": "晴天路口直行", "failure_analysis": t1_ref, "top_k": 3,
        }, {
            "video_path": "/v.mp4", "match_score": 0.8, "mode": "local_hit_hybrid", "source_file": "/s.mp4",
            "scene_ref": _fake_scene_ref(tok),
            "alternatives": [{"rank": 2, "video_path": "/v2.mp4", "match_score": 0.75, "source_file": "/s2.mp4",
                              "scene_ref": _fake_scene_ref(f"{tok}_alt")}],
        })
        _add_step(state, tmp_path, 2 + 2 * i, "edit_planner", {
            "failure_analysis": t1_ref, "retrieval_result": t3_ref, "evaluate_all_candidates": True,
        }, {
            "suitability": "unsuitable", "reasons": ["no oncoming lane " + ("x" * 200)],
            "checks": {"road": "pass", "lanes": "fail", "space": "unknown"},
            "scene_id": f"log-{tok}", "scene_token": tok, "candidate_id": "direct_1",
            "target_scene": "sum", "failure_context": {"outcome": "collision", "failure_driver": "collision_with_vehicle", "map_context": "cross_intersection"},
            "retrieval_suggestion": "晴天双向路口",
            "candidate_evaluations": [{"rank": 1, "scene_token": tok, "suitability": "unsuitable"}],
        })

    final_t3_ref = _add_step(state, tmp_path, 9, "video_retriever", {
        "requirement": "晴天双向路口", "failure_analysis": t1_ref, "top_k": 3,
    }, {
        "video_path": "/v_ok.mp4", "match_score": 0.9, "mode": "local_hit_reranked", "source_file": "/s_ok.mp4",
        "scene_ref": _fake_scene_ref("tok_ok_1"),
        "alternatives": [
            {"rank": 2, "video_path": "/v_ok2.mp4", "match_score": 0.86, "source_file": "/s_ok2.mp4",
             "scene_ref": _fake_scene_ref("tok_ok_2"), "catalog_summary": {"ego_speed_15s_mps": 7.1}},
        ],
    })
    _add_step(state, tmp_path, 10, "edit_planner", {
        "failure_analysis": t1_ref, "retrieval_result": final_t3_ref, "evaluate_all_candidates": True,
    }, {
        "suitability": "ready", "reasons": ["both ready"], "checks": {"road": "pass", "lanes": "pass", "space": "pass"},
        "target_window_s": [3.0, 5.5],
        "adapted_plan": {"conflict_role": "oncoming", "attack_edit_strategy": "add oncoming"},
        "scene_id": "log-tok_ok_1", "scene_token": "tok_ok_1", "candidate_id": "direct_1", "target_scene": "sum",
        "failure_context": {"outcome": "collision", "failure_driver": "collision_with_vehicle", "map_context": "cross_intersection"},
        "attack_input": {"scene_ref": _fake_scene_ref("tok_ok_1"), "operation": "add_vehicle",
                         "reference_kinematics": {"huge": list(range(200))}},
        "ready_plans": [
            {"rank": 1, "scene_id": "log-tok_ok_1", "scene_token": "tok_ok_1",
             "attack_input": {"scene_ref": _fake_scene_ref("tok_ok_1"), "operation": "add_vehicle"}},
            {"rank": 2, "scene_id": "log-tok_ok_2", "scene_token": "tok_ok_2",
             "attack_input": {"scene_ref": _fake_scene_ref("tok_ok_2"), "operation": "add_vehicle"}},
        ],
    })

    compact = state.to_orchestrator_dict()
    compact_text = json.dumps(compact, ensure_ascii=False)
    full_text = json.dumps(state.to_dict(), ensure_ascii=False)

    assert len(compact_text) < len(full_text) * 0.45
    assert len(compact_text) < 12_000
    # Superseded entries collapsed cleanly, latest entries retained with ready_plans
    vr_entries = [e for e in compact["history"] if e.get("tool") == "video_retriever"]
    assert all(e["result"]["result"].get("superseded") is True for e in vr_entries[:-1])
    assert vr_entries[-1]["result"]["result"].get("superseded") is None
    assert len(vr_entries[-1]["result"]["result"]["alternatives"]) == 1
    ep_entries = [e for e in compact["history"] if e.get("tool") == "edit_planner"]
    assert all(e["result"]["result"].get("superseded") is True for e in ep_entries[:-1])
    assert len(ep_entries[-1]["result"]["result"]["ready_plans"]) == 2
    assert "reference_kinematics" not in (ep_entries[-1]["result"]["result"].get("attack_input") or {})
