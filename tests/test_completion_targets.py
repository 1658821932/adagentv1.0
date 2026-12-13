"""Completion uses the declared target and its durable artifact."""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from agent.completion import TARGETS, completion_reasons
from agent.config import AgentConfig
from agent.main import Agent
from agent.state import AgentState
from tools.tool01_failure_analyzer.mock import run as analyze


def _retrieval(tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fixture")
    for name in ("manifest.json", "frames.json", "cameras.json"):
        (tmp_path / name).write_text("{}")
    return {
        "video_path": str(clip), "source_file": str(clip), "mode": "real", "match_score": 0.9,
        "scene_ref": {
            "scene_id": "scene", "scene_token": "scene", "sample_root": str(tmp_path),
            "dataset": "fixture", "matched_camera": "CAM_F0", "frame_count": 24,
            "manifest_path": str(tmp_path / "manifest.json"),
            "frames_path": str(tmp_path / "frames.json"),
            "cameras_path": str(tmp_path / "cameras.json"), "cameras": {}, "images_complete": True,
        },
    }


def _write_result(run_dir, step, tool, result, inputs=None):
    folder = run_dir / "tools" / f"step_{step:02d}_{tool}"
    folder.mkdir(parents=True)
    reference = folder / "output.json"
    envelope = {"status": "success", "tool": tool, "result": result}
    reference.write_text(json.dumps(envelope))
    (folder / "input.json").write_text(json.dumps(inputs or {}))
    return str(reference), envelope


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("valid", [True, False])
def test_each_target_requires_its_artifact(tmp_path, target, valid):
    state = AgentState("fixture", completion_target=target)
    tool, _ = TARGETS[target]
    assert completion_reasons(target, state, tmp_path)
    if target == "analysis":
        result = analyze({"token": "source"})["result"]
        if not valid:
            result["kinematics"] = {}
    elif target == "retrieval":
        result = _retrieval(tmp_path)
        if not valid:
            Path(result["video_path"]).unlink()
    elif target == "training":
        checkpoint = tmp_path / "epoch_1.pth"
        if valid:
            checkpoint.write_bytes(b"fixture")
        result = {"training_mode": "ilft", "checkpoint": str(checkpoint), "log_path": "fixture.log",
                  "training_audit": {"finite_losses": True, "changed_parameter_count": 1}}
    else:
        _write_result(tmp_path, 1, "failure_analyzer", {"failure": {"outcome": "collision"}})
        edit, _ = _write_result(tmp_path, 2, "attack_vehicle_editor",
                                {"status": "completed", "scene_token": "scene"})
        result = {"pdm_subscores": {"score": 0.2 if valid else 1.0, "first_violation_step": 8,
                                    "no_at_fault_collisions": 0.0},
                  "rlft_data_report": {"status": "ready", "eligible_scene_count": 1}}
    ref, envelope = _write_result(tmp_path, 3, tool, result,
                                  {"attack_result": edit} if target == "closed_loop" else None)
    state.add_tool_result(tool, envelope, result_ref=ref)
    assert (completion_reasons(target, state, tmp_path) == []) is valid


def _agent(tmp_path, decisions):
    config = replace(AgentConfig.load(), logs_root=tmp_path, max_steps=len(decisions) or 1)
    class Planner:
        class Client:
            model = "fixture"
            base_url = "https://example.invalid"
        llm_client = Client()

        def decide_turn(self, session, *, step, completion_target):
            assert completion_target == "analysis"
            return decisions.pop(0), None, f"call_{step}"
    with patch("agent.main.Orchestrator", return_value=Planner()):
        return Agent(config)


@pytest.mark.parametrize("target", [None, "invalid"])
def test_missing_or_invalid_target_fails_before_prewarm(tmp_path, target):
    agent = _agent(tmp_path, [])
    with patch("agent.main.prewarm.start") as prewarm, pytest.raises(ValueError, match="completion_target"):
        agent.run("fixture", completion_target=target)
    prewarm.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_agent_rejects_premature_finish_then_accepts_analysis(tmp_path):
    agent = _agent(tmp_path, [
        {"action": "finish", "reason": "premature"},
        {"action": "call_tool", "tool_name": "failure_analyzer", "arguments": {"token": "source"}, "reason": "analyze"},
        {"action": "finish", "reason": "ready"},
    ])
    with patch("agent.main.prewarm.start"), patch.object(agent.executor, "execute", side_effect=lambda _, args: analyze(args)):
        state = agent.run("only analyze", completion_target="analysis")
    assert state["status"] == "finished"
    assert state["completion_target"] == agent.logger.run_metadata["completion_target"] == "analysis"
    assert any("FINISH_REJECTED" in entry.get("content", "") for entry in agent.session.entries)


def test_agent_records_audit_exception_as_error(tmp_path):
    agent = _agent(tmp_path, [{"action": "finish", "reason": "fixture"}])
    with patch("agent.main.prewarm.start"), patch("agent.main.completion_reasons", side_effect=ValueError("bad artifact")):
        with pytest.raises(ValueError, match="bad artifact"):
            agent.run("fixture", completion_target="analysis")
    final = json.loads(agent.logger.final_state_path.read_text())
    assert final["status"] == "error"
    assert "bad artifact" in final["error"]


def test_retrieval_requires_the_bound_scene_files(tmp_path):
    result = _retrieval(tmp_path)
    Path(result["scene_ref"]["manifest_path"]).unlink()
    state = AgentState("fixture", completion_target="retrieval")
    ref, envelope = _write_result(tmp_path, 1, "video_retriever", result)
    state.add_tool_result("video_retriever", envelope, result_ref=ref)
    assert completion_reasons("retrieval", state, tmp_path) == [
        "retrieved scene is missing its manifest, frames or camera metadata",
    ]
