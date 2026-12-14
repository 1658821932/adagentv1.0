"""Unit tests for configurable PDM threshold, 3-bucket classification, and Round 2 ordering."""
from __future__ import annotations

import json
import sys

import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _write_run(
    run_dir: Path, *, base_tok: str, t05_status: str = "completed",
    t06_score=None, t06_step=None, edit_step=1,
):
    source = run_dir / "tools" / "step_00_failure_analyzer"
    source.mkdir(parents=True, exist_ok=True)
    (source / "output.json").write_text(json.dumps({
        "status": "success", "result": {"failure": {"outcome": "collision"}},
    }))
    t05 = run_dir / "tools" / f"step_{edit_step:02d}_attack_vehicle_editor"
    t05.mkdir(parents=True, exist_ok=True)
    (t05 / "input.json").write_text(json.dumps({"scene_ref": {"scene_token": base_tok}}))
    if t05_status in ("completed", "unable_to_complete"):
        (t05 / "output.json").write_text(json.dumps({"status": "success", "tool": "attack_vehicle_editor", "result": {"status": t05_status, "scene_token": base_tok}}))
    else:
        (t05 / "output.json").write_text(json.dumps({"status": "error", "error": {"type": t05_status, "message": t05_status}}))

    if t06_score is not None:
        t06 = run_dir / "tools" / f"step_{edit_step + 1:02d}_policy_runner"
        t06.mkdir(parents=True, exist_ok=True)
        (t06 / "input.json").write_text(json.dumps({"attack_result": str(t05 / "output.json")}))
        sub = {"score": t06_score, "no_at_fault_collisions": 0.0}
        if t06_step is not None:
            sub["first_violation_step"] = t06_step
        (t06 / "output.json").write_text(json.dumps({"status": "success", "result": {"pdm_subscores": sub, "rlft_data_report": {"status": "ready", "eligible_scene_count": 1}}}))


def test_configurable_pdm_threshold(monkeypatch):
    from common.scene_pool import PDM_THRESHOLD_ENV_VAR, get_pdm_failure_threshold

    monkeypatch.delenv(PDM_THRESHOLD_ENV_VAR, raising=False)
    assert get_pdm_failure_threshold() == 0.5

    monkeypatch.setenv(PDM_THRESHOLD_ENV_VAR, "0.3")
    assert get_pdm_failure_threshold() == 0.3

    assert get_pdm_failure_threshold(0.8) == 0.8


def test_classify_three_buckets_and_variable_threshold(tmp_path, monkeypatch):
    from common.scene_pool import PDM_THRESHOLD_ENV_VAR, classify_run_result

    monkeypatch.setenv(PDM_THRESHOLD_ENV_VAR, "0.5")

    r_ok = tmp_path / "r_ok"
    _write_run(r_ok, base_tok="base_a", t06_score=0.4, t06_step=8)
    v_ok = classify_run_result(r_ok)
    assert v_ok["bucket"] == "class_1_success"
    assert v_ok["base_scene_token"] == "base_a"

    # Lowering threshold to 0.3 flips score=0.4 from Class 1 to Class 2!
    v_strict = classify_run_result(r_ok, pdm_threshold=0.3)
    assert v_strict["bucket"] == "class_2_retry_speed"

    # Early violation (< step 6) -> Class 2
    r_early = tmp_path / "r_early"
    _write_run(r_early, base_tok="base_b", t06_score=0.0, t06_step=4)
    assert classify_run_result(r_early)["bucket"] == "class_2_retry_speed"

    # Tool 05 timeout / no Tool 06 -> Class 3
    r_timeout = tmp_path / "r_timeout"
    _write_run(r_timeout, base_tok="base_c", t05_status="TimeoutExpired", t06_score=None)
    v_to = classify_run_result(r_timeout)
    assert v_to["bucket"] == "class_3_no_result"
    assert v_to["tool05_status"] == "timeout"


def test_round2_priority_api_then_pdm_eq_one_then_rest(tmp_path):
    from scripts.run_batch_generation import round2_queue

    api_dir = tmp_path / "run_api"
    api_dir.mkdir()
    (api_dir / "final_state.json").write_text('{"error": "DashScope embedding error: status=400"}')

    hang_dir = tmp_path / "run_hang"
    hang_dir.mkdir()

    ok_dir = tmp_path / "run_normal_timeout"
    (ok_dir / "tools" / "step_00_failure_analyzer").mkdir(parents=True)

    tokens = ["t_sub1", "t_ok", "t_api", "t_hang", "t_norm_c3", "t_eq1", "t_early"]
    state = {
        "items": {
            "t_sub1": {"round1": {"bucket": "class_2_retry_speed", "pdm_score": 0.78}},
            "t_ok": {"round1": {"bucket": "class_1_success", "pdm_score": 0.0}},
            "t_api": {"round1": {"bucket": "class_3_no_result", "run_dir": str(api_dir)}},
            "t_hang": {"round1": {"bucket": "class_3_no_result", "timed_out": True, "run_dir": str(hang_dir)}},
            "t_norm_c3": {"round1": {"bucket": "class_3_no_result", "timed_out": True, "run_dir": str(ok_dir)}},
            "t_eq1": {"round1": {"bucket": "class_2_retry_speed", "pdm_score": 1.0}},
            "t_early": {"round1": {"bucket": "class_2_retry_speed", "pdm_score": 0.0, "first_violation_step": 4.0}},
        }
    }
    q = round2_queue(state, tokens)
    assert [t for t, _ in q] == ["t_api", "t_hang", "t_eq1", "t_norm_c3", "t_early", "t_sub1"]


def test_batch_credits_the_base_scene_used_by_the_passing_rollout(tmp_path):
    from common.scene_pool import audit_run_for_finish, classify_run_result

    _write_run(tmp_path, base_tok="passing_base", t06_score=0.4, t06_step=8)
    _write_run(tmp_path, base_tok="later_base", t06_score=1.0, t06_step=8, edit_step=3)

    assert classify_run_result(tmp_path)["base_scene_token"] == "passing_base"
    later = tmp_path / "tools" / "step_04_policy_runner" / "output.json"
    assert not audit_run_for_finish(tmp_path, policy_result_ref=later)["passed"]


def test_memory_records_the_edit_used_by_the_passing_rollout(tmp_path, monkeypatch):
    from memory.hooks import record_run_to_memory
    from memory.scene_memory import SceneMemory
    from memory.strategy_memory import StrategyMemory

    monkeypatch.setenv("ADAGENT_MEMORY_SCENE", "1")
    monkeypatch.setenv("ADAGENT_MEMORY_STRATEGY", "1")
    _write_run(tmp_path, base_tok="passing_base", t06_score=0.4, t06_step=8, edit_step=3)
    _write_run(tmp_path, base_tok="later_base", t06_score=1.0, t06_step=8, edit_step=5)

    tools = tmp_path / "tools"
    failure_path = tools / "step_00_failure_analyzer" / "output.json"
    failure = json.loads(failure_path.read_text())
    failure["result"]["token"] = "source"
    failure_path.write_text(json.dumps(failure))
    context = tools / "step_02_scene_instance_generator"
    context.mkdir()
    (context / "output.json").write_text(json.dumps({
        "status": "success",
        "result": {
            "failure_context": {"failure_driver": "other_vehicle"},
            "minimal_script": "A car cuts into the ego lane",
        },
    }))
    passing_edit = tools / "step_03_attack_vehicle_editor"
    later_edit = tools / "step_05_attack_vehicle_editor"
    (passing_edit / "input.json").write_text(json.dumps({"edit_ego": True}))
    (later_edit / "input.json").write_text(json.dumps({"delete_vehicle_tracks": ["different"]}))

    class Client:
        def chat(self, messages):
            assert "edit_ego" in messages[-1]["content"]
            assert "delete_vehicles" not in messages[-1]["content"]
            return json.dumps({
                "event": {"other_action": "cut_in_left"},
                "action_recipe": "edit_ego",
                "insight": "Observed cut-in",
            })

    store = tmp_path / "store"
    out = record_run_to_memory(tmp_path, llm_client=Client(), store_dir=store)
    assert out["edit_result_ref"] == str(passing_edit / "output.json")
    assert out["base_token"] == "passing_base"
    assert out["exec_success"] is True
    (scene,) = SceneMemory(store).load_events()
    (strategy,) = StrategyMemory(store).load_events()
    assert scene["base_token"] == strategy["base_token"] == "passing_base"
    assert strategy["strategy"] == "edit_ego"


def test_continuation_audits_inherited_result_refs(tmp_path):
    from common.scene_pool import audit_run_for_finish

    parent = tmp_path / "parent"
    _write_run(parent, base_tok="original", t06_score=0.4, t06_step=8)
    child = tmp_path / "child"
    child.mkdir()
    history = [
        {"tool": path.parent.name.split("_", 2)[2], "result_ref": str(path)}
        for path in (parent / "tools").glob("step_*/output.json")
    ]
    (child / "initial_state.json").write_text(json.dumps({"history": history}))
    assert audit_run_for_finish(child)["info"]["base_token"] == "original"


@pytest.mark.parametrize("score, step, source, report", [
    (float("nan"), 8, "collision", {"status": "ready", "eligible_scene_count": 1}),
    (0.3, float("inf"), "collision", {"status": "ready", "eligible_scene_count": 1}),
    (0.3, 8, "", {"status": "ready", "eligible_scene_count": 1}),
    (0.3, 8, "collision", None),
])
def test_audit_requires_valid_metrics_source_and_solvability(score, step, source, report):
    from common.scene_pool import audit_tool06_result

    result = {
        "pdm_subscores": {"score": score, "first_violation_step": step, "no_at_fault_collisions": 0.0},
        "candidate_rewards_present": True,
        "rlft_data_report": report,
    }
    passed, _, _ = audit_tool06_result(result, src_outcome=source, src_v0=None, threshold=0.5)
    assert not passed


def test_run_directory_is_selected_by_process_owner(tmp_path):
    from scripts.run_batch_generation import _run_dir_for_process

    for name, pid in (("run_old", 10), ("run_owned", 10), ("run_unrelated", 11)):
        run = tmp_path / name
        run.mkdir()
        (run / "run.json").write_text(json.dumps({"owner_pid": pid}))
    assert _run_dir_for_process(tmp_path, {"run_old"}, 10) == tmp_path / "run_owned"
    assert _run_dir_for_process(tmp_path, {"run_old"}, 12) is None
    with pytest.raises(RuntimeError, match="Multiple new Agent runs"):
        _run_dir_for_process(tmp_path, set(), 10)


def test_rollout_with_overridden_input_does_not_credit_the_reference(tmp_path):
    from common.scene_pool import audit_run_for_finish

    _write_run(tmp_path, base_tok="source_base", t06_score=0.4, t06_step=8)
    inputs = tmp_path / "tools" / "step_02_policy_runner" / "input.json"
    data = json.loads(inputs.read_text())
    data["scenario_data_folder_path"] = str(tmp_path / "another_scene")
    inputs.write_text(json.dumps(data))
    audit = audit_run_for_finish(tmp_path)
    assert not audit["passed"]
    assert "cannot be linked" in audit["reasons"][0]


def test_missing_tool_input_fails_explicitly(tmp_path):
    from common.scene_pool import audit_run_for_finish

    _write_run(tmp_path, base_tok="source_base", t06_score=0.4, t06_step=8)
    (tmp_path / "tools" / "step_02_policy_runner" / "input.json").unlink()
    with pytest.raises(FileNotFoundError, match="input.json"):
        audit_run_for_finish(tmp_path)


@pytest.mark.parametrize("returncode,status,expected", [
    (1, "error", "class_3_no_result"),
    (0, "error", "class_3_no_result"),
    (0, "finished", "class_1_success"),
])
def test_batch_requires_successful_agent_completion_even_with_passing_artifacts(tmp_path, monkeypatch, returncode, status, expected):
    from scripts import run_batch_generation as batch

    logs = tmp_path / "logs"
    run = logs / "case"
    _write_run(run, base_tok="evaluated", t06_score=0.4, t06_step=8)
    (run / "state.json").write_text(json.dumps({"status": "running"}))
    (run / "final_state.json").write_text(json.dumps({"status": status, "error": "memory write failed"}))

    class Proc:
        pid = 37

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def wait(self, **kwargs):
            return returncode

    monkeypatch.setattr(batch.subprocess, "Popen", lambda *args, **kwargs: Proc())
    monkeypatch.setattr(batch, "_run_dir_for_process", lambda *args: run)
    pool = tmp_path / "pool.json"
    result = batch._run_single_scene(
        python_bin="python", simulation="base", token="source", round_idx=1,
        prev_bucket=None, pdm_threshold=0.5, tool05_timeout_s=30,
        run_timeout_s=60, pool_file=pool, logs_root=logs,
    )
    assert result["bucket"] == expected
    assert pool.exists() == (expected == "class_1_success")
    if expected != "class_1_success":
        assert "memory write failed" in result["reason"]


def test_scene_pool_claim_prevents_concurrent_duplicate_and_prunes_dead_pid(tmp_path):
    import os
    from common.scene_pool import (
        claim_scene_token,
        load_excluded_scene_tokens,
        record_used_scene_token,
        release_scene_claims,
    )

    pool = tmp_path / "used_base_scenes.json"
    my_pid = os.getpid()

    ok, reason = claim_scene_token(pool, "base_a", owner_pid=my_pid, run_id="run_a")
    assert ok and reason is None

    assert load_excluded_scene_tokens(pool, ignore_run_id="run_b") == ["base_a"]
    assert load_excluded_scene_tokens(pool, ignore_run_id="run_a") == []

    ok_b, reason_b = claim_scene_token(pool, "base_a", owner_pid=my_pid, run_id="run_b")
    assert not ok_b and reason_b.startswith("claimed_by:") and reason_b.endswith(":run_a")

    ok_a2, _ = claim_scene_token(pool, "base_b", owner_pid=my_pid, run_id="run_a")
    assert ok_a2
    assert load_excluded_scene_tokens(pool, ignore_run_id="run_b") == ["base_b"]

    raw = json.loads(pool.read_text())
    raw["active_claims"]["base_dead"] = {"owner_pid": 99999999, "run_id": "run_dead", "claimed_at": "2026-01-01T00:00:00Z"}
    pool.write_text(json.dumps(raw))
    assert "base_dead" not in load_excluded_scene_tokens(pool, ignore_run_id="run_b")

    record_used_scene_token(pool, "base_b", source_token="src_1", metadata={"run_dir": "/tmp/run_a"})
    record_used_scene_token(pool, "base_b", source_token="src_1", metadata={"run_dir": "/tmp/run_a", "round": 1})
    final = json.loads(pool.read_text())
    assert final["used_scene_tokens"] == ["base_b"]
    assert "active_claims" not in final
    assert len(final["records"]) == 1

    ok_c, reason_c = claim_scene_token(pool, "base_b", owner_pid=my_pid, run_id="run_c")
    assert not ok_c and reason_c == "already_used"

    assert claim_scene_token(pool, "base_c", owner_pid=my_pid, run_id="run_c")[0]
    assert release_scene_claims(pool, run_id="run_c") == ["base_c"]
    assert load_excluded_scene_tokens(pool) == ["base_b"]
