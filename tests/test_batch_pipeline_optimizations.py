"""Unit tests for planner prewarm wiring, pool screening cap, edit_plan_ref/batch editing, batch runner staging, and experience recording."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from agent.context import summarize
from agent.tool_descriptions import REFERENCE_FIELDS, get_function_tools
from common.scene_experience import load_experience, record_run_experience_if_configured
from mcp_servers.scene_editing.adapter.schemas import AttackInput, resolve_edit_plan_attack_input
from tools.tool06_policy_runner.schemas import Input as PolicyRunnerInput


def _make_scene_ref(token: str) -> dict:
    return {
        "scene_id": f"2021.09.16-{token}",
        "scene_token": token,
        "sample_root": f"/data/samples/{token}",
        "dataset": "navtrain_ep_per1",
        "matched_camera": "CAM_F0",
        "frame_count": 24,
        "fps": 2.0,
        "manifest_path": f"/runtime/{token}/scene_binding.json",
        "frames_path": f"/data/samples/{token}/metadata/frames.json",
        "cameras_path": f"/data/samples/{token}/metadata/cameras.json",
        "images_complete": True,
        "cameras": {"CAM_F0": {"frame_count": 24, "available_images": 24, "images_complete": True}},
    }


def _make_attack_input(token: str, *, speed: float | None = None) -> dict:
    return {
        "scene_ref": _make_scene_ref(token),
        "instruction": f"Place oncoming vehicle against ego in {token}",
        "operation": "add_vehicle",
        "maneuver": "moving",
        "vehicle_catalog_class": "any",
        "prepare_ego_history": speed is not None,
        "ego_history_target_speed_mps": speed,
    }


def test_attack_input_hydrates_from_edit_plan_ref_and_allows_overrides(tmp_path: Path):
    plan_file = tmp_path / "step_02_edit_planner" / "output.json"
    plan_file.parent.mkdir(parents=True)
    payload = {
        "status": "success",
        "tool": "edit_planner",
        "result": {
            "suitability": "ready",
            "attack_input": _make_attack_input("tok_rank1"),
            "ready_plans": [
                {"rank": 1, "scene_token": "tok_rank1", "attack_input": _make_attack_input("tok_rank1")},
                {"rank": 2, "scene_token": "tok_rank2", "attack_input": _make_attack_input("tok_rank2")},
            ],
        },
    }
    plan_file.write_text(json.dumps(payload), encoding="utf-8")

    # Select rank 2 and override ego speed
    parsed = AttackInput.model_validate({
        "edit_plan_ref": str(plan_file),
        "plan_rank": 2,
        "prepare_ego_history": True,
        "ego_history_target_speed_mps": 6.0,
    })
    assert parsed.scene_ref.scene_token == "tok_rank2"
    assert parsed.prepare_ego_history is True
    assert parsed.ego_history_target_speed_mps == 6.0

    # plan_ranks keeps the batch envelope unhydrated so rank 1 never leaks into other ranks
    batch_parsed = AttackInput.model_validate({
        "edit_plan_ref": str(plan_file),
        "plan_ranks": [1, 2],
    })
    assert batch_parsed.scene_ref is None
    assert batch_parsed.instruction is None
    assert batch_parsed.operation is None
    assert batch_parsed.plan_ranks == [1, 2]

    # Missing both edit_plan_ref and required fields still raises
    with pytest.raises(ValueError, match="scene_ref, instruction, and operation"):
        AttackInput.model_validate({"maneuver": "moving"})

    with pytest.raises(ValueError, match="plan_rank=9 not found"):
        resolve_edit_plan_attack_input(payload["result"], 9)


def test_policy_runner_unwraps_batch_attack_result_and_drops_single_target(tmp_path: Path):
    t5_file = tmp_path / "step_03_attack_vehicle_editor" / "output.json"
    t5_file.parent.mkdir(parents=True)
    t5_file.write_text(json.dumps({
        "status": "success",
        "tool": "attack_vehicle_editor",
        "result": {
            "status": "completed",
            "mode": "real",
            "target_track": "synthetic_vehicle_001",
            "simulation_input": {
                "scenario_data_folder_path": "/r1/native_attack",
                "asset_folder_path": "/r1/native_attack/assets",
                "scenario_pkl_file_name": "all_scenarios.pkl",
            },
            "batch_scenario_pkls": [
                "/r1/native_attack/all_scenarios.pkl",
                "/r2/native_attack/all_scenarios.pkl",
            ],
            "batch_asset_folders": [
                "/r1/native_attack/assets",
                "/r2/native_attack/assets",
            ],
        },
    }), encoding="utf-8")

    inp = PolicyRunnerInput.model_validate({
        "attack_result": str(t5_file),
        "collision_target_track": "synthetic_vehicle_001",
        "with_dense_reward_manager": False,
    })
    assert inp.batch_scenario_pkls == ["/r1/native_attack/all_scenarios.pkl", "/r2/native_attack/all_scenarios.pkl"]
    assert inp.batch_asset_folders == ["/r1/native_attack/assets", "/r2/native_attack/assets"]
    assert inp.collision_target_track is None
    assert inp.with_dense_reward_manager is False


def test_optimized_attack_pool_caps_strict_screening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    adv_dir = Path(__file__).resolve().parents[1] / "mcp_servers/scene_editing/core/adversarial"
    if str(adv_dir) not in sys.path:
        sys.path.insert(0, str(adv_dir))

    try:
        import numpy as np  # noqa: F401
        has_numpy = True
    except ImportError:
        has_numpy = False
        stub_np = types.ModuleType("numpy")
        stub_np.sqrt = lambda x: x ** 0.5
        stub_np.mean = lambda arr: sum(arr) / max(1, len(arr))
        stub_np.sum = lambda arr, axis=None: arr
        monkeypatch.setitem(sys.modules, "numpy", stub_np)

    # Provide lightweight stub modules so test runs in agent venv without heavy sim imports
    fake_ae = types.ModuleType("attack_editor")
    fake_ae.MAX_INTERNAL_PER_CALL = 200
    fake_ae.MAX_INTERNAL_PER_RUN = 500
    monkeypatch.setitem(sys.modules, "attack_editor", fake_ae)

    fake_vcs = types.ModuleType("vehicle_control_search")

    class StubSearch:
        def __init__(self, editor, arguments):
            self.last_metrics = {}
            self.search_phase = "test"
            self.active_pose = None
            self.continuation_source = None
            self.rejected_initial_poses = []

        def optimize(self, evaluate, remaining, reserve=None):
            ranked = []
            for i in range(1, 20):
                controls = [float(i), 0.0]
                if reserve:
                    reserve(controls)
                rec = evaluate(controls, None, None, float(i))
                ranked.append((float(i), i, rec))
            return ranked

        def simulate(self, controls, initial_pose=None):
            # Return distinct trajectory per attempt so dedup doesn't skip them
            val = float(controls[0])
            if has_numpy:
                import numpy as _np
                return (_np.array([[val * 2.0, 0.0], [val * 2.0 + 1.0, 0.0]]),), None

            class _Vec(list):
                def __sub__(self, other):
                    return _Vec([(a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 for a, b in zip(self, other)])
                def __pow__(self, p):
                    return _Vec([x ** p for x in self])

            return (_Vec([[val * 2.0, 0.0], [val * 2.0 + 1.0, 0.0]]),), None

    fake_vcs.ControlSearch = StubSearch
    monkeypatch.setitem(sys.modules, "vehicle_control_search", fake_vcs)

    fake_ao = types.ModuleType("attack_objective")
    fake_ao.goal_cost = lambda d: 0.0
    monkeypatch.setitem(sys.modules, "attack_objective", fake_ao)

    def _atomic_json(path, data):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    fake_er = types.ModuleType("experiment_runtime")
    fake_er.atomic_json = _atomic_json
    monkeypatch.setitem(sys.modules, "experiment_runtime", fake_er)

    import optimized_attack_pool as oap

    monkeypatch.setattr(oap, "MAX_STRICT_FINALISTS", 8)
    monkeypatch.setattr(oap, "MAX_STRICT_SCREEN_SECONDS", 999.0)

    class StubEditor:
        def __init__(self, run_dir: Path):
            self.run_dir = run_dir
            self.constraints = {}
            self.nodes = {}

        def construct_controls(self, op, persist=True):
            return {
                "reference_screen_passed": False,
                "failed_checks": ["target_contact"],
                "pdm_probe_eligible": False,
                "construction_goal": {"goal_met": False, "dense": {}},
                "candidate_id": "cand_001" if persist else None,
            }

    run_dir = tmp_path / "attack_run"
    run_dir.mkdir()
    editor = StubEditor(run_dir)
    out = oap.construct_pool(
        editor,
        {
            "parent_candidate_id": "seed",
            "max_candidates": 1,
            "reason": "test",
            "objective": {"interaction_window_s": [3.0, 7.0]},
        },
    )
    assert out["strict_stop_reason"] == "max_strict_finalists_reached"
    assert out["strict_finalist_count"] == 8

    # Also test time budget stop after MIN_STRICT_FINALISTS=6
    monkeypatch.setattr(oap, "MAX_STRICT_FINALISTS", 50)
    monkeypatch.setattr(oap, "MAX_STRICT_SCREEN_SECONDS", 0.0)
    run_dir2 = tmp_path / "attack_run2"
    run_dir2.mkdir()
    out2 = oap.construct_pool(
        StubEditor(run_dir2),
        {
            "parent_candidate_id": "seed",
            "max_candidates": 1,
            "reason": "test",
            "objective": {"interaction_window_s": [3.0, 7.0]},
        },
    )
    assert out2["strict_stop_reason"] == "strict_screen_time_budget_reached"
    assert out2["strict_finalist_count"] == oap.MIN_STRICT_FINALISTS


def test_experience_records_across_resumed_lineage_and_batch_results(tmp_path: Path):
    parent_dir = tmp_path / "run_20261202_090000_000001"
    child_dir = tmp_path / "run_20261202_091000_000002"
    (parent_dir / "tools" / "step_00_failure_analyzer").mkdir(parents=True)
    (parent_dir / "tools" / "step_02_attack_vehicle_editor").mkdir(parents=True)
    (child_dir / "tools" / "step_03_policy_runner").mkdir(parents=True)

    (parent_dir / "run.json").write_text(json.dumps({"run_id": parent_dir.name}), encoding="utf-8")
    (child_dir / "run.json").write_text(
        json.dumps({"run_id": child_dir.name, "parent_run_id": parent_dir.name}),
        encoding="utf-8",
    )

    (parent_dir / "tools" / "step_00_failure_analyzer" / "output.json").write_text(
        json.dumps({
            "status": "success",
            "result": {
                "token": "2021.09.16-4abb45d9ee1a5c5c",
                "failure": {
                    "failure_driver": "collision_with_vehicle",
                    "map_context": "curve",
                    "ego_behavior": "自车右转驶出路口",
                    "other_behavior": "对向大型车左转进入自车前方",
                },
                "kinematics": {"ego": {"speed_start_mps": 3.5}},
            },
        }),
        encoding="utf-8",
    )

    (parent_dir / "tools" / "step_02_attack_vehicle_editor" / "output.json").write_text(
        json.dumps({
            "status": "success",
            "result": {
                "status": "completed",
                "scene_token": "tok_a",
                "operation": "add_vehicle",
                "batch_results": [
                    {"rank": 1, "scene_token": "tok_a", "status": "completed", "operation": "add_vehicle"},
                    {"rank": 2, "scene_token": "6ea16dba8b16523b", "status": "completed", "operation": "add_vehicle"},
                ],
            },
        }),
        encoding="utf-8",
    )

    (child_dir / "tools" / "step_03_policy_runner" / "output.json").write_text(
        json.dumps({
            "status": "success",
            "result": {
                "batch_results": {
                    "tok_a": {"token": "log-tok_a", "score": 0.72},
                    "6ea16dba8b16523b": {"token": "log-6ea16dba8b16523b", "score": 0.0, "first_violation_step": 13.0},
                }
            },
        }),
        encoding="utf-8",
    )

    exp_file = tmp_path / "scene_experience.json"
    recorded = record_run_experience_if_configured(child_dir, path=exp_file)
    assert recorded == "6ea16dba8b16523b"
    store = load_experience(exp_file)
    assert "6ea16dba8b16523b" in store["scenes"]
    assert "tok_a" not in store["scenes"]


def test_tool_descriptions_and_context_preserve_edit_plan_ref_and_batch_summaries():
    assert "edit_plan_ref" in REFERENCE_FIELDS["attack_vehicle_editor"]
    tools = {fn["function"]["name"]: fn["function"]["parameters"] for fn in get_function_tools()}
    atk_args = tools["attack_vehicle_editor"]["properties"]["arguments"]["properties"]
    assert atk_args["edit_plan_ref"]["type"] == "string"

    s5 = summarize("attack_vehicle_editor", {
        "status": "completed",
        "scene_token": "tok_1",
        "batch_scenario_pkls": ["/a.pkl", "/b.pkl"],
        "batch_results": [{"rank": 1, "scene_token": "tok_1", "status": "completed", "scenario_pkl": "/a.pkl"}],
    })
    assert s5["batch_scenario_pkls"] == ["/a.pkl", "/b.pkl"]
    assert s5["batch_results"][0]["scene_token"] == "tok_1"

    s6 = summarize("policy_runner", {
        "result_dir": "/sim",
        "policy_result": "completed",
        "staged_scenario_pkl": "/staged/all_scenarios.pkl",
        "batch_results": {"tok_2": {"score": 0.0}},
    })
    assert s6["staged_scenario_pkl"] == "/staged/all_scenarios.pkl"
    assert s6["batch_results"]["tok_2"]["score"] == 0.0


def test_run_attack_editing_parallel_batch_preserves_distinct_ranks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from mcp_servers.scene_editing.adapter import service as edit_service

    plan_file = tmp_path / "step_02_edit_planner" / "output.json"
    plan_file.parent.mkdir(parents=True)
    payload = {
        "status": "success",
        "tool": "edit_planner",
        "result": {
            "suitability": "ready",
            "attack_input": _make_attack_input("tok_rank1"),
            "ready_plans": [
                {"rank": 1, "scene_token": "tok_rank1", "attack_input": _make_attack_input("tok_rank1")},
                {"rank": 2, "scene_token": "tok_rank2", "attack_input": _make_attack_input("tok_rank2")},
            ],
        },
    }
    plan_file.write_text(json.dumps(payload), encoding="utf-8")

    # Simulate tools/registry.py pre-validation BEFORE run_attack_editing
    validated_args = AttackInput.model_validate({
        "edit_plan_ref": str(plan_file),
        "plan_ranks": [1, 2],
        "revision_feedback": {"request": "retry batch cleanly"},
    }).model_dump()

    seen_calls: list[tuple[str, str, str, dict | None]] = []

    def fake_single(child_args, *, session_suffix=""):
        tok = child_args["scene_ref"]["scene_token"]
        seen_calls.append((tok, child_args["instruction"], session_suffix, child_args.get("revision_feedback")))
        return {
            "status": "completed",
            "scene_id": f"2021.09.16-{tok}",
            "scene_token": tok,
            "operation": child_args["operation"],
            "target_track": "synthetic_vehicle_001",
            "run_dir": f"/tmp/{tok}",
            "frozen_scene_path": f"/tmp/{tok}/frozen",
            "simulation_input": {
                "scenario_data_folder_path": f"/tmp/{tok}/native",
                "asset_folder_path": f"/tmp/{tok}/native/assets",
                "scenario_pkl_file_name": "all_scenarios.pkl",
            },
        }

    monkeypatch.setattr(edit_service, "_run_single_attack_rank", fake_single)
    out = edit_service.run_attack_editing(validated_args)

    assert sorted(c[0] for c in seen_calls) == ["tok_rank1", "tok_rank2"]
    assert all(tok in instr for tok, instr, _, _ in seen_calls)
    assert sorted(sfx for _, _, sfx, _ in seen_calls) == ["_r1", "_r2"]
    assert all(fb == {"request": "retry batch cleanly"} for _, _, _, fb in seen_calls)
    assert out["batch_scenario_pkls"] == [
        "/tmp/tok_rank1/native/all_scenarios.pkl",
        "/tmp/tok_rank2/native/all_scenarios.pkl",
    ]
    assert [r["scene_token"] for r in out["batch_results"]] == ["tok_rank1", "tok_rank2"]


def test_planner_prewarm_default_idle_timeout_covers_tool05():
    import inspect
    from mcp_servers.worldengine.adapter import planner_prewarm

    sig = inspect.signature(planner_prewarm.serve)
    assert sig.parameters["idle_seconds"].default is None
    src = inspect.getsource(planner_prewarm.serve)
    assert "3600" in src


def test_optimized_attack_pool_parallel_matches_serial_and_early_stops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    adv_dir = Path(__file__).resolve().parents[1] / "mcp_servers/scene_editing/core/adversarial"
    if str(adv_dir) not in sys.path:
        sys.path.insert(0, str(adv_dir))

    try:
        import numpy as np  # noqa: F401
        has_numpy = True
    except ImportError:
        has_numpy = False
        stub_np = types.ModuleType("numpy")
        stub_np.sqrt = lambda x: x ** 0.5
        stub_np.mean = lambda arr: sum(arr) / max(1, len(arr))
        stub_np.sum = lambda arr, axis=None: arr
        monkeypatch.setitem(sys.modules, "numpy", stub_np)

    fake_ae = types.ModuleType("attack_editor")
    fake_ae.MAX_INTERNAL_PER_CALL = 200
    fake_ae.MAX_INTERNAL_PER_RUN = 500
    monkeypatch.setitem(sys.modules, "attack_editor", fake_ae)

    fake_vcs = types.ModuleType("vehicle_control_search")

    class StubSearch:
        def __init__(self, editor, arguments):
            self.last_metrics = {}
            self.search_phase = "test"
            self.active_pose = None
            self.continuation_source = None
            self.rejected_initial_poses = []

        def optimize(self, evaluate, remaining, reserve=None):
            ranked = []
            for i in range(1, 16):
                controls = [float(i), 0.0]
                if reserve:
                    reserve(controls)
                rec = evaluate(controls, None, None, float(i))
                ranked.append((float(i), i, rec))
            return ranked

        def simulate(self, controls, initial_pose=None):
            val = float(controls[0])
            if has_numpy:
                import numpy as _np
                return (_np.array([[val * 2.0, 0.0], [val * 2.0 + 1.0, 0.0]]),), None

            class _Vec(list):
                def __sub__(self, other):
                    return _Vec([(a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 for a, b in zip(self, other)])
                def __pow__(self, p):
                    return _Vec([x ** p for x in self])

            return (_Vec([[val * 2.0, 0.0], [val * 2.0 + 1.0, 0.0]]),), None

    fake_vcs.ControlSearch = StubSearch
    monkeypatch.setitem(sys.modules, "vehicle_control_search", fake_vcs)

    fake_ao = types.ModuleType("attack_objective")
    fake_ao.goal_cost = lambda d: 0.0
    monkeypatch.setitem(sys.modules, "attack_objective", fake_ao)

    def _atomic_json(path, data):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    fake_er = types.ModuleType("experiment_runtime")
    fake_er.atomic_json = _atomic_json
    monkeypatch.setitem(sys.modules, "experiment_runtime", fake_er)

    import optimized_attack_pool as oap

    monkeypatch.setattr(oap, "MAX_STRICT_FINALISTS", 24)
    monkeypatch.setattr(oap, "MAX_STRICT_SCREEN_SECONDS", 999.0)

    class DeterministicEditor:
        def __init__(self, run_dir: Path):
            self.run_dir = run_dir
            self.constraints = {}
            self.nodes = {}

        def construct_controls(self, op, persist=True):
            idx = int(op["controls"][0])
            eligible = idx == 8
            return {
                "reference_screen_passed": eligible,
                "failed_checks": [] if eligible else ["target_contact"],
                "pdm_probe_eligible": eligible,
                "construction_goal": {"goal_met": eligible, "dense": {}},
                "candidate_id": f"cand_{idx:03d}" if persist else None,
            }

    results = {}
    for workers in (1, 4):
        monkeypatch.setattr(oap, "STRICT_SCREEN_WORKERS", workers)
        run_dir = tmp_path / f"run_w{workers}"
        run_dir.mkdir()
        out = oap.construct_pool(
            DeterministicEditor(run_dir),
            {
                "parent_candidate_id": "seed",
                "max_candidates": 1,
                "reason": "test",
                "objective": {"interaction_window_s": [3.0, 7.0]},
            },
        )
        finalists = json.loads((run_dir / "construction_pools/pool_001/strict-finalists.json").read_text())
        results[workers] = (out, finalists)

    out_serial, fin_serial = results[1]
    out_parallel, fin_parallel = results[4]
    assert out_serial["strict_stop_reason"] == out_parallel["strict_stop_reason"] == "qualified_candidate_found_after_minimum"
    assert out_serial["strict_finalist_count"] == out_parallel["strict_finalist_count"] == 8
    assert [f["attempt_id"] for f in fin_serial] == [f["attempt_id"] for f in fin_parallel]
    assert out_serial["candidates"][0]["candidate_id"] == out_parallel["candidates"][0]["candidate_id"] == "cand_008"


def test_main_llm_client_midstream_fallback_to_non_stream(monkeypatch):
    from types import SimpleNamespace as NS
    from agent.llm_client import LLMClient

    monkeypatch.setattr("time.sleep", lambda _: None)
    stream_flags = []

    class UpstreamAPIError(Exception):
        pass

    UpstreamAPIError.__name__ = "APIError"

    def create(**kwargs):
        stream_flags.append(kwargs.get("stream"))
        if kwargs.get("stream"):
            chunk = NS(
                usage=None,
                choices=[NS(index=0, delta=NS(reasoning_content=None, content="partial", tool_calls=[]), finish_reason=None)],
            )

            class BrokenStream:
                def __iter__(self):
                    yield chunk
                    raise UpstreamAPIError("upstream stream dropped")

                def close(self):
                    return None

            return BrokenStream()

        return NS(
            usage=NS(model_dump=lambda: {"prompt_tokens": 12, "completion_tokens": 4}),
            choices=[
                NS(
                    index=0,
                    finish_reason="tool_calls",
                    message=NS(
                        content=None,
                        reasoning_content=None,
                        tool_calls=[
                            NS(id="call_99", function=NS(name="finish", arguments='{"summary":"done"}'))
                        ],
                    ),
                )
            ],
        )

    client = LLMClient.__new__(LLMClient)
    client.model = "gpt-6.2-sol"
    client.max_tokens = 128
    client.timeout = 60
    client.no_output_timeout = 30.0
    client.base_url = "https://example.invalid"
    client.api_key = "fixture-only"
    client.request_profile = {}
    client.on_delta = None
    client.client = NS(chat=NS(completions=NS(create=create)))

    out = client.call_functions([{"role": "user", "content": "hi"}], [])
    assert stream_flags == [True, False]
    assert out["finish_reason"] == "tool_calls"
    assert out["message"]["tool_calls"][0]["id"] == "call_99"


def test_action_validation_float_tolerance_and_heading_hint():
    from mcp_servers.scene_editing.core.adversarial.action_validation import invalid_action_result, prevalidate_action

    # IEEE-754: 4.05 - 3.95 == 0.09999999999999964 < 0.1; must pass cleanly with 1e-6 tolerance
    prevalidate_action(
        "construct_attack_candidates",
        {"objective": {"keyframes": [{"time_window_s": [3.95, 4.05], "hold_duration_s": 0.1}]}},
    )

    err_res = invalid_action_result(
        "construct_attack_candidates",
        {"objective": {"keyframes": [{"time_window_s": [5.6, 7.5], "hold_duration_s": 0.2}]}},
        ValueError("heading_difference_rad is outside its allowed range [-3.14159, 3.14159] ([-pi, pi])"),
    )
    hints = err_res["decision_summary"]["parameter_hints"]
    assert any(isinstance(h, dict) and h.get("field") == "heading_difference_rad" and h.get("allowed_range_rad") == [-3.14159, 3.14159] for h in hints)
