"""Unit tests for Tool 04/05 early-harvest timeouts and deferred dense-reward gating."""
from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

import pytest

from common.scene_experience import load_experience, record_run_experience_if_configured
from mcp_servers.process import ProcessCancelled, run_logged
from tools.tool01_failure_analyzer import mock as tool01_mock
from tools.tool02_scene_instance_generator import mock as tool02_mock
from tools.tool04_edit_planner import real as tool04_real


def _make_scene_ref(tmp: Path, token: str) -> dict:
    sdir = tmp / token
    sdir.mkdir(parents=True, exist_ok=True)
    frames = sdir / "frames.json"
    cams = sdir / "cameras.json"
    pkl = sdir / "all_scenarios.pkl"
    manifest = sdir / "scene_binding.json"
    frames.write_text("[]", encoding="utf-8")
    cams.write_text("{}", encoding="utf-8")
    pkl.write_bytes(b"")
    manifest.write_text("{}", encoding="utf-8")
    return {
        "scene_id": f"2021.09.16-{token}",
        "scene_token": token,
        "sample_root": str(sdir),
        "dataset": "navtrain_ep_per1",
        "matched_camera": "CAM_F0",
        "frame_count": 24,
        "fps": 2.0,
        "scenario_pkl": str(pkl),
        "frames_path": str(frames),
        "cameras_path": str(cams),
        "manifest_path": str(manifest),
        "images_complete": True,
        "cameras": {"CAM_F0": {"frame_count": 24, "available_images": 24, "images_complete": True}},
    }


def _make_attack_input(tmp: Path, token: str) -> dict:
    return {
        "scene_ref": _make_scene_ref(tmp, token),
        "instruction": f"Place oncoming vehicle against ego in {token}",
        "operation": "add_vehicle",
        "maneuver": "moving",
        "vehicle_catalog_class": "any",
    }


def test_tool04_early_harvests_slow_straggler_without_marking_unsuitable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    t1 = tool01_mock.run({"token": "bus_tok", "simulation": "exp/batch"})
    t2 = tool02_mock.run({"failure_analysis": t1})

    ref1 = _make_scene_ref(tmp_path, "tok_fast_1")
    ref2 = _make_scene_ref(tmp_path, "tok_fast_2")
    ref3 = _make_scene_ref(tmp_path, "tok_slow_3")

    t3 = {
        "status": "success",
        "tool": "video_retriever",
        "result": {
            "scene_ref": ref1,
            "candidate_id": "cand_1",
            "mode": "real",
            "alternatives": [
                {"rank": 2, "scene_ref": ref2},
                {"rank": 3, "scene_ref": ref3},
            ],
        },
    }

    release_slow = threading.Event()

    def fake_evaluate_one(sub_data, run_dir, llm_client=None, key_slot=None):
        tok = sub_data.retrieval_result.scene_ref.scene_token
        if tok == "tok_slow_3":
            release_slow.wait(timeout=5.0)
        return {
            "suitability": "ready",
            "reasons": [f"{tok} ready"],
            "checks": {"road": "pass", "lanes": "pass", "space": "pass"},
            "target_window_s": [2.0, 6.0],
            "adapted_plan": {"conflict_role": "oncoming", "attack_edit_strategy": "ok"},
            "retrieval_suggestion": None,
            "retrieved_bev_image": str(tmp_path / f"{tok}.png"),
            "attack_input": _make_attack_input(tmp_path, tok),
            "evidence": {"ego_speed_alignment": {"aligned": True}},
        }, "stub-model"

    monkeypatch.setattr(tool04_real, "_evaluate_one", fake_evaluate_one)
    monkeypatch.setattr(tool04_real, "RECORDS_ROOT", tmp_path / "tool04_records")
    monkeypatch.setenv("ADAGENT_TOOL04_EARLY_HARVEST_READY", "2")
    monkeypatch.setenv("ADAGENT_TOOL04_GRACE_SECONDS", "0.25")
    monkeypatch.setenv("ADAGENT_TOOL04_FAST_GRACE_SECONDS", "0.25")

    t0 = time.monotonic()
    try:
        res = tool04_real.run({
            "scenario_result": t2,
            "candidate_id": "cand_1",
            "retrieval_result": t3,
            "evaluate_all_candidates": True,
        })
    finally:
        release_slow.set()
    elapsed = time.monotonic() - t0

    assert res["status"] == "success", res
    assert elapsed < 2.0, f"Tool 04 did not early-harvest promptly: {elapsed:.2f}s"
    result = res["result"]
    assert len(result["ready_plans"]) == 2
    evals = {row["scene_token"]: row for row in result["candidate_evaluations"]}
    assert evals["tok_fast_1"]["suitability"] == "ready"
    assert evals["tok_fast_2"]["suitability"] == "ready"
    assert evals["tok_slow_3"]["suitability"] == "needs_information"
    assert evals["tok_slow_3"]["early_harvested"] is True


def test_run_logged_cancel_event_terminates_subprocess(tmp_path: Path):
    pid_file = tmp_path / "child.pid"
    cancel_ev = threading.Event()
    script = (
        f"import os, time; from pathlib import Path; "
        f"Path({str(pid_file)!r}).write_text(str(os.getpid())); "
        f"time.sleep(30)"
    )

    def _trigger():
        deadline = time.monotonic() + 3.0
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.1)
        cancel_ev.set()

    watcher = threading.Thread(target=_trigger, daemon=True)
    watcher.start()
    t0 = time.monotonic()
    with pytest.raises(ProcessCancelled):
        run_logged(
            [sys.executable, "-c", script],
            cwd=tmp_path,
            log_path=tmp_path / "proc.log",
            timeout=30,
            cancel_event=cancel_ev,
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 2.5
    assert pid_file.is_file()
    child_pid = int(pid_file.read_text().strip())
    # Poll briefly for kernel process reaping
    dead = False
    for _ in range(20):
        try:
            os.kill(child_pid, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            dead = True
            break
    assert dead, f"Child PID {child_pid} still alive after ProcessCancelled"


def test_tool05_early_harvest_ignores_straggler_in_experience(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from mcp_servers.scene_editing.adapter import service as edit_service

    plan_file = tmp_path / "step_02_edit_planner" / "output.json"
    plan_file.parent.mkdir(parents=True)
    atk1 = _make_attack_input(tmp_path, "tok_fast")
    atk2 = _make_attack_input(tmp_path, "tok_slow")
    plan_file.write_text(
        json.dumps({
            "status": "success",
            "tool": "edit_planner",
            "result": {
                "suitability": "ready",
                "attack_input": atk1,
                "ready_plans": [
                    {"rank": 1, "scene_token": "tok_fast", "attack_input": atk1},
                    {"rank": 2, "scene_token": "tok_slow", "attack_input": atk2},
                ],
            },
        }),
        encoding="utf-8",
    )

    def fake_single(child_args, *, session_suffix="", key_slot=None, cancel_event=None):
        tok = child_args["scene_ref"]["scene_token"]
        if tok == "tok_slow":
            assert cancel_event is not None
            if not cancel_event.wait(timeout=5.0):
                raise RuntimeError("cancel_event never fired")
            raise ProcessCancelled("cancelled")
        return {
            "status": "completed",
            "mode": "real",
            "scene_id": child_args["scene_ref"]["scene_id"],
            "scene_token": tok,
            "operation": "add_vehicle",
            "target_track": "synthetic_vehicle_001",
            "run_dir": str(tmp_path / tok / "run"),
            "frozen_scene_path": str(tmp_path / tok / "frozen"),
            "simulation_input": {
                "scenario_data_folder_path": str(tmp_path / tok / "sim"),
                "scenario_pkl_file_name": "all_scenarios.pkl",
                "asset_folder_path": str(tmp_path / tok / "sim" / "assets"),
            },
        }

    monkeypatch.setattr(edit_service, "_run_single_attack_rank", fake_single)
    monkeypatch.setenv("ADAGENT_TOOL05_GRACE_SECONDS", "0.25")
    monkeypatch.setenv("ADAGENT_TOOL05_CANCEL_DRAIN_SECONDS", "2.0")

    t0 = time.monotonic()
    res = edit_service.run_attack_editing({
        "edit_plan_ref": str(plan_file),
        "plan_ranks": [1, 2],
    })
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0
    assert res["status"] == "completed"
    assert res["early_harvested_ranks"] == [2]
    by_rank = {item["rank"]: item for item in res["batch_results"]}
    assert by_rank[1]["status"] == "completed"
    assert by_rank[2]["status"] == "early_harvested"

    # Verify scene_experience does not penalize early_harvested rank
    run_dir = tmp_path / "agent_run"
    (run_dir / "tools" / "step_00_failure_analyzer").mkdir(parents=True)
    (run_dir / "tools" / "step_01_attack_vehicle_editor").mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({"run_id": run_dir.name}), encoding="utf-8")
    (run_dir / "tools" / "step_00_failure_analyzer" / "output.json").write_text(
        json.dumps({"status": "success", "result": {"token": "src_tok", "failure": {"failure_driver": "collision_with_vehicle"}}}),
        encoding="utf-8",
    )
    (run_dir / "tools" / "step_01_attack_vehicle_editor" / "output.json").write_text(
        json.dumps({"status": "success", "result": res}),
        encoding="utf-8",
    )
    exp_file = tmp_path / "exp.json"
    record_run_experience_if_configured(run_dir, path=exp_file)
    store = load_experience(exp_file)
    assert "tok_slow" not in store["scenes"]


def test_worldengine_client_skips_dense_reward_error_when_all_scenes_non_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from mcp_servers.worldengine.adapter import client as we_client

    def _run_case(pdm_score: float):
        result_dir = tmp_path / f"sim_{pdm_score}"
        (result_dir / "WE_output" / "openscene_format" / "pdms_pkl").mkdir(parents=True)
        (result_dir / "plan_traj").mkdir(parents=True)
        (result_dir / "plan_traj" / "plan_idx.csv").write_text("prefix,step,plan_idx\ntok,4,0\n", encoding="utf-8")

        class _Proc:
            returncode = 0
            stderr = ""
            stdout = json.dumps({
                "status": "success",
                "result": {
                    "result_dir": str(result_dir),
                    "reports": [{"succeeded": True}],
                },
            })

        monkeypatch.setattr(we_client, "resolve_policy_inputs", lambda d: d)
        monkeypatch.setattr(we_client, "run_logged", lambda *a, **kw: _Proc())
        monkeypatch.setattr(we_client, "summarize_policy_behavior", lambda *a, **kw: None)
        monkeypatch.setattr(we_client, "export_ego_sim_frames", lambda *a, **kw: None)
        monkeypatch.setattr(we_client, "read_pdm_subscores", lambda _dir: {"score": pdm_score})
        monkeypatch.setattr(
            we_client,
            "current_run",
            lambda _name: type("Task", (), {"child_env": lambda self: {}, "logs": tmp_path, "input": tmp_path, "output": tmp_path})(),
        )
        return we_client.run_policy({
            "visualize_video": False,
            "visualize_BEV": False,
            "with_dense_reward_manager": True,
            "max_frame_per_scene": 16,
            "num_history": 4,
        })

    # Non-failure: allowed cleanly with skipped_non_failure report
    ok_res = _run_case(0.72)
    assert ok_res["candidate_rewards_present"] is False
    assert ok_res["rlft_training_data"] is None
    assert ok_res["rlft_data_report"]["status"] == "skipped_non_failure"

    # Failure (< 0.5) without reward files must STILL raise!
    with pytest.raises(RuntimeError, match="without candidate reward files"):
        _run_case(0.0)
