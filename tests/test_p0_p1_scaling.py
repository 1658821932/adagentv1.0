"""Unit tests for P0/P1 scaling improvements:
- Nested pdm_subscores extraction & skipped_non_failure return (preserving auto-refine)
- Single-GPU parallel Tool 06 prewarm slot isolation & legacy video fallback guard
- Pipeline quota drain (--drain-completed-tool05), active Tool 05 cancellation, & --target-verified-total
- Deterministic collision token pre-screening / balancing & multi-wave relay resume
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest

from common.scene_experience import load_experience
from mcp_servers.worldengine.adapter import client as we_client
from mcp_servers.worldengine.adapter import planner_prewarm, simulator_prewarm
from mcp_servers.worldengine.adapter.policy_videos import collect_policy_videos
from scripts import run_relay_batches as rrb
from scripts import run_trajectory_pipeline as rtp
from scripts import select_collision_tokens as sct


@pytest.fixture(autouse=True)
def _isolate_trajectory_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ADAGENT_TRAJECTORY_MEMORY_FILE", str(tmp_path / "trajectory_memory.json"))


def test_extract_scene_pdm_scores_nested_batch_and_edge_cases():
    nested_single = {
        "scores_file": "/tmp/all_scenes_pdm_averages_NR.csv",
        "overall_average": {"score": 0.77272, "no_at_fault_collisions": 1.0},
        "scenes": {"2021.10.05-37bec2d7febd5086": {"score": 0.77272, "ego_progress": 0.45453}},
    }
    assert we_client.extract_scene_pdm_scores(nested_single) == [0.77272]

    nested_zero = {
        "overall_average": {"score": 0.0},
        "scenes": {"2021.06.23-4b40b8a639a65762": {"score": 0.0}},
    }
    assert we_client.extract_scene_pdm_scores(nested_zero) == [0.0]

    overall_only = {"overall_average": {"score": 0.65}, "scenes": {}}
    assert we_client.extract_scene_pdm_scores(overall_only) == [0.65]

    flat_compat = {"score": 0.81}
    assert we_client.extract_scene_pdm_scores(flat_compat) == [0.81]

    bool_ignored = {"score": True, "scenes": {"a": {"score": False}}}
    assert we_client.extract_scene_pdm_scores(bool_ignored) == []

    batch = {"tok1": {"score": 0.71}, "tok2": {"score": 0.82}}
    assert we_client.extract_scene_pdm_scores(None, is_batch=True, batch_results=batch) == [0.71, 0.82]


def test_run_policy_nested_non_failure_skip_and_slot_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ADAGENT_RUNTIME_ROOT", str(tmp_path / "rt"))
    sim_dir = tmp_path / "sim_out"
    rollout = sim_dir / "WE_output" / "openscene_format"
    (rollout / "pdms_pkl").mkdir(parents=True)
    # Create a stray legacy video that MUST NOT be copied when slot isolation is active.
    we_root = tmp_path / "we_root"
    legacy_dir = we_root / "projects" / "SimEngine" / "dbg" / "video_visualizer" / "other_run"
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "other.mp4").write_bytes(b"other-worker-video")

    captured_env: dict[str, str] = {}

    def fake_run_logged(cmd, *, input=None, cwd=None, env=None, log_path=None, json_stdout=False, timeout=None):
        captured_env.clear()
        captured_env.update(env or {})
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({
                "status": "success",
                "result": {
                    "result_dir": str(sim_dir),
                    "reports": [[{"scenario_name": "s1", "succeeded": True}]],
                },
            }),
            stderr="",
        )

    monkeypatch.setattr(we_client, "resolve_policy_inputs", lambda d: {**d, "config_path": "c.py", "checkpoint_path": "m.pth"})
    monkeypatch.setattr(we_client, "scene_frame_count", lambda *_: 24)
    monkeypatch.setattr(we_client, "run_logged", fake_run_logged)
    monkeypatch.setattr(we_client, "summarize_policy_behavior", lambda *a, **kw: {"initial_speed_mps": 6.0})
    monkeypatch.setattr(we_client, "export_ego_sim_frames", lambda *a, **kw: str(tmp_path / "ego.json"))
    monkeypatch.setattr(we_client, "WorldEngineConfig", lambda: SimpleNamespace(project_root=we_root))
    monkeypatch.setattr(
        we_client,
        "read_pdm_subscores",
        lambda *_: {
            "scores_file": str(rollout / "all_scenes_pdm_averages_NR.csv"),
            "overall_average": {"score": 0.77272},
            "scenes": {"2021.10.05-37bec2d7febd5086": {"score": 0.77272}},
        },
    )

    assert "ADAGENT_PREWARM_SLOT" not in os.environ
    with we_client.prewarm_slot_context(1, cpu_thread_cap=8):
        res = we_client.run_policy({
            "scenario_data_folder_path": str(tmp_path),
            "with_dense_reward_manager": True,
            "visualize_video": True,
        })
    assert "ADAGENT_PREWARM_SLOT" not in os.environ
    assert captured_env.get("ADAGENT_PREWARM_SLOT") == "1"
    assert captured_env.get("ADAGENT_DISABLE_LEGACY_VIDEO_FALLBACK") == "1"
    assert captured_env.get("OMP_NUM_THREADS") == "8"
    assert res["candidate_rewards_present"] is False
    assert res["rlft_training_data"] is None
    assert res["rlft_data_report"]["status"] == "skipped_non_failure"
    assert "videos" not in res  # legacy video from another concurrent worker NOT stolen!

    # Direct collect_policy_videos check: fallback disabled ignores legacy dir, enabled copies it.
    assert collect_policy_videos(sim_dir, we_root, time.time() - 5, allow_legacy_fallback=False) == []
    copied = collect_policy_videos(sim_dir, we_root, time.time() - 5, allow_legacy_fallback=True)
    assert len(copied) == 1 and Path(copied[0]).name == "other.mp4"

    # A true failure (PDM < 0.5) missing *_scores.pkl MUST still raise RuntimeError.
    monkeypatch.setattr(
        we_client,
        "read_pdm_subscores",
        lambda *_: {"overall_average": {"score": 0.0}, "scenes": {"s1": {"score": 0.0}}},
    )
    with pytest.raises(RuntimeError, match="without candidate reward files"):
        we_client.run_policy({
            "scenario_data_folder_path": str(tmp_path),
            "with_dense_reward_manager": True,
            "visualize_video": False,
        })


def test_prewarm_slot_layout_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    we_root = tmp_path / "we"
    (we_root / "projects/AlgEngine/closed_loop").mkdir(parents=True)
    (we_root / "projects/AlgEngine/closed_loop/sim_test.py").write_text("# stub\n")
    (we_root / "projects/SimEngine/worldengine/runner").mkdir(parents=True)
    (we_root / "projects/SimEngine/worldengine/runner/run_simulation.py").write_text("# stub\n")
    cfg = tmp_path / "cfg.py"
    ckpt = tmp_path / "ckpt.pth"
    cfg.write_text("# cfg\n")
    ckpt.write_bytes(b"ckpt")
    monkeypatch.delenv("ADAGENT_PREWARM_SLOT", raising=False)

    base_p = {"worldengine_root": str(we_root), "config_path": str(cfg), "checkpoint_path": str(ckpt)}
    f_none = planner_prewarm._layout(base_p)[3]
    f_empty = planner_prewarm._layout({**base_p, "prewarm_slot": ""})[3]
    f_zero = planner_prewarm._layout({**base_p, "prewarm_slot": "0"})[3]
    f_one = planner_prewarm._layout({**base_p, "prewarm_slot": "1"})[3]
    f_two = planner_prewarm._layout({**base_p, "prewarm_slot": "2"})[3]
    assert f_none == f_empty == f_zero
    assert len({f_none, f_one, f_two}) == 3

    base_s = {"worldengine_root": str(we_root)}
    s_none = simulator_prewarm._layout(base_s)[3]
    s_zero = simulator_prewarm._layout({**base_s, "prewarm_slot": "0"})[3]
    s_one = simulator_prewarm._layout({**base_s, "prewarm_slot": "1"})[3]
    s_two = simulator_prewarm._layout({**base_s, "prewarm_slot": "2"})[3]
    assert s_none == s_zero
    assert len({s_none, s_one, s_two}) == 3


def _stub_t1(token: str) -> dict:
    return {
        "status": "success",
        "tool": "failure_analyzer",
        "result": {
            "token": f"2021.09.16-{token}",
            "violation_step": 8,
            "simulation": "exp/batch",
            "failure": {
                "outcome": "collision",
                "failure_driver": "collision_with_vehicle",
                "target_class": "car",
                "map_context": "straight_road",
                "ego_behavior": "自车直行",
                "other_behavior": "切入碰撞",
                "summary": "直路切入碰撞",
            },
            "kinematics": {
                "ego": {"speed_start_mps": 6.0, "speed_violation_mps": 6.0},
                "other": {"size_m": [4.5, 2.0, 1.6], "relative_heading_at_violation_deg": 5.0},
            },
            "environment": {"weather": "clear"},
        },
    }


def _stub_t3(tokens: list[str]) -> dict:
    def _ref(tok: str) -> dict:
        return {
            "scene_id": f"2021.10.01-{tok}",
            "scene_token": tok,
            "sample_root": f"/tmp/{tok}",
            "dataset": "navtrain_ep_per1",
            "matched_camera": "CAM_F0",
            "frame_count": 24,
            "fps": 2.0,
            "frames_path": f"/tmp/{tok}/frames.json",
            "cameras_path": f"/tmp/{tok}/cameras.json",
            "manifest_path": f"/tmp/{tok}/manifest.json",
            "scenario_pkl": f"/tmp/{tok}/all_scenarios.pkl",
        }

    return {
        "status": "success",
        "tool": "video_retriever",
        "result": {
            "video_path": f"/tmp/{tokens[0]}.mp4",
            "match_score": 0.95,
            "mode": "real",
            "source_file": f"/tmp/{tokens[0]}_src.mp4",
            "scene_ref": _ref(tokens[0]),
            "alternatives": [
                {"rank": idx + 2, "video_path": f"/tmp/{tok}.mp4", "match_score": 0.9, "source_file": f"/tmp/{tok}.mp4", "scene_ref": _ref(tok)}
                for idx, tok in enumerate(tokens[1:])
            ],
        },
    }


def test_pipeline_drain_completed_tool05_and_cancel_inflight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    exp_file = tmp_path / "exp.json"
    monkeypatch.setenv("ADAGENT_SCENE_EXPERIENCE_FILE", str(exp_file))
    both_done = threading.Barrier(2, timeout=5.0)
    slow_started = threading.Event()
    slow_cancelled = threading.Event()

    monkeypatch.setattr(rtp, "_call_tool01", lambda p: _stub_t1(p["token"]))
    monkeypatch.setattr(rtp, "_call_tool03", lambda p: _stub_t3(["fast_a", "bonus_b", "slow_c"]))
    monkeypatch.setattr(
        rtp,
        "_call_tool04",
        lambda p, *, key_slot: {
            "status": "success",
            "tool": "edit_planner",
            "result": {
                "suitability": "ready",
                "reasons": ["ok"],
                "attack_input": {"scene_ref": p["retrieval_result"]["result"]["scene_ref"], "instruction": "ok", "operation": "add_vehicle"},
            },
        },
    )

    def fake_t5(attack_args: dict, *, session_suffix: str, key_slot: int, cancel_event: threading.Event | None = None) -> dict:
        ref = attack_args["scene_ref"]
        tok = ref["scene_token"]
        if tok == "slow_c":
            slow_started.set()
            assert cancel_event is not None
            if cancel_event.wait(timeout=5.0):
                slow_cancelled.set()
                return {"status": "cancelled", "tool": "attack_vehicle_editor", "result": {"status": "cancelled", "stop_reason": "quota_reached_cancelled"}}
            raise AssertionError("slow_c was NOT cancelled when quota was reached!")
        # Wait until slow_c is running and both fast_a & bonus_b complete Tool 05 before Tool 06 finishes.
        slow_started.wait(timeout=5.0)
        both_done.wait()
        return {
            "status": "success",
            "tool": "attack_vehicle_editor",
            "result": {
                "status": "completed",
                "scene_id": ref["scene_id"],
                "scene_token": tok,
                "operation": "add_vehicle",
                "target_track": "synthetic_vehicle_001",
                "simulation_input": {
                    "scenario_data_folder_path": str(tmp_path / tok),
                    "scenario_pkl_file_name": "all_scenarios.pkl",
                    "asset_folder_path": str(tmp_path / tok / "assets"),
                },
            },
        }

    def fake_t6(payload: dict) -> dict:
        tok = Path(payload["scenario_data_folder_path"]).name
        time.sleep(0.08)
        return {
            "status": "success",
            "tool": "policy_runner",
            "result": {
                "result_dir": str(tmp_path / tok / "sim"),
                "pdm_subscores": {"scenes": {tok: {"score": 0.0, "first_violation_step": 8.0}}},
                "rlft_data_report": {"status": "ready", "vocab_solvability": {tok: {"solvable": True, "max_safe_vocab_count": 1500}}},
            },
        }

    monkeypatch.setattr(rtp, "_call_tool05", fake_t5)
    monkeypatch.setattr(rtp, "_call_tool06", fake_t6)
    monkeypatch.setattr(rtp, "_call_tool07", lambda p: {"status": "success", "result": {"is_failure_case": True}})

    t0 = time.monotonic()
    summary = rtp.run_trajectory_pipeline(
        simulation="exp/sim",
        tokens=["src_01"],
        top_k=3,
        max_trajectories_per_token=1,
        drain_completed_tool05=True,
        cancel_inflight_on_quota=True,
        tool04_workers=3,
        tool05_workers=3,
        tool06_workers=1,
        no_prewarm=True,
        out_dir=tmp_path / "out",
    )
    elapsed = time.monotonic() - t0

    assert elapsed < 2.5
    assert slow_cancelled.is_set()
    # Both already-completed Tool 05 scenes (fast_a and bonus_b) were drained through Tool 06!
    assert summary["verified_total"] == 2
    assert {v["base_scene_token"] for v in summary["verified_trajectories"]} == {"fast_a", "bonus_b"}
    assert summary["per_token"]["src_01"]["candidates"]["slow_c"]["stage"] == "cancelled_quota_reached"
    # Cancelled scene MUST NOT be poisoned in negative scene_experience!
    exp = load_experience(exp_file)
    assert "slow_c" not in exp.get("scenes", {})


def test_pipeline_global_target_and_parallel_tool06_slots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    slots_seen: set[str | None] = set()
    slot_lock = threading.Lock()
    t6_barrier = threading.Barrier(2, timeout=3.0)

    monkeypatch.setattr(rtp, "_call_tool01", lambda p: _stub_t1(p["token"]))
    monkeypatch.setattr(rtp, "_call_tool03", lambda p: _stub_t3(["b1", "b2"]))
    monkeypatch.setattr(
        rtp,
        "_call_tool04",
        lambda p, *, key_slot: {
            "status": "success",
            "tool": "edit_planner",
            "result": {
                "suitability": "ready",
                "reasons": ["ok"],
                "attack_input": {"scene_ref": p["retrieval_result"]["result"]["scene_ref"], "instruction": "ok", "operation": "add_vehicle"},
            },
        },
    )
    monkeypatch.setattr(
        rtp,
        "_call_tool05",
        lambda a, *, session_suffix, key_slot, cancel_event=None: {
            "status": "success",
            "tool": "attack_vehicle_editor",
            "result": {
                "status": "completed",
                "scene_id": a["scene_ref"]["scene_id"],
                "scene_token": a["scene_ref"]["scene_token"],
                "operation": "add_vehicle",
                "target_track": "synthetic_vehicle_001",
                "simulation_input": {
                    "scenario_data_folder_path": str(tmp_path / a["scene_ref"]["scene_token"]),
                    "scenario_pkl_file_name": "all_scenarios.pkl",
                    "asset_folder_path": str(tmp_path / a["scene_ref"]["scene_token"] / "assets"),
                },
            },
        },
    )

    def fake_t6_parallel(payload: dict) -> dict:
        tok = Path(payload["scenario_data_folder_path"]).name
        with slot_lock:
            slots_seen.add(we_client._PREWARM_SLOT_CTX.get())
        t6_barrier.wait()  # proves both Tool 06 workers run concurrently!
        return {
            "status": "success",
            "tool": "policy_runner",
            "result": {
                "result_dir": str(tmp_path / tok / "sim"),
                "pdm_subscores": {"scenes": {tok: {"score": 0.0, "first_violation_step": 8.0}}},
                "rlft_data_report": {"status": "ready", "vocab_solvability": {tok: {"solvable": True, "max_safe_vocab_count": 1000}}},
            },
        }

    monkeypatch.setattr(rtp, "_call_tool06", fake_t6_parallel)
    monkeypatch.setattr(rtp, "_call_tool07", lambda p: {"status": "success", "result": {"is_failure_case": True}})

    summary = rtp.run_trajectory_pipeline(
        simulation="exp/sim",
        tokens=["src_par"],
        top_k=2,
        tool04_workers=2,
        tool05_workers=2,
        tool06_workers=2,
        no_prewarm=True,
        out_dir=tmp_path / "par_out",
    )
    assert summary["verified_total"] == 2
    assert summary["tool06_workers"] == 2
    assert slots_seen == {"0", "1"}

    # Verify global target_verified_total=1 caps total across 2 tokens (sequential tool06_workers=1).
    monkeypatch.setattr(rtp, "_call_tool03", lambda p: _stub_t3([f"x_{json.loads(Path(p['failure_analysis']).read_text())['result']['token'][-1]}"]))
    monkeypatch.setattr(
        rtp,
        "_call_tool06",
        lambda payload: {
            "status": "success",
            "tool": "policy_runner",
            "result": {
                "result_dir": str(tmp_path / "g"),
                "pdm_subscores": {"scenes": {Path(payload["scenario_data_folder_path"]).name: {"score": 0.0, "first_violation_step": 8.0}}},
                "rlft_data_report": {"status": "ready", "vocab_solvability": {Path(payload["scenario_data_folder_path"]).name: {"solvable": True, "max_safe_vocab_count": 900}}},
            },
        },
    )
    gsum = rtp.run_trajectory_pipeline(
        simulation="exp/sim",
        tokens=["src_a", "src_b"],
        top_k=1,
        target_verified_total=1,
        drain_completed_tool05=True,
        tool06_workers=1,
        no_prewarm=True,
        out_dir=tmp_path / "global_out",
    )
    assert gsum["verified_total"] == 1
    assert gsum["target_verified_total"] == 1


def test_select_collision_tokens_and_relay_batches_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    scores_csv = tmp_path / "scores.csv"
    with scores_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["token", "score", "no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "ego_progress", "first_violation_step"])
        w.writeheader()
        w.writerow({"token": "log-t_offroad", "score": "0.0", "no_at_fault_collisions": "1.0", "drivable_area_compliance": "0.0", "time_to_collision_within_bound": "1.0", "ego_progress": "0.2", "first_violation_step": "8.0"})
        w.writerow({"token": "log-t_early", "score": "0.0", "no_at_fault_collisions": "0.0", "drivable_area_compliance": "1.0", "time_to_collision_within_bound": "0.0", "ego_progress": "0.0", "first_violation_step": "4.0"})
        w.writerow({"token": "log-t_ped", "score": "0.0", "no_at_fault_collisions": "0.0", "drivable_area_compliance": "1.0", "time_to_collision_within_bound": "0.0", "ego_progress": "0.0", "first_violation_step": "8.0"})
        w.writerow({"token": "log-t_bos1", "score": "0.0", "no_at_fault_collisions": "0.0", "drivable_area_compliance": "1.0", "time_to_collision_within_bound": "0.0", "ego_progress": "0.0", "first_violation_step": "8.0"})
        w.writerow({"token": "log-t_pit1", "score": "0.0", "no_at_fault_collisions": "0.0", "drivable_area_compliance": "1.0", "time_to_collision_within_bound": "0.0", "ego_progress": "0.0", "first_violation_step": "8.0"})
        w.writerow({"token": "log-t_pit2", "score": "0.0", "no_at_fault_collisions": "0.0", "drivable_area_compliance": "1.0", "time_to_collision_within_bound": "0.0", "ego_progress": "0.0", "first_violation_step": "7.0"})
        w.writerow({"token": "log-t_pass", "score": "0.9", "no_at_fault_collisions": "1.0", "drivable_area_compliance": "1.0", "time_to_collision_within_bound": "1.0", "ego_progress": "0.9", "first_violation_step": ""})

    scenes_csv = tmp_path / "scenes.csv"
    with scenes_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["scene_id", "map"])
        w.writeheader()
        for tok, mp in [("t_bos1", "boston"), ("t_pit1", "pittsburgh"), ("t_pit2", "pittsburgh"), ("t_ped", "vegas")]:
            w.writerow({"scene_id": f"log-{tok}", "map": mp})

    fake_facts = {
        "t_ped": {"target_class": "pedestrian", "failure_driver": "collision_with_pedestrian"},
        "t_bos1": {"target_class": "car", "failure_driver": "collision_with_vehicle", "kinematics": {"other": {"relative_heading_at_violation_deg": 5.0}}},
        "t_pit1": {"target_class": "bus", "failure_driver": "collision_with_vehicle", "kinematics": {"other": {"relative_heading_at_violation_deg": 175.0}}},
        "t_pit2": {"target_class": "car", "failure_driver": "collision_with_vehicle", "kinematics": {"other": {"relative_heading_at_violation_deg": 170.0}}},
    }
    monkeypatch.setattr(sct, "failure_facts", lambda tok, sim: fake_facts[tok])

    rep = sct.select_collision_tokens(
        simulation="exp/sim",
        scores_csv=scores_csv,
        scenes_csv=scenes_csv,
        inspect_facts=True,
    )
    assert set(rep["tokens"]) == {"t_bos1", "t_pit1", "t_pit2"}
    assert rep["drop_reasons"]["ego_only_offroad"] == 1
    assert rep["drop_reasons"]["early_violation_step_4_lt_6"] == 1
    assert rep["drop_reasons"]["non_vehicle_target:pedestrian"] == 1
    # Balanced ordering should not put both pittsburgh oncoming tokens back-to-back!
    assert rep["tokens"][1] == "t_bos1"

    out_txt = tmp_path / "wl.txt"
    sct.write_whitelist_outputs(rep, out_txt=out_txt, out_json=tmp_path / "wl.json")
    assert rtp._load_tokens_arg([], str(out_txt)) == rep["tokens"]

    # Relay batching: wave_size=2 over 5 tokens -> stops early when target_verified_total=3 is reached.
    assert rrb.partition_waves(["a", "b", "c", "d", "e"], 2) == [["a", "b"], ["c", "d"], ["e"]]
    ran_cmds: list[list[str]] = []

    def fake_wave_sub(cmd: list[str], *, env: dict[str, str], log_path: Path, cwd: Path) -> int:
        ran_cmds.append(cmd)
        out_idx = cmd.index("--out-dir") + 1
        wdir = Path(cmd[out_idx])
        wdir.mkdir(parents=True, exist_ok=True)
        wname = wdir.name
        recs = (
            [
                {"source_token": "a", "base_scene_token": "ba1", "rlft_training_data": {"manifest_path": "/m/1.json"}},
                {"source_token": "b", "base_scene_token": "bb1", "rlft_training_data": {"manifest_path": "/m/2.json"}},
            ]
            if wname == "wave_01"
            else [{"source_token": "c", "base_scene_token": "bc1", "rlft_training_data": {"manifest_path": "/m/3.json"}}]
        )
        (wdir / "pipeline_summary.json").write_text(json.dumps({"verified_trajectories": recs}))
        return 0

    monkeypatch.setattr(rrb, "_run_wave_subprocess", fake_wave_sub)
    monkeypatch.setattr(rrb, "reap_orphan_editing_backends", lambda: [])

    relay_dir = tmp_path / "relay"
    m1 = rrb.run_relay_batches(
        simulation="exp/sim",
        tokens=["a", "b", "c", "d", "e"],
        wave_size=2,
        target_verified_total=3,
        tool06_workers=2,
        out_dir=relay_dir,
        pause_seconds=0.0,
    )
    assert m1["status"] == "target_reached"
    assert m1["verified_total"] == 3
    assert len(ran_cmds) == 2  # wave_03 skipped!
    assert "--drain-completed-tool05" in ran_cmds[0]
    assert ran_cmds[0][ran_cmds[0].index("--target-verified-total") + 1] == "3"
    assert ran_cmds[1][ran_cmds[1].index("--target-verified-total") + 1] == "1"

    # Resume with higher target=4 must skip wave_01 and wave_02 and run ONLY wave_03!
    ran_cmds.clear()
    m2 = rrb.run_relay_batches(
        simulation="exp/sim",
        tokens=["a", "b", "c", "d", "e"],
        wave_size=2,
        target_verified_total=4,
        resume_dir=relay_dir,
        pause_seconds=0.0,
    )
    assert len(ran_cmds) == 1
    assert ran_cmds[0][ran_cmds[0].index("--out-dir") + 1].endswith("wave_03")
    assert m2["verified_total"] == 3  # deduped same (c, bc1) key cleanly


def test_part_a_and_b_experience_dedup_whitelist_and_refinement_spawn_hint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from common.scene_experience import (
        prune_stale_failures,
        query_experience,
        record_success,
        record_tool05_failure,
        record_unsuitable,
    )
    from common.scene_pool import load_excluded_scene_tokens, record_used_scene_token

    exp_file = tmp_path / "exp.json"
    qp = {"map_context": "straight_road", "conflict_role": "oncoming", "operation": "add_vehicle"}
    cat = {"scenes": {"tok_imm": {}, "tok_fast": {}, "tok_old": {}}}

    # 1. Deterministic fast_precheck=True structural reject still hard-excludes on 1st strike.
    record_unsuitable("tok_fast", qp, reasons=["road_height_missing"], fast_precheck=True, path=exp_file)
    q_fast = query_experience(qp, cat, path=exp_file)
    assert "tok_fast" in q_fast["hard_excluded"]

    # 2. Same-role verified_success gives immunity from hard_excluded even after 3 Tool 05 failures.
    record_success("tok_imm", qp, source_token="src1", operation="add_vehicle", achieved_pdm=0.0, path=exp_file)
    for _ in range(3):
        record_tool05_failure("tok_imm", qp, stop_reason="repeated_failure", reason="no goal", path=exp_file)
    q_imm = query_experience(qp, cat, path=exp_file)
    assert "tok_imm" not in q_imm["hard_excluded"]
    assert q_imm["penalties"]["tok_imm"] <= 0.15

    # 3. Boost cap honored (0.0 disables positive boost).
    monkeypatch.setenv("ADAGENT_EXPERIENCE_MAX_BOOST", "0.25")
    assert query_experience(qp, cat, path=exp_file)["boosts"]["tok_imm"] <= 0.25 + 1e-9
    monkeypatch.setenv("ADAGENT_EXPERIENCE_MAX_BOOST", "0.0")
    assert "tok_imm" not in query_experience(qp, cat, path=exp_file)["boosts"]
    monkeypatch.delenv("ADAGENT_EXPERIENCE_MAX_BOOST", raising=False)

    # 4. policy_version isolates older edit_fail entries & prune_stale_failures keeps verified_success.
    monkeypatch.setenv("ADAGENT_EXPERIENCE_POLICY_VERSION", "v1.legacy")
    for _ in range(3):
        record_tool05_failure("tok_old", qp, stop_reason="repeated_failure", reason="old bug", path=exp_file)
    monkeypatch.setenv("ADAGENT_EXPERIENCE_POLICY_VERSION", "v2.24f")
    assert "tok_old" not in query_experience(qp, cat, path=exp_file)["hard_excluded"]
    raw_exp = json.loads(exp_file.read_text(encoding="utf-8"))
    for k, rec in raw_exp["scenes"]["tok_old"]["verified_failures"].items():
        rec["last_updated"] = "2026-12-01T00:00:00+00:00"
    exp_file.write_text(json.dumps(raw_exp), encoding="utf-8")
    bak = tmp_path / "exp.bak.json"
    pruned = prune_stale_failures("2026-12-05T17:00:00", path=exp_file, backup_path=bak)
    assert bak.is_file() and pruned["removed_failure_entries"] >= 1
    after = load_experience(exp_file)
    assert after["scenes"]["tok_old"]["verified_failures"] == {}
    assert len(after["scenes"]["tok_imm"]["verified_success"]) >= 1

    # 5. dedup_scope=pair & max_uses_per_base_scene.
    pool = tmp_path / "used.json"
    record_used_scene_token(pool, "base_1", source_token="src_a")
    record_used_scene_token(pool, "base_1", source_token="src_b")
    record_used_scene_token(pool, "base_2", source_token="src_a")
    assert set(load_excluded_scene_tokens(pool, source_token="src_c", dedup_scope="global")) == {"base_1", "base_2"}
    assert load_excluded_scene_tokens(pool, source_token="src_c", dedup_scope="pair") == []
    assert load_excluded_scene_tokens(pool, source_token="src_a", dedup_scope="pair") == ["base_1", "base_2"]
    assert load_excluded_scene_tokens(pool, source_token="src_c", dedup_scope="pair", max_uses_per_base_scene=2) == ["base_1"]
    assert load_excluded_scene_tokens(pool, source_token="src_a", dedup_scope="none") == []

    # 6. select_collision_tokens maps real structure_facts nearby_vehicles & unlinks temp files.
    tmp_bev = tmp_path / "tool01-bev-demo.png"
    tmp_traj = tmp_path / "tool01-traj-demo.json"
    tmp_bev.write_bytes(b"png")
    tmp_traj.write_text("{}")
    meta = sct._extract_fact_metadata({
        "outcome": "collision",
        "map_location": "us-pa-pittsburgh-hazelwood",
        "ego_kinematics": {"speed_start_mps": 7.5, "displacement_m": 25.0, "yaw_change_deg": 2.0},
        "nearby_vehicles": [
            {"vehicle": "V2", "label": "vehicle", "size_m": [4.5, 2.0, 1.5], "violation_distance_m": 12.0, "min_distance_m": 10.0, "relative_heading_at_violation_deg": 3.0, "kinematics": {"is_stationary": False}},
            {"vehicle": "V1", "label": "vehicle", "size_m": [11.8, 2.6, 3.1], "violation_distance_m": 0.0, "min_distance_m": 0.0, "relative_heading_at_violation_deg": 176.0, "kinematics": {"is_stationary": False}},
        ],
    })
    assert meta["target_class"] == "bus"
    assert meta["conflict_role"] == "oncoming"
    assert meta["target_violation_distance_m"] == 0.0
    sct._unlink_temp_fact_artifact(str(tmp_bev))
    sct._unlink_temp_fact_artifact(str(tmp_traj))
    assert not tmp_bev.exists() and not tmp_traj.exists()

    # 7. Relay command forwards dedup flags when explicitly passed.
    cmd = rrb.build_wave_command(
        python_exe="python", simulation="s", wave_tokens=["t1"], out_dir=tmp_path,
        top_k=5, max_trajectories_per_token=2, remaining_target=10,
        max_retrieval_retries=1, max_refines=1, min_violation_step=6.0, pdm_threshold=None,
        key_lease_mode="request", max_inflight_per_key=1,
        tool04_workers=5, tool05_workers=6, tool06_workers=2,
        drain_completed_tool05=True, cancel_inflight_on_quota=True,
        dedup_scope="pair", max_uses_per_base_scene=3,
    )
    assert cmd[cmd.index("--dedup-scope") + 1] == "pair"
    assert cmd[cmd.index("--max-uses-per-base-scene") + 1] == "3"

    # 8. Refinement preserves attempt=0 verified in-road spawn hint.
    t5_run = tmp_path / "t5_a0"
    sel_file = t5_run / "output/attack/object_selection/output.json"
    sel_file.parent.mkdir(parents=True)
    sel_file.write_text(json.dumps({
        "status": "completed",
        "target": {
            "operation": "add_vehicle",
            "asset_id": "sedan_01",
            "initial_speed_mps": 6.5,
            "initial_state": {"x_m": 31.2, "y_m": -2.4, "yaw_rad": 3.01},
        },
    }))
    refined = rtp.build_refinement_attack_args(
        {"scene_ref": {}, "instruction": "test", "operation": "add_vehicle"},
        t1_result=_stub_t1("src")["result"],
        t6_result={"policy_behavior_summary": {"initial_speed_mps": 6.0}, "collision_report": {}},
        pdm_score=0.73,
        first_violation_step=None,
        solvable=None,
        t5_result={"run_dir": str(t5_run), "operation": "add_vehicle"},
    )
    prev = refined["revision_feedback"]["evidence"]["previous_valid_initial_state"]
    assert prev["x_m"] == 31.2 and prev["y_m"] == -2.4 and prev["asset_id"] == "sedan_01"
    assert "31.20" in refined["revision_feedback"]["guidance"]


def test_batch_global_reservation_and_wall_token_timeouts_and_relay_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 1. Global mode reserves dispatched base scenes across simultaneous sources in the same batch;
    #    pair mode still allows both sources to evaluate the same base scene.
    monkeypatch.setenv("ADAGENT_SCENE_EXPERIENCE_FILE", str(tmp_path / "exp_res.json"))
    monkeypatch.setattr(rtp, "_call_tool01", lambda p: _stub_t1(p["token"]))
    seen_excludes: list[list[str]] = []

    def fake_t3_shared(p: dict) -> dict:
        ex = set(p.get("exclude_scene_tokens") or [])
        seen_excludes.append(sorted(ex))
        pool = [t for t in ("shared_b", "uniq_a", "uniq_b") if t not in ex]
        return _stub_t3(pool or ["fallback_x"])

    monkeypatch.setattr(rtp, "_call_tool03", fake_t3_shared)
    monkeypatch.setattr(
        rtp,
        "_call_tool04",
        lambda p, *, key_slot: {
            "status": "success",
            "tool": "edit_planner",
            "result": {"suitability": "unsuitable", "reasons": ["nope"]},
        },
    )
    sum_global = rtp.run_trajectory_pipeline(
        simulation="exp/sim",
        tokens=["src_g1", "src_g2"],
        top_k=2,
        max_retrieval_retries=0,
        dedup_scope="global",
        no_prewarm=True,
        out_dir=tmp_path / "run_g",
    )
    c1 = set(sum_global["per_token"]["src_g1"]["candidates"].keys())
    c2 = set(sum_global["per_token"]["src_g2"]["candidates"].keys())
    assert c1.isdisjoint(c2), f"global mode collided: {c1} vs {c2}"
    assert "shared_b" in seen_excludes[1]

    seen_excludes.clear()
    sum_pair = rtp.run_trajectory_pipeline(
        simulation="exp/sim",
        tokens=["src_p1", "src_p2"],
        top_k=2,
        max_retrieval_retries=0,
        dedup_scope="pair",
        no_prewarm=True,
        out_dir=tmp_path / "run_p",
    )
    assert "shared_b" in sum_pair["per_token"]["src_p1"]["candidates"]
    assert "shared_b" in sum_pair["per_token"]["src_p2"]["candidates"]

    # 2. --max-wall-minutes cancels lingering Tool 05 cleanly without poisoning experience.
    exp_wall = tmp_path / "exp_wall.json"
    monkeypatch.setenv("ADAGENT_SCENE_EXPERIENCE_FILE", str(exp_wall))
    monkeypatch.setattr(rtp, "_call_tool03", lambda p: _stub_t3(["b_slow"]))
    monkeypatch.setattr(
        rtp,
        "_call_tool04",
        lambda p, *, key_slot: {
            "status": "success",
            "tool": "edit_planner",
            "result": {
                "suitability": "ready",
                "reasons": ["ok"],
                "attack_input": {"scene_ref": p["retrieval_result"]["result"]["scene_ref"], "instruction": "ok", "operation": "add_vehicle"},
            },
        },
    )
    wall_cancelled = threading.Event()

    def fake_t5_hang(attack_args: dict, *, session_suffix: str, key_slot: int, cancel_event: threading.Event | None = None) -> dict:
        assert cancel_event is not None
        if cancel_event.wait(timeout=4.0):
            wall_cancelled.set()
            return {"status": "cancelled", "tool": "attack_vehicle_editor", "result": {"status": "cancelled", "stop_reason": "quota_reached_cancelled"}}
        raise AssertionError("Tool 05 was not cancelled on max_wall_minutes!")

    monkeypatch.setattr(rtp, "_call_tool05", fake_t5_hang)
    sum_wall = rtp.run_trajectory_pipeline(
        simulation="exp/sim",
        tokens=["src_w1"],
        top_k=1,
        max_wall_minutes=0.004,  # 0.24s
        max_retrieval_retries=0,
        no_prewarm=True,
        out_dir=tmp_path / "run_w",
    )
    assert wall_cancelled.is_set()
    assert sum_wall["status"] == "completed"
    assert sum_wall["stop_reason"] == "wall_time_reached"
    assert load_experience(exp_wall)["scenes"] == {}

    # 3. --max-token-minutes stops only the slow token while fast sibling finishes normally.
    monkeypatch.setattr(rtp, "_call_tool03", lambda p: _stub_t3(["bt_slow"] if "src_slow" in p["failure_analysis"] else ["bt_fast"]))

    def fake_t5_mixed(attack_args: dict, *, session_suffix: str, key_slot: int, cancel_event: threading.Event | None = None) -> dict:
        ref = attack_args["scene_ref"]
        tok = ref["scene_token"]
        if tok == "bt_slow":
            assert cancel_event is not None and cancel_event.wait(timeout=4.0)
            return {"status": "cancelled", "tool": "attack_vehicle_editor", "result": {"status": "cancelled", "stop_reason": "quota_reached_cancelled"}}
        return {
            "status": "success",
            "tool": "attack_vehicle_editor",
            "result": {
                "status": "completed",
                "scene_id": ref["scene_id"],
                "scene_token": tok,
                "operation": "add_vehicle",
                "target_track": "synthetic_vehicle_001",
                "simulation_input": {"scenario_data_folder_path": str(tmp_path / tok), "scenario_pkl_file_name": "a.pkl", "asset_folder_path": str(tmp_path / tok)},
            },
        }

    monkeypatch.setattr(rtp, "_call_tool05", fake_t5_mixed)
    monkeypatch.setattr(
        rtp,
        "_call_tool06",
        lambda p: {
            "status": "success",
            "result": {
                "result_dir": str(tmp_path / "sim_fast"),
                "pdm_subscores": {"scenes": {"bt_fast": {"score": 0.0, "first_violation_step": 8.0}}},
                "rlft_data_report": {"status": "ready", "vocab_solvability": {"bt_fast": {"solvable": True, "max_safe_vocab_count": 1000}}},
            },
        },
    )
    monkeypatch.setattr(rtp, "_call_tool07", lambda p: {"status": "success", "result": {"is_failure_case": True}})
    sum_tok = rtp.run_trajectory_pipeline(
        simulation="exp/sim",
        tokens=["src_slow", "src_fast"],
        top_k=1,
        max_trajectories_per_token=1,
        max_token_minutes=0.004,  # 0.24s
        max_retrieval_retries=0,
        tool04_workers=2,
        tool05_workers=2,
        no_prewarm=True,
        out_dir=tmp_path / "run_tok",
    )
    assert sum_tok["per_token"]["src_fast"]["verified_count"] == 1
    assert sum_tok["per_token"]["src_slow"]["status"] == "timed_out"

    # 4. Relay forwards --max-wall-minutes & --max-token-minutes, records partial_wall_time, and cleans relay.pid.
    seen_cmds: list[list[str]] = []

    def fake_relay_wall(cmd: list[str], *, env: dict[str, str], log_path: Path, cwd: Path) -> int:
        seen_cmds.append(cmd)
        wdir = Path(cmd[cmd.index("--out-dir") + 1])
        wdir.mkdir(parents=True, exist_ok=True)
        (wdir / "pipeline_summary.json").write_text(json.dumps({
            "status": "completed",
            "stop_reason": "wall_time_reached",
            "verified_trajectories": [{"source_token": "a", "base_scene_token": "ba1"}],
        }))
        return 0

    monkeypatch.setattr(rrb, "_run_wave_subprocess", fake_relay_wall)
    monkeypatch.setattr(rrb, "reap_orphan_editing_backends", lambda: [])
    rdir = tmp_path / "relay_wall"
    rm = rrb.run_relay_batches(
        simulation="exp/sim",
        tokens=["a", "b", "c", "d"],
        wave_size=2,
        target_verified_total=10,
        max_wall_minutes=240.0,
        max_token_minutes=45.0,
        out_dir=rdir,
        pause_seconds=0.0,
    )
    assert rm["status"] == "wall_time_reached"
    assert rm["verified_total"] == 1
    assert len(seen_cmds) == 1
    assert "--max-wall-minutes" in seen_cmds[0]
    assert seen_cmds[0][seen_cmds[0].index("--max-token-minutes") + 1] == "45.00"
    assert rm["waves"][0]["status"] == "partial_wall_time"
    assert not (rdir / "relay.pid").exists()


def test_balance_exhaustion_circuit_breaker_and_relay_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(rtp, "_detect_api_key_count", lambda default=1: 5)
    monkeypatch.setattr(rtp, "_call_tool01", lambda p: _stub_t1(p["token"]))
    monkeypatch.setattr(rtp, "_call_tool07", lambda p: {"status": "success", "result": {"is_failure_case": True}})

    # 1. Single empty key (balance error interspersed with normal successes) resets counter and does NOT stop.
    monkeypatch.setattr(rtp, "_call_tool03", lambda p: _stub_t3([f"ok_{i}" for i in range(6)]))
    seq_idx = {"n": 0}

    def fake_t4_mixed(p: dict, *, key_slot: int) -> dict:
        i = seq_idx["n"]
        seq_idx["n"] += 1
        if i in (0, 2, 4):
            return {"status": "error", "error": {"message": "HTTP 402 insufficient_balance"}}
        return {"status": "success", "result": {"suitability": "not_suitable", "reasons": ["geom"]}}

    monkeypatch.setattr(rtp, "_call_tool04", fake_t4_mixed)
    s_ok = rtp.run_trajectory_pipeline(
        simulation="exp/sim",
        tokens=["src_mix"],
        top_k=6,
        max_retrieval_retries=0,
        tool04_workers=1,
        tool05_workers=1,
        no_prewarm=True,
        out_dir=tmp_path / "mix_run",
    )
    assert s_ok["stop_reason"] == "completed"
    assert seq_idx["n"] == 6

    # 2. Five consecutive balance errors trigger stop_reason="insufficient_balance" and skip remaining work
    #    (cached Tool 01 responses with meta.cached=True must NOT reset the consecutive error counter).
    monkeypatch.setattr(rtp, "_call_tool01", lambda p: {**_stub_t1(p["token"]), "meta": {"cached": True}})
    monkeypatch.setattr(rtp, "_call_tool03", lambda p: _stub_t3([f"err_{i}" for i in range(8)]))
    err_calls = {"n": 0}

    def fake_t4_empty(p: dict, *, key_slot: int) -> dict:
        err_calls["n"] += 1
        return {"status": "error", "error": {"message": "MiniMax API error: insufficient balance (余额不足)"}}

    monkeypatch.setattr(rtp, "_call_tool04", fake_t4_empty)
    s_stop = rtp.run_trajectory_pipeline(
        simulation="exp/sim",
        tokens=["src_empty_1", "src_empty_2"],
        top_k=8,
        max_retrieval_retries=1,
        tool04_workers=1,
        tool05_workers=1,
        no_prewarm=True,
        out_dir=tmp_path / "empty_run",
    )
    assert s_stop["stop_reason"] == "insufficient_balance"
    assert err_calls["n"] == 5
    assert any(ev.get("stage") == "balance_exhausted_triggered" for ev in s_stop["timeline_events"])

    # 3. Relay stops immediately on wave 1 with status="stopped_insufficient_balance".
    waves_ran: list[str] = []

    def fake_relay_bal(cmd: list[str], *, env: dict[str, str], log_path: Path, cwd: Path) -> int:
        wdir = Path(cmd[cmd.index("--out-dir") + 1])
        wdir.mkdir(parents=True, exist_ok=True)
        waves_ran.append(wdir.name)
        (wdir / "pipeline_summary.json").write_text(json.dumps({
            "status": "completed",
            "stop_reason": "insufficient_balance",
            "verified_trajectories": [],
        }))
        return 0

    monkeypatch.setattr(rrb, "_run_wave_subprocess", fake_relay_bal)
    monkeypatch.setattr(rrb, "reap_orphan_editing_backends", lambda: [])
    rm = rrb.run_relay_batches(
        simulation="exp/sim",
        tokens=["a", "b", "c", "d"],
        wave_size=2,
        target_verified_total=0,
        max_wall_minutes=240.0,
        out_dir=tmp_path / "relay_bal",
        pause_seconds=0.0,
    )
    assert rm["status"] == "stopped_insufficient_balance"
    assert rm["waves"][0]["status"] == "stopped_insufficient_balance"
    assert waves_ran == ["wave_01"]


def test_pdm_threshold_075_propagation_and_tier_tagging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert rtp.classify_pdm_tier(0.0) == "hard_0"
    assert rtp.classify_pdm_tier(0.256) == "nearmiss_lt05"
    assert rtp.classify_pdm_tier(0.68) == "freeze_lt075"
    assert rtp.classify_pdm_tier(0.79) == "yield_ge075"

    seen_env: list[str | None] = []
    monkeypatch.delenv("ADAGENT_PDM_FAILURE_THRESHOLD", raising=False)
    monkeypatch.setattr(rtp, "_call_tool01", lambda p: _stub_t1(p["token"]))
    monkeypatch.setattr(rtp, "_call_tool03", lambda p: _stub_t3(["b_freeze"]))
    monkeypatch.setattr(
        rtp,
        "_call_tool04",
        lambda p, *, key_slot: {
            "status": "success",
            "result": {
                "suitability": "ready",
                "reasons": ["ok"],
                "attack_input": {"scene_ref": p["retrieval_result"]["result"]["scene_ref"], "instruction": "ok", "operation": "add_vehicle"},
            },
        },
    )
    monkeypatch.setattr(
        rtp,
        "_call_tool05",
        lambda a, *, session_suffix, key_slot, cancel_event=None: {
            "status": "success",
            "result": {
                "status": "completed",
                "scene_id": a["scene_ref"]["scene_id"],
                "scene_token": a["scene_ref"]["scene_token"],
                "operation": "add_vehicle",
                "target_track": "synthetic_vehicle_001",
                "simulation_input": {
                    "scenario_data_folder_path": str(tmp_path / "b_freeze"),
                    "scenario_pkl_file_name": "all_scenarios.pkl",
                    "asset_folder_path": str(tmp_path / "b_freeze" / "assets"),
                },
            },
        },
    )

    def fake_t6_freeze(payload: dict) -> dict:
        seen_env.append(os.environ.get("ADAGENT_PDM_FAILURE_THRESHOLD"))
        return {
            "status": "success",
            "result": {
                "result_dir": str(tmp_path / "sim"),
                "pdm_subscores": {"scenes": {"b_freeze": {"score": 0.68, "no_at_fault_collisions": 1.0, "drivable_area_compliance": 1.0, "time_to_collision_within_bound": 1.0, "ego_progress": 0.23, "first_violation_step": None}}},
                "rlft_data_report": {"status": "ready", "vocab_solvability": {"b_freeze": {"solvable": True, "max_safe_vocab_count": 1200}}},
                "rlft_training_data": {"manifest_path": "/m/freeze.json"},
            },
        }

    monkeypatch.setattr(rtp, "_call_tool06", fake_t6_freeze)
    monkeypatch.setattr(rtp, "_call_tool07", lambda p: {"status": "success", "result": {"is_failure_case": False}})
    summ = rtp.run_trajectory_pipeline(
        simulation="exp/sim",
        tokens=["src_frz"],
        top_k=1,
        pdm_threshold=0.75,
        max_retrieval_retries=0,
        tool04_workers=1,
        tool05_workers=1,
        no_prewarm=True,
        out_dir=tmp_path / "frz_out",
    )
    assert seen_env == ["0.75"]
    assert os.environ.get("ADAGENT_PDM_FAILURE_THRESHOLD") is None  # restored cleanly
    assert summ["verified_total"] == 1
    assert summ["verified_trajectories"][0]["pdm_tier"] == "freeze_lt075"
    assert summ["pdm_threshold"] == 0.75


def test_api_key_lease_anti_starvation_aging_and_tool01_defaults(tmp_path: Path):
    import fcntl
    from common.api_key_lease import acquire_api_key_lease
    from tools.tool01_failure_analyzer.schemas import Input as Tool01Input

    assert Tool01Input(token="abc").timeout == 600

    # Keep a persistent live high-priority waiter marker file while slot 0 is free:
    # a low-priority waiter must yield initially, then age in after low_promote_seconds.
    lease_dir = tmp_path / "leases"
    lease_dir.mkdir()
    hw_path = lease_dir / "hw_fake_999.wait"
    hw_fd = os.open(str(hw_path), os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(hw_fd, fcntl.LOCK_EX)
    try:
        t0 = time.monotonic()
        with acquire_api_key_lease(
            priority="low",
            num_slots=1,
            per_key_limit=1,
            lease_dir=lease_dir,
            poll_interval_s=0.02,
            low_promote_seconds=0.12,
        ) as (slot, waited):
            elapsed = time.monotonic() - t0
            assert slot == 0
            assert waited >= 0.10
            assert elapsed < 1.0
    finally:
        fcntl.flock(hw_fd, fcntl.LOCK_UN)
        os.close(hw_fd)





