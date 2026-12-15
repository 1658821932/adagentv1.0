"""Unit tests for Scheme A barrier-free streaming trajectory pipeline."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from common.scene_experience import load_experience
from common.scene_pool import EXCLUDE_ENV_VAR, load_excluded_scene_tokens
from scripts import run_trajectory_pipeline as rtp


@pytest.fixture(autouse=True)
def _isolate_trajectory_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ADAGENT_TRAJECTORY_MEMORY_FILE", str(tmp_path / "trajectory_memory.json"))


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
                "ego_behavior": "自车直行加速",
                "other_behavior": "对向车逼近碰撞",
                "summary": "双向直路对向车碰撞",
            },
            "kinematics": {
                "ego": {"speed_start_mps": 3.5, "speed_violation_mps": 6.5},
                "other": {"size_m": [4.5, 2.0, 1.6], "relative_heading_at_violation_deg": 170.0},
            },
            "environment": {"weather": "cloudy"},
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

    alts = [
        {
            "rank": idx + 2,
            "video_path": f"/tmp/{tok}.mp4",
            "match_score": 0.9 - 0.05 * idx,
            "source_file": f"/tmp/{tok}_src.mp4",
            "scene_ref": _ref(tok),
        }
        for idx, tok in enumerate(tokens[1:])
    ]
    return {
        "status": "success",
        "tool": "video_retriever",
        "result": {
            "video_path": f"/tmp/{tokens[0]}.mp4",
            "match_score": 0.95,
            "mode": "real",
            "source_file": f"/tmp/{tokens[0]}_src.mp4",
            "scene_ref": _ref(tokens[0]),
            "alternatives": alts,
        },
    }


def test_streaming_pipeline_overlaps_stages_without_cancelling_slow_siblings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    timestamps: dict[str, float] = {}
    t_lock = threading.Lock()
    t0 = time.monotonic()

    monkeypatch.setattr(rtp, "_call_tool01", lambda p: _stub_t1(p["token"]))
    monkeypatch.setattr(rtp, "_call_tool03", lambda p: _stub_t3(["fast_1", "mid_2", "slow_3"]))

    def fake_t4(payload: dict, *, key_slot: int) -> dict:
        ref = payload["retrieval_result"]["result"]["scene_ref"]
        tok = ref["scene_token"]
        delays = {"fast_1": 0.02, "mid_2": 0.12, "slow_3": 0.45}
        time.sleep(delays[tok])
        with t_lock:
            timestamps[f"t4_done:{tok}"] = time.monotonic() - t0
        return {
            "status": "success",
            "tool": "edit_planner",
            "result": {
                "suitability": "ready",
                "reasons": ["ready"],
                "attack_input": {"scene_ref": ref, "instruction": "test", "operation": "add_vehicle"},
            },
        }

    def fake_t5(attack_args: dict, *, session_suffix: str, key_slot: int) -> dict:
        ref = attack_args["scene_ref"]
        tok = ref["scene_token"]
        time.sleep(0.03)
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
        time.sleep(0.03)
        with t_lock:
            timestamps[f"t6_done:{tok}"] = time.monotonic() - t0
        return {
            "status": "success",
            "tool": "policy_runner",
            "result": {
                "result_dir": str(tmp_path / tok / "sim"),
                "pdm_subscores": {"scenes": {tok: {"score": 0.0, "first_violation_step": 9.0}}},
                "rlft_data_report": {
                    "status": "ready",
                    "vocab_solvability": {tok: {"solvable": True, "max_safe_vocab_count": 1234}},
                },
            },
        }

    monkeypatch.setattr(rtp, "_call_tool04", fake_t4)
    monkeypatch.setattr(rtp, "_call_tool05", fake_t5)
    monkeypatch.setattr(rtp, "_call_tool06", fake_t6)
    monkeypatch.setattr(rtp, "_call_tool07", lambda p: {"status": "success", "result": {"is_failure_case": True}})

    summary = rtp.run_trajectory_pipeline(
        simulation="exp/sim",
        tokens=["src_01"],
        top_k=3,
        tool04_workers=3,
        tool05_workers=3,
        tool06_workers=1,
        no_prewarm=True,
        out_dir=tmp_path / "out",
    )

    assert summary["status"] == "completed"
    # All 3 distinct base scenes completed with ZERO cancelled slow siblings
    assert summary["verified_total"] == 3
    # fast_1 finished Tool 06 strictly BEFORE slow_3 finished Tool 04 (no sync barrier!)
    assert timestamps["t6_done:fast_1"] < timestamps["t4_done:slow_3"]


def test_pipeline_one_shot_refinement_rescues_and_caps_at_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    attempts_seen: dict[str, list[tuple[int, float | None, str | None]]] = {"rescue": [], "hopeless": []}

    monkeypatch.setattr(rtp, "_call_tool01", lambda p: _stub_t1(p["token"]))
    monkeypatch.setattr(rtp, "_call_tool03", lambda p: _stub_t3(["rescue", "hopeless"]))
    monkeypatch.setattr(
        rtp,
        "_call_tool04",
        lambda payload, *, key_slot: {
            "status": "success",
            "tool": "edit_planner",
            "result": {
                "suitability": "ready",
                "reasons": ["ready"],
                "attack_input": {
                    "scene_ref": payload["retrieval_result"]["result"]["scene_ref"],
                    "instruction": "test",
                    "operation": "add_vehicle",
                },
            },
        },
    )

    def fake_t5(attack_args: dict, *, session_suffix: str, key_slot: int) -> dict:
        ref = attack_args["scene_ref"]
        tok = ref["scene_token"]
        att = 0 if "_a0" in session_suffix else 1 if "_a1" in session_suffix else 2
        attempts_seen[tok].append((
            att,
            attack_args.get("ego_history_target_speed_mps"),
            attack_args.get("revision_feedback"),
        ))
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
                    "scenario_data_folder_path": str(tmp_path / f"{tok}_a{att}"),
                    "scenario_pkl_file_name": "all_scenarios.pkl",
                    "asset_folder_path": str(tmp_path / f"{tok}_a{att}" / "assets"),
                },
            },
        }

    def fake_t6(payload: dict) -> dict:
        folder = Path(payload["scenario_data_folder_path"]).name
        tok, att_str = folder.rsplit("_a", 1)
        att = int(att_str)
        if tok == "rescue" and att == 1:
            return {
                "status": "success",
                "tool": "policy_runner",
                "result": {
                    "result_dir": str(tmp_path / folder / "sim"),
                    "pdm_subscores": {"scenes": {tok: {"score": 0.0, "first_violation_step": 8.0}}},
                    "rlft_data_report": {
                        "status": "ready",
                        "vocab_solvability": {tok: {"solvable": True, "max_safe_vocab_count": 900}},
                    },
                },
            }
        # First attempt of rescue, and both attempts of hopeless, return non-failure PDM
        return {
            "status": "success",
            "tool": "policy_runner",
            "result": {
                "result_dir": str(tmp_path / folder / "sim"),
                "pdm_subscores": {"scenes": {tok: {"score": 0.68, "first_violation_step": None}}},
                "policy_behavior_summary": {"initial_speed_mps": 4.2, "stopped_detected": False},
                "collision_report": {"min_target_clearance_m": 2.4, "closest_approach": {"time_s": 5.0, "target_forward_m": 3.0, "target_left_m": 0.5}},
                "rlft_data_report": {"status": "skipped_non_failure", "eligible_scene_count": 0},
            },
        }

    monkeypatch.setattr(rtp, "_call_tool05", fake_t5)
    monkeypatch.setattr(rtp, "_call_tool06", fake_t6)
    monkeypatch.setattr(rtp, "_call_tool07", lambda p: {"status": "success", "result": {"is_failure_case": True}})

    summary = rtp.run_trajectory_pipeline(
        simulation="exp/sim",
        tokens=["src_ref"],
        top_k=2,
        max_refines=1,
        no_prewarm=True,
        out_dir=tmp_path / "out",
    )

    assert summary["verified_total"] == 1
    assert summary["verified_trajectories"][0]["base_scene_token"] == "rescue"
    assert summary["verified_trajectories"][0]["attempt"] == 1
    assert len(attempts_seen["rescue"]) == 2
    assert attempts_seen["rescue"][1][1] is not None and attempts_seen["rescue"][1][1] > 4.2
    rev_fb = attempts_seen["rescue"][1][2]
    assert isinstance(rev_fb, dict)
    assert rev_fb["outcome"] == "non_failure_pass"
    assert "PDM=0.680" in rev_fb["guidance"]
    # Strictly capped at 1 refinement (2 total attempts: a0, a1)
    assert len(attempts_seen["hopeless"]) == 2


def test_pipeline_multi_token_quota_retrieval_retry_and_experience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    exp_file = tmp_path / "scene_experience.json"
    pool_file = tmp_path / "used_base_scenes.json"
    monkeypatch.setenv("ADAGENT_SCENE_EXPERIENCE_FILE", str(exp_file))
    monkeypatch.setenv(EXCLUDE_ENV_VAR, str(pool_file))

    t3_calls: dict[str, int] = {"src_a": 0, "src_b": 0}

    monkeypatch.setattr(rtp, "_call_tool01", lambda p: _stub_t1(p["token"]))

    def fake_t3(payload: dict) -> dict:
        t1_data = json.loads(Path(payload["failure_analysis"]).read_text(encoding="utf-8"))
        src = t1_data["result"]["token"].split("-")[-1]
        t3_calls[src] += 1
        if src == "src_a" and t3_calls[src] == 1:
            return _stub_t3(["a_bad1", "a_bad2"])
        if src == "src_a":
            assert set(payload.get("exclude_scene_tokens") or []) == {"a_bad1", "a_bad2"}
            return _stub_t3(["a_fail5", "a_good"])
        return _stub_t3(["b_good1", "b_extra"])

    def fake_t4(payload: dict, *, key_slot: int) -> dict:
        ref = payload["retrieval_result"]["result"]["scene_ref"]
        tok = ref["scene_token"]
        if tok.startswith("a_bad"):
            return {
                "status": "success",
                "tool": "edit_planner",
                "result": {
                    "suitability": "unsuitable",
                    "reasons": ["bad road"],
                    "retrieval_suggestion": "双向城市直路，无隔离",
                },
            }
        return {
            "status": "success",
            "tool": "edit_planner",
            "result": {
                "suitability": "ready",
                "reasons": ["ok"],
                "attack_input": {"scene_ref": ref, "instruction": "ok", "operation": "add_vehicle"},
            },
        }

    def fake_t5(attack_args: dict, *, session_suffix: str, key_slot: int) -> dict:
        ref = attack_args["scene_ref"]
        tok = ref["scene_token"]
        if tok == "a_fail5":
            return {
                "status": "success",
                "tool": "attack_vehicle_editor",
                "result": {
                    "status": "unable_to_complete",
                    "stop_reason": "no_conflict_trajectory",
                    "reason": "no valid trajectories due to road height map",
                },
            }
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
        return {
            "status": "success",
            "tool": "policy_runner",
            "result": {
                "result_dir": str(tmp_path / tok / "sim"),
                "pdm_subscores": {"scenes": {tok: {"score": 0.0, "first_violation_step": 10.0}}},
                "rlft_data_report": {
                    "status": "ready",
                    "vocab_solvability": {tok: {"solvable": True, "max_safe_vocab_count": 2000}},
                },
            },
        }

    monkeypatch.setattr(rtp, "_call_tool03", fake_t3)
    monkeypatch.setattr(rtp, "_call_tool04", fake_t4)
    monkeypatch.setattr(rtp, "_call_tool05", fake_t5)
    monkeypatch.setattr(rtp, "_call_tool06", fake_t6)
    monkeypatch.setattr(rtp, "_call_tool07", lambda p: {"status": "success", "result": {"is_failure_case": True}})

    summary = rtp.run_trajectory_pipeline(
        simulation="exp/sim",
        tokens=["src_a", "src_b"],
        top_k=2,
        max_trajectories_per_token=1,
        tool04_workers=2,
        tool05_workers=2,
        tool06_workers=1,
        no_prewarm=True,
        out_dir=tmp_path / "out",
    )

    assert t3_calls["src_a"] == 2
    assert summary["verified_total"] == 2
    assert summary["per_token"]["src_a"]["verified_count"] == 1
    assert summary["per_token"]["src_b"]["verified_count"] == 1
    used = set(load_excluded_scene_tokens(pool_file))
    assert {"a_good", "b_good1"} <= used
    exp = load_experience(exp_file)
    assert "a_fail5" in exp["scenes"] and exp["scenes"]["a_fail5"]["verified_failures"]
    assert "a_good" in exp["scenes"] and exp["scenes"]["a_good"]["verified_success"]


def test_role_aware_requirement_and_crowding_filter():
    from common.scene_catalog import score_scene

    cut_in_t1 = {
        "result": {
            "token": "src-cutin",
            "failure": {
                "failure_driver": "collision_with_vehicle",
                "map_context": "straight_road",
                "other_behavior": "左前方同向车向右并线切入",
                "summary": "直路左侧同向车切入碰撞",
            },
            "kinematics": {
                "ego": {"displacement_m": 20.0, "yaw_change_deg": 1.0, "speed_start_mps": 6.0},
                "other": {"is_stationary": False, "relative_heading_at_violation_deg": 8.0, "rel_lat_at_start_m": 3.0},
            },
            "environment": {"weather": "clear"},
        }
    }
    q = rtp.build_compact_requirement(cut_in_t1)
    assert "同向多车道直路" in q
    assert "左侧同向邻道空旷" in q
    assert "双向" not in q

    qp = {"conflict_role": "oncoming", "map_context": "straight_road", "ego_maneuver": "straight", "operation": "add_vehicle", "need_clear_space": True}
    base = {"eligible": True, "recon_covered": True, "images_complete": True, "available_roles": ["oncoming"], "oncoming_unseparated": True, "ego_maneuver": "straight", "map_contexts": ["straight_road"], "ego_speed_15s_mps": 6.0}
    ok_jam, _, reasons_jam = score_scene({**base, "ahead_vehicle_count": 35, "clear_ahead": False}, qp, strict_role=True)
    assert ok_jam is False and any("severely_crowded_ahead" in r for r in reasons_jam)
    ok_sparse, sc_sparse, _ = score_scene({**base, "ahead_vehicle_count": 1, "clear_ahead": False}, qp, strict_role=True)
    ok_busy, sc_busy, _ = score_scene({**base, "ahead_vehicle_count": 18, "clear_ahead": False}, qp, strict_role=True)
    assert ok_sparse and ok_busy and sc_sparse > sc_busy + 0.1


def test_key_lease_pool_enforces_cap_and_prioritizes_tool05():
    pool = rtp._KeyLeasePool(num_keys=2, per_key_limit=1)
    active = 0
    peak = 0
    guard = threading.Lock()
    order: list[str] = []

    with pool.acquire(high_priority=False) as s0, pool.acquire(high_priority=False) as s1:
        assert {s0, s1} == {0, 1}
        def _waiter(label: str, hp: bool):
            nonlocal active, peak
            with pool.acquire(high_priority=hp):
                with guard:
                    order.append(label)
                    active += 1
                    peak = max(peak, active)
                time.sleep(0.05)
                with guard:
                    active -= 1
        t_low = threading.Thread(target=_waiter, args=("t04", False))
        t_high = threading.Thread(target=_waiter, args=("t05", True))
        t_low.start()
        time.sleep(0.02)
        t_high.start()
        time.sleep(0.02)
    t_low.join(timeout=2.0)
    t_high.join(timeout=2.0)
    assert peak <= 2
    assert order[0] == "t05"


def test_llm_client_chat_streams_with_null_delta_and_retry_cap(monkeypatch: pytest.MonkeyPatch):
    from types import SimpleNamespace
    from agent.llm_client import LLMClient

    class _FakeStream:
        def __init__(self, chunks):
            self._chunks = list(chunks)
            self.closed = False
        def __iter__(self):
            return iter(self._chunks)
        def close(self):
            self.closed = True

    c = object.__new__(LLMClient)
    c.model = "MiniMax-M4"
    c.base_url = "https://example.invalid/v1"
    c.api_key = "sk-test"
    c._api_keys = ["sk-test"]
    c.timeout = 120
    c.no_output_timeout = 30.0
    c.max_tokens = 1024
    c.on_delta = None
    c.request_profile = {"request_dialect": "thinking", "thinking_mode": "enabled", "reasoning_effort": "max"}
    captured = {}

    stream = _FakeStream([
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(reasoning_content="think...", content=None), finish_reason=None)], usage=None),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(reasoning_content=None, content='{"ok":'), finish_reason=None)], usage=None),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(reasoning_content=None, content=' true}'), finish_reason="stop")], usage=None),
        # Trailing MiniMax-M4 usage chunk with choice.delta=None
        SimpleNamespace(choices=[SimpleNamespace(delta=None, finish_reason=None)], usage=SimpleNamespace(model_dump=lambda: {"total_tokens": 42})),
    ])

    def fake_create(**kw):
        captured.update(kw)
        return stream

    c.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    out = c.chat([{"role": "user", "content": "hi"}])
    assert out == '{"ok": true}'
    assert captured.get("stream") is True
    assert stream.closed is True
    assert c.last_usage == {"total_tokens": 42}
    assert c.last_request_metrics["chunks"] == 4


def test_tool04_local_anchor_snap_fixes_centerline_offset_without_vlm_retry(tmp_path: Path):
    from tools.tool04_edit_planner import real as tool04_real

    frames_p = tmp_path / "frames.json"
    frames_p.write_text(json.dumps([{"ego2global": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}]), encoding="utf-8")
    rendered = {
        "ego_bev_xy": [[2.0 * i, 0.0] for i in range(16)],
        "placeable_lanes": [
            [[0.0, 0.0], [60.0, 0.0]],
            [[60.0, 3.5], [0.0, 3.5]],
        ],
    }
    # S1 is 2.8m north of oncoming centerline y=3.5 (>2.2m miss -> should auto-snap onto y=3.5!)
    plans = [
        {"start_xy": [40.0, 6.3], "rationale": "slightly north of oncoming lane"},
        {"start_xy": [48.0, 3.5], "rationale": "already exact"},
    ]
    snapped, n = tool04_real._snap_geometric_anchors_locally(frames_p, plans, rendered, "oncoming")
    assert n == 1
    assert abs(snapped[0]["start_xy"][1] - 3.5) <= 0.1
    issues, ok = tool04_real._check_attack_plans_geometry(frames_p, snapped, rendered, "oncoming")
    assert issues == [] and len(ok) == 2

    # Wrong-direction lane (semantic error) must NOT be silently auto-snapped!
    wrong_dir = [{"start_xy": [36.0, 0.0], "rationale": "wrong lane"}]
    snapped_w, n_w = tool04_real._snap_geometric_anchors_locally(frames_p, wrong_dir, rendered, "oncoming")
    assert n_w == 0 and snapped_w[0]["start_xy"] == [36.0, 0.0]


def test_gap_driven_replenishment_triggers_on_tool05_shortfall_despite_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Regression test: when quota=2 and round 0 produces ready>=1 that later fails Tool 05,
    replenishment MUST trigger automatically instead of waiting for ready_count==0."""
    t3_calls: list[list[str]] = []
    monkeypatch.setattr(rtp, "_call_tool01", lambda p: _stub_t1(p["token"]))

    def fake_t3(payload: dict) -> dict:
        t3_calls.append(sorted(payload.get("exclude_scene_tokens") or []))
        if len(t3_calls) == 1:
            return _stub_t3(["r0_rej", "r0_t5fail", "r0_good"])
        return _stub_t3(["r1_good"])

    def fake_t4(payload: dict, *, key_slot: int) -> dict:
        ref = payload["retrieval_result"]["result"]["scene_ref"]
        tok = ref["scene_token"]
        if tok == "r0_rej":
            return {"status": "success", "tool": "edit_planner", "result": {"suitability": "unsuitable", "reasons": ["crowded"]}}
        return {
            "status": "success",
            "tool": "edit_planner",
            "result": {
                "suitability": "ready",
                "reasons": ["ok"],
                "attack_input": {"scene_ref": ref, "instruction": "ok", "operation": "add_vehicle"},
            },
        }

    def fake_t5(attack_args: dict, *, session_suffix: str, key_slot: int) -> dict:
        ref = attack_args["scene_ref"]
        tok = ref["scene_token"]
        if tok == "r0_t5fail":
            time.sleep(0.02)
            return {
                "status": "success",
                "tool": "attack_vehicle_editor",
                "result": {"status": "unable_to_complete", "stop_reason": "repeated_failure", "reason": "no_feasible_goal"},
            }
        if tok == "r0_good":
            time.sleep(0.12)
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
        return {
            "status": "success",
            "tool": "policy_runner",
            "result": {
                "result_dir": str(tmp_path / tok / "sim"),
                "pdm_subscores": {"scenes": {tok: {"score": 0.0, "first_violation_step": 8.0}}},
                "rlft_data_report": {
                    "status": "ready",
                    "vocab_solvability": {tok: {"solvable": True, "max_safe_vocab_count": 1500}},
                },
            },
        }

    monkeypatch.setattr(rtp, "_call_tool03", fake_t3)
    monkeypatch.setattr(rtp, "_call_tool04", fake_t4)
    monkeypatch.setattr(rtp, "_call_tool05", fake_t5)
    monkeypatch.setattr(rtp, "_call_tool06", fake_t6)
    monkeypatch.setattr(rtp, "_call_tool07", lambda p: {"status": "success", "result": {"is_failure_case": True}})

    summary = rtp.run_trajectory_pipeline(
        simulation="exp/sim",
        tokens=["src_gap"],
        top_k=3,
        max_trajectories_per_token=2,
        max_retrieval_retries=2,
        tool04_workers=3,
        tool05_workers=3,
        tool06_workers=1,
        no_prewarm=True,
        out_dir=tmp_path / "out",
    )

    assert len(t3_calls) == 2
    assert set(t3_calls[1]) == {"r0_rej", "r0_t5fail", "r0_good"}
    assert summary["verified_total"] == 2
    assert {v["base_scene_token"] for v in summary["verified_trajectories"]} == {"r0_good", "r1_good"}
    assert summary["key_lease_mode"] == "request"
    assert any(ev["stage"] == "replenish_triggered" and ev["round"] == 1 for ev in summary["timeline_events"])


def test_cross_process_request_key_lease_priority_reap_and_subprocess(tmp_path: Path):
    import subprocess
    import sys
    from common.api_key_lease import acquire_api_key_lease

    lease_dir = tmp_path / "leases"
    lease_dir.mkdir()
    stale = lease_dir / "hw_999999_0_0.wait"
    stale.write_text("orphan", encoding="utf-8")

    # Stale unlocked waiter file is automatically reaped so low-priority never starves.
    with acquire_api_key_lease(
        priority="low", num_slots=2, per_key_limit=1, lease_dir=lease_dir, poll_interval_s=0.01
    ) as (slot0, _):
        assert slot0 in (0, 1)
        assert not stale.exists()

    # High-priority waiter preempts low-priority waiter when both slots are occupied.
    order: list[str] = []
    guard = threading.Lock()
    with acquire_api_key_lease(priority="low", preferred_slot=0, num_slots=2, per_key_limit=1, lease_dir=lease_dir, poll_interval_s=0.01) as (s0, _), \
         acquire_api_key_lease(priority="low", preferred_slot=1, num_slots=2, per_key_limit=1, lease_dir=lease_dir, poll_interval_s=0.01) as (s1, _):
        assert {s0, s1} == {0, 1}

        def _waiter(label: str, prio: str):
            with acquire_api_key_lease(priority=prio, num_slots=2, per_key_limit=1, lease_dir=lease_dir, poll_interval_s=0.01):
                with guard:
                    order.append(label)
                time.sleep(0.05)

        tl = threading.Thread(target=_waiter, args=("t04", "low"))
        th = threading.Thread(target=_waiter, args=("t05", "high"))
        tl.start()
        time.sleep(0.03)
        th.start()
        time.sleep(0.04)
    tl.join(timeout=2.0)
    th.join(timeout=2.0)
    assert order[0] == "t05"

    # Real cross-process mutual exclusion via flock.
    ready_flag = tmp_path / "child_locked"
    repo_root = str(Path(__file__).resolve().parents[1])
    code = (
        f"import sys, time; from pathlib import Path; sys.path.insert(0, {repo_root!r}); "
        f"from common.api_key_lease import acquire_api_key_lease; "
        f"cm = acquire_api_key_lease(priority='high', num_slots=1, per_key_limit=1, lease_dir={str(lease_dir)!r}, poll_interval_s=0.01); "
        f"s, _ = cm.__enter__(); Path({str(ready_flag)!r}).write_text(str(s)); time.sleep(0.18); cm.__exit__(None, None, None)"
    )
    proc = subprocess.Popen([sys.executable, "-c", code])
    try:
        deadline = time.monotonic() + 3.0
        while not ready_flag.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready_flag.exists()
        with acquire_api_key_lease(priority="low", num_slots=1, per_key_limit=1, lease_dir=lease_dir, poll_interval_s=0.01) as (slot_after, wait_s):
            assert slot_after == 0
            assert wait_s >= 0.08
    finally:
        proc.wait(timeout=5.0)


def test_llm_client_dynamically_picks_free_request_lease_slot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from types import SimpleNamespace
    from agent.llm_client import LLMClient
    from common.api_key_lease import LEASE_DIR_ENV, LEASE_PER_KEY_ENV, LEASE_SLOTS_ENV, acquire_api_key_lease

    lease_dir = tmp_path / "req_leases"
    monkeypatch.setenv(LEASE_DIR_ENV, str(lease_dir))
    monkeypatch.setenv(LEASE_SLOTS_ENV, "2")
    monkeypatch.setenv(LEASE_PER_KEY_ENV, "1")

    c = object.__new__(LLMClient)
    c.model = "MiniMax-M4"
    c.base_url = "https://example.invalid/v1"
    c.api_key = "sk-0"
    c._api_keys = ["sk-0", "sk-1"]
    c._key_slot = 0
    c._slot_clients = {}
    c._slot_clients_lock = threading.Lock()
    c.timeout = 60
    c.no_output_timeout = 30.0
    c.max_tokens = 256
    c.on_delta = None
    c.request_profile = {}
    c.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
                    usage=None,
                )
            )
        )
    )

    with acquire_api_key_lease(priority="high", preferred_slot=0, num_slots=2, per_key_limit=1, lease_dir=lease_dir):
        assert c.chat([{"role": "user", "content": "hi"}]) == "ok"
        assert c.last_request_metrics["key_slot"] == 1
        # Slot 1 must already be released once chat() returns!
        with acquire_api_key_lease(priority="low", preferred_slot=1, num_slots=2, per_key_limit=1, lease_dir=lease_dir, poll_interval_s=0.01) as (reacq, wait_s):
            assert reacq == 1 and wait_s < 0.05


def test_pipeline_auto_multi_mcts_branches_and_shared_grace_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    observed_mcts_paths: list[str] = []
    seen_first_completed_in_b2: list[bool] = []

    monkeypatch.setattr(rtp, "_call_tool01", lambda p: _stub_t1(p["token"]))
    monkeypatch.setattr(rtp, "_call_tool03", lambda p: _stub_t3(["base_mcts"]))

    def fake_t4(payload: dict, *, key_slot: int) -> dict:
        assert payload.get("operation") == "auto_multi"
        assert payload.get("max_branches") == 2
        ref = payload["retrieval_result"]["result"]["scene_ref"]
        return {
            "status": "success",
            "tool": "edit_planner",
            "result": {
                "suitability": "ready",
                "reasons": ["heterogeneous ready"],
                "attack_input": {"scene_ref": ref, "instruction": "b1", "operation": "edit_existing", "target_track": "1111222233334444"},
                "branches": [
                    {
                        "branch_id": "B1",
                        "operation": "edit_existing",
                        "attack_input": {"scene_ref": ref, "instruction": "b1", "operation": "edit_existing", "target_track": "1111222233334444"},
                    },
                    {
                        "branch_id": "B2",
                        "operation": "add_vehicle",
                        "attack_input": {"scene_ref": ref, "instruction": "b2", "operation": "add_vehicle"},
                    },
                ],
            },
        }

    def fake_t5(attack_args: dict, *, session_suffix: str, key_slot: int, cancel_event=None, mcts_state_path=None) -> dict:
        assert mcts_state_path is not None
        observed_mcts_paths.append(mcts_state_path)
        ref = attack_args["scene_ref"]
        op = attack_args["operation"]
        bid = "B1" if "_B1_" in session_suffix else "B2"
        if bid == "B2":
            # Wait briefly so B1 completes first and stamps first_completed_wall_s
            for _ in range(40):
                state = json.loads(Path(mcts_state_path).read_text(encoding="utf-8"))
                if state.get("first_completed_wall_s") is not None:
                    seen_first_completed_in_b2.append(True)
                    break
                time.sleep(0.01)
        return {
            "status": "success",
            "tool": "attack_vehicle_editor",
            "result": {
                "status": "completed",
                "scene_id": ref["scene_id"],
                "scene_token": ref["scene_token"],
                "operation": op,
                "target_track": "1111222233334444" if op == "edit_existing" else "synthetic_vehicle_001",
                "simulation_input": {
                    "scenario_data_folder_path": str(tmp_path / f"{ref['scene_token']}_{bid}"),
                    "scenario_pkl_file_name": "all_scenarios.pkl",
                    "asset_folder_path": str(tmp_path / f"{ref['scene_token']}_{bid}" / "assets"),
                },
            },
        }

    def fake_t6(payload: dict) -> dict:
        folder = Path(payload["scenario_data_folder_path"]).name
        return {
            "status": "success",
            "tool": "policy_runner",
            "result": {
                "result_dir": str(tmp_path / folder / "sim"),
                "pdm_subscores": {"scenes": {"base_mcts": {"score": 0.0, "first_violation_step": 8.0}}},
                "rlft_data_report": {
                    "status": "ready",
                    "vocab_solvability": {"base_mcts": {"solvable": True, "max_safe_vocab_count": 777}},
                },
            },
        }

    monkeypatch.setattr(rtp, "_call_tool04", fake_t4)
    monkeypatch.setattr(rtp, "_call_tool05", fake_t5)
    monkeypatch.setattr(rtp, "_call_tool06", fake_t6)
    monkeypatch.setattr(rtp, "_call_tool07", lambda p: {"status": "success", "result": {"is_failure_case": True}})

    summary = rtp.run_trajectory_pipeline(
        simulation="exp/sim",
        tokens=["src_mcts"],
        operation="auto_multi",
        max_branches=2,
        mcts_grace_seconds=90.0,
        top_k=1,
        tool04_workers=1,
        tool05_workers=2,
        tool06_workers=1,
        no_prewarm=True,
        out_dir=tmp_path / "out_mcts",
    )
    assert summary["status"] == "completed"
    assert summary["operation"] == "auto_multi"
    assert summary["verified_total"] == 2
    assert {r["branch_id"] for r in summary["verified_trajectories"]} == {"B1", "B2"}
    assert {r["operation"] for r in summary["verified_trajectories"]} == {"edit_existing", "add_vehicle"}
    assert len(set(observed_mcts_paths)) == 1
    assert seen_first_completed_in_b2 == [True]
    state = json.loads(Path(observed_mcts_paths[0]).read_text(encoding="utf-8"))
    assert state["first_branch_id"] == "B1"
    assert state["grace_after_first_s"] == 90.0


def test_target_interaction_relevance_gates_non_target_hard0(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ADAGENT_REQUIRE_TARGET_HIT_ON_HARD0", raising=False)
    monkeypatch.delenv("ADAGENT_MAX_TARGET_CLEARANCE_M", raising=False)

    # Case 1: hard_0 (pdm_score=0.0) WITH target_collision_detected=True -> accepted
    ok, reason, clr = rtp._check_target_interaction_relevance(
        {"collision_report": {"target_collision_detected": True, "min_target_clearance_m": 0.0}},
        operation="add_vehicle",
        failure_driver="collision_with_vehicle",
        pdm_score=0.0,
    )
    assert ok is True and reason is None and clr == 0.0

    # Case 2: hard_0 (pdm_score=0.0) WITHOUT target hit (like 00e08ab8 B2 swerve + offroad) -> rejected
    ok2, reason2, clr2 = rtp._check_target_interaction_relevance(
        {"collision_report": {"target_collision_detected": False, "min_target_clearance_m": 0.096}},
        operation="add_vehicle",
        failure_driver="collision_with_vehicle",
        pdm_score=0.0,
    )
    assert ok2 is False
    assert reason2 == "non_target_collision_or_offroad"
    assert clr2 == pytest.approx(0.096)

    # Case 3: near-miss (0 < pdm_score < threshold) within 5.0m clearance -> accepted
    ok3, reason3, clr3 = rtp._check_target_interaction_relevance(
        {"collision_report": {"target_collision_detected": False, "min_target_clearance_m": 1.25}},
        operation="edit_existing",
        failure_driver="collision_with_vehicle",
        pdm_score=0.35,
    )
    assert ok3 is True and reason3 is None and clr3 == pytest.approx(1.25)

    # Case 4: near-miss / degraded score far from target (> 5.0m) -> rejected
    ok4, reason4, _ = rtp._check_target_interaction_relevance(
        {"collision_report": {"target_collision_detected": False, "min_target_clearance_m": 8.2}},
        operation="edit_existing",
        failure_driver="collision_with_vehicle",
        pdm_score=0.35,
    )
    assert ok4 is False
    assert reason4 == "unrelated_ego_offroad"


def test_same_op_duplicate_base_branch_is_skipped_after_first_verifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ADAGENT_MAX_VERIFIED_PER_BASE_OP", raising=False)
    monkeypatch.setattr(rtp, "_call_tool01", lambda p: _stub_t1(p["token"]))
    monkeypatch.setattr(rtp, "_call_tool03", lambda p: _stub_t3(["base_dup"]))
    monkeypatch.setattr(
        rtp,
        "_call_tool04",
        lambda payload, *, key_slot: {
            "status": "success",
            "tool": "edit_planner",
            "result": {
                "suitability": "ready",
                "reasons": ["two add_vehicle branches"],
                "attack_input": {"scene_ref": payload["retrieval_result"]["result"]["scene_ref"], "instruction": "b1", "operation": "add_vehicle"},
                "branches": [
                    {
                        "branch_id": "B1",
                        "operation": "add_vehicle",
                        "attack_input": {"scene_ref": payload["retrieval_result"]["result"]["scene_ref"], "instruction": "b1", "operation": "add_vehicle"},
                    },
                    {
                        "branch_id": "B2",
                        "operation": "add_vehicle",
                        "attack_input": {"scene_ref": payload["retrieval_result"]["result"]["scene_ref"], "instruction": "b2", "operation": "add_vehicle"},
                    },
                ],
            },
        },
    )
    t6_calls: list[str] = []

    def fake_t5(attack_args: dict, *, session_suffix: str, key_slot: int, cancel_event=None, mcts_state_path=None) -> dict:
        bid = "B1" if "_B1_" in session_suffix else "B2"
        if bid == "B2":
            time.sleep(0.15)
        ref = attack_args["scene_ref"]
        return {
            "status": "success",
            "tool": "attack_vehicle_editor",
            "result": {
                "status": "completed",
                "scene_id": ref["scene_id"],
                "scene_token": ref["scene_token"],
                "operation": "add_vehicle",
                "target_track": "synthetic_vehicle_001",
                "simulation_input": {
                    "scenario_data_folder_path": str(tmp_path / f"{ref['scene_token']}_{bid}"),
                    "scenario_pkl_file_name": "all_scenarios.pkl",
                    "asset_folder_path": str(tmp_path / f"{ref['scene_token']}_{bid}" / "assets"),
                },
            },
        }

    def fake_t6(payload: dict) -> dict:
        folder = Path(payload["scenario_data_folder_path"]).name
        t6_calls.append(folder)
        return {
            "status": "success",
            "tool": "policy_runner",
            "result": {
                "result_dir": str(tmp_path / folder / "sim"),
                "pdm_subscores": {"scenes": {"base_dup": {"score": 0.0, "first_violation_step": 8.0}}},
                "rlft_data_report": {
                    "status": "ready",
                    "vocab_solvability": {"base_dup": {"solvable": True, "max_safe_vocab_count": 900}},
                },
            },
        }

    monkeypatch.setattr(rtp, "_call_tool05", fake_t5)
    monkeypatch.setattr(rtp, "_call_tool06", fake_t6)
    monkeypatch.setattr(rtp, "_call_tool07", lambda p: {"status": "success", "result": {"is_failure_case": True}})

    summary = rtp.run_trajectory_pipeline(
        simulation="exp/sim",
        tokens=["src_dup"],
        operation="auto_multi",
        max_branches=2,
        mcts_grace_seconds=90.0,
        top_k=1,
        tool04_workers=1,
        tool05_workers=2,
        tool06_workers=1,
        no_prewarm=True,
        out_dir=tmp_path / "out_dup",
    )
    assert summary["verified_total"] == 1
    assert len(t6_calls) == 1


