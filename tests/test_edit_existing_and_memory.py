"""Unit tests for edit_existing 3DGS track filtering, Tool 04 planning, and memory isolation."""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from unittest import mock
import zipfile

import pytest

from common.editable_tracks import ckpt_rigid_vehicle_tokens, editable_existing_vehicle_tracks
from common.scene_catalog import score_scene
from common.trajectory_memory import (
    classify_attack_outcome,
    load_memory,
    query_attack_memory,
    record_attack_episode,
)
from tools.tool04_edit_planner import real as t4_real


def _make_fake_ckpt(path: Path, keys: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: {"config": {"type": "MirroredRigidSubModel"}} for k in keys}
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps(payload, protocol=4))


def test_editable_tracks_intersects_ckpt_and_all_frames(tmp_path: Path) -> None:
    sample = tmp_path / "sample_a"
    t1 = "1111111111111111"
    t2 = "2222222222222222"
    t3 = "3333333333333333"
    _make_fake_ckpt(
        sample / "source_asset" / "background" / "scene.ckpt",
        [f"rigid_object_{t1}", f"rigid_object_{t2}", "background"],
    )
    frames = [
        {"anns": {"track_tokens": [t1, t2, t3], "gt_names": ["vehicle", "vehicle", "vehicle"]}},
        {"anns": {"track_tokens": [t1, t3], "gt_names": ["vehicle", "vehicle"]}},
    ]
    fp = sample / "metadata" / "frames.json"
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(json.dumps(frames), encoding="utf-8")

    assert ckpt_rigid_vehicle_tokens(sample) == {t1, t2}
    # t1 is in ckpt & all frames; t2 drops out of frame 1; t3 is not in ckpt
    assert editable_existing_vehicle_tracks(sample, fp) == {t1}


def test_scene_catalog_scores_edit_existing_with_movable_counts() -> None:
    base = {
        "eligible": True,
        "recon_covered": True,
        "images_complete": True,
        "available_roles": ["lead_vehicle"],
        "ego_speed_15s_mps": 6.0,
        "ego_maneuver": "straight",
        "map_contexts": ["straight_road"],
        "ahead_vehicle_count": 8,
    }
    qp = {
        "conflict_role": "lead_vehicle",
        "map_context": "straight_road",
        "ego_maneuver": "straight",
        "source_speed_15s_mps": 6.0,
        "operation": "edit_existing",
    }
    ok0, _, reasons0 = score_scene({**base, "editable_existing_ahead_count": 0, "editable_existing_moving_count": 0}, qp, strict_role=True)
    assert not ok0
    assert "no_editable_3dgs_vehicle_for_edit_existing" in reasons0

    ok_static, sc_static, _ = score_scene({**base, "editable_existing_ahead_count": 2, "editable_existing_moving_count": 0}, qp, strict_role=True)
    ok_moving, sc_moving, _ = score_scene({**base, "editable_existing_ahead_count": 2, "editable_existing_moving_count": 1}, qp, strict_role=True)
    assert ok_static and ok_moving
    assert sc_moving > sc_static

    # auto_multi prefers sweet-spot scenes with moving 3DGS editable vehicles + moderate traffic over empty roads
    qp_am = {**qp, "operation": "auto_multi"}
    ok_am_empty, sc_am_empty, _ = score_scene({**base, "ahead_vehicle_count": 0, "clear_ahead": True, "editable_existing_ahead_count": 0, "editable_existing_moving_count": 0}, qp_am, strict_role=True)
    ok_am_sweet, sc_am_sweet, _ = score_scene({**base, "ahead_vehicle_count": 5, "clear_ahead": False, "editable_existing_ahead_count": 2, "editable_existing_moving_count": 1}, qp_am, strict_role=True)
    assert ok_am_empty and ok_am_sweet
    assert sc_am_sweet > sc_am_empty


def test_memory_tracks_failed_existing_tracks_and_isolates_spawn_hints(tmp_path: Path) -> None:
    mem_path = tmp_path / "mem.json"
    assert classify_attack_outcome(stage="tool05", stop_reason="unsupported_initial_state") == "t05_unsupported_initial_state"

    # Record an add_vehicle verified anchor on base1 (should NOT leak into edit_existing queries)
    t5_add = tmp_path / "t5_add"
    (t5_add / "output" / "attack" / "object_selection").mkdir(parents=True)
    (t5_add / "output" / "attack" / "object_selection" / "output.json").write_text(
        json.dumps({
            "target": {
                "operation": "add_vehicle",
                "track_id": "synthetic_vehicle_001",
                "asset_id": "vehicle_01",
                "initial_speed_mps": 4.0,
                "initial_state": {"x_m": 15.0, "y_m": 0.5, "yaw_rad": 0.0},
            }
        }),
        encoding="utf-8",
    )
    record_attack_episode(
        source_token="aaaa1111bbbb2222",
        base_scene_token="cccc3333dddd4444",
        stage="tool06",
        operation="add_vehicle",
        query_profile={"conflict_role": "lead_vehicle", "map_context": "straight_road"},
        accepted=True,
        pdm_score=0.0,
        first_violation_step=8.0,
        solvable=True,
        t5_run_dir=t5_add,
        path=mem_path,
    )

    # Record an edit_existing unsupported_initial_state failure on track deadbeef
    t5_edit = tmp_path / "t5_edit"
    (t5_edit / "output" / "attack" / "object_selection").mkdir(parents=True)
    (t5_edit / "output" / "attack" / "object_selection" / "output.json").write_text(
        json.dumps({"target": {"operation": "edit_existing", "track_id": "deadbeef12345678"}}),
        encoding="utf-8",
    )
    record_attack_episode(
        source_token="aaaa1111bbbb2222",
        base_scene_token="cccc3333dddd4444",
        stage="tool05",
        operation="edit_existing",
        query_profile={"conflict_role": "lead_vehicle", "map_context": "straight_road"},
        accepted=False,
        stop_reason="unsupported_initial_state",
        reason="recorded rear-axle lateral slip exceeds policy",
        t5_run_dir=t5_edit,
        path=mem_path,
    )

    store = load_memory(mem_path)
    base_row = store["by_base_scene"]["cccc3333dddd4444"]
    assert base_row["failed_existing_tracks"] == ["deadbeef12345678"]

    q_edit = query_attack_memory(
        source_token="aaaa1111bbbb2222",
        conflict_role="lead_vehicle",
        map_context="straight_road",
        base_scene_token="cccc3333dddd4444",
        operation="edit_existing",
        path=mem_path,
    )
    assert q_edit["avoid_existing_tracks"] == ["deadbeef12345678"]
    assert all("prior legal spawn near" not in h for h in q_edit["tool05_hints"])
    assert any("排除" in h for h in q_edit["tool04_hints"])

    q_add = query_attack_memory(
        source_token="aaaa1111bbbb2222",
        conflict_role="lead_vehicle",
        map_context="straight_road",
        base_scene_token="cccc3333dddd4444",
        operation="add_vehicle",
        path=mem_path,
    )
    assert any("prior legal spawn near" in h for h in q_add["tool05_hints"])


def test_tool04_edit_existing_fast_reject_and_ready_without_anchor_check(tmp_path: Path) -> None:
    sample = tmp_path / "sample_e"
    trk_ok = "aaaaaaaaaaaaaaaa"
    trk_bg = "bbbbbbbbbbbbbbbb"
    _make_fake_ckpt(sample / "source_asset" / "background" / "s.ckpt", [f"rigid_object_{trk_ok}"])
    frames = [
        {"timestamp": 0, "ego2global": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
         "anns": {"track_tokens": [trk_ok, trk_bg], "gt_names": ["vehicle", "vehicle"]}},
        {"timestamp": 500000, "ego2global": [[1, 0, 0, 3], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
         "anns": {"track_tokens": [trk_ok, trk_bg], "gt_names": ["vehicle", "vehicle"]}},
    ]
    fp = sample / "metadata" / "frames.json"
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(json.dumps(frames), encoding="utf-8")
    cams = sample / "metadata" / "cameras.json"
    cams.write_text("{}", encoding="utf-8")
    src_bev = tmp_path / "src_bev.png"
    src_bev.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    ret_bev = tmp_path / "ret_bev.png"
    ret_bev.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    manifest_p = sample / "scene_binding.json"
    manifest_p.write_text("{}", encoding="utf-8")
    (sample / "all_scenarios.pkl").write_bytes(b"")
    base_input = {
        "failure_analysis": {
            "token": "src0001",
            "bev_image": str(src_bev),
            "failure": {
                "outcome": "collision",
                "failure_driver": "collision_with_vehicle",
                "map_context": "straight_road",
                "target_class": "car",
                "other_behavior": "同向前车减速",
                "summary": "直路前车减速碰撞",
            },
            "kinematics": {
                "ego": {"speed_start_mps": 6.0, "speed_violation_mps": 5.0, "displacement_m": 24.0, "yaw_change_deg": 0.5},
                "other": {"size_m": [4.5, 2.0, 1.5], "is_stationary": False, "speed_start_mps": 4.0, "speed_violation_mps": 1.0, "displacement_m": 12.0, "yaw_change_deg": 0.2},
            },
        },
        "retrieval_result": {
            "mode": "real",
            "source_file": str(tmp_path / "video.mp4"),
            "scene_ref": {
                "scene_id": "scene-1",
                "scene_token": "tok0001",
                "sample_root": str(sample),
                "dataset": "navtrain_ep_per1",
                "matched_camera": "CAM_F0",
                "frame_count": 24,
                "fps": 2.0,
                "frames_path": str(fp),
                "cameras_path": str(cams),
                "scenario_pkl": str(sample / "all_scenarios.pkl"),
                "manifest_path": str(manifest_p),
                "images_complete": True,
                "cameras": {},
            },
        },
        "operation": "edit_existing",
    }

    # Case 1: Only background vehicle trk_bg is nearby -> fast precheck rejects with 0 LLM calls
    rendered_bg_only = {
        "ok": True,
        "bev_image": str(ret_bev),
        "trajectories_path": str(tmp_path / "traj.json"),
        "frame_count": 2,
        "eval_frames": 2,
        "eval_duration_s": 0.5,
        "ego_kinematics": {"speed_start_mps": 6.0, "speed_violation_mps": 6.0, "displacement_m": 3.0, "yaw_change_deg": 0.0},
        "nearby_vehicles": [{"vehicle": "V1", "track": trk_bg, "size_m": [4.5, 2.0, 1.5], "min_distance_m": 10.0, "kinematics": {"is_stationary": False, "speed_start_mps": 4.0, "speed_violation_mps": 4.0}}],
        "behind_only_count": 0,
    }
    fake_llm = mock.MagicMock()
    with mock.patch.object(t4_real, "resolve_baseline_frames_path", return_value=None), \
         mock.patch.object(t4_real, "_render_retrieved_bev", return_value=rendered_bg_only), \
         mock.patch.object(t4_real, "_should_record_experience", return_value=False):
        out1 = t4_real.run({**base_input, "_llm_client": fake_llm})
    assert out1["status"] == "success"
    assert out1["result"]["suitability"] == "unsuitable"
    assert out1["result"]["evidence"]["fast_precheck_rejected"] is True
    assert fake_llm.chat.call_count == 0

    # Case 2: Editable 3DGS vehicle trk_ok is nearby -> VLM picks V1, returns ready edit_existing without anchor check
    rendered_with_ok = {
        **rendered_bg_only,
        "nearby_vehicles": [
            {"vehicle": "V1", "track": trk_ok, "size_m": [4.5, 2.0, 1.5], "min_distance_m": 12.0,
             "rel_lon_at_start_m": 15.0, "rel_lat_at_start_m": 0.2, "relative_heading_at_violation_deg": 1.0,
             "kinematics": {"is_stationary": False, "speed_start_mps": 4.5, "speed_violation_mps": 3.0}},
        ],
    }
    fake_llm.chat.return_value = json.dumps({
        "suitability": "ready",
        "checks": {"road": "pass", "lanes": "pass", "space": "pass"},
        "reasons": ["V1 is directly ahead in the same lane."],
        "target_window_s": [3.0, 5.5],
        "target_vehicle_id": "V1",
        "adapted_plan": {
            "conflict_role": "lead_vehicle",
            "attack_edit_strategy": "让前方同向车 V1 减速制造追尾风险",
            "attack_plans": [{"start_xy": [999, 999], "rationale": "dummy ignored for edit_existing"}],
            "ego_input_edit_strategy": None,
        },
        "retrieval_suggestion": None,
    })
    with mock.patch.object(t4_real, "resolve_baseline_frames_path", return_value=None), \
         mock.patch.object(t4_real, "_render_retrieved_bev", return_value=rendered_with_ok), \
         mock.patch.object(t4_real, "_should_record_experience", return_value=False):
        out2 = t4_real.run({**base_input, "_llm_client": fake_llm})
    assert out2["status"] == "success", out2
    assert out2["result"]["suitability"] == "ready"
    ai = out2["result"]["attack_input"]
    assert ai["operation"] == "edit_existing"
    assert ai["target_track"] == trk_ok
    assert out2["result"]["adapted_plan"]["attack_plans"] is None


def test_scene_experience_isolates_operations_and_caps_tags(tmp_path: Path) -> None:
    from common.scene_experience import (
        MAX_FAILURE_KEYS_PER_SCENE,
        load_experience,
        query_experience,
        record_tool05_failure,
        record_unsuitable,
    )
    exp_path = tmp_path / "exp.json"
    tok = "abcd1234abcd1234"
    qp_edit = {"conflict_role": "lead_vehicle", "map_context": "straight_road", "ego_maneuver": "straight", "operation": "edit_existing"}
    qp_add = {**qp_edit, "operation": "add_vehicle"}

    # Fast-precheck rejection for edit_existing (no editable 3DGS vehicle) must NOT block add_vehicle!
    is_struct = record_unsuitable(
        tok, qp_edit, checks={"road": "pass", "lanes": "pass", "space": "fail"},
        reasons=["no editable 3DGS vehicle"], fast_precheck=True, path=exp_path,
    )
    assert is_struct is False
    q_edit = query_experience(qp_edit, path=exp_path)
    q_add = query_experience(qp_add, path=exp_path)
    assert tok in q_edit["hard_excluded"]
    assert tok not in q_add["hard_excluded"]

    # Repeated distinct failure patterns per scene must remain capped at MAX_FAILURE_KEYS_PER_SCENE
    for i in range(MAX_FAILURE_KEYS_PER_SCENE + 8):
        record_tool05_failure(
            tok,
            {"conflict_role": f"role_{i}", "map_context": "straight_road", "ego_maneuver": "straight", "operation": "add_vehicle"},
            stop_reason="no_feasible_goal",
            reason=f"fail {i}",
            operation="add_vehicle",
            path=exp_path,
        )
    store = load_experience(exp_path)
    assert len(store["scenes"][tok]["verified_failures"]) <= MAX_FAILURE_KEYS_PER_SCENE


def test_relay_operation_schedule_dry_run(tmp_path: Path) -> None:
    from scripts.run_relay_batches import run_relay_batches
    plan = run_relay_batches(
        simulation="sim",
        tokens=["t1", "t2", "t3", "t4"],
        operation="mixed",
        operation_schedule=["add_vehicle", "add_vehicle", "edit_existing"],
        wave_size=2,
        cycles=2,
        out_dir=tmp_path / "relay_dry",
        dry_run=True,
    )
    ops = [w["operation"] for w in plan["planned_waves"]]
    assert ops == ["add_vehicle", "add_vehicle", "edit_existing", "add_vehicle"]


def test_tool04_unsuitable_normalizes_missing_fail_check_and_suggestion() -> None:
    raw = json.dumps({
        "suitability": "unsuitable",
        "checks": {"road": "pass", "lanes": "pass", "space": "pass"},
        "reasons": ["既有车辆航向均不匹配"],
        "target_window_s": [3.0, 5.5],
        "target_vehicle_id": "V1",
        "adapted_plan": {"conflict_role": "oncoming"},
        "retrieval_suggestion": None,
    })
    parsed = t4_real._parse_vlm_decision(raw, single_vehicle=False)
    assert parsed["suitability"] == "unsuitable"
    assert parsed["checks"]["space"] == "fail"
    assert parsed["adapted_plan"] is None
    assert parsed["target_vehicle_id"] is None
    assert parsed["target_window_s"] is None
    assert isinstance(parsed["retrieval_suggestion"], str) and parsed["retrieval_suggestion"].strip()


def test_tool06_target_interaction_relevance_and_refine() -> None:
    from common.trajectory_memory import classify_attack_outcome
    from scripts.run_trajectory_pipeline import (
        _check_target_interaction_relevance,
        build_refinement_attack_args,
    )

    far_t6 = {
        "collision_report": {
            "target_collision_detected": False,
            "min_target_clearance_m": 19.41,
            "closest_approach": {"time_s": 3.0, "target_forward_m": -2.18, "target_left_m": -23.11},
        },
        "policy_behavior_summary": {"initial_speed_mps": 7.4, "max_speed_mps": 10.77, "stopped_detected": False},
    }
    ok, reason, clr = _check_target_interaction_relevance(far_t6, operation="edit_existing")
    assert ok is False
    assert reason == "unrelated_ego_offroad"
    assert clr == 19.41
    assert classify_attack_outcome(stage="tool06", accepted=False, pdm_score=0.0, stop_reason=reason) == "t06_unrelated_ego_offroad"

    close_t6 = {
        "collision_report": {"target_collision_detected": False, "min_target_clearance_m": 0.44},
    }
    ok2, reason2, clr2 = _check_target_interaction_relevance(close_t6, operation="edit_existing")
    assert ok2 is True and reason2 is None and clr2 == 0.44

    # Single-vehicle departure scene bypasses target relevance gate
    ok3, _, _ = _check_target_interaction_relevance(far_t6, operation="edit_existing", failure_driver="departure_ego_only")
    assert ok3 is True

    # Refinement on unrelated off-road lowers ego speed instead of boosting it
    refined = build_refinement_attack_args(
        {"scene_ref": {}, "operation": "edit_existing", "instruction": "test"},
        t1_result={"kinematics": {"ego": {"speed_violation_mps": 8.0}}},
        t6_result=far_t6,
        pdm_score=0.0,
        first_violation_step=9.0,
        solvable=True,
        threshold=0.75,
        target_relevant=False,
    )
    assert refined["revision_feedback"]["outcome"] == "unrelated_ego_offroad"
    assert refined["ego_history_target_speed_mps"] < 6.5


def test_curve_aware_auto_a0_ego_speed(tmp_path: Path) -> None:
    from common.trajectory_memory import record_attack_episode
    from scripts.run_trajectory_pipeline import apply_memory_and_speed_priors_to_attack_input

    mem_p = tmp_path / "mem.json"
    for i in range(3):
        record_attack_episode(
            source_token="2d578825c3a8565f",
            base_scene_token=f"base00000000000{i}",
            stage="tool06",
            accepted=False,
            pdm_score=0.92,
            threshold=0.75,
            query_profile={"conflict_role": "oncoming", "map_context": "t_junction"},
            operation="add_vehicle",
            extra_metrics={"ego_init_speed_mps": 5.5},
            path=mem_p,
        )

    base_atk = {"operation": "edit_existing", "instruction": "test", "prepare_ego_history": False}
    t1 = {"kinematics": {"ego": {"speed_violation_mps": 7.5}}}
    qp = {"conflict_role": "oncoming", "map_context": "t_junction", "operation": "edit_existing"}

    # Sharp turn (>=25 deg) for edit_existing skips forced auto speedup completely
    upd_turn_ee, _, diag_turn_ee = apply_memory_and_speed_priors_to_attack_input(
        base_atk, source_token="2d578825c3a8565f", base_token="38e8a4b341b7575c",
        query_profile=qp, t1_result=t1, base_ego_speed_mps=3.9, base_ego_yaw_change_deg=60.0, memory_path=mem_p,
    )
    assert upd_turn_ee["prepare_ego_history"] is False
    assert "auto_a0_speed_skipped" in diag_turn_ee

    # Sharp turn for add_vehicle caps target speed <= 5.5 and boost <= +0.8
    upd_turn_add, _, _ = apply_memory_and_speed_priors_to_attack_input(
        {**base_atk, "operation": "add_vehicle"}, source_token="2d578825c3a8565f", base_token="38e8a4b341b7575c",
        query_profile={**qp, "operation": "add_vehicle"}, t1_result=t1,
        base_ego_speed_mps=3.9, base_ego_yaw_change_deg=60.0, memory_path=mem_p,
    )
    assert upd_turn_add.get("ego_history_target_speed_mps", 0.0) <= 4.75

    # Straight road allows regular boost
    upd_str, _, _ = apply_memory_and_speed_priors_to_attack_input(
        base_atk, source_token="2d578825c3a8565f", base_token="d023b77af22c51a3",
        query_profile=qp, t1_result=t1, base_ego_speed_mps=4.5, base_ego_yaw_change_deg=4.0, memory_path=mem_p,
    )
    assert upd_str["prepare_ego_history"] is True
    assert upd_str["ego_history_target_speed_mps"] >= 6.5


def test_per_key_quota_quarantine_and_rotation(tmp_path: Path) -> None:
    from common.api_key_lease import (
        AllApiKeysExhaustedError,
        acquire_api_key_lease,
        clear_quarantined_slots,
        get_quarantined_slots,
        is_quota_or_balance_error,
        quarantine_api_key_slot,
    )

    lease_dir = tmp_path / "lease"
    clear_quarantined_slots(lease_dir=lease_dir)
    try:
        assert is_quota_or_balance_error("Error code: 403 - {'error': {'message': 'token quota is not enough, token remain quota: $0.17'}}")
        quarantine_api_key_slot(0, reason="token quota is not enough", lease_dir=lease_dir)
        assert 0 in get_quarantined_slots(lease_dir=lease_dir)

        with acquire_api_key_lease(preferred_slot=0, num_slots=3, per_key_limit=1, lease_dir=lease_dir) as (slot, _):
            assert slot == 1

        quarantine_api_key_slot(1, reason="402", lease_dir=lease_dir)
        quarantine_api_key_slot(2, reason="402", lease_dir=lease_dir)
        with pytest.raises(AllApiKeysExhaustedError):
            with acquire_api_key_lease(preferred_slot=0, num_slots=3, per_key_limit=1, lease_dir=lease_dir):
                pass
    finally:
        clear_quarantined_slots(lease_dir=lease_dir)


def test_has_supported_initial_motion_filters_reversing_existing_vehicles() -> None:
    from common.editable_tracks import fully_observed_vehicle_tracks, has_supported_initial_motion

    ident = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    fwd = "aaaa1111bbbb2222"
    rev = "cccc3333dddd4444"
    frames = [
        {
            "timestamp": 1_000_000,
            "ego2global": ident,
            "lidar2ego": ident,
            "anns": {
                "track_tokens": [fwd, rev],
                "gt_names": ["vehicle", "vehicle"],
                "gt_boxes": [
                    [10.0, 0.0, 0.0, 4.5, 2.0, 1.5, 0.0],
                    [20.0, 0.0, 0.0, 4.5, 2.0, 1.5, 0.0],
                ],
            },
        },
        {
            "timestamp": 1_500_000,
            "ego2global": ident,
            "lidar2ego": ident,
            "anns": {
                "track_tokens": [fwd, rev],
                "gt_names": ["vehicle", "vehicle"],
                "gt_boxes": [
                    [12.0, 0.0, 0.0, 4.5, 2.0, 1.5, 0.0],  # +4.0 m/s forward
                    [19.2, 0.0, 0.0, 4.5, 2.0, 1.5, 0.0],  # -1.6 m/s reversing
                ],
            },
        },
    ]
    assert has_supported_initial_motion(frames, fwd) is True
    assert has_supported_initial_motion(frames, rev) is False
    assert fully_observed_vehicle_tracks(frames) == {fwd}




