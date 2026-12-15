"""Unit tests for Phase-1 deterministic RSI trajectory memory & hard-scene speed/refinement fixes."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from common.trajectory_memory import (
    classify_attack_outcome,
    classify_defense_outcome,
    load_memory,
    query_attack_memory,
    query_defense_memory,
    record_attack_episode,
    record_defense_episode,
)
from scripts import run_trajectory_pipeline as rtp


def test_outcome_classification_attack_and_defense():
    assert classify_attack_outcome(stage="tool06", accepted=True, pdm_score=0.0, collision_score=0.0, dac_score=1.0) == "verified_hard_collision"
    assert classify_attack_outcome(stage="tool06", accepted=True, pdm_score=0.0, collision_score=1.0, dac_score=0.0) == "verified_offroad"
    assert classify_attack_outcome(stage="tool06", accepted=True, pdm_score=0.38, collision_score=1.0, dac_score=1.0) == "verified_ttc_low_progress"
    assert classify_attack_outcome(stage="tool06", accepted=False, pdm_score=0.72) == "t06_policy_yielded"
    assert classify_attack_outcome(stage="tool06", accepted=False, pdm_score=0.0, first_violation_step=4.0, solvable=False) == "t06_early_and_unsolvable"
    assert classify_attack_outcome(stage="tool06", accepted=False, pdm_score=0.0, first_violation_step=4.0, solvable=True) == "t06_too_early"
    assert classify_attack_outcome(stage="tool06", accepted=False, pdm_score=0.0, first_violation_step=8.0, solvable=False) == "t06_unsolvable_dead_end"
    assert classify_attack_outcome(stage="tool05", stop_reason="request_timeout_exhausted") == "t05_transient_timeout"
    assert classify_attack_outcome(stage="tool05", stop_reason="repeated_failure", reason="no_feasible_goal") == "t05_geometry_infeasible"
    assert classify_attack_outcome(stage="tool05", stop_reason="action_budget_exhausted") == "t05_budget_exhausted"
    assert classify_attack_outcome(stage="tool05", stop_reason="finished_without_object_selection") == "t05_asset_or_refusal"

    assert classify_defense_outcome(accepted=True) == "defense_verified"
    assert classify_defense_outcome(accepted=False, failed_checks=["comfort_jerk"]) == "defense_comfort_fail"
    assert classify_defense_outcome(accepted=False, stop_reason="no_feasible_corridor") == "defense_no_corridor"


def test_memory_synthesis_version_isolation_and_rule_suppression(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mem_file = tmp_path / "traj_mem.json"
    monkeypatch.setenv("ADAGENT_EXPERIENCE_POLICY_VERSION", "v2.24f")
    qp = {"conflict_role": "crossing", "map_context": "straight_road", "operation": "add_vehicle"}

    # Transient timeouts must NEVER trigger tactical warnings.
    for i in range(4):
        record_attack_episode(
            source_token="src_cross",
            base_scene_token=f"b_to_{i}",
            stage="tool05",
            run_id="r1",
            query_profile=qp,
            stop_reason="request_timeout_exhausted",
            path=mem_file,
        )
    q0 = query_attack_memory(source_token="src_cross", conflict_role="crossing", map_context="straight_road", path=mem_file)
    assert q0["tool05_hints"] == []
    assert q0["suggested_a0_ego_speed_mps"] is None

    # Older policy version episodes are isolated.
    for i in range(3):
        record_attack_episode(
            source_token="src_cross",
            base_scene_token=f"b_old_{i}",
            stage="tool06",
            run_id="r0",
            query_profile=qp,
            accepted=False,
            pdm_score=0.75,
            policy_version="v1.legacy",
            path=mem_file,
        )
    assert query_attack_memory(source_token="src_cross", conflict_role="crossing", map_context="straight_road", path=mem_file)["tool05_hints"] == []

    # 1st policy_yielded below min_evidence=2 -> no rule yet; 2nd triggers slow-other crossing rule.
    for i, (pdm, clr, ev) in enumerate([(0.67, 5.5, 3.0), (0.70, 6.9, 4.8)]):
        record_attack_episode(
            source_token="src_cross",
            base_scene_token=f"b_y_{i}",
            stage="tool06",
            run_id="r1",
            query_profile=qp,
            accepted=False,
            pdm_score=pdm,
            extra_metrics={"ego_init_speed_mps": ev, "min_target_clearance_m": clr, "source_ego_speed_mps": 7.2, "source_other_speed_mps": 0.7},
            path=mem_file,
        )
    q1 = query_attack_memory(source_token="src_cross", conflict_role="crossing", map_context="straight_road", path=mem_file)
    assert q1["suggested_a0_ego_speed_mps"] == pytest.approx(8.4, abs=0.05)
    assert any("0.7 m/s" in h for h in q1["tool05_hints"])
    assert len(q1["tool05_prompt_suffix"]) <= 460
    slow_rule_id = "src_policy_yielded_slow_other:src_cross"
    assert slow_rule_id in q1["injected_rule_ids"]

    # Auto-suppression after N=3 unproductive injections.
    monkeypatch.setenv("ADAGENT_MEMORY_RULE_AUTO_DISABLE_MIN", "3")
    for i in range(3):
        record_attack_episode(
            source_token="src_cross",
            base_scene_token=f"b_fail_{i}",
            stage="tool06",
            run_id="r2",
            query_profile=qp,
            accepted=False,
            pdm_score=0.80,
            injected_rule_ids=[slow_rule_id],
            path=mem_file,
        )
    mem_data = load_memory(mem_file)
    assert mem_data["rule_stats"][slow_rule_id]["suppressed"] is True
    q_after = query_attack_memory(source_token="src_cross", conflict_role="crossing", map_context="straight_road", path=mem_file)
    assert slow_rule_id not in q_after["injected_rule_ids"]

    # Verified attack + defense escape corridor prior
    record_attack_episode(
        source_token="src_ok",
        base_scene_token="base_shared",
        stage="tool06",
        run_id="r1",
        query_profile={"conflict_role": "oncoming", "map_context": "t_junction"},
        accepted=True,
        pdm_score=0.0,
        collision_score=0.0,
        first_violation_step=8.0,
        solvable=True,
        max_safe_vocab_count=3000,
        extra_metrics={
            "spawn_xy_m": [31.5, -2.8],
            "spawn_yaw_rad": 3.0,
            "attack_init_speed_mps": 6.5,
            "escape_corridor": {"safe_count": 3000, "dominant_escape": "right", "left_pct": 12.0, "right_pct": 68.0, "brake_pct": 20.0},
        },
        path=mem_file,
    )
    record_defense_episode(
        base_scene_token="base_shared",
        source_token="src_ok",
        conflict_role="oncoming",
        map_context="t_junction",
        run_id="d1",
        accepted=True,
        escape_direction="right",
        path=mem_file,
    )
    dmem = query_defense_memory("base_shared", source_token="src_ok", conflict_role="oncoming", map_context="t_junction", path=mem_file)
    assert dmem["attack_prior"]["escape_corridor"]["dominant_escape"] == "right"
    assert any("dominant=right" in h for h in dmem["defense_hints"])


def test_a0_auto_speedup_and_proportional_refinement_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mem_file = tmp_path / "traj_mem.json"
    monkeypatch.setenv("ADAGENT_EXPERIENCE_POLICY_VERSION", "v2.24f")
    t1 = {"kinematics": {"ego": {"speed_start_mps": 6.4, "speed_violation_mps": 7.2}, "other": {"speed_violation_mps": 0.7}}}
    base_in = {"scene_ref": {"scene_token": "bt1"}, "instruction": "cross road", "operation": "add_vehicle", "prepare_ego_history": False}

    # 1. Base scene speed 3.0 lags source 7.2 by 4.2 m/s -> auto enable prepare_ego_history, capped at base+3.0 = 6.0!
    upd, rids, diag = rtp.apply_memory_and_speed_priors_to_attack_input(
        base_in,
        source_token="src_c",
        base_token="bt1",
        query_profile={"conflict_role": "crossing", "map_context": "straight_road"},
        t1_result=t1,
        base_ego_speed_mps=3.0,
        memory_path=mem_file,
    )
    assert upd["prepare_ego_history"] is True
    assert upd["ego_history_target_speed_mps"] == pytest.approx(6.0)
    assert diag["auto_a0_speed_reason"] == "base_speed_deficit"

    # 2. Fast base scene (6.8 vs 7.2) leaves prepare_ego_history=False.
    upd_fast, _, _ = rtp.apply_memory_and_speed_priors_to_attack_input(
        base_in,
        source_token="src_c",
        base_token="bt2",
        query_profile={"conflict_role": "crossing", "map_context": "straight_road"},
        t1_result=t1,
        base_ego_speed_mps=6.8,
        memory_path=mem_file,
    )
    assert upd_fast["prepare_ego_history"] is False

    # 3. Close-miss refinement (min_clearance=2.26m like 3c84f4df) uses modest +1.0 m/s & keeps ego_sim_frames_path!
    sim_frames = tmp_path / "ego_sim.json"
    sim_frames.write_text("[]")
    ref_close = rtp.build_refinement_attack_args(
        base_in,
        t1_result={"kinematics": {"ego": {"speed_violation_mps": 6.41}}},
        t6_result={
            "policy_behavior_summary": {"initial_speed_mps": 4.51, "stopped_detected": False},
            "collision_report": {"min_target_clearance_m": 2.26, "closest_approach": {"time_s": 3.5, "target_forward_m": 4.65}},
            "ego_sim_frames_path": str(sim_frames),
        },
        pdm_score=0.74,
        first_violation_step=None,
        solvable=None,
    )
    assert ref_close["ego_history_target_speed_mps"] == pytest.approx(5.51, abs=0.05)
    assert ref_close["ego_reference_frames_path"] == str(sim_frames)

    # 4. Far-miss refinement (min_clearance=6.95m, 3.0 -> 6.0 m/s jump >= 1.5) SKIPS stale braked ego_sim_frames_path!
    ref_far = rtp.build_refinement_attack_args(
        base_in,
        t1_result=t1,
        t6_result={
            "policy_behavior_summary": {"initial_speed_mps": 3.0, "stopped_detected": False},
            "collision_report": {"min_target_clearance_m": 6.95, "closest_approach": {"time_s": 4.5, "target_forward_m": 11.5}},
            "ego_sim_frames_path": str(sim_frames),
        },
        pdm_score=0.70,
        first_violation_step=None,
        solvable=None,
    )
    assert ref_far["ego_history_target_speed_mps"] == pytest.approx(6.0, abs=0.05)
    assert "ego_reference_frames_path" not in ref_far
    assert ref_far["revision_feedback"]["evidence"]["ego_reference_skipped_speed_jump"] is True

    # 5. clamp_refine_step=True caps even far-miss speed bump to <= +1.2 m/s!
    ref_clamped = rtp.build_refinement_attack_args(
        base_in,
        t1_result=t1,
        t6_result={
            "policy_behavior_summary": {"initial_speed_mps": 4.0, "stopped_detected": True},
            "collision_report": {"min_target_clearance_m": 7.0, "closest_approach": {}},
        },
        pdm_score=0.72,
        first_violation_step=None,
        solvable=None,
        clamp_refine_step=True,
    )
    assert ref_clamped["ego_history_target_speed_mps"] == pytest.approx(5.2, abs=0.05)
    assert "first_contact_s >= 3.5s" in ref_clamped["revision_feedback"]["guidance"]


def test_query_attack_memory_separates_tool04_and_truncated_tool05_rule_ids(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mem_file = tmp_path / "traj_mem.json"
    monkeypatch.setenv("ADAGENT_EXPERIENCE_POLICY_VERSION", "v2.24f")
    qp = {"conflict_role": "crossing", "map_context": "straight_road", "operation": "add_vehicle"}
    for i in range(2):
        record_attack_episode(
            source_token="src_sep",
            base_scene_token=f"bg_{i}",
            stage="tool05",
            run_id="r1",
            query_profile=qp,
            stop_reason="repeated_failure",
            reason="no_feasible_goal",
            path=mem_file,
        )
        record_attack_episode(
            source_token="src_sep",
            base_scene_token=f"by_{i}",
            stage="tool06",
            run_id="r1",
            query_profile=qp,
            accepted=False,
            pdm_score=0.72,
            extra_metrics={"source_ego_speed_mps": 7.0, "source_other_speed_mps": 0.7},
            path=mem_file,
        )
    # Full budget: Tool 04 src_geom_filter MUST live only in tool04_rule_ids, NEVER in Tool 05 injected_rule_ids.
    q_full = query_attack_memory(source_token="src_sep", conflict_role="crossing", map_context="straight_road", path=mem_file, max_chars=800)
    assert "src_geom_filter:src_sep" in q_full["tool04_rule_ids"]
    assert "src_geom_filter:src_sep" not in q_full["injected_rule_ids"]
    assert "src_geom_spawn:src_sep" in q_full["injected_rule_ids"]

    # Tight char budget: truncated 2nd Tool 05 hint must NOT be counted as injected!
    q_tight = query_attack_memory(source_token="src_sep", conflict_role="crossing", map_context="straight_road", path=mem_file, max_chars=220)
    assert len(q_tight["tool05_hints"]) == 1
    assert len(q_tight["injected_rule_ids"]) == 1
    assert "src_geom_spawn:src_sep" not in q_tight["injected_rule_ids"]

