"""Tests for static scene catalog, multi-tag experience memory, Tool 03 hybrid funnel, and Tool 04 enhancements."""
from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest

from common.scene_catalog import (
    classify_ego_maneuver,
    derive_query_profile,
    find_sibling_scenes,
    infer_conflict_role,
    infer_conflict_side,
    score_scene,
)
from common.scene_experience import (
    EXPERIENCE_ENV_VAR,
    load_experience,
    query_experience,
    record_run_experience_if_configured,
    record_success,
    record_unsuitable,
)
from tools.tool01_failure_analyzer import mock as tool01_mock
from tools.tool04_edit_planner import real as tool04_real
from tools.tool04_edit_planner.schemas import Output as Tool04Output


def _sample_catalog() -> dict[str, dict]:
    return {
        "tok_oncoming_fast": {
            "scene_id": "log-tok_oncoming_fast",
            "scene_token": "tok_oncoming_fast",
            "recon_covered": True,
            "images_complete": True,
            "eligible": True,
            "ego_speed_15s_mps": 7.5,
            "ego_maneuver": "left_turn",
            "ahead_vehicle_count": 0,
            "clear_ahead": True,
            "available_roles": ["oncoming", "crossing", "stationary"],
            "map_contexts": ["cross_intersection", "t_junction", "curve"],
            "baseline_pdm": 0.95,
        },
        "tok_oncoming_sibling": {
            "scene_id": "log-tok_oncoming_sibling",
            "scene_token": "tok_oncoming_sibling",
            "recon_covered": True,
            "images_complete": True,
            "eligible": True,
            "ego_speed_15s_mps": 7.0,
            "ego_maneuver": "left_turn",
            "ahead_vehicle_count": 0,
            "clear_ahead": True,
            "available_roles": ["oncoming", "crossing", "stationary"],
            "map_contexts": ["cross_intersection", "t_junction", "curve"],
            "baseline_pdm": 0.92,
        },
        "tok_slow_same_dir": {
            "scene_id": "log-tok_slow_same_dir",
            "scene_token": "tok_slow_same_dir",
            "recon_covered": True,
            "images_complete": True,
            "eligible": True,
            "ego_speed_15s_mps": 1.0,
            "ego_maneuver": "straight",
            "ahead_vehicle_count": 2,
            "clear_ahead": False,
            "available_roles": ["lead_vehicle", "adjacent_cut_in"],
            "map_contexts": ["straight_road"],
            "baseline_pdm": 0.98,
        },
        "tok_bad_recon": {
            "scene_id": "log-tok_bad_recon",
            "scene_token": "tok_bad_recon",
            "recon_covered": False,
            "images_complete": True,
            "eligible": False,
            "ego_speed_15s_mps": 7.0,
            "ego_maneuver": "left_turn",
            "ahead_vehicle_count": 0,
            "clear_ahead": True,
            "available_roles": ["oncoming"],
            "map_contexts": ["cross_intersection"],
        },
    }


def test_catalog_inference_and_scoring():
    assert classify_ego_maneuver(1.5, 0.0) == "stopped"
    assert classify_ego_maneuver(20.0, 5.0) == "straight"
    assert classify_ego_maneuver(20.0, 22.0) == "curve_left"
    assert classify_ego_maneuver(20.0, -45.0) == "right_turn"

    t1 = tool01_mock.run({"token": "bus_tok", "simulation": "exp/batch"})
    assert infer_conflict_role(t1["result"]) == "oncoming"
    qp = derive_query_profile(t1)
    assert qp["conflict_role"] == "oncoming"
    assert qp["ego_maneuver"] == "right_turn"
    assert qp["operation"] == "add_vehicle"

    cat = _sample_catalog()
    ok_bad, _, reasons_bad = score_scene(cat["tok_bad_recon"], qp)
    assert not ok_bad and "ineligible" in reasons_bad

    ok_miss, _, reasons_miss = score_scene(cat["tok_slow_same_dir"], qp, strict_role=True)
    assert not ok_miss and "missing_role:oncoming" in reasons_miss

    ok_good, s_good, _ = score_scene(cat["tok_oncoming_fast"], {**qp, "ego_maneuver": "left_turn", "source_speed_15s_mps": 7.2})
    assert ok_good and s_good > 0.85

    siblings = find_sibling_scenes(cat, ["tok_oncoming_fast"], excluded={"tok_oncoming_fast"}, query_profile=qp)
    assert "tok_oncoming_sibling" in siblings


def test_experience_multitag_hard_reject_and_sibling_transfer(tmp_path):
    exp_file = tmp_path / "exp.json"
    cat = _sample_catalog()
    qp_oncoming = {
        "source_token": "src_a",
        "map_context": "cross_intersection",
        "failure_driver": "collision_with_vehicle",
        "conflict_role": "oncoming",
        "ego_maneuver": "left_turn",
        "source_speed_15s_mps": 7.2,
        "operation": "add_vehicle",
    }
    qp_crossing = {**qp_oncoming, "conflict_role": "crossing"}

    # One scene supports multiple distinct positive patterns (一景多标)
    record_success("tok_oncoming_fast", qp_oncoming, achieved_pdm=0.0, first_violation_step=8, path=exp_file)
    record_success("tok_oncoming_fast", qp_crossing, achieved_pdm=0.0, first_violation_step=9, path=exp_file)
    # Same scene rejects a different role structurally
    assert record_unsuitable(
        "tok_oncoming_fast",
        {**qp_oncoming, "conflict_role": "adjacent_cut_in"},
        checks={"road": "pass", "lanes": "fail", "space": "unknown"},
        reasons=["no adjacent lane"],
        path=exp_file,
    )
    # Space-only failure is NOT a structural reject
    assert not record_unsuitable(
        "tok_oncoming_sibling",
        qp_oncoming,
        checks={"road": "pass", "lanes": "pass", "space": "fail"},
        reasons=["temporary traffic"],
        path=exp_file,
    )

    store = load_experience(exp_file)
    assert len(store["scenes"]["tok_oncoming_fast"]["verified_success"]) == 2
    assert store["scenes"]["tok_oncoming_fast"]["verified_failures"]["role:adjacent_cut_in"]["structural_reject"] is True

    # Querying for oncoming boosts tok_oncoming_fast; when excluded, transfers boost to sibling
    res_open = query_experience(qp_oncoming, cat, path=exp_file)
    assert "tok_oncoming_fast" in res_open["boosts"]
    assert "tok_oncoming_fast" not in res_open["hard_excluded"]

    res_excluded = query_experience(qp_oncoming, cat, excluded_tokens=["tok_oncoming_fast"], path=exp_file)
    assert "tok_oncoming_sibling" in res_excluded["boosts"]

    res_adj_1 = query_experience({**qp_oncoming, "conflict_role": "adjacent_cut_in"}, cat, path=exp_file)
    # Single VLM structural rejection softens to penalty instead of 1-shot permanent ban.
    assert "tok_oncoming_fast" not in res_adj_1["hard_excluded"]
    assert res_adj_1["penalties"]["tok_oncoming_fast"] == pytest.approx(0.35)
    # 2nd VLM structural rejection promotes to hard_excluded.
    record_unsuitable(
        "tok_oncoming_fast",
        {**qp_oncoming, "conflict_role": "adjacent_cut_in"},
        checks={"road": "pass", "lanes": "fail", "space": "unknown"},
        reasons=["no adjacent lane (confirmed)"],
        path=exp_file,
    )
    res_adj_2 = query_experience({**qp_oncoming, "conflict_role": "adjacent_cut_in"}, cat, path=exp_file)
    assert "tok_oncoming_fast" in res_adj_2["hard_excluded"]


def test_record_run_experience_if_configured(tmp_path):
    exp_file = tmp_path / "exp.json"
    run_dir = tmp_path / "run_01"
    (run_dir / "tools" / "step_00_failure_analyzer").mkdir(parents=True)
    (run_dir / "tools" / "step_00_failure_analyzer" / "output.json").write_text(
        json.dumps(tool01_mock.run({"token": "src_tok", "simulation": "exp/batch"}))
    )
    (run_dir / "tools" / "step_01_attack_vehicle_editor").mkdir(parents=True)
    (run_dir / "tools" / "step_01_attack_vehicle_editor" / "output.json").write_text(
        json.dumps({"status": "success", "result": {"status": "completed", "scene_token": "tok_ok_1", "operation": "add_vehicle"}})
    )
    (run_dir / "tools" / "step_02_policy_runner").mkdir(parents=True)
    (run_dir / "tools" / "step_02_policy_runner" / "output.json").write_text(
        json.dumps({"status": "success", "result": {"pdm_subscores": {"score": 0.0, "first_violation_step": 8.0}}})
    )
    recorded = record_run_experience_if_configured(run_dir, path=exp_file)
    assert recorded == "tok_ok_1"
    assert "tok_ok_1" in load_experience(exp_file)["scenes"]


def test_tool04_direct_handoff_fast_precheck_and_parallel_topk(tmp_path, monkeypatch):
    from PIL import Image
    monkeypatch.setenv(EXPERIENCE_ENV_VAR, str(tmp_path / "exp.json"))
    src_bev = tmp_path / "src_bev.png"
    ret_bev = tmp_path / "ret_bev.png"
    Image.new("RGB", (32, 32), (255, 255, 255)).save(src_bev)
    Image.new("RGB", (32, 32), (240, 240, 240)).save(ret_bev)

    t1 = tool01_mock.run({"token": "bus_tok", "simulation": "exp/batch"})
    t1["result"]["bev_image"] = str(src_bev)
    t1_ref = tmp_path / "t1.json"
    t1_ref.write_text(json.dumps(t1, ensure_ascii=False))

    def _make_scene(tok: str):
        sdir = tmp_path / tok
        (sdir / "metadata").mkdir(parents=True)
        pose = {"ego2global": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "timestamp": 1000000}
        (sdir / "metadata" / "frames.json").write_text(json.dumps([pose]))
        (sdir / "metadata" / "cameras.json").write_text("{}")
        return {
            "scene_id": f"log-{tok}",
            "scene_token": tok,
            "sample_root": str(sdir),
            "dataset": "navtrain_ep_per1",
            "matched_camera": "CAM_F0",
            "frame_count": 24,
            "fps": 2.0,
            "scenario_pkl": str(sdir / "all_scenarios.pkl"),
            "frames_path": str(sdir / "metadata" / "frames.json"),
            "cameras_path": str(sdir / "metadata" / "cameras.json"),
            "manifest_path": str(sdir / "scene_binding.json"),
            "images_complete": True,
            "cameras": {},
        }

    s1 = _make_scene("tok_same_dir_only")
    s2 = _make_scene("tok_valid_oncoming")
    t3 = {
        "status": "success",
        "tool": "video_retriever",
        "result": {
            "scene_ref": s1,
            "mode": "local_hit_hybrid",
            "video_path": "/v1.mp4",
            "source_file": "/s1.mp4",
            "match_score": 0.9,
            "alternatives": [
                {
                    "rank": 2,
                    "scene_ref": s2,
                    "video_path": "/v2.mp4",
                    "source_file": "/s2.mp4",
                    "match_score": 0.85,
                }
            ],
        },
    }

    def fake_render(frames_path, run_dir, sample_root=None):
        tok = Path(frames_path).parent.parent.name
        lanes = (
            [[[28.0, 0.0], [55.0, 0.0]]]  # only same-direction, NO oncoming lane!
            if tok == "tok_same_dir_only"
            else [[[55.0, 3.5], [28.0, 3.5]], [[28.0, 0.0], [55.0, 0.0]]]
        )
        return {
            "ok": True,
            "frame_count": 24,
            "eval_frames": 16,
            "eval_duration_s": 7.5,
            "ego_kinematics": {
                "speed_start_mps": 8.0, "speed_violation_mps": 2.0,
                "displacement_m": 44.0, "yaw_change_deg": -67.0, "tail_yaw_deg": -7.0, "is_stationary": False,
            },
            "nearby_vehicles": [],
            "behind_only_count": 0,
            "bev_image": str(ret_bev),
            "trajectories_path": str(tmp_path / f"{tok}_traj.json"),
            "ego_bev_xy": [[2.0 * i, 0.0] for i in range(16)],
            "placeable_lanes": lanes,
        }

    ready_reply = {
        "suitability": "ready",
        "checks": {"road": "pass", "lanes": "pass", "space": "pass"},
        "reasons": ["对向车道几何匹配"],
        "target_window_s": [3.0, 5.5],
        "target_vehicle_id": None,
        "adapted_plan": {
            "conflict_role": "oncoming",
            "attack_edit_strategy": "在对向车道放置公交车迎面驶来",
            "attack_plans": [{"start_xy": [x, 3.5], "rationale": "对向来车"} for x in (36.0, 42.0, 48.0)],
            "ego_input_edit_strategy": None,
        },
        "retrieval_suggestion": None,
    }

    class _StubClient:
        def __init__(self):
            self.calls = 0
            self.model = "stub-vlm"

        def chat(self, _messages):
            self.calls += 1
            return json.dumps(ready_reply, ensure_ascii=False)

    stub = _StubClient()
    with mock.patch.object(tool04_real, "_render_retrieved_bev", side_effect=fake_render), \
         mock.patch.object(tool04_real, "RECORDS_ROOT", tmp_path / "rec"):
        res = tool04_real.run({
            "failure_analysis": str(t1_ref),
            "retrieval_result": t3,
            "evaluate_all_candidates": True,
            "_llm_client": stub,
        })

    assert res["status"] == "success", res
    out = Tool04Output.model_validate(res["result"])
    # Rank 1 was rejected by fast topology precheck with 0 VLM calls; rank 2 ran VLM (1 call) and won!
    assert stub.calls == 1
    assert out.scene_token == "tok_valid_oncoming"
    assert out.suitability == "ready"
    assert len(out.candidate_evaluations) == 2
    assert out.candidate_evaluations[0]["fast_rejected"] is True
    assert len(out.ready_plans) == 1 and out.ready_plans[0]["rank"] == 2
    # Rank 1 was automatically written as structural negative tag in experience store!
    exp = load_experience(tmp_path / "exp.json")
    assert exp["scenes"]["tok_same_dir_only"]["verified_failures"]["role:oncoming"]["structural_reject"] is True


def test_tool03_hybrid_adapter_no_rerank_binds_alternatives(tmp_path, monkeypatch):
    pytest.importorskip("requests")
    from mcp_servers.sentry_video_search.adapter import service as vs_adapter
    from mcp_servers.sentry_video_search.core import service as vs_core
    from mcp_servers.sentry_video_search.core.config import SearchConfig

    cat_file = tmp_path / "catalog.json"
    exp_file = tmp_path / "exp.json"
    monkeypatch.setenv("ADAGENT_SCENE_CATALOG_FILE", str(cat_file))
    monkeypatch.setenv("ADAGENT_SCENE_EXPERIENCE_FILE", str(exp_file))
    monkeypatch.setenv("ADAGENT_RUNTIME_ROOT", str(tmp_path / "runtime"))

    cat = _sample_catalog()
    cat_file.write_text(json.dumps({"version": 1, "scenes": cat}))
    # Mark tok_oncoming_sibling structurally unsuitable for oncoming -> must be excluded!
    record_unsuitable(
        "tok_oncoming_sibling",
        {"conflict_role": "oncoming", "map_context": "cross_intersection", "ego_maneuver": "left_turn"},
        checks={"road": "pass", "lanes": "fail", "space": "unknown"},
        path=exp_file,
    )
    # Add a second valid oncoming scene
    cat["tok_oncoming_second"] = {**cat["tok_oncoming_fast"], "scene_token": "tok_oncoming_second", "scene_id": "log-tok_oncoming_second"}
    cat_file.write_text(json.dumps({"version": 1, "scenes": cat}))

    def fake_search_index(query, config, **kwargs):
        return [
            {"source_file": f"/data/{tok}/CAM_F0.mp4", "start_time": 0.0, "end_time": 11.5, "similarity_score": score}
            for tok, score in [
                ("tok_bad_recon", 0.99),
                ("tok_oncoming_sibling", 0.95),
                ("tok_slow_same_dir", 0.92),
                ("tok_oncoming_fast", 0.80),
                ("tok_oncoming_second", 0.78),
            ]
        ]

    def fake_token(src):
        return Path(src).parent.name

    def fake_bind(src, out_dir):
        tok = Path(src).parent.name
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        return {
            "scene_id": f"log-{tok}",
            "scene_token": tok,
            "sample_root": str(tmp_path / tok),
            "dataset": "navtrain_ep_per1",
            "matched_camera": "CAM_F0",
            "frame_count": 24,
            "fps": 2.0,
            "frames_path": str(tmp_path / tok / "frames.json"),
            "cameras_path": str(tmp_path / tok / "cameras.json"),
            "manifest_path": str(Path(out_dir) / "scene_binding.json"),
            "images_complete": True,
            "cameras": {},
        }

    def fake_trim(hit, req, cfg, **kwargs):
        p = cfg.output_dir / f"{Path(hit['source_file']).parent.name}.mp4"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"mp4")
        return p

    with mock.patch.object(vs_core, "_ensure_dashscope_key"), \
         mock.patch.object(vs_core, "_search_index", side_effect=fake_search_index), \
         mock.patch.object(vs_core, "_trim_hit", side_effect=fake_trim), \
         mock.patch("mcp_servers.sentry_video_search.adapter.scene_binding.source_scene_token", side_effect=fake_token), \
         mock.patch("mcp_servers.sentry_video_search.adapter.scene_binding.bind_scene", side_effect=fake_bind):
        res = vs_adapter.search_local(
            "白天路口左转",
            SearchConfig(runtime_home=tmp_path / "idx"),
            query_profile={
                "map_context": "cross_intersection",
                "failure_driver": "collision_with_vehicle",
                "conflict_role": "oncoming",
                "ego_maneuver": "left_turn",
                "source_speed_15s_mps": 7.5,
                "operation": "add_vehicle",
            },
            top_k=3,
            use_rerank=False,
        )

    assert res.mode == "local_hit_hybrid"
    assert res.scene_ref["scene_token"] == "tok_oncoming_fast"
    assert len(res.alternatives) == 1
    assert res.alternatives[0]["scene_ref"]["scene_token"] == "tok_oncoming_second"
    assert res.catalog_summary["ego_maneuver"] == "left_turn"
    assert res.retrieval_meta["eligible_pool_size"] == 2


def test_conflict_side_ego_only_pdm_and_multicand_rejection(tmp_path):
    from mcp_servers.sentry_video_search.adapter.client import rejected_scene_tokens

    fa_left = {
        "failure": {"failure_driver": "collision_with_vehicle", "map_context": "straight_road"},
        "kinematics": {
            "ego": {"displacement_m": 25.0, "yaw_change_deg": 0.0},
            "other": {"relative_heading_at_violation_deg": -5.0, "rel_lat_at_start_m": 2.8},
        },
    }
    fa_right = {
        "failure": {"failure_driver": "collision_with_vehicle", "map_context": "straight_road"},
        "kinematics": {
            "ego": {"displacement_m": 25.0, "yaw_change_deg": 0.0},
            "other": {"relative_heading_at_violation_deg": 5.0, "rel_lat_at_start_m": -2.4},
        },
    }
    assert infer_conflict_side(fa_left, "adjacent_cut_in") == "left"
    assert infer_conflict_side(fa_right, "adjacent_cut_in") == "right"
    assert infer_conflict_side(fa_left, "oncoming") is None

    qp_left = derive_query_profile(fa_left)
    assert qp_left["conflict_role"] == "adjacent_cut_in"
    assert qp_left["conflict_side"] == "left"

    base_entry = {
        "recon_covered": True, "images_complete": True, "eligible": True,
        "ego_speed_15s_mps": 8.0, "ego_maneuver": "straight", "ahead_vehicle_count": 0,
        "clear_ahead": True, "available_roles": ["adjacent_cut_in", "lead_vehicle"],
        "map_contexts": ["straight_road"], "baseline_pdm": 0.90,
    }
    ok_r, _, reasons_r = score_scene({**base_entry, "adjacent_sides": ["right"]}, qp_left, strict_role=True)
    assert not ok_r and "missing_adjacent_side:left" in reasons_r

    ok_l, score_l, _ = score_scene({**base_entry, "adjacent_sides": ["left", "right"]}, qp_left, strict_role=True)
    assert ok_l and score_l > 0.85

    # Legacy entries without adjacent_sides remain backward-compatible.
    ok_legacy, _, _ = score_scene(base_entry, qp_left, strict_role=True)
    assert ok_legacy

    # ego_only favors lower/borderline baseline_pdm scenes over trivial high-PDM scenes.
    qp_ego = derive_query_profile({
        "failure": {"failure_driver": "departure_ego_only", "map_context": "curve"},
        "kinematics": {"ego": {"displacement_m": 25.0, "yaw_change_deg": 20.0}},
    })
    assert qp_ego["operation"] == "ego_only"
    _, sc_hard, _ = score_scene({**base_entry, "ego_maneuver": "curve_left", "map_contexts": ["curve"], "baseline_pdm": 0.65}, qp_ego)
    _, sc_easy, reasons_easy = score_scene({**base_entry, "ego_maneuver": "curve_left", "map_contexts": ["curve"], "baseline_pdm": 0.98}, qp_ego)
    assert sc_hard > sc_easy
    assert "high_baseline_pdm:0.98" in reasons_easy

    # Tool 03 rejection collector excludes unsuitable candidate_evaluations across all ranks, not only rank 1.
    tools_dir = tmp_path / "tools" / "step_02_edit_planner"
    tools_dir.mkdir(parents=True)
    (tools_dir / "output.json").write_text(json.dumps({
        "status": "success",
        "tool": "edit_planner",
        "result": {
            "scene_token": "tok_r1_ready",
            "suitability": "ready",
            "candidate_evaluations": [
                {"rank": 1, "scene_token": "tok_r1_ready", "suitability": "ready"},
                {"rank": 2, "scene_token": "tok_r2_bad", "suitability": "unsuitable"},
                {"rank": 3, "scene_token": "tok_r3_unknown", "suitability": "needs_information"},
            ],
        },
    }))
    excluded = rejected_scene_tokens(str(tmp_path))
    assert excluded == ["tok_r2_bad", "tok_r3_unknown"]


def test_oncoming_unseparated_filtering_and_soft_penalty():
    base_entry = {
        "recon_covered": True,
        "images_complete": True,
        "eligible": True,
        "ego_speed_15s_mps": 7.5,
        "ego_maneuver": "straight",
        "ahead_vehicle_count": 0,
        "clear_ahead": True,
        "available_roles": ["oncoming"],
        "map_contexts": ["straight_road", "cross_intersection"],
        "baseline_pdm": 0.90,
    }
    qp_straight = {
        "map_context": "straight_road",
        "conflict_role": "oncoming",
        "ego_maneuver": "straight",
        "source_speed_15s_mps": 7.5,
        "operation": "add_vehicle",
        "need_clear_space": True,
    }
    qp_curve = {**qp_straight, "map_context": "curve"}
    qp_ix = {**qp_straight, "map_context": "cross_intersection"}

    # Separated median on straight/curve is hard-rejected when strict_role=True
    ok_sep_st, _, reasons_sep_st = score_scene({**base_entry, "oncoming_unseparated": False}, qp_straight, strict_role=True)
    assert not ok_sep_st and "oncoming_separated_median" in reasons_sep_st
    ok_sep_cv, _, reasons_sep_cv = score_scene({**base_entry, "oncoming_unseparated": False}, qp_curve, strict_role=True)
    assert not ok_sep_cv and "oncoming_separated_median" in reasons_sep_cv

    # In intersections it stays allowed with a soft penalty
    ok_sep_ix, sc_sep_ix, reasons_sep_ix = score_scene({**base_entry, "oncoming_unseparated": False}, qp_ix, strict_role=True)
    ok_unsep_ix, sc_unsep_ix, _ = score_scene({**base_entry, "oncoming_unseparated": True}, qp_ix, strict_role=True)
    assert ok_sep_ix and "oncoming_separated_median" in reasons_sep_ix
    assert ok_unsep_ix and sc_unsep_ix > sc_sep_ix

    # Unseparated passes straight_road cleanly, and legacy entries without the field stay compatible
    ok_unsep_st, sc_unsep_st, _ = score_scene({**base_entry, "oncoming_unseparated": True}, qp_straight, strict_role=True)
    assert ok_unsep_st and sc_unsep_st > 0.85
    ok_legacy, _, _ = score_scene(base_entry, qp_straight, strict_role=True)
    assert ok_legacy


def test_bidirectional_experience_space_crowded_and_tool05_failure(tmp_path):
    from common.scene_experience import record_tool05_failure

    exp_file = tmp_path / "exp.json"
    cat = _sample_catalog()
    qp_add = {
        "map_context": "straight_road",
        "conflict_role": "oncoming",
        "ego_maneuver": "straight",
        "operation": "add_vehicle",
        "need_clear_space": True,
    }
    qp_edit = {**qp_add, "operation": "edit_existing", "need_clear_space": False}

    # 1st space=fail on add_vehicle -> penalizes add_vehicle, recommends edit_existing
    assert not record_unsuitable(
        "tok_oncoming_fast",
        qp_add,
        checks={"road": "pass", "lanes": "pass", "space": "fail"},
        reasons=["前方车辆密集占用对向接近车道"],
        path=exp_file,
    )
    q1_add = query_experience(qp_add, cat, path=exp_file)
    assert "tok_oncoming_fast" not in q1_add["hard_excluded"]
    assert q1_add["penalties"]["tok_oncoming_fast"] == pytest.approx(0.35)
    q1_edit = query_experience(qp_edit, cat, path=exp_file)
    assert q1_edit["boosts"]["tok_oncoming_fast"] >= 0.45

    # 2nd space=fail -> hard-excluded for add_vehicle, STILL boosted for edit_existing
    record_unsuitable(
        "tok_oncoming_fast",
        qp_add,
        checks={"road": "pass", "lanes": "pass", "space": "fail"},
        reasons=["拥堵无法新增"],
        path=exp_file,
    )
    q2_add = query_experience(qp_add, cat, path=exp_file)
    assert "tok_oncoming_fast" in q2_add["hard_excluded"]
    q2_edit = query_experience(qp_edit, cat, path=exp_file)
    assert "tok_oncoming_fast" not in q2_edit["hard_excluded"]
    assert q2_edit["boosts"]["tok_oncoming_fast"] >= 0.45

    # Tool 05 failure: ignores transient timeout, penalizes 1st failure, excludes 2nd failure
    assert not record_tool05_failure(
        "tok_oncoming_sibling",
        qp_add,
        stop_reason="request_timeout_exhausted",
        reason="timeout",
        path=exp_file,
    )
    assert record_tool05_failure(
        "tok_oncoming_sibling",
        qp_add,
        stop_reason="object_selection_budget_exhausted",
        reason="Road height map missing coverage",
        path=exp_file,
    )
    q_t5_1 = query_experience(qp_add, cat, path=exp_file)
    assert q_t5_1["penalties"]["tok_oncoming_sibling"] == pytest.approx(0.25)
    # 2nd failure strengthens soft penalty; 3rd failure promotes to hard_excluded.
    assert record_tool05_failure(
        "tok_oncoming_sibling",
        qp_add,
        stop_reason="object_selection_budget_exhausted",
        reason="Road height map missing coverage",
        path=exp_file,
    )
    q_t5_2 = query_experience(qp_add, cat, path=exp_file)
    assert "tok_oncoming_sibling" not in q_t5_2["hard_excluded"]
    assert q_t5_2["penalties"]["tok_oncoming_sibling"] == pytest.approx(0.40)
    assert record_tool05_failure(
        "tok_oncoming_sibling",
        qp_add,
        stop_reason="object_selection_budget_exhausted",
        reason="Road height map missing coverage",
        path=exp_file,
    )
    q_t5_3 = query_experience(qp_add, cat, path=exp_file)
    assert "tok_oncoming_sibling" in q_t5_3["hard_excluded"]

    # Run-level recorder persists batch Tool 05 unable_to_complete failures even without Tool 06
    r_stop = tmp_path / "run_stop"
    (r_stop / "tools" / "step_00_failure_analyzer").mkdir(parents=True)
    (r_stop / "tools" / "step_00_failure_analyzer" / "output.json").write_text(
        json.dumps(tool01_mock.run({"token": "src_tok", "simulation": "exp/batch"}))
    )
    (r_stop / "tools" / "step_01_attack_vehicle_editor").mkdir(parents=True)
    (r_stop / "tools" / "step_01_attack_vehicle_editor" / "output.json").write_text(json.dumps({
        "status": "success",
        "result": {
            "status": "completed",
            "batch_results": [
                {"rank": 1, "scene_token": "tok_batch_fail", "status": "unable_to_complete", "stop_reason": "repeated_failure", "reason": "no feasible goal"},
            ],
        },
    }))
    assert record_run_experience_if_configured(r_stop, path=exp_file) is None
    store = load_experience(exp_file)
    assert any(k.startswith("edit_fail:") for k in store["scenes"]["tok_batch_fail"]["verified_failures"])


def test_tool04_road_height_footprint_check(tmp_path):
    import struct

    sample = tmp_path / "sample"
    rhm_dir = sample / "asset" / "road_height_map"
    rhm_dir.mkdir(parents=True)
    (sample / "asset_config.yaml").write_text("road_block:\n  - 0.0\n  - 0.0\n  - 0.0\n  - 0.0\n")
    (rhm_dir / "sim2.json").write_text(json.dumps({"R": [[1.0, 0.0], [0.0, 1.0]], "t": [10.0, 10.0], "s": 1.0}))

    rows, cols = 21, 21
    hdr_dict = repr({"descr": "<f4", "fortran_order": False, "shape": (rows, cols)}).encode("latin1")
    pad_len = (16 - ((10 + len(hdr_dict) + 1) % 16)) % 16
    header = hdr_dict + b" " * pad_len + b"\n"
    magic = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header
    values = [
        0.0 if (5 <= iy <= 15 and 5 <= ix <= 15) else float("nan")
        for iy in range(rows)
        for ix in range(cols)
    ]
    (rhm_dir / "road_height_map.npy").write_bytes(magic + struct.pack(f"<{len(values)}f", *values))

    checker = tool04_real._load_road_height_checker(sample)
    assert checker is not None
    assert checker(0.0, 0.0, 1.0, 0.0) is True
    # Near edge: center (3.5, 0.0) is valid, but front corner (+2.0 along ux=1.0 -> 5.5) falls outside [-5, 5]!
    assert checker(3.5, 0.0, 1.0, 0.0) is False


def test_tool04_parallel_eval_isolates_single_rank_exception(tmp_path, monkeypatch):
    from PIL import Image

    monkeypatch.setenv(EXPERIENCE_ENV_VAR, str(tmp_path / "exp.json"))
    src_bev = tmp_path / "src_bev.png"
    ret_bev = tmp_path / "ret_bev.png"
    Image.new("RGB", (32, 32), (255, 255, 255)).save(src_bev)
    Image.new("RGB", (32, 32), (240, 240, 240)).save(ret_bev)

    t1 = tool01_mock.run({"token": "bus_tok", "simulation": "exp/batch"})
    t1["result"]["bev_image"] = str(src_bev)
    t1_ref = tmp_path / "t1.json"
    t1_ref.write_text(json.dumps(t1, ensure_ascii=False))

    def _make_scene(tok: str):
        sdir = tmp_path / tok
        (sdir / "metadata").mkdir(parents=True)
        pose = {"ego2global": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "timestamp": 1000000}
        (sdir / "metadata" / "frames.json").write_text(json.dumps([pose]))
        (sdir / "metadata" / "cameras.json").write_text("{}")
        return {
            "scene_id": f"log-{tok}",
            "scene_token": tok,
            "sample_root": str(sdir),
            "dataset": "navtrain_ep_per1",
            "matched_camera": "CAM_F0",
            "frame_count": 24,
            "fps": 2.0,
            "scenario_pkl": str(sdir / "all_scenarios.pkl"),
            "frames_path": str(sdir / "metadata" / "frames.json"),
            "cameras_path": str(sdir / "metadata" / "cameras.json"),
            "manifest_path": str(sdir / "scene_binding.json"),
            "images_complete": True,
            "cameras": {},
        }

    s1 = _make_scene("tok_r1_ready")
    s2 = _make_scene("tok_r2_timeout")
    t3 = {
        "status": "success",
        "tool": "video_retriever",
        "result": {
            "scene_ref": s1,
            "mode": "local_hit_hybrid",
            "video_path": "/v1.mp4",
            "source_file": "/s1.mp4",
            "match_score": 0.9,
            "alternatives": [
                {"rank": 2, "scene_ref": s2, "video_path": "/v2.mp4", "source_file": "/s2.mp4", "match_score": 0.85}
            ],
        },
    }

    def fake_render(frames_path, run_dir, sample_root=None):
        return {
            "ok": True,
            "frame_count": 24,
            "eval_frames": 16,
            "eval_duration_s": 7.5,
            "ego_kinematics": {
                "speed_start_mps": 8.0, "speed_violation_mps": 2.0,
                "displacement_m": 44.0, "yaw_change_deg": -67.0, "tail_yaw_deg": -7.0, "is_stationary": False,
            },
            "nearby_vehicles": [],
            "behind_only_count": 0,
            "bev_image": str(ret_bev),
            "trajectories_path": str(tmp_path / "traj.json"),
            "ego_bev_xy": [[2.0 * i, 0.0] for i in range(16)],
            "placeable_lanes": [[[55.0, 3.5], [28.0, 3.5]], [[28.0, 0.0], [55.0, 0.0]]],
        }

    ready_reply = {
        "suitability": "ready",
        "checks": {"road": "pass", "lanes": "pass", "space": "pass"},
        "reasons": ["对向车道几何匹配"],
        "target_window_s": [3.0, 5.5],
        "target_vehicle_id": None,
        "adapted_plan": {
            "conflict_role": "oncoming",
            "attack_edit_strategy": "在对向车道放置公交车迎面驶来",
            "attack_plans": [{"start_xy": [x, 3.5], "rationale": "对向来车"} for x in (36.0, 42.0, 48.0)],
            "ego_input_edit_strategy": None,
        },
        "retrieval_suggestion": None,
    }

    class _StubClient:
        model = "stub-vlm"

        def chat(self, messages):
            text = messages[1]["content"][0]["text"]
            if "tok_r2_timeout" in text:
                raise TimeoutError("Request timed out.")
            return json.dumps(ready_reply, ensure_ascii=False)

    with mock.patch.object(tool04_real, "_render_retrieved_bev", side_effect=fake_render), \
         mock.patch.object(tool04_real, "RECORDS_ROOT", tmp_path / "rec"):
        res = tool04_real.run({
            "failure_analysis": str(t1_ref),
            "retrieval_result": t3,
            "evaluate_all_candidates": True,
            "_llm_client": _StubClient(),
        })

    assert res["status"] == "success", res
    out = Tool04Output.model_validate(res["result"])
    assert out.suitability == "ready"
    assert out.scene_token == "tok_r1_ready"
    assert len(out.candidate_evaluations) == 2
    assert out.candidate_evaluations[0]["suitability"] == "ready"
    assert out.candidate_evaluations[1]["suitability"] == "needs_information"
