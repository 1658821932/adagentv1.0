"""Unit tests for Tool 04 v2: heterogeneous multi-branch planning, smart anchors, corner_case mode, and CAM_F0 math."""
from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from unittest import mock
import zipfile

from PIL import Image

from tools.tool04_edit_planner import real as t4_real
from tools.tool04_edit_planner.cam_f0_strip import _ego_to_cam, _project_cam_point, _quat_wxyz_to_rot
from tools.tool04_edit_planner.schemas import Output


def _make_fake_ckpt(path: Path, keys: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: {"config": {"type": "MirroredRigidSubModel"}} for k in keys}
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps(payload, protocol=4))


def _make_scene_fixture(tmp_path: Path, track_ok: str = "1111222233334444") -> tuple[Path, dict, Path, Path]:
    sample = tmp_path / "sample_v2"
    _make_fake_ckpt(sample / "source_asset" / "background" / "s.ckpt", [f"rigid_object_{track_ok}"])
    frames = [
        {
            "timestamp": 0,
            "ego2global": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            "anns": {"track_tokens": [track_ok], "gt_names": ["vehicle"]},
        },
        {
            "timestamp": 500000,
            "ego2global": [[1, 0, 0, 3], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            "anns": {"track_tokens": [track_ok], "gt_names": ["vehicle"]},
        },
    ]
    fp = sample / "metadata" / "frames.json"
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(json.dumps(frames), encoding="utf-8")
    cams = sample / "metadata" / "cameras.json"
    cams.write_text("{}", encoding="utf-8")
    manifest = sample / "scene_binding.json"
    manifest.write_text("{}", encoding="utf-8")
    (sample / "all_scenarios.pkl").write_bytes(b"")
    src_bev = tmp_path / "src_bev.png"
    ret_bev = tmp_path / "ret_bev.png"
    Image.new("RGB", (64, 64), (255, 255, 255)).save(src_bev)
    Image.new("RGB", (64, 64), (240, 240, 240)).save(ret_bev)
    retrieval = {
        "mode": "real",
        "source_file": str(tmp_path / "vid.mp4"),
        "scene_ref": {
            "scene_id": "scene_v2",
            "scene_token": "tok_v2",
            "sample_root": str(sample),
            "dataset": "navtrain_ep_per1",
            "matched_camera": "CAM_F0",
            "frame_count": 24,
            "fps": 2.0,
            "frames_path": str(fp),
            "cameras_path": str(cams),
            "scenario_pkl": str(sample / "all_scenarios.pkl"),
            "manifest_path": str(manifest),
            "images_complete": True,
            "cameras": {},
        },
    }
    return sample, retrieval, src_bev, ret_bev


def _make_rendered(ret_bev: Path, tmp_path: Path, track_ok: str) -> dict:
    return {
        "ok": True,
        "bev_frame": "ego_up",
        "ego_heading0_rad": 0.0,
        "bev_image": str(ret_bev),
        "trajectories_path": str(tmp_path / "traj.json"),
        "frame_count": 24,
        "eval_frames": 16,
        "eval_duration_s": 7.5,
        "ego_kinematics": {
            "speed_start_mps": 6.0, "speed_violation_mps": 6.0,
            "displacement_m": 42.0, "yaw_change_deg": 0.0, "tail_yaw_deg": 0.0, "is_stationary": False,
        },
        "ego_bev_xy": [[3.0 * i, 0.0] for i in range(16)],
        "placeable_lanes": [
            [[50.0, 3.5], [10.0, 3.5]],
            [[10.0, -3.5], [50.0, -3.5]],
        ],
        "nearby_vehicles": [
            {
                "vehicle": "V1",
                "track": track_ok,
                "editable_3dgs": True,
                "size_m": [4.5, 2.0, 1.5],
                "min_distance_m": 12.0,
                "rel_lon_at_start_m": 32.0,
                "rel_lat_at_start_m": 3.5,
                "relative_heading_at_violation_deg": 179.0,
                "kinematics": {"is_stationary": False, "speed_start_mps": 6.0, "speed_violation_mps": 6.0},
            }
        ],
        "anchors": [
            {
                "id": "A1",
                "role": "oncoming",
                "band": "mid",
                "side": "左侧",
                "e0_en_xy": [36.0, 3.5],
                "local_xy_m": [36.0, 3.5],
                "bev_xy": [-3.5, 36.0],
                "lane_yaw_rad": math.pi,
                "rel_heading_deg": 180.0,
                "s_to_meet_m": 20.0,
                "t_meet_s": 3.5,
                "est_speed_mps": 5.7,
                "via_intersection": False,
                "lane_polyline_e0": [[50.0, 3.5], [36.0, 3.5], [20.0, 3.5]],
                "summary": "对向来车车道(中段)，t=0相对自车前36m偏左3.5m",
            },
            {
                "id": "A2",
                "role": "adjacent_cut_in",
                "band": "near",
                "side": "右侧",
                "e0_en_xy": [18.0, -3.5],
                "local_xy_m": [18.0, -3.5],
                "bev_xy": [3.5, 18.0],
                "lane_yaw_rad": 0.0,
                "rel_heading_deg": 0.0,
                "s_to_meet_m": 8.0,
                "t_meet_s": 3.0,
                "est_speed_mps": 6.0,
                "via_intersection": False,
                "lane_polyline_e0": [[10.0, -3.5], [18.0, -3.5], [40.0, -3.5]],
                "summary": "同向相邻车道(近段)，t=0相对自车前18m偏右3.5m",
            },
        ],
        "behind_only_count": 0,
    }


def test_tool04_v2_auto_multi_heterogeneous_branches_and_anchor_slide(tmp_path: Path) -> None:
    track_ok = "1111222233334444"
    _, retrieval, src_bev, ret_bev = _make_scene_fixture(tmp_path, track_ok)
    rendered = _make_rendered(ret_bev, tmp_path, track_ok)

    vlm_reply = {
        "suitability": "ready",
        "scene_understanding": {
            "visual_hazards": "画面清晰无围挡，对向车道视野通透",
            "road_summary": "双向两车道直路，无中央实体隔离带",
        },
        "checks": {"road": "pass", "lanes": "pass", "space": "pass"},
        "reasons": ["V1 与 A1 均处于无隔离对向车道，适合异构双分支并行测试"],
        "branches": [
            {
                "branch_id": "B1",
                "priority": 1,
                "operation": "edit_existing",
                "conflict_role": "oncoming",
                "target_vehicle_id": "V1",
                "anchor_ids": None,
                "along_lane_shift_m": 0.0,
                "custom_zone_xy": None,
                "maneuver": "moving",
                "target_window_s": [3.0, 5.5],
                "attack_edit_strategy": "沿原对向车道略加速并浅压中线",
                "ego_input_edit_strategy": None,
                "rationale": "V1为真实对向车，视觉自然度最高",
            },
            {
                "branch_id": "B2",
                "priority": 2,
                "operation": "add_vehicle",
                "conflict_role": "oncoming",
                "target_vehicle_id": None,
                "anchor_ids": ["A1"],
                "along_lane_shift_m": -4.0,  # 4m upstream -> x moves from 36 to 40 along oncoming lane [50->20]
                "custom_zone_xy": None,
                "maneuver": "moving",
                "target_window_s": [3.5, 6.0],
                "attack_edit_strategy": "从A1上游4m处新增对向车迎面逼近",
                "ego_input_edit_strategy": None,
                "rationale": "A1对向车道高程完整且空旷",
            },
        ],
        "retrieval_suggestion": None,
    }

    fake_llm = mock.MagicMock()
    fake_llm.model = "MiniMax-M4"
    fake_llm.last_usage = {"total_tokens": 1234}
    fake_llm.chat.return_value = json.dumps(vlm_reply, ensure_ascii=False)

    fa = {
        "token": "src_tok",
        "bev_image": str(src_bev),
        "failure": {"outcome": "collision", "failure_driver": "collision_with_vehicle", "map_context": "straight_road", "target_class": "car", "other_behavior": "对向来车压线"},
        "kinematics": {
            "ego": {"speed_start_mps": 6.0, "speed_violation_mps": 5.0, "displacement_m": 30.0, "yaw_change_deg": 1.0},
            "other": {"size_m": [4.5, 2.0, 1.5], "is_stationary": False, "speed_start_mps": 6.0, "speed_violation_mps": 6.0, "displacement_m": 25.0, "yaw_change_deg": 0.0, "relative_heading_at_violation_deg": 178.0},
        },
    }

    with mock.patch.object(t4_real, "resolve_baseline_frames_path", return_value=None), \
         mock.patch.object(t4_real, "_render_retrieved_bev", return_value=rendered), \
         mock.patch.object(t4_real, "_should_record_experience", return_value=False), \
         mock.patch.object(t4_real, "RECORDS_ROOT", tmp_path / "rec"):
        res = t4_real.run({
            "failure_analysis": fa,
            "retrieval_result": retrieval,
            "operation": "auto_multi",
            "max_branches": 3,
            "_llm_client": fake_llm,
        })

    assert res["status"] == "success", res
    out = Output.model_validate(res["result"])
    assert out.suitability == "ready"
    assert out.branches is not None and len(out.branches) == 2
    assert [b.operation for b in out.branches] == ["edit_existing", "add_vehicle"]
    assert out.branches[0].target_track == track_ok
    # Top-level attack_input mirrors primary branch B1
    assert out.attack_input == out.branches[0].attack_input
    # B2 slid -4m upstream along oncoming lane [50,3.5]->[20,3.5]: 36 -> 40
    b2_hint = out.branches[1].attack_input["spatial_hint"]
    assert abs(b2_hint["attack_start_xy_m"][0] - 40.0) < 0.05
    assert abs(b2_hint["attack_start_xy_m"][1] - 3.5) < 0.05
    assert b2_hint["soft_search_radius_m"] == 8.0
    assert fake_llm.chat.call_count == 1  # zero self-check retries!
    assert out.evidence["v2_features"]["llm_calls"] == 1


def test_tool04_v2_corner_case_mode_without_failure_analysis_and_drop_bad_branch(tmp_path: Path) -> None:
    track_ok = "1111222233334444"
    _, retrieval, _, ret_bev = _make_scene_fixture(tmp_path, track_ok)
    rendered = _make_rendered(ret_bev, tmp_path, track_ok)

    vlm_reply = {
        "suitability": "ready",
        "scene_understanding": {
            "visual_hazards": "右侧树荫形成轻微盲区",
            "road_summary": "双车道直路带右侧邻道",
        },
        "checks": {"road": "pass", "lanes": "pass", "space": "pass"},
        "reasons": ["发现右侧切入与自定义路边加车极端场景"],
        "branches": [
            {
                "branch_id": "B1",
                "priority": 1,
                "operation": "edit_existing",
                "conflict_role": "oncoming",
                "target_vehicle_id": "V99",  # invalid -> should be dropped cleanly!
                "anchor_ids": None,
                "maneuver": "moving",
                "target_window_s": [3.0, 5.5],
                "attack_edit_strategy": "无效目标测试",
                "rationale": "should drop",
            },
            {
                "branch_id": "B2",
                "priority": 2,
                "operation": "add_vehicle",
                "conflict_role": "adjacent_cut_in",
                "target_vehicle_id": None,
                "anchor_ids": None,
                "custom_zone_xy": [4.0, 22.0],  # Ego-Up (+4 right, +22 fwd) -> snaps onto [22, -3.5]
                "maneuver": "moving",
                "target_window_s": [3.2, 5.8],
                "attack_edit_strategy": "从右侧相邻车道加速切入自车前方",
                "rationale": "右侧树荫盲区切入测试策略反应",
            },
        ],
        "retrieval_suggestion": None,
    }
    fake_llm = mock.MagicMock()
    fake_llm.model = "MiniMax-M4"
    fake_llm.last_usage = None
    fake_llm.chat.return_value = json.dumps(vlm_reply, ensure_ascii=False)

    with mock.patch.object(t4_real, "resolve_baseline_frames_path", return_value=None), \
         mock.patch.object(t4_real, "_render_retrieved_bev", return_value=rendered), \
         mock.patch.object(t4_real, "_should_record_experience", return_value=False), \
         mock.patch.object(t4_real, "RECORDS_ROOT", tmp_path / "rec"):
        res = t4_real.run({
            "mode": "corner_case",
            "retrieval_result": retrieval,
            "_llm_client": fake_llm,
        })

    assert res["status"] == "success", res
    out = Output.model_validate(res["result"])
    assert out.mode == "corner_case"
    assert out.suitability == "ready"
    assert out.branches is not None and len(out.branches) == 1
    assert out.branches[0].branch_id == "B1"  # promoted after B1 drop!
    assert out.branches[0].operation == "add_vehicle"
    assert len(out.evidence["dropped_branches"]) == 1
    # custom_zone [u=4.0, v=22.0] snapped to y=-3.5, x=22.0
    xy = out.branches[0].attack_input["spatial_hint"]["attack_start_xy_m"]
    assert abs(xy[0] - 22.0) < 0.2 and abs(xy[1] - (-3.5)) < 0.2


def test_tool04_v2_auto_multi_fast_precheck_zero_llm(tmp_path: Path) -> None:
    _, retrieval, src_bev, ret_bev = _make_scene_fixture(tmp_path)
    rendered_empty = {
        "ok": True,
        "bev_frame": "ego_up",
        "bev_image": str(ret_bev),
        "trajectories_path": str(tmp_path / "traj.json"),
        "frame_count": 24,
        "eval_frames": 16,
        "eval_duration_s": 7.5,
        "ego_kinematics": {"speed_start_mps": 6.0, "speed_violation_mps": 6.0, "displacement_m": 40.0, "yaw_change_deg": 0.0, "tail_yaw_deg": 0.0, "is_stationary": False},
        "nearby_vehicles": [],
        "anchors": [],
        "behind_only_count": 0,
    }
    fake_llm = mock.MagicMock()
    with mock.patch.object(t4_real, "resolve_baseline_frames_path", return_value=None), \
         mock.patch.object(t4_real, "_render_retrieved_bev", return_value=rendered_empty), \
         mock.patch.object(t4_real, "_should_record_experience", return_value=False), \
         mock.patch.object(t4_real, "RECORDS_ROOT", tmp_path / "rec"):
        res = t4_real.run({
            "mode": "corner_case",
            "retrieval_result": retrieval,
            "_llm_client": fake_llm,
        })
    assert res["status"] == "success"
    assert res["result"]["suitability"] == "unsuitable"
    assert res["result"]["evidence"]["fast_precheck_rejected"] is True
    assert fake_llm.chat.call_count == 0


def test_cam_f0_projection_center_alignment() -> None:
    # Ideal front-facing camera quaternion wxyz = (-0.5, 0.5, -0.5, 0.5) -> +z_cam = +x_ego, +x_cam = -y_ego, +y_cam = -z_ego
    rot = _quat_wxyz_to_rot([-0.5, 0.5, -0.5, 0.5])
    t = (1.5, 0.0, 1.5)
    K = [[1500.0, 0.0, 960.0], [0.0, 1500.0, 540.0], [0.0, 0.0, 1.0]]
    pc = _ego_to_cam((21.5, 0.0, 1.5), rot, t)
    assert abs(pc[0]) < 1e-6 and abs(pc[1]) < 1e-6 and abs(pc[2] - 20.0) < 1e-6
    uv = _project_cam_point(pc, K, use_distortion=False)
    assert uv is not None and abs(uv[0] - 960.0) < 1e-4 and abs(uv[1] - 540.0) < 1e-4
    # Point 2m to ego's LEFT (+y_ego = +2) projects to LEFT of image center (u < 960)
    pc_left = _ego_to_cam((21.5, 2.0, 1.5), rot, t)
    uv_left = _project_cam_point(pc_left, K, use_distortion=False)
    assert uv_left is not None and uv_left[0] < 960.0
