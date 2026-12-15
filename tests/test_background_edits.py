"""Unit tests for 3DGS-safe background vehicle edits (delay/remove) across Tool 04, Tool 05, export, and MTGS."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.background_edits import (
    BACKGROUND_EDITS_FILENAME,
    apply_background_edits_to_frames,
    eligible_background_tracks,
    materialize_background_edited_scene,
    normalize_background_edits,
    track_motion_stats,
)

_BUS_MATCHES = sorted((PROJECT_ROOT / "data/navtrain_ep_per1").glob("*/*429bbb65947e59c8")) or sorted((PROJECT_ROOT / "data/navtrain_ep_per1").glob("*429bbb65947e59c8"))
REAL_BUS_SCENE = _BUS_MATCHES[0] if _BUS_MATCHES else (PROJECT_ROOT / "data/navtrain_ep_per1/missing_429")
REAL_BUS_TRACK = "6d05d91d188354e6"


def _make_synthetic_frames(n: int = 8) -> list[dict]:
    """Build synthetic 2Hz frames with ego moving +x, one moving car ahead, one static car on side."""
    frames: list[dict] = []
    for i in range(n):
        t = i * 0.5
        ex = 3.0 * t
        e2g = [
            [1.0, 0.0, 0.0, ex],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        l2e = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        # Moving bus approaching from ahead on right lane (y=-3.0, x=40 - 6*t)
        bx_global = 40.0 - 6.0 * t
        by_global = -3.0
        # Static car parked on left (x=15, y=+6.0)
        sx_global = 15.0
        sy_global = 6.0
        frames.append({
            "token": f"f_{i:02d}",
            "timestamp": int(1_000_000_000 + t * 1_000_000),
            "map_location": "us-nv-las-vegas-strip",
            "ego2global": e2g,
            "ego2global_translation": [ex, 0.0, 0.0],
            "ego2global_rotation": [1.0, 0.0, 0.0, 0.0],
            "lidar2ego": l2e,
            "lidar2ego_translation": [0.0, 0.0, 0.0],
            "lidar2ego_rotation": [1.0, 0.0, 0.0, 0.0],
            "anns": {
                "gt_boxes": [
                    [bx_global - ex, by_global, 0.9, 12.0, 2.8, 3.0, math.pi],
                    [sx_global - ex, sy_global, 0.8, 4.5, 2.0, 1.6, 0.0],
                ],
                "gt_names": ["vehicle", "vehicle"],
                "gt_velocity_3d": [[-6.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                "instance_tokens": ["aaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbb"],
                "track_tokens": ["aaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbb"],
            },
        })
    return frames


def test_normalize_and_limit_background_edits():
    norm = normalize_background_edits([
        {"track_id": "aaaa1111bbbb2222", "action": "delay"},
        {"track": "cccc3333dddd4444", "action": "REMOVE", "reason": "blocks exit"},
    ])
    assert len(norm) == 2
    assert norm[0]["action"] == "delay" and norm[0]["speed_scale"] == 0.25
    assert norm[1]["action"] == "remove"

    with pytest.raises(ValueError, match="At most 2"):
        normalize_background_edits([
            {"track_id": "t1", "action": "remove"},
            {"track_id": "t2", "action": "remove"},
            {"track_id": "t3", "action": "remove"},
        ])


def test_apply_remove_and_delay_rejects_static_and_preserves_roundtrip():
    frames = _make_synthetic_frames(8)

    # Static vehicle must be refused
    with pytest.raises(ValueError, match="stationary"):
        apply_background_edits_to_frames(
            frames,
            [{"track_id": "bbbbbbbbbbbbbbbb", "action": "remove"}],
            sample_root=None,
            require_ckpt=False,
        )

    # Delaying moving vehicle keeps it present on every frame and slows displacement smoothly
    delayed_frames, rep_d = apply_background_edits_to_frames(
        frames,
        [{"track_id": "aaaaaaaaaaaaaaaa", "action": "delay", "speed_scale": 0.25}],
        sample_root=None,
        require_ckpt=False,
    )
    assert rep_d["delayed_tracks"] == ["aaaaaaaaaaaaaaaa"]
    assert rep_d["removed_tracks"] == []
    st_orig = track_motion_stats(frames, "aaaaaaaaaaaaaaaa")
    st_new = track_motion_stats(delayed_frames, "aaaaaaaaaaaaaaaa")
    assert st_orig is not None and st_new is not None
    assert st_new["obs_indices"] == st_orig["obs_indices"]
    assert abs(st_new["net_displacement_m"] - 0.25 * st_orig["net_displacement_m"]) < 0.05

    # Removing moving vehicle strips it cleanly from every frame
    removed_frames, rep_r = apply_background_edits_to_frames(
        frames,
        [{"track_id": "aaaaaaaaaaaaaaaa", "action": "remove"}],
        sample_root=None,
        require_ckpt=False,
    )
    assert rep_r["removed_tracks"] == ["aaaaaaaaaaaaaaaa"]
    assert all("aaaaaaaaaaaaaaaa" not in f["anns"]["track_tokens"] for f in removed_frames)
    assert all("bbbbbbbbbbbbbbbb" in f["anns"]["track_tokens"] for f in removed_frames)


@pytest.mark.skipif(not REAL_BUS_SCENE.is_dir(), reason="Real navtrain bus scene not present")
def test_real_429bbb65_bus_is_eligible_for_delay_and_remove(tmp_path):
    frames = json.loads((REAL_BUS_SCENE / "metadata/frames.json").read_text(encoding="utf-8"))
    eligible = eligible_background_tracks(REAL_BUS_SCENE, frames, require_ckpt=True)
    assert REAL_BUS_TRACK in eligible
    bus_info = eligible[REAL_BUS_TRACK]
    assert bus_info["has_ckpt_rigid_model"] is True
    assert bus_info["can_remove"] is True
    assert bus_info["can_delay"] is True
    assert bus_info["last_frame"] >= 20
    assert bus_info["net_displacement_m"] >= 10.0

    # Materialize a delayed scene and a removed scene cleanly
    out_delay, rep_delay = materialize_background_edited_scene(
        REAL_BUS_SCENE,
        tmp_path / "delayed_429",
        [{"track_id": REAL_BUS_TRACK, "action": "delay", "speed_scale": 0.20}],
        orig_source_scene=REAL_BUS_SCENE,
    )
    assert (out_delay / BACKGROUND_EDITS_FILENAME).is_file()
    assert rep_delay["delayed_tracks"] == [REAL_BUS_TRACK]

    out_rem, rep_rem = materialize_background_edited_scene(
        REAL_BUS_SCENE,
        tmp_path / "removed_429",
        [{"track_id": REAL_BUS_TRACK, "action": "remove"}],
        orig_source_scene=REAL_BUS_SCENE,
    )
    assert rep_rem["removed_tracks"] == [REAL_BUS_TRACK]
    rem_frames = json.loads((out_rem / "metadata/frames.json").read_text(encoding="utf-8"))
    assert all(REAL_BUS_TRACK not in map(str, f["anns"]["track_tokens"]) for f in rem_frames)


def test_mtgs_hidden_tokens_logic_source_check():
    mtgs_src = (
        PROJECT_ROOT
        / "mcp_servers/worldengine/core/projects/SimEngine/worldengine/render/mtgs/mtgs.py"
    ).read_text(encoding="utf-8")
    assert "self.hidden_asset_tokens" in mtgs_src
    assert "if asset_token in hidden:" in mtgs_src
    assert mtgs_src.count("if asset_token in hidden:") >= 2
    assert "removed_tracks" in mtgs_src


def test_post_contact_extract_blocking_tracks_reads_track_id():
    adv_dir = str(PROJECT_ROOT / "mcp_servers/scene_editing/core/adversarial")
    if adv_dir not in sys.path:
        sys.path.insert(0, adv_dir)
    try:
        from post_contact_continuation import _extract_blocking_tracks, _is_only_observed_others_failed
    except ModuleNotFoundError:
        pytest.skip("scene_editing dependencies (numpy/shapely) not installed in this venv")

    cand = {
        "reference_screen_passed": False,
        "checks": {"reference_contact": True, "official_road": True, "observed_others": False, "native_replay_geometry": False},
        "failed_checks": ["observed_others", "native_replay_geometry"],
        "native_replay_geometry": {"official_road": True, "observed_others": False},
        "other_contacts": [{"time_s": 8.4, "track_id": REAL_BUS_TRACK}],
        "geometry_feedback": {"first_other_contact": {"time_s": 8.4, "track_id": REAL_BUS_TRACK}},
    }
    assert _is_only_observed_others_failed(cand) is True
    assert _extract_blocking_tracks(cand) == [REAL_BUS_TRACK]


def test_front_center_occluder_blocks_remove_on_691e3518_but_allows_delay():
    scene_691 = PROJECT_ROOT / "data/navtrain_ep_per1/samples/691e351832a75fd6"
    if not scene_691.is_dir():
        pytest.skip("Real 691e3518 scene not present")
    frames = json.loads((scene_691 / "metadata/frames.json").read_text(encoding="utf-8"))
    eligible = eligible_background_tracks(scene_691, frames, require_ckpt=True)
    tid = "eb39a0eca75e5281"
    assert tid in eligible
    assert eligible[tid]["is_front_occluder"] is True
    assert eligible[tid]["can_remove"] is False
    assert eligible[tid]["can_delay"] is True
    with pytest.raises(ValueError, match="front-center CAM_F0 occluder"):
        apply_background_edits_to_frames(
            frames,
            [{"track_id": tid, "action": "remove"}],
            sample_root=scene_691,
            require_ckpt=True,
        )


def test_pick_fast_add_asset_diversifies_across_catalog():
    adv_dir = str(PROJECT_ROOT / "mcp_servers/scene_editing/core/adversarial")
    if adv_dir not in sys.path:
        sys.path.insert(0, adv_dir)
    try:
        from specialized_workers import pick_fast_add_asset
    except ModuleNotFoundError:
        pytest.skip("scene_editing dependencies not installed in this venv")

    assets = [
        {"asset_id": f"car_{i:02d}", "path": f"/tmp/car_{i:02d}.ply", "size_m": [4.1 + 0.1 * i, 1.88 + 0.03 * i, 1.55]}
        for i in range(10)
    ]
    picked = {
        pick_fast_add_asset(assets, {}, seed_key=f"scene_{k}|A1")["asset_id"]
        for k in range(30)
    }
    assert len(picked) >= 6


def test_action_validation_handles_missing_time_window_without_keyerror():
    adv_dir = str(PROJECT_ROOT / "mcp_servers/scene_editing/core/adversarial")
    if adv_dir not in sys.path:
        sys.path.insert(0, adv_dir)
    from action_validation import invalid_action_result, prevalidate_action

    bad_args = {"parent_candidate_id": "seed_000", "objective": {"keyframes": [{"hold_duration_s": 1.0}]}}
    with pytest.raises(ValueError, match="time_window_s"):
        prevalidate_action("construct_attack_candidates", bad_args)
    res = invalid_action_result("construct_attack_candidates", bad_args, ValueError("missing time_window_s"))
    assert res["status"] == "invalid"
    assert res["decision_summary"]["parameter_hints"]


