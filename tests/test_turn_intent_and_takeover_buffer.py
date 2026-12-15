"""Unit tests for event-aligned turn_intent_motion and takeover safety buffer guidance."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

np = pytest.importorskip("numpy")
shapely = pytest.importorskip("shapely")

CORE = Path(__file__).resolve().parents[1] / "mcp_servers/scene_editing/core/adversarial"
if str(CORE) not in sys.path:
    sys.path.insert(0, str(CORE))

from vehicle_control_search import ControlSearch  # noqa: E402
from vehicle_trajectory import screen_attack  # noqa: E402


def _make_straight_road():
    from shapely.geometry import box
    from shapely.prepared import prep

    poly = box(-20.0, -20.0, 120.0, 20.0)
    return NS(union=poly, prepared=[prep(poly)], meta={})


def _base_ego(times):
    ego_xy = np.column_stack([times * 8.0, np.zeros(len(times))])
    ego_yaw = np.zeros(len(times))
    return ego_xy, ego_yaw


def test_turn_intent_motion_uses_event_window_peak_and_allows_post_contact_straightening():
    times = np.arange(0.0, 8.01, 0.5)
    dense_times = np.arange(0.0, 8.01, 0.1)
    ego_xy, ego_yaw = _base_ego(times)
    road = _make_straight_road()
    target = {"track_id": "atk_1", "size_m": [4.5, 2.0, 1.6]}

    # Move target parallel on left lane y=3.5, cut in (right turn -0.45 rad ~ -25.8 deg) toward contact at t=4.0s,
    # then straighten out after contact back to yaw ~ 0 rad by t=8.0s.
    # Straight-line motion in world: construct yaw turning -0.42 rad before t=4s and back to 0 by t=8s.
    dense_yaw = np.zeros(len(dense_times))
    for i, t in enumerate(dense_times):
        if t <= 1.5:
            dense_yaw[i] = 0.0
        elif t <= 4.0:
            dense_yaw[i] = -0.42 * ((t - 1.5) / 2.5)
        elif t <= 6.0:
            dense_yaw[i] = -0.42 * (1.0 - (t - 4.0) / 2.0)
        else:
            dense_yaw[i] = 0.0

    # Place target so its trajectory intersects ego around t=4.0s without penetrating before t=3.5s
    # Ego is at x = 8*t, y = 0. At t=4.0s ego is at x=32, y=0.
    vx = 8.0 * np.cos(dense_yaw)
    vy = 8.0 * np.sin(dense_yaw)
    dense_xy = np.zeros((len(dense_times), 2))
    for i in range(1, len(dense_times)):
        dt = dense_times[i] - dense_times[i - 1]
        dense_xy[i] = dense_xy[i - 1] + dt * 0.5 * np.array([vx[i - 1] + vx[i], vy[i - 1] + vy[i]])
    # Shift trajectory so dense_xy at t=4.0s (idx 40) aligns with ego at (32.0, 0.0)
    idx_4 = int(np.argmin(np.abs(dense_times - 4.0)))
    dense_xy = dense_xy + (np.array([32.0, 0.0]) - dense_xy[idx_4])

    seed_xy = np.column_stack([np.interp(times, dense_times, dense_xy[:, 0]), np.interp(times, dense_times, dense_xy[:, 1])])
    seed_yaw = np.interp(times, dense_times, dense_yaw)
    constraints = {
        "agent_decides_interaction": True,
        "event_window_s": [1.5, 7.5],
        "reference_kinematics": {"other": {"is_stationary": False, "yaw_change_deg": -35.0}},
    }

    res = screen_attack(
        times, ego_xy, ego_yaw, [[] for _ in times], target, seed_xy, seed_yaw,
        dense_times, dense_xy, dense_yaw, road, constraints,
    )
    # Whole-horizon delta is ~0 deg (post-contact straightening), which previously failed turn_intent_motion.
    assert abs(float(np.degrees(dense_yaw[-1] - dense_yaw[0]))) < 1e-6
    assert res["checks"]["turn_intent_motion"] is True
    assert res["geometry_feedback"]["turn_intent_evidence"]["candidate_peak_signed_yaw_deg"] <= -10.0
    assert res["geometry_feedback"]["takeover_buffer_min_clearance_m"] is not None

    # Default mirror-aware mode accepts a genuine mirrored turn (>=10 deg),
    # while explicit strict_turn_intent_sign=True still rejects the opposite sign.
    mirror_res = screen_attack(
        times, ego_xy, ego_yaw, [[] for _ in times], target, seed_xy, -seed_yaw,
        dense_times, dense_xy, -dense_yaw, road, constraints,
    )
    assert mirror_res["checks"]["turn_intent_motion"] is True
    assert mirror_res["geometry_feedback"]["turn_intent_evidence"]["mirrored"] is True

    strict_constraints = {**constraints, "strict_turn_intent_sign": True}
    wrong_res = screen_attack(
        times, ego_xy, ego_yaw, [[] for _ in times], target, seed_xy, -seed_yaw,
        dense_times, dense_xy, -dense_yaw, road, strict_constraints,
    )
    assert wrong_res["checks"]["turn_intent_motion"] is False

    # Pure straight (0 deg yaw span) trajectory must still fail turn_intent_motion.
    flat_yaw = np.zeros_like(dense_yaw)
    flat_res = screen_attack(
        times, ego_xy, ego_yaw, [[] for _ in times], target, seed_xy, np.zeros_like(seed_yaw),
        dense_times, dense_xy, flat_yaw, road, constraints,
    )
    assert flat_res["checks"]["turn_intent_motion"] is False


def test_control_search_applies_takeover_buffer_and_turn_intent_residuals():
    times = np.arange(0.0, 6.01, 0.5)
    ego_xy = np.column_stack([times * 8.0, np.zeros(len(times))])
    ego_yaw = np.zeros(len(times))
    road = _make_straight_road()

    def _run_residual(*, danger_start_s: float, ref_yaw_deg: float | None, xy, yaw):
        search = ControlSearch.__new__(ControlSearch)
        search.times = times
        search.ego = ego_xy
        search.ego_center = ego_xy + np.array([1.2, 0.0])
        search.ego_yaw = ego_yaw
        search.obstacles = []
        search.active_seed_xy = xy.copy()
        search.active_seed_yaw = yaw.copy()
        search.parent = {"dense_xy": xy.copy(), "dense_yaw": yaw.copy()}
        search.arguments = {"objective": {"interaction_window_s": [1.5, 5.5], "keyframes": []}}
        ref = {"is_stationary": False, "yaw_change_deg": ref_yaw_deg} if ref_yaw_deg is not None else {}
        search.editor = NS(
            times=times,
            seed_xy=xy.copy(),
            seed_yaw=yaw.copy(),
            edit_start_s=0.0,
            danger_start_s=danger_start_s,
            road=road,
            target={"track_id": "atk_1", "size_m": [4.5, 2.0, 1.6]},
            constraints={
                "agent_decides_interaction": True,
                "event_window_s": [3.5, 5.5],
                "reference_kinematics": {"other": ref},
            },
        )
        state = np.column_stack([np.full(len(times), 8.0), np.zeros(len(times)), np.zeros(len(times))])
        res = np.asarray(search.residual((None, None, xy, yaw), state), dtype=float)
        return float(np.sum(res ** 2)), dict(search.last_metrics)

    # Trajectory placed only ~1.1m laterally from ego during t=[1.5, 2.5]s with straight yaw (0 deg)
    close_xy = np.column_stack([times * 8.0, np.full(len(times), 3.1)])
    straight_yaw = np.zeros(len(times))

    cost_no_guards, metrics_no_guards = _run_residual(
        danger_start_s=0.0, ref_yaw_deg=None, xy=close_xy, yaw=straight_yaw,
    )
    cost_with_guards, metrics_with_guards = _run_residual(
        danger_start_s=3.5, ref_yaw_deg=-35.0, xy=close_xy, yaw=straight_yaw,
    )
    assert "takeover_buffer_min_gap_m" not in metrics_no_guards
    assert metrics_with_guards["takeover_buffer_min_gap_m"] < 3.0
    assert abs(metrics_with_guards["turn_intent_peak_deg"]) < 1.0
    assert cost_with_guards > cost_no_guards

    # Trajectory with >3m takeover buffer on [1.5, 2.5]s and >=12 deg turn in reference direction incurs zero extra penalty.
    safe_xy = np.column_stack([times * 8.0, np.full(len(times), 7.0)])
    turn_yaw = np.where(times <= 3.5, -0.35 * (times / 3.5), -0.35)
    cost_safe_no_guards, _ = _run_residual(
        danger_start_s=0.0, ref_yaw_deg=None, xy=safe_xy, yaw=turn_yaw,
    )
    cost_safe_with_guards, metrics_safe = _run_residual(
        danger_start_s=3.5, ref_yaw_deg=-35.0, xy=safe_xy, yaw=turn_yaw,
    )
    assert metrics_safe["takeover_buffer_min_gap_m"] >= 3.0
    assert metrics_safe["turn_intent_peak_deg"] <= -12.0
    assert abs(cost_safe_with_guards - cost_safe_no_guards) < 1e-9


def test_official_road_horizon_and_braking_aware_precontact_stall():
    from shapely.geometry import box
    from shapely.prepared import prep

    times = np.arange(0.0, 11.51, 0.5)
    dense_times = np.arange(0.0, 11.51, 0.1)
    ego_xy = np.column_stack([times * 6.0, np.zeros(len(times))])
    ego_yaw = np.zeros(len(times))
    # Road ends at x = 48m: target moving at 6 m/s hits ego at t=4.0s (x=24m) and exits road at t=8.5s (x=51m, past 7.5s sim horizon!)
    poly = box(-10.0, -10.0, 48.0, 10.0)
    road = NS(union=poly, prepared=[prep(poly)], meta={})
    target = {"track_id": "atk_1", "size_m": [4.5, 2.0, 1.6]}

    # Moving target starts ahead at x=12, y=3.0, merges onto y=0 at t=4.0s (x=24), then keeps moving past x=48 after t=8.0s.
    t_x = 6.0 * dense_times
    t_y = np.where(dense_times <= 4.0, 3.0 * (1.0 - dense_times / 4.0), 0.0)
    dense_xy = np.column_stack([t_x, t_y])
    dense_yaw = np.zeros(len(dense_times))
    seed_xy = np.column_stack([np.interp(times, dense_times, t_x), np.interp(times, dense_times, t_y)])
    seed_yaw = np.zeros(len(times))

    # Full 24-frame (0..11.5s) official_road check MUST stay strictly enforced
    # because WorldEngine DenseRewardManager reads the 8-frame lookahead (8.0..11.5s).
    res = screen_attack(
        times, ego_xy, ego_yaw, [[] for _ in times], target, seed_xy, seed_yaw,
        dense_times, dense_xy, dense_yaw, road, {"agent_decides_interaction": True, "event_window_s": [1.5, 7.5]},
    )
    assert res["checks"]["official_road"] is False
    assert all(v["time_s"] > 4.0 for v in res["geometry_feedback"]["road_evidence"]["violations"])

    # Braking-aware no_precontact_stall: target stops at x=28.0 at t=2.0s; ego front reaches 28-2.25=25.75 around t=3.7s -> ~1.6s stall (between 0.6s and 2.5s!).
    bx = np.where(dense_times <= 2.0, 14.0 + 7.0 * dense_times, 28.0)
    b_xy = np.column_stack([bx, np.zeros(len(dense_times))])
    b_seed = np.column_stack([np.interp(times, dense_times, bx), np.zeros(len(times))])
    poly_wide = box(-10.0, -10.0, 120.0, 10.0)
    road_wide = NS(union=poly_wide, prepared=[prep(poly_wide)], meta={})

    braking_ref = {"other": {"is_stationary": False, "speed_start_mps": 8.67, "speed_violation_mps": 0.79}}
    cruise_ref = {"other": {"is_stationary": False, "speed_start_mps": 9.29, "speed_violation_mps": 9.57}}
    res_brake = screen_attack(
        times, ego_xy, ego_yaw, [[] for _ in times], target, b_seed, seed_yaw,
        dense_times, b_xy, dense_yaw, road_wide,
        {"agent_decides_interaction": True, "event_window_s": [1.5, 7.5], "reference_kinematics": braking_ref},
    )
    res_cruise = screen_attack(
        times, ego_xy, ego_yaw, [[] for _ in times], target, b_seed, seed_yaw,
        dense_times, b_xy, dense_yaw, road_wide,
        {"agent_decides_interaction": True, "event_window_s": [1.5, 7.5], "reference_kinematics": cruise_ref},
    )
    assert res_brake["checks"]["no_precontact_stall"] is True
    assert res_cruise["checks"]["no_precontact_stall"] is False


def test_budgeted_archive_excludes_key_lease_wait_seconds(tmp_path: Path):
    import time
    from attack_budget import BudgetedArchive

    class _FakeArchive:
        def __init__(self):
            self.last_lease_wait_seconds = 0.0

        def complete(self, label, *args, **kwargs):
            time.sleep(0.18)
            self.last_lease_wait_seconds = 0.14
            return "ok", tmp_path / "attempt_001"

    ba = BudgetedArchive(_FakeArchive(), tmp_path, max_requests=10, max_api_seconds=900)
    ba.complete("edit_01", [])
    ctx = ba.context()
    assert ctx["requests"] == 1
    assert ctx["api_seconds"] < 0.10


def test_post_contact_continuation_preserves_prefix_and_repairs_full_24_frames(tmp_path: Path, monkeypatch):
    from shapely.geometry import box
    from shapely.prepared import prep
    import acceptance_policy as policy
    from connector_route import offset_polyline
    import post_contact_continuation as pcc
    from vehicle_control_search import integrate_controls

    # 1. offset_polyline shifts left (+y for +x travel).
    line = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    shifted = offset_polyline(line, 1.25)
    assert np.allclose(shifted[:, 1], 1.25, atol=1e-9)

    # 2. is_post_contact_repairable gating.
    times = np.arange(0.0, 11.51, 0.5)
    dense_times = np.arange(0.0, 11.51, 0.1)
    fake_ed = NS(times=times, constraints={"event_window_s": [1.5, 7.5]})
    post_only = {
        "reference_screen_passed": False,
        "first_contact_time_s": 4.0,
        "failed_checks": ["official_road"],
        "road_violations": [{"time_s": 7.5}],
    }
    assert pcc.is_post_contact_repairable(post_only, fake_ed, {}) is True
    assert pcc.is_post_contact_repairable(post_only, fake_ed, {"preserve_outside_window": True}) is False
    assert pcc.is_post_contact_repairable(
        {**post_only, "road_violations": [{"time_s": 3.5}]}, fake_ed, {},
    ) is False
    assert pcc.is_post_contact_repairable(
        {**post_only, "failed_checks": ["official_road", "reference_contact"]}, fake_ed, {},
    ) is False

    # 3. End-to-end 24-frame repair keeps [0, first_contact_time_s] unchanged and passes full road check.
    ego_xy = np.column_stack([times * 6.0, np.zeros(len(times))])
    ego_yaw = np.zeros(len(times))
    road_poly = box(-10.0, -8.0, 120.0, 8.0)
    road = NS(union=road_poly, prepared=[prep(road_poly)], meta={})
    target = {"track_id": "atk_1", "size_m": [4.5, 2.0, 1.6]}
    seed_xy = np.column_stack([12.0 + times * 6.0, np.full(len(times), -3.0)])
    seed_yaw = np.zeros(len(times))
    # Gentle left turn (steer > 0) crosses y=0 around t=4.0s and would exit y > 8.0 after t=6.5s.
    base_controls = {
        "times_s": [0.0, 2.0, 4.0, 11.5],
        "acceleration_mps2": [0.0, 0.0, 0.0, 0.0],
        "steering_rad": [0.04, 0.04, 0.04, 0.04],
    }
    constraints = {"agent_decides_interaction": True, "event_window_s": [1.5, 7.5]}
    effective = policy.resolve(None)

    # Provide a straight downstream lane centerline along y=0.
    monkeypatch.setattr(
        pcc,
        "downstream_lane_chains",
        lambda *a, **kw: [np.array([[0.0, 0.0], [40.0, 0.0], [80.0, 0.0], [115.0, 0.0]])],
    )

    class _MiniEditor:
        def __init__(self):
            self.scene = tmp_path
            self.frames = [{"ego2global": np.eye(4).tolist()}]
            self.times = times
            self.dense_times = dense_times
            self.actors = [[] for _ in times]
            self.target = target
            self.road = road
            self.road_surface = None
            self.edit_start_s = 0.0
            self.constraints = constraints
            self.seed_xy = seed_xy
            self.seed_yaw = seed_yaw
            self.nodes = {"seed_000": {"xy": seed_xy, "yaw": seed_yaw}}

        def construct_controls(self, op, persist=False):
            (c_xy, c_yaw, d_xy, d_yaw), _ = integrate_controls(
                times, seed_xy, seed_yaw, dense_times, target["size_m"], op["controls"], 0.0, effective,
            )
            res = screen_attack(
                times, ego_xy, ego_yaw, self.actors, target, c_xy, c_yaw,
                dense_times, d_xy, d_yaw, road, constraints,
            )
            passed = bool(res["checks"]["official_road"] and res["checks"]["motion"])
            return {
                "reference_screen_passed": passed,
                "failed_checks": [k for k in ("official_road", "motion") if not res["checks"][k]],
                "first_contact_time_s": 4.0,
                "construction_goal": {"goal_met": True},
                "road_violations": res["geometry_feedback"]["road_evidence"]["violations"],
            }

    ed = _MiniEditor()
    orig_res = ed.construct_controls({"controls": base_controls})
    assert orig_res["reference_screen_passed"] is False
    assert pcc.is_post_contact_repairable(orig_res, ed, {}) is True

    repaired = pcc.repair_post_contact_controls(
        ed, base_controls,
        parent_candidate_id="seed_000",
        initial_pose_adjustment=None,
        first_contact_time_s=4.0,
        arguments={"parent_candidate_id": "seed_000"},
        time_budget_s=3.0,
    )
    assert repaired is not None
    new_controls, new_cand, tag = repaired
    assert new_cand["reference_screen_passed"] is True
    assert tag == "post_contact_lane_continuation"

    (o_xy, _, _, _), _ = integrate_controls(times, seed_xy, seed_yaw, dense_times, target["size_m"], base_controls, 0.0, effective)
    (n_xy, _, _, _), _ = integrate_controls(times, seed_xy, seed_yaw, dense_times, target["size_m"], new_controls, 0.0, effective)
    pre_mask = times <= 4.0 + 1e-6
    assert float(np.max(np.linalg.norm(o_xy[pre_mask] - n_xy[pre_mask], axis=1))) < 1e-12
    assert len(n_xy) == 24
