"""Deterministic post-contact bicycle continuation preserving strict full-horizon compliance.

When a constructed attack candidate already creates a valid reference collision inside
`event_window_s` and passes every pre-contact check, yet drifts off `official_road` or
hits a `road_surface` flatness / height-map edge strictly *after* `first_contact_time_s`
(e.g. during open-loop extrapolation through t=11.5s needed by WorldEngine's 8-frame
dense-reward lookahead and evasive ego rollouts), this module keeps every control knot
for `t < first_contact_time_s` bit-for-bit untouched and synthesizes legal post-contact
bicycle controls through `times[-1]` (`11.5s`):

  1. Phase A (preferred): Pure-pursuit continuation along downstream connected scene
     lane centerlines (with small in-lane lateral offsets and curve/pull-away speed
     control) so the attacker finishes its turn/cut-in and keeps driving legally in-lane.
  2. Phase B (fallback): Smooth rate-limited steering recovery + braking to a legal stop
     (or gentle pull-away if already stopped in front of a trailing actor) inside the
     official road & road height map.

Every returned candidate is emitted as standard `controls` (`times_s`, `acceleration_mps2`,
`steering_rad`) and MUST pass the full official 24-frame `editor.construct_controls` check
suite (`official_road`, `road_surface <= 0.10m`, `observed_others`, `vehicle_motion`,
`native_replay_geometry`, etc.) with zero check relaxation.
"""
from __future__ import annotations

import os
import time as _time
from typing import Any

import numpy as np
from shapely.geometry import Point

import acceptance_policy as policy
from connector_route import downstream_lane_chains, offset_polyline
from initial_pose_edit import adjusted_seed
from vehicle_control_search import integrate_controls, signed_box_gap
from vehicle_initial_state import initial_lateral_velocity, initial_state
from vehicle_trajectory import actor_observation_series, actor_pose_at_time

_REPAIRABLE_CHECKS = frozenset({
    'official_road',
    'road_surface',
    'native_replay_geometry',
    'observed_others',
})
_REPAIRABLE_NATIVE_SUBCHECKS = frozenset({
    'official_road',
    'observed_others',
})


def _is_enabled() -> bool:
    raw = (os.getenv('ADAGENT_POST_CONTACT_CONTINUATION', 'true') or 'true').strip().lower()
    return raw not in ('0', 'false', 'off', 'no')


def _downsample_polyline(pts: np.ndarray, min_step_m: float = 1.2) -> np.ndarray:
    arr = np.asarray(pts, dtype=float)
    if len(arr) <= 2:
        return arr
    kept = [arr[0]]
    for pt in arr[1:-1]:
        if float(np.hypot(pt[0] - kept[-1][0], pt[1] - kept[-1][1])) >= min_step_m:
            kept.append(pt)
    if float(np.hypot(arr[-1][0] - kept[-1][0], arr[-1][1] - kept[-1][1])) > 1e-4 or len(kept) < 2:
        kept.append(arr[-1])
    return np.asarray(kept, dtype=float)


def is_post_contact_repairable(candidate: dict[str, Any], editor: Any, arguments: dict[str, Any]) -> bool:
    """Return True iff the candidate hits ego in-window and ONLY fails strictly after contact."""
    if not _is_enabled():
        return False
    if candidate.get('reference_screen_passed'):
        return False
    if arguments.get('preserve_outside_window'):
        return False
    fc = candidate.get('first_contact_time_s')
    if fc is None:
        return False
    fc = float(fc)
    ev_win = editor.constraints.get('event_window_s')
    if ev_win and not (float(ev_win[0]) - 0.01 <= fc <= float(ev_win[1]) + 0.01):
        return False
    if fc >= float(editor.times[-1]) - 0.25:
        return False

    failed = set(candidate.get('failed_checks') or ())
    if not failed or not failed.issubset(_REPAIRABLE_CHECKS):
        return False
    if 'native_replay_geometry' in failed:
        nrg = candidate.get('native_replay_geometry') or {}
        sub_bad = {k for k, ok in nrg.items() if not ok}
        if not sub_bad.issubset(_REPAIRABLE_NATIVE_SUBCHECKS):
            return False

    cutoff = fc + 0.05
    if 'official_road' in failed:
        viols = candidate.get('road_violations') or ((candidate.get('geometry_feedback') or {}).get('road_evidence') or {}).get('violations') or []
        if not viols or any(float(v.get('time_s', -1.0)) <= cutoff for v in viols):
            return False
    if 'road_surface' in failed:
        rsf = candidate.get('road_surface_failures') or []
        if not rsf or any(float(v.get('time_s', -1.0)) <= cutoff for v in rsf):
            return False
    if 'observed_others' in failed:
        oc = candidate.get('other_contacts') or []
        if not oc:
            foc = (candidate.get('geometry_feedback') or {}).get('first_other_contact')
            if isinstance(foc, dict):
                oc = [foc]
        if not oc or any(float(v.get('time_s', -1.0)) <= cutoff for v in oc):
            return False
    return True


def _prefix_state_at(times, seed_xy, seed_yaw, size, controls, boundary, effective, t_react):
    """Integrate the exact unchanged bicycle dynamics from `boundary` up to `t_react`."""
    speed_limit = float(effective['generator_max_speed_mps'])
    initial = initial_state(times, seed_xy, seed_yaw, size, boundary, effective)
    angle = float(initial['yaw'])
    speed = float(initial['speed'])
    wheelbase = 0.6 * float(size[0])
    rear = np.asarray(initial['rear_xy'], dtype=float).copy()
    acceleration = 0.0
    steering = float(initial['steering'])
    ct = np.asarray(controls['times_s'], dtype=float)
    ca = np.asarray(controls['acceleration_mps2'], dtype=float)
    cs = np.asarray(controls['steering_rad'], dtype=float)
    if t_react <= boundary:
        return dict(rear=rear, angle=angle, speed=speed, acceleration=acceleration, steering=steering, initial=initial)
    steps = max(1, int(np.ceil((t_react - boundary) / 0.025)))
    dt = (t_react - boundary) / steps
    for idx in range(steps):
        now = boundary + (idx + 0.5) * dt
        cidx = min(len(ct) - 1, int(np.searchsorted(ct, now, side='right') - 1))
        acceleration += max(-4.0 * dt, min(4.0 * dt, float(ca[cidx]) - acceleration))
        limit = min(0.55, float(np.arctan(3.4 * wheelbase / max(speed ** 2, 0.1))))
        desired = max(-limit, min(limit, float(cs[cidx])))
        steering += max(-0.7 * dt, min(0.7 * dt, desired - steering))
        following = max(0.0, min(speed_limit, speed + acceleration * dt))
        mid_v = 0.5 * (speed + following)
        yaw_rate = mid_v / wheelbase * np.tan(steering)
        mid_a = angle + 0.5 * yaw_rate * dt
        rear = rear + dt * (
            mid_v * np.array([np.cos(mid_a), np.sin(mid_a)])
            + initial_lateral_velocity(initial, now) * np.array([-np.sin(mid_a), np.cos(mid_a)])
        )
        angle += yaw_rate * dt
        speed = following
    return dict(rear=rear, angle=angle, speed=speed, acceleration=acceleration, steering=steering, initial=initial)


def _build_tail_knots(base_controls: dict[str, Any], t_react: float, t_end: float, step_s: float = 0.5):
    """Keep all knots strictly before `t_react`, then lay regular knots `[t_react, ..., t_end]`."""
    ct = np.asarray(base_controls['times_s'], dtype=float)
    ca = np.asarray(base_controls['acceleration_mps2'], dtype=float)
    cs = np.asarray(base_controls['steering_rad'], dtype=float)
    keep = ct < t_react - 1e-4
    if not keep.any():
        keep[0] = True
        t_react = max(t_react, float(ct[0]) + 0.05)
    tail_t = [float(t_react)]
    cur = float(t_react) + step_s
    while cur < t_end - 0.15:
        tail_t.append(round(cur, 4))
        cur += step_s
    tail_t.append(float(t_end))
    return ct[keep].tolist(), ca[keep].tolist(), cs[keep].tolist(), tail_t


def _fast_rollout_tail_frames(state0, wheelbase, speed_limit, tail_t, ca_tail, cs_tail, eval_times):
    """Roll out ONLY `eval_times` (`>= tail_t[0]`) at 0.05s substeps for fast pre-screening."""
    rear = state0['rear'].copy()
    angle = float(state0['angle'])
    speed = float(state0['speed'])
    acceleration = float(state0['acceleration'])
    steering = float(state0['steering'])
    initial = state0['initial']
    half_wb = 0.5 * wheelbase
    ct = np.asarray(tail_t, dtype=float)
    prev_t = float(tail_t[0])
    out_xy = np.zeros((len(eval_times), 2), dtype=float)
    out_yaw = np.zeros(len(eval_times), dtype=float)
    for out_i, t_target in enumerate(eval_times):
        t_tgt = float(t_target)
        if t_tgt > prev_t:
            dur = t_tgt - prev_t
            steps = max(1, int(np.ceil(dur / 0.05)))
            dt = dur / steps
            for idx in range(steps):
                now = prev_t + (idx + 0.5) * dt
                cidx = min(len(ct) - 1, int(np.searchsorted(ct, now, side='right') - 1))
                acceleration += max(-4.0 * dt, min(4.0 * dt, ca_tail[cidx] - acceleration))
                limit = min(0.55, float(np.arctan(3.4 * wheelbase / max(speed ** 2, 0.1))))
                desired = max(-limit, min(limit, cs_tail[cidx]))
                steering += max(-0.7 * dt, min(0.7 * dt, desired - steering))
                following = max(0.0, min(speed_limit, speed + acceleration * dt))
                mid_v = 0.5 * (speed + following)
                yaw_rate = mid_v / wheelbase * np.tan(steering)
                mid_a = angle + 0.5 * yaw_rate * dt
                rear[0] += dt * (mid_v * np.cos(mid_a) - initial_lateral_velocity(initial, now) * np.sin(mid_a))
                rear[1] += dt * (mid_v * np.sin(mid_a) + initial_lateral_velocity(initial, now) * np.cos(mid_a))
                angle += yaw_rate * dt
                speed = following
            prev_t = t_tgt
        out_xy[out_i, 0] = rear[0] + half_wb * np.cos(angle)
        out_xy[out_i, 1] = rear[1] + half_wb * np.sin(angle)
        out_yaw[out_i] = angle
    return out_xy, out_yaw


def _pure_pursuit_tail(state0, wheelbase, speed_limit, tail_t, route, *, target_speed_mps, accel_bias=None, lookahead_gain=0.85, min_lookahead=4.5):
    """Roll out closed-loop pure-pursuit along `route` over `tail_t` (0.05s substeps)."""
    segments = np.diff(route, axis=0)
    lengths = np.maximum(np.linalg.norm(segments, axis=1), 1e-9)
    distance = np.r_[0.0, np.cumsum(lengths)]
    rear = state0['rear'].copy()
    angle = float(state0['angle'])
    speed = float(state0['speed'])
    acceleration = float(state0['acceleration'])
    steering = float(state0['steering'])
    initial = state0['initial']
    ca_tail = []
    cs_tail = []
    prev_t = float(tail_t[0])
    for k, t_now in enumerate(tail_t):
        if k > 0:
            dur = float(t_now) - prev_t
            steps = max(1, int(np.ceil(dur / 0.05)))
            dt = dur / steps
            cmd_a = ca_tail[-1]
            cmd_s = cs_tail[-1]
            for idx in range(steps):
                now = prev_t + (idx + 0.5) * dt
                acceleration += max(-4.0 * dt, min(4.0 * dt, cmd_a - acceleration))
                limit = min(0.55, float(np.arctan(3.4 * wheelbase / max(speed ** 2, 0.1))))
                desired = max(-limit, min(limit, cmd_s))
                steering += max(-0.7 * dt, min(0.7 * dt, desired - steering))
                following = max(0.0, min(speed_limit, speed + acceleration * dt))
                mid_v = 0.5 * (speed + following)
                yaw_rate = mid_v / wheelbase * np.tan(steering)
                mid_a = angle + 0.5 * yaw_rate * dt
                rear[0] += dt * (mid_v * np.cos(mid_a) - initial_lateral_velocity(initial, now) * np.sin(mid_a))
                rear[1] += dt * (mid_v * np.sin(mid_a) + initial_lateral_velocity(initial, now) * np.cos(mid_a))
                angle += yaw_rate * dt
                speed = following
            prev_t = float(t_now)

        if speed < 0.08 and (target_speed_mps <= 0.05 or (accel_bias is not None and accel_bias < -0.5)):
            ca_tail.append(-1.5)
            cs_tail.append(0.0)
            continue

        proj = np.sum((rear - route[:-1]) * segments, axis=1) / (lengths ** 2)
        frac = np.clip(proj, 0.0, 1.0)
        closest = route[:-1] + frac[:, None] * segments
        cidx = int(np.argmin(np.linalg.norm(closest - rear, axis=1)))
        along = float(distance[cidx] + frac[cidx] * lengths[cidx])
        if cidx == 0 and proj[0] < 0.0:
            along = float(proj[0] * lengths[0])
        lookahead = max(min_lookahead, speed * lookahead_gain)
        query = along + lookahead
        if query <= distance[-1]:
            tgt = np.array([np.interp(query, distance, route[:, ax]) for ax in range(2)])
        else:
            tgt = route[-1] + (query - distance[-1]) * segments[-1] / lengths[-1]
        delta = tgt - rear
        lateral = -np.sin(angle) * delta[0] + np.cos(angle) * delta[1]
        steer_cmd = float(np.arctan2(2.0 * wheelbase * lateral, max(float(delta @ delta), 0.25)))
        steer_cmd = float(np.clip(steer_cmd, -0.55, 0.55))

        if accel_bias is not None:
            acc_cmd = float(accel_bias)
        else:
            v_des = float(target_speed_mps)
            if abs(steer_cmd) > 0.14 and v_des > 0.0:
                v_curve = float(np.sqrt(max(0.5, 2.4 * wheelbase / max(abs(np.tan(steer_cmd)), 0.08))))
                v_des = min(v_des, max(2.2, v_curve))
            a_lat = (speed * speed / wheelbase) * abs(float(np.tan(steer_cmd)))
            # Keep combined longitudinal + lateral acceleration comfortably under official 6.0 m/s^2.
            long_lim = float(np.sqrt(max(1.5, 3.8 * 3.8 - min(a_lat, 3.5) ** 2)))
            acc_cmd = float(np.clip((v_des - speed) * 1.1, -min(3.5, long_lim), min(2.0, long_lim)))
        ca_tail.append(float(np.clip(acc_cmd, -4.5, 2.5)))
        cs_tail.append(steer_cmd)
    return ca_tail, cs_tail


def _build_tail_obstacles(editor: Any, eval_times: np.ndarray):
    dt_tol = 1.1 * float(np.median(np.diff(editor.times)))
    target_r = 0.5 * float(np.hypot(editor.target['size_m'][0], editor.target['size_m'][1]))
    obs = []
    for _, observed, poses in actor_observation_series(editor.times, editor.actors, editor.target['track_id']):
        idxs = []
        arr = []
        for i, t_val in enumerate(eval_times):
            pose = actor_pose_at_time(observed, poses, float(t_val), dt_tol, scene_times=editor.times)
            if pose is not None:
                idxs.append(i)
                arr.append(pose)
        if idxs:
            arr_np = np.asarray(arr, dtype=float)
            obs_r = 0.5 * float(np.max(np.hypot(arr_np[:, 3], arr_np[:, 4])))
            obs.append((np.asarray(idxs, dtype=int), arr_np, (target_r + obs_r + 0.25) ** 2))
    return obs


def _prepare_surface_ctx(editor: Any):
    if editor.road_surface is None:
        return None
    origin = np.asarray(editor.frames[0]['ego2global'], dtype=float)
    heading = float(np.arctan2(origin[1, 0], origin[0, 0]))
    rot = np.array([[np.cos(heading), -np.sin(heading)], [np.sin(heading), np.cos(heading)]])
    return (editor.road_surface, origin[:2, 3] - editor.recon_translation[:2], heading, rot,
            float(editor.target['size_m'][0]), float(editor.target['size_m'][1]), float(policy.ROAD_FOOTPRINT_FLATNESS_M))


def _quick_tail_feasible(editor: Any, tail_xy: np.ndarray, tail_yaw: np.ndarray, obstacles, surface_ctx) -> bool:
    """Fast check of observed_others box gap, official_road 4 corners, and road_surface <= 0.10m."""
    size = editor.target['size_m']
    for idxs, arr, r2_lim in obstacles:
        diff = tail_xy[idxs] - arr[:, :2]
        near = (diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1]) <= r2_lim
        if not np.any(near):
            continue
        near_idxs = idxs[near]
        near_arr = arr[near]
        gaps = signed_box_gap(tail_xy[near_idxs], tail_yaw[near_idxs], size, near_arr[:, :2], near_arr[:, 2], near_arr[:, 3:5])
        if float(np.min(gaps)) <= 0.08:
            return False

    half_l = 0.5 * float(size[0])
    half_w = 0.5 * float(size[1])
    road_prep = getattr(editor.road, 'prepared', None) or []
    road_union = getattr(editor.road, 'union', None)

    def _pt_in_road(px: float, py: float) -> bool:
        pt = Point(px, py)
        if road_prep:
            return any(p.covers(pt) for p in road_prep)
        return bool(road_union.covers(pt)) if road_union is not None else True

    for i in range(len(tail_xy)):
        cx, cy = float(tail_xy[i, 0]), float(tail_xy[i, 1])
        ang = float(tail_yaw[i])
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        for dx, dy in ((half_l, half_w), (half_l, -half_w), (-half_l, half_w), (-half_l, -half_w)):
            if not _pt_in_road(cx + ca * dx - sa * dy, cy + sa * dx + ca * dy):
                return False

    if surface_ctx is not None:
        rs, shift_xy, heading, rot, sl, sw, flat_lim = surface_ctx
        positions = tail_xy @ rot.T + shift_xy
        n_pos = len(tail_xy)
        order = list(range(0, n_pos, 2)) + list(range(1, n_pos, 2))
        for i in order:
            try:
                pl = rs.placement_plane(float(positions[i, 0]), float(positions[i, 1]), sl, sw, heading + float(tail_yaw[i]))
                if pl['max_corner_residual_m'] > flat_lim:
                    return False
            except ValueError:
                return False
    return True


def repair_post_contact_controls(
    editor: Any,
    base_controls: dict[str, Any],
    *,
    parent_candidate_id: str,
    initial_pose_adjustment: dict[str, Any] | None,
    first_contact_time_s: float,
    arguments: dict[str, Any],
    time_budget_s: float = 4.0,
) -> tuple[dict[str, Any], dict[str, Any], str] | None:
    """Try synthesizing strictly legal 24-frame bicycle controls past `first_contact_time_s`.

    Returns `(new_controls, evaluated_public_candidate, continuation_tag)` on success, or `None`.
    Prefers a `goal_candidate` continuing smoothly in-lane (Phase A), then smooth stop/pull-away (Phase B).
    """
    started = _time.monotonic()
    parent = editor.nodes[parent_candidate_id]
    initial_seed = adjusted_seed(editor, parent, initial_pose_adjustment)
    effective = policy.resolve(editor.constraints.get('acceptance_policy'))
    size = editor.target['size_m']
    wheelbase = 0.6 * float(size[0])
    speed_limit = float(effective['generator_max_speed_mps'])
    boundary = float(editor.edit_start_s)
    t_end = float(editor.times[-1])
    t_react = min(t_end - 0.2, max(boundary + 0.05, float(first_contact_time_s)))

    state0 = _prefix_state_at(editor.times, initial_seed[0], initial_seed[1], size, base_controls, boundary, effective, t_react)
    head_t, head_a, head_s, tail_t = _build_tail_knots(base_controls, t_react, t_end, step_s=0.5)
    eval_times = editor.times[editor.times >= t_react - 1e-6]
    obstacles = _build_tail_obstacles(editor, eval_times)
    surface_ctx = _prepare_surface_ctx(editor)
    body_c = state0['rear'] + 0.5 * wheelbase * np.array([np.cos(state0['angle']), np.sin(state0['angle'])])
    v_c = float(state0['speed'])
    rem_s = max(1.0, t_end - t_react)

    best_fallback = None
    fallback_extra_evals = 0
    seen_sigs = set()
    full_evals = 0
    has_other_contact = 'observed_others' in set(candidate.get('failed_checks') or ())
    max_full_evals = 18 if has_other_contact else 12
    bucket_evals: dict[tuple[Any, ...], int] = {}

    def _done() -> bool:
        if _time.monotonic() - started > time_budget_s or full_evals >= max_full_evals:
            return True
        if best_fallback is not None and fallback_extra_evals >= 2:
            return True
        return False

    def _evaluate_tail(ca_tail, cs_tail, tag: str, bucket: tuple[Any, ...] | None = None):
        nonlocal best_fallback, fallback_extra_evals, full_evals
        if _done():
            return None
        if bucket is not None and bucket_evals.get(bucket, 0) >= 2:
            return None
        ca_clip = [float(np.clip(x, -4.5, 2.5)) for x in ca_tail]
        cs_clip = [float(np.clip(x, -0.55, 0.55)) for x in cs_tail]
        sig = (tuple(round(x, 2) for x in ca_clip), tuple(round(x, 2) for x in cs_clip))
        if sig in seen_sigs:
            return None
        seen_sigs.add(sig)
        tail_xy, tail_yaw = _fast_rollout_tail_frames(state0, wheelbase, speed_limit, tail_t, ca_clip, cs_clip, eval_times)
        if not _quick_tail_feasible(editor, tail_xy, tail_yaw, obstacles, surface_ctx):
            return None
        new_controls = dict(
            times_s=head_t + tail_t,
            acceleration_mps2=head_a + ca_clip,
            steering_rad=head_s + cs_clip,
        )
        full_evals += 1
        if best_fallback is not None:
            fallback_extra_evals += 1
        if bucket is not None:
            bucket_evals[bucket] = bucket_evals.get(bucket, 0) + 1
        op = dict(
            parent_candidate_id=parent_candidate_id,
            controls=new_controls,
            construction_goal=arguments,
            reason=arguments.get('reason', 'post_contact_continuation'),
            initial_pose_adjustment=initial_pose_adjustment,
        )
        try:
            cand = editor.construct_controls(op, persist=False)
        except Exception:
            return None
        if not cand.get('reference_screen_passed'):
            return None
        goal_ok = bool((cand.get('construction_goal') or {}).get('goal_met', True))
        if goal_ok:
            return new_controls, cand, tag
        if best_fallback is None:
            best_fallback = (new_controls, cand, tag)
        return None

    # Fast check for already-stopped / near-stopped attackers: try holding clean stop first,
    # then a brief low-speed steer-kick to clear any local surface irregularity without leaving the lane.
    n_tail = len(tail_t)
    if v_c < 0.8:
        hit = _evaluate_tail([-1.5] * n_tail, [0.0] * n_tail, 'post_contact_hold_stop')
        if hit is not None:
            return hit

    # Phase A: Pure-pursuit along downstream connected official lane centerlines.
    raw_chains = downstream_lane_chains(
        editor.scene, editor.frames,
        float(body_c[0]), float(body_c[1]), float(state0['angle']),
        needed_m=max(40.0, max(v_c, 5.0) * rem_s + 15.0),
        max_snap_m=12.0, max_angle_rad=1.50, max_chains=5,
    )
    chains = [_downsample_polyline(ch, min_step_m=1.2) for ch in raw_chains]

    speed_targets = []
    if v_c < 2.5:
        # Stopped / low-speed attacker: allow pulling away smoothly so trailing observed traffic never rear-ends it.
        raw_vts = (5.5, 8.0, 3.5, 2.0, 10.0, v_c) if has_other_contact else (3.5, 5.5, 2.0, 7.5, v_c)
    else:
        # Try gentle coasting / slight deceleration first; if observed_others failed, prioritize faster pull-away speeds.
        if has_other_contact:
            raw_vts = (
                min(speed_limit - 0.5, max(v_c + 3.5, 9.5)),
                min(speed_limit - 0.5, max(v_c + 2.0, 7.5)),
                v_c, min(v_c, 5.0), min(v_c, 3.0), 0.0,
            )
        else:
            raw_vts = (v_c, min(v_c, 7.0), min(v_c, 5.0), min(v_c, 3.0), min(speed_limit - 1.0, v_c + 2.0), 0.0)
    for vt in raw_vts:
        vt_r = round(max(0.0, float(vt)), 2)
        if vt_r not in speed_targets:
            speed_targets.append(vt_r)

    min_la = 2.6 if v_c < 2.5 else max(4.5, 0.55 * v_c)
    # Round-robin lat_off on the outside so diverse (vt, chain) combinations are tried first.
    lat_offs = (0.0, 0.6, -0.6, 1.2, -1.2, 1.8, -1.8) if has_other_contact else (0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5)
    for lat_off in lat_offs:
        for vt in speed_targets:
            tag = 'post_contact_lane_continuation' if vt > 0.1 else 'post_contact_lane_stop'
            for ci, chain in enumerate(chains):
                if _done():
                    return best_fallback
                shifted = offset_polyline(chain, lat_off) if abs(lat_off) > 1e-6 else chain
                ca_tail, cs_tail = _pure_pursuit_tail(
                    state0, wheelbase, speed_limit, tail_t, shifted,
                    target_speed_mps=vt,
                    accel_bias=(-3.0 if vt <= 0.1 else None),
                    min_lookahead=min_la,
                )
                hit = _evaluate_tail(ca_tail, cs_tail, tag, bucket=('A', vt, ci))
                if hit is not None:
                    return hit

    # Low-speed initial steer-kick onto a lane (clears 0.5m local road_surface bumps right ahead of a stopped pose).
    if v_c < 2.5 and n_tail >= 4:
        for steer_kick in (0.45, -0.45, 0.55, -0.55, 0.28, -0.28):
            for kick_n in (2, 3, 4):
                if kick_n >= n_tail:
                    continue
                for acc in (1.2, 2.0, 0.6):
                    if _done():
                        return best_fallback
                    cs_tail = [steer_kick] * kick_n + [-0.3 * steer_kick] * min(2, n_tail - kick_n)
                    cs_tail += [0.0] * (n_tail - len(cs_tail))
                    ca_tail = [acc] * min(4, n_tail) + [0.0] * max(0, n_tail - 4)
                    hit = _evaluate_tail(ca_tail, cs_tail, 'post_contact_pull_away', bucket=('K', steer_kick))
                    if hit is not None:
                        return hit
                    # Also try pulling just ~1-2m clear of a rough spot and stopping smoothly.
                    ca_short = [acc] * min(2, n_tail) + [-2.5] * max(0, n_tail - 2)
                    hit = _evaluate_tail(ca_short, cs_tail, 'post_contact_smooth_stop', bucket=('KS', steer_kick))
                    if hit is not None:
                        return hit

    # Also test firmer braking along top chains if road height map terminates right downstream.
    for chain_i, chain in enumerate(chains[:3]):
        for decel in (-4.0, -2.5):
            for lat_off in (0.0, 0.5, -0.5):
                if _done():
                    return best_fallback
                shifted = offset_polyline(chain, lat_off) if abs(lat_off) > 1e-6 else chain
                ca_tail, cs_tail = _pure_pursuit_tail(
                    state0, wheelbase, speed_limit, tail_t, shifted,
                    target_speed_mps=0.0, accel_bias=decel,
                )
                hit = _evaluate_tail(ca_tail, cs_tail, 'post_contact_lane_stop', bucket=('B', chain_i, decel))
                if hit is not None:
                    return hit

    # Phase B: Smooth steering recovery + brake-to-stop (or gentle pull-away if slow) fallback.
    s0 = float(np.clip(state0['steering'], -0.55, 0.55))
    acc_list = (1.5, 2.2, -2.5, -4.0) if v_c < 2.0 else (-2.0, -3.2, -4.2)
    for acc in acc_list:
        tag = 'post_contact_pull_away' if acc > 0.0 else 'post_contact_smooth_stop'
        for steer_cmd in (0.0, s0, 0.15, -0.15, 0.30, -0.30, 0.45, -0.45, 0.55, -0.55):
            if _done():
                return best_fallback
            ca_tail = [acc] * n_tail
            cs_tail = [steer_cmd] * n_tail
            hit = _evaluate_tail(ca_tail, cs_tail, tag)
            if hit is not None:
                return hit
            if abs(steer_cmd) > 0.1 and n_tail >= 4:
                half = n_tail // 2
                cs_two = [steer_cmd] * half + [0.0] * (n_tail - half)
                hit = _evaluate_tail(ca_tail, cs_two, tag)
                if hit is not None:
                    return hit

    return best_fallback


def _bg_fallback_enabled() -> bool:
    raw = (os.getenv('ADAGENT_BACKGROUND_EDIT_FALLBACK', 'true') or 'true').strip().lower()
    return raw not in ('0', 'false', 'off', 'no')


def _is_only_observed_others_failed(item: dict[str, Any]) -> bool:
    """Return True iff the candidate passes ego contact, road, surface, and motion, failing ONLY observed_others."""
    if item.get('reference_screen_passed'):
        return False
    checks = item.get('checks') or {}
    if not checks.get('reference_contact'):
        return False
    failed = set(item.get('failed_checks') or ())
    if not failed or 'observed_others' not in failed:
        return False
    if not failed.issubset({'observed_others', 'native_replay_geometry'}):
        return False
    if 'native_replay_geometry' in failed:
        nrg = item.get('native_replay_geometry') or {}
        bad_sub = {k for k, ok in nrg.items() if not ok}
        if not bad_sub.issubset({'observed_others'}):
            return False
    return True


def _extract_blocking_tracks(item: dict[str, Any]) -> list[str]:
    tracks: list[str] = []
    for entry in (item.get('other_contacts') or []):
        if isinstance(entry, dict):
            raw_id = entry.get('track_id') or entry.get('track')
            if raw_id:
                tid = str(raw_id)
                if tid not in tracks:
                    tracks.append(tid)
    gf = item.get('geometry_feedback') or {}
    foc = gf.get('first_other_contact')
    if isinstance(foc, dict):
        raw_id = foc.get('track_id') or foc.get('track')
        if raw_id:
            tid = str(raw_id)
            if tid not in tracks:
                tracks.append(tid)
    return tracks


def resolve_blocking_background_vehicles(
    editor: Any,
    verified: list[dict[str, Any]],
    records: dict[str, dict[str, Any]],
    operation_fn: Any,
    arguments: dict[str, Any],
) -> tuple[str, dict[str, Any], dict[str, Any], str] | None:
    """Deterministic zero-LLM fallback when a candidate ONLY fails observed_others on moving ckpt rigid_objects.

    Tries Action B (slow/delay along recorded centerline) first to preserve realistic traffic flow,
    then falls back to Action A (3DGS-consistent removal) if delaying cannot clear the corridor.
    Strictly restricted to <= MAX_BACKGROUND_EDITS moving vehicles present in scene.ckpt.
    """
    if not _bg_fallback_enabled():
        return None
    if arguments.get('preserve_outside_window'):
        return None

    import sys as _sys
    from pathlib import Path
    _repo_root = str(Path(__file__).resolve().parents[4])
    if _repo_root not in _sys.path:
        _sys.path.insert(0, _repo_root)
    from common.background_edits import (
        MAX_BACKGROUND_EDITS,
        apply_background_edits_to_frames,
        eligible_background_tracks,
    )
    from ego_history import source_scene as _orig_source_scene
    from run_ego_reference import observed_objects_from_frames

    existing_count = len(getattr(editor, 'background_edits', None) or [])
    remaining_slots = MAX_BACKGROUND_EDITS - existing_count
    if remaining_slots <= 0:
        return None

    cands = [item for item in verified if _is_only_observed_others_failed(item)]
    if not cands:
        return None
    cands.sort(key=lambda c: (len(_extract_blocking_tracks(c)) or 99, float(c.get('guidance_cost', 0.0))))

    orig_source = _orig_source_scene(editor.scene)
    target_id = str(editor.target['track_id'])
    eligible = eligible_background_tracks(orig_source, editor.frames, exclude_tracks=[target_id], require_ckpt=True)
    if not eligible:
        return None

    orig_frames = editor.frames
    orig_actors = editor.actors
    orig_cache = editor.geometry_cache

    for item in cands[:3]:
        src_rec = records.get(item['attempt_id'])
        if src_rec is None:
            continue
        blockers = _extract_blocking_tracks(item)
        if not blockers or len(blockers) > remaining_slots:
            continue
        if not all(tid in eligible for tid in blockers):
            continue

        # Action B (preferred): deterministic slowdown along each blocker's own recorded path.
        # Action A (fallback): clean 3DGS removal of the moving ckpt rigid_object blocker.
        trial_plans: list[tuple[str, list[dict[str, Any]]]] = []
        if all(eligible[tid].get('can_delay') for tid in blockers):
            for spd in (0.25, 0.10, 0.0):
                trial_plans.append((
                    'background_delay_resolved',
                    [{
                        'track_id': tid,
                        'action': 'delay',
                        'speed_scale': spd,
                        'source': 'tool05_fallback',
                        'reason': f'Deterministic speed_scale={spd} to clear post-contact corridor for {target_id}',
                    } for tid in blockers],
                ))
        if all(eligible[tid].get('can_remove') for tid in blockers):
            trial_plans.append((
                'background_remove_resolved',
                [{
                    'track_id': tid,
                    'action': 'remove',
                    'source': 'tool05_fallback',
                    'reason': f'Deterministic 3DGS-safe removal of moving rigid_object blocker for {target_id}',
                } for tid in blockers],
            ))

        for tag, plan_edits in trial_plans:
            try:
                edited_frames, report = apply_background_edits_to_frames(
                    orig_frames,
                    plan_edits,
                    sample_root=orig_source,
                    exclude_tracks=[target_id],
                    require_ckpt=True,
                    check_collisions=True,
                )
            except ValueError:
                continue

            try:
                editor.frames = edited_frames
                editor.actors = observed_objects_from_frames(edited_frames)
                editor.geometry_cache = {}
                rechecked = editor.construct_controls(operation_fn(src_rec), persist=False)
            except Exception:
                editor.frames = orig_frames
                editor.actors = orig_actors
                editor.geometry_cache = orig_cache
                continue

            if rechecked.get('reference_screen_passed'):
                editor.apply_dynamic_background_edits(edited_frames, plan_edits, report)
                new_aid = f"{item['attempt_id']}_bg"
                new_rec = dict(src_rec, attempt_id=new_aid, background_edit_tag=tag, background_edits=plan_edits)
                records[new_aid] = new_rec
                rechecked['candidate_id'] = None
                print(
                    f"[Tool 05 background_edit_fallback] {tag}: "
                    + ", ".join(f"{e['action']}({e['track_id'][:8]})" for e in plan_edits),
                    flush=True,
                )
                return new_aid, new_rec, rechecked, tag

            editor.frames = orig_frames
            editor.actors = orig_actors
            editor.geometry_cache = orig_cache

    return None
