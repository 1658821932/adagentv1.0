"""Specialized Tool 05 worker fast-paths (EditExistingWorker & AddVehicleWorker) and MCTS shrinking helpers."""
from __future__ import annotations

import json
import os
import time as _wall_time
from pathlib import Path

import numpy as np

import acceptance_policy as policy
from attack_editor import AttackEditor, write_trajectory
from experiment_runtime import atomic_json
from run_ego_reference import EGO_FRONT, EGO_REAR, EGO_WIDTH, polygon
from vehicle_trajectory import actor_observation_series, actor_pose_at_time, sample_xy


EDIT_EXISTING_SPECIALIZATION = (
    "\n[SPECIALIZED WORKER: EditExistingWorker]\n"
    "- Target is an already-verified 24-frame 3DGS-movable real vehicle in its native lane.\n"
    "- Strict native-lane preservation: keep t=0 pose within <=15m longitudinal along its original heading, "
    "<=1.5m lateral, and <=20 deg yaw change; tune arrival timing/speed and shallow lateral encroachment (0.2-0.5m) "
    "using construct_attack_candidates / edit_speed_profile / edit_route rather than cross-lane jumps or heading reversal.\n"
    "- Full 24-frame (0..11.5s) post-contact clearance: keep the vehicle moving cleanly along its lane after reference "
    "contact instead of parking inside an active lane where late-entering observed vehicles may collide with it. "
    "If observed_others fails, inspect first_other_contact.time_s/position and accelerate or shift laterally to clear it.\n"
)

ADD_VEHICLE_SPECIALIZATION = (
    "\n[SPECIALIZED WORKER: AddVehicleWorker]\n"
    "- seed_000 is already placed on a road-height-verified legal lane anchor from Tool 04 v2; you may use "
    "initial_pose_search or adjust_initial_pose within ~8m along the same lane corridor if timing/clearance needs tuning.\n"
    "- CRITICAL 24-frame (0..11.5s) post-contact clear-away rule: unless stationary_target=true, NEVER brake to a dead stop "
    "in a narrow lane after reference contact (3.0-7.5s)! Keep driving smoothly forward along your exit lane through t=11.5s "
    "(e.g. >= 4-8 m/s) so late-arriving observed vehicles (such as buses/trucks entering at 7.5-11.5s) pass cleanly with zero "
    "observed_others contact. If observed_others fails strictly after contact, read first_other_contact (time_s, other_xy_m, "
    "other_size_m) and increase post-contact exit speed or hug the far legal lane edge to clear that corridor before contact.\n"
)


def read_mcts_sibling_remaining_s() -> tuple[float | None, dict | None]:
    """Read cooperative MCTS shared state written when a sibling branch completes first."""
    raw_path = (os.getenv("ADAGENT_MCTS_SHARED_STATE_PATH") or "").strip()
    if not raw_path:
        return None, None
    p = Path(raw_path)
    if not p.is_file():
        return None, None
    try:
        state = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None, None
    first_at = state.get("first_completed_wall_s")
    if not isinstance(first_at, (int, float)):
        return None, None
    grace_s = float(state.get("grace_after_first_s", 120.0))
    return (float(first_at) + grace_s) - _wall_time.time(), state


def pick_fast_add_asset(assets, constraints, *, seed_key: str = ""):
    if not assets:
        return None
    if len(assets) == 1:
        return assets[0]
    sized = [a for a in assets if isinstance(a.get("size_m"), (list, tuple)) and len(a["size_m"]) >= 2]
    if not sized:
        return assets[0]
    ref_other = (constraints.get("reference_kinematics") or {}).get("other")
    ref_size = ref_other.get("size_m") if isinstance(ref_other, dict) else None
    ref_len = float(ref_size[0]) if isinstance(ref_size, (list, tuple)) and len(ref_size) >= 1 else None
    if ref_len is not None and ref_len >= 5.2:
        large_pool = [a for a in sized if float(a["size_m"][0]) >= 4.9]
        pool = sorted(large_pool or [max(sized, key=lambda a: float(a["size_m"][0]))], key=lambda a: str(a.get("asset_id") or ""))
    else:
        std_pool = [a for a in sized if 3.8 <= float(a["size_m"][0]) <= 5.4]
        pool = sorted(std_pool or sized, key=lambda a: str(a.get("asset_id") or ""))
    if len(pool) == 1:
        return pool[0]
    import hashlib
    h_in = seed_key or json.dumps(
        [
            (constraints.get("spatial_hint") or {}).get("anchor_ids"),
            (constraints.get("spatial_hint") or {}).get("attack_start_xy_m"),
            ref_size,
        ],
        sort_keys=True,
        default=str,
    )
    idx = int.from_bytes(hashlib.sha256(h_in.encode("utf-8")).digest()[:4], "big") % len(pool)
    return pool[idx]


def try_fast_select_object(
    *,
    scene,
    folder,
    instruction,
    assets,
    constraints,
    times,
    ego,
    yaw,
    actors,
    road,
    margin,
    common,
    frames,
    rejections,
    required_operation,
    required_track,
    options,
    check_initial_relation_fn,
):
    """Deterministic zero-LLM Stage 1 bypass when Tool 04 v2 already supplied a verified track or anchor."""
    fast_enabled = (os.getenv("ADAGENT_TOOL05_FAST_SELECT", "true") or "true").strip().lower() not in (
        "0", "false", "off", "no",
    )
    if not fast_enabled:
        return None
    if constraints.get("object_reselection_count", 0) > 0 or options:
        return None

    from attack_scene_evidence import (
        _surface_poses_supported,
        find_road_compatible_asset,
        initial_road_failure,
        snap_initial_pose_to_road,
    )
    from connector_route import lane_centerline_seed
    from road_height import RoadHeightMap, read_recon_translation

    fixed_end = float(
        constraints.get("attack_prefix_lock_s", policy.edit_start(policy.resolve(constraints.get("acceptance_policy"))))
    )
    prefix_times = np.linspace(times[0], fixed_end, 31) if fixed_end > times[0] else np.asarray([times[0]])
    ego_prefix = sample_xy(times, ego, prefix_times)
    ego_angles = np.interp(prefix_times, times, yaw)
    dt_med = 1.1 * float(np.median(np.diff(times)))

    def _validate_and_commit(target, seed, angles, size, track, reason, surface_ctx=None):
        prefix_xy = sample_xy(times, seed, prefix_times)
        prefix_yaw = np.interp(prefix_times, times, angles)
        is_add = target["operation"] == "add_vehicle"
        rej = initial_road_failure(prefix_times, prefix_xy, prefix_yaw, size, road, margin, check_footprint=is_add)
        surface_needs_snap = False
        if is_add and surface_ctx is not None and rej is None:
            chk_xy = prefix_xy[:1] if constraints.get("stationary_target") else prefix_xy
            chk_yaw = prefix_yaw[:1] if constraints.get("stationary_target") else prefix_yaw
            surface_needs_snap = not _surface_poses_supported(chk_xy, chk_yaw, size, surface_ctx)
        if is_add and (rej is not None or surface_needs_snap):
            orig_x, orig_y = float(prefix_xy[0, 0]), float(prefix_xy[0, 1])
            ego0_pos = ego_prefix[0]
            ego0_ang = float(ego_angles[0])
            ego0_center = ego0_pos + (EGO_FRONT - EGO_REAR) / 2 * np.array([np.cos(ego0_ang), np.sin(ego0_ang)])
            t0_obstacles = [polygon(*ego0_center, ego0_ang, EGO_FRONT + EGO_REAR, EGO_WIDTH)]
            for _, observed_t, poses_t in actor_observation_series(times, actors, track):
                p0 = actor_pose_at_time(observed_t, poses_t, float(prefix_times[0]), dt_med, scene_times=times)
                if p0 is not None:
                    t0_obstacles.append(polygon(*p0[:2], p0[2], p0[3], p0[4]))
            snapped = snap_initial_pose_to_road(
                orig_x, orig_y, float(prefix_yaw[0]), size, road, margin,
                max_shift_m=2.5, surface_ctx=surface_ctx, obstacle_polys=t0_obstacles,
                prefix_times=prefix_times, prefix_xy=prefix_xy, prefix_yaw=prefix_yaw,
            )
            if snapped is not None and snapped[2]:
                sx, sy, _ = snapped
                dx, dy = sx - orig_x, sy - orig_y
                seed = seed + np.array([dx, dy], float)
                prefix_xy = sample_xy(times, seed, prefix_times)
                target["initial_state"] = dict(
                    x_m=round(sx, 4), y_m=round(sy, 4), yaw_rad=float(target["initial_state"]["yaw_rad"]),
                )
                target["spawn_auto_snapped"] = dict(
                    requested_xy_m=[round(orig_x, 4), round(orig_y, 4)],
                    snapped_xy_m=[round(sx, 4), round(sy, 4)],
                    shift_m=round(float(np.hypot(dx, dy)), 4),
                    trigger="official_road" if rej is not None else "road_surface",
                )
                rej = initial_road_failure(prefix_times, prefix_xy, prefix_yaw, size, road, margin, check_footprint=True)
        if rej is not None and is_add and len(assets) > 1:
            asset_cur = next((a for a in assets if a["asset_id"] == target.get("asset_id")), assets[0])
            compat = find_road_compatible_asset(assets, asset_cur, prefix_times, prefix_xy, prefix_yaw, road, margin)
            if compat is not None:
                size = compat["size_m"]
                target.update(asset_id=compat["asset_id"], asset_path=compat["path"], size_m=size)
                rej = None
        if rej is not None:
            return None
        series = actor_observation_series(times, actors, track)
        for moment, position, angle, ego_position, ego_angle in zip(prefix_times, prefix_xy, prefix_yaw, ego_prefix, ego_angles):
            body = polygon(*position, angle, *size[:2])
            center = ego_position + (EGO_FRONT - EGO_REAR) / 2 * np.array([np.cos(ego_angle), np.sin(ego_angle)])
            if body.intersection(polygon(*center, ego_angle, EGO_FRONT + EGO_REAR, EGO_WIDTH)).area > 1e-9:
                return None
            for _, observed, poses in series:
                pose = actor_pose_at_time(observed, poses, moment, dt_med, scene_times=times)
                if pose is not None and body.intersection(polygon(*pose[:2], pose[2], pose[3], pose[4])).area > 1e-9:
                    return None
        if surface_ctx is not None:
            surface = surface_ctx["surface"]
            recon = surface_ctx["recon"]
            origin = surface_ctx["origin"]
            yaw0 = surface_ctx["yaw0"]
            rotation = surface_ctx["rotation"]
            support_xy = prefix_xy[:1] if constraints.get("stationary_target") else prefix_xy
            support_yaw = prefix_yaw[:1] if constraints.get("stationary_target") else prefix_yaw
            for position, angle in zip(support_xy @ rotation.T + origin[:2, 3] - recon[:2], support_yaw):
                try:
                    plane = surface.placement_plane(*position, *size[:2], yaw0 + angle)
                except ValueError:
                    return None
                if plane["max_corner_residual_m"] > 0.1:
                    return None
        initial_relation = check_initial_relation_fn(times, seed, angles, ego, yaw, size, constraints.get("initial_relation"))
        seed_path = folder / "placements" / "attempt_00_fast" / "seed_trajectory.csv"
        write_trajectory(seed_path, times, seed, angles, size)
        selection = dict(
            schema_version="attack_object.v1",
            status="completed",
            scene=str(scene),
            instruction=instruction,
            target=target,
            seed_trajectory_path=str(seed_path),
            plan_choice=None,
            selection_reason=reason,
            initial_relation=initial_relation,
            fast_selected=True,
            annotation_changes=dict(
                operation="none",
                note="Fast deterministic Stage 1 selection from Tool 04 v2 verified target/anchor",
            ),
        )
        selection["editing_scene"] = str(scene)
        forecast_editor = AttackEditor(scene, selection, folder / "placement_check_00_fast", constraints)
        selection["geometry_feedback"] = forecast_editor.public("seed_000")
        atomic_json(folder / "output.json", selection)
        print(f"[Tool 05 fast_select] Bypassed Stage 1 LLM ({target['operation']} -> {track})", flush=True)
        return selection

    # Fast-path A: EditExistingWorker with Tool 04 verified required_track
    if (
        required_operation == "edit_existing"
        and required_track
        and required_track in common
        and ("select_vehicle", required_track) not in rejections
    ):
        try:
            sequence = [next(actor for actor in frame if actor["track"] == required_track) for frame in actors]
            seed = np.array([[actor["x"], actor["y"]] for actor in sequence], dtype=float)
            angles = np.unwrap([actor["yaw"] for actor in sequence])
            raw_index = frames[0]["anns"]["track_tokens"].index(required_track)
            size = frames[0]["anns"]["gt_boxes"][raw_index][3:6]
            target = dict(operation="edit_existing", track_id=required_track, size_m=size, asset_path=None)
            sel = _validate_and_commit(
                target, seed, angles, size, required_track,
                f"Fast deterministic select_vehicle for Tool 04 verified 3DGS track {required_track}",
            )
            if sel is not None:
                return sel
        except Exception:
            pass

    # Fast-path B: AddVehicleWorker with Tool 04 v2 verified smart anchor(s)
    spatial_hint = constraints.get("spatial_hint")
    if (
        required_operation == "add_vehicle"
        and assets
        and isinstance(spatial_hint, dict)
        and isinstance(spatial_hint.get("attack_plans_local"), list)
        and spatial_hint.get("anchor_ids")
    ):
        scene_seed_prefix = f"{Path(scene).resolve().name}|{str(instruction or '')[:120]}"
        asset = pick_fast_add_asset(
            assets,
            constraints,
            seed_key=f"{scene_seed_prefix}|{spatial_hint.get('anchor_ids')}",
        )
        if asset is None:
            return None
        origin_m = np.asarray(frames[0]["ego2global"], float)
        yaw0_m = float(np.arctan2(origin_m[1, 0], origin_m[0, 0]))
        surface_ctx = None
        if constraints.get("vehicle_motion_model") == "bicycle.v1":
            try:
                surface_ctx = dict(
                    surface=RoadHeightMap.load(scene),
                    recon=read_recon_translation(scene),
                    origin=origin_m,
                    yaw0=yaw0_m,
                    rotation=np.array([[np.cos(yaw0_m), -np.sin(yaw0_m)], [np.sin(yaw0_m), np.cos(yaw0_m)]]),
                )
            except Exception:
                surface_ctx = None
        track_ids = {actor["track"] for frame in actors for actor in frame}
        track_index = 1
        while f"synthetic_vehicle_{track_index:03d}" in track_ids:
            track_index += 1
        track = f"synthetic_vehicle_{track_index:03d}"
        goal_xy = [float(ego[len(ego) // 2, 0]), float(ego[len(ego) // 2, 1])] if len(ego) else None
        for plan_item in spatial_hint["attack_plans_local"]:
            if not isinstance(plan_item, dict):
                continue
            st = plan_item.get("start_xy_m")
            if not (isinstance(st, list) and len(st) == 2):
                continue
            sx, sy = float(st[0]), float(st[1])
            if isinstance(plan_item.get("local_yaw_rad"), (int, float)):
                lyaw = float(plan_item["local_yaw_rad"])
            elif isinstance(plan_item.get("lane_yaw_rad"), (int, float)):
                diff_y = float(plan_item["lane_yaw_rad"]) - yaw0_m
                lyaw = float(np.arctan2(np.sin(diff_y), np.cos(diff_y)))
            else:
                continue
            if constraints.get("stationary_target"):
                spd = 0.0
            else:
                est_v = plan_item.get("est_speed_mps")
                spd = float(np.clip(float(est_v), 3.5, 8.0)) if isinstance(est_v, (int, float)) and est_v > 0.5 else 5.5
            try:
                # Use an exact zero-lateral-slip straight tangent seed aligned with the verified lane heading.
                # Curved connector polylines can exceed bicycle rear-axle lateral slip limits on tight turns,
                # whereas Stage 2's bicycle control optimizer generates the full smooth curved trajectory from t=0.
                direction = np.array([np.cos(lyaw), np.sin(lyaw)])
                seed = np.array([sx, sy]) + (times - times[0])[:, None] * spd * direction
                angles = np.full(len(times), lyaw)
                init_state = dict(x_m=sx, y_m=sy, yaw_rad=lyaw)
                size = list(asset["size_m"])
                target = dict(
                    operation="add_vehicle",
                    track_id=track,
                    size_m=size,
                    asset_id=asset["asset_id"],
                    asset_path=asset["path"],
                    initial_speed_mps=spd,
                    initial_state=init_state,
                    anchor_id=plan_item.get("anchor_id"),
                )
                sel = _validate_and_commit(
                    target, seed, angles, size, track,
                    f"Fast deterministic add_vehicle on Tool 04 v2 verified anchor {plan_item.get('anchor_id')}",
                    surface_ctx=surface_ctx,
                )
                if sel is not None:
                    return sel
            except Exception:
                continue
    return None
