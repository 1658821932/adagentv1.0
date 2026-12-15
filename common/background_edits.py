"""Deterministic, 3DGS-safe background vehicle edits (delay/slow & remove).

Pure-Python stdlib implementation (zero numpy/shapely dependency) so it can be
imported directly by Tool 04 (`agent` venv), Tool 05 (`scene_editing` venv),
`native_scene_export`, and WorldEngine adapters alike.

Only background vehicles that have an independent ``rigid_object_<track>`` 3DGS
submodel in ``source_asset/background/*.ckpt`` AND are genuinely moving in the
recording may be delayed or removed. Background-baked static vehicles are NEVER
touched, and removed tracks are propagated to both ``metadata/frames.json`` and
WorldEngine's ``MTGSRenderEngine`` (``removed_tracks``) so physics, annotations,
and camera rendering stay 100% consistent.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import shutil
from typing import Any

from common.editable_tracks import ckpt_rigid_vehicle_tokens

BACKGROUND_EDITS_FILENAME = "background-edits.json"
MAX_BACKGROUND_EDITS = 2
MIN_MOVING_DISPLACEMENT_M = 1.5
MIN_MOVING_PEAK_SPEED_MPS = 0.8

_EGO_FRONT = 4.049
_EGO_REAR = 1.127
_EGO_WIDTH = 2.297


def _unwrap_angles(angles: list[float]) -> list[float]:
    if not angles:
        return []
    out = [float(angles[0])]
    for ang in angles[1:]:
        diff = math.atan2(math.sin(float(ang) - out[-1]), math.cos(float(ang) - out[-1]))
        out.append(out[-1] + diff)
    return out


def _interp1d(x: float, xs: list[float], ys: list[float]) -> float:
    if not xs:
        return 0.0
    if x <= xs[0]:
        return float(ys[0])
    if x >= xs[-1]:
        return float(ys[-1])
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    denom = xs[hi] - xs[lo]
    frac = 0.0 if abs(denom) < 1e-12 else (x - xs[lo]) / denom
    return float(ys[lo] + frac * (ys[hi] - ys[lo]))


def _solve_2x2(m00: float, m01: float, m10: float, m11: float, b0: float, b1: float) -> tuple[float, float]:
    det = m00 * m11 - m01 * m10
    if abs(det) < 1e-12:
        raise ValueError("Singular 2x2 lidar2ego planar rotation matrix")
    return (m11 * b0 - m01 * b1) / det, (-m10 * b0 + m00 * b1) / det


def _ego_plan_frames(
    frames: list[dict[str, Any]],
) -> tuple[list[float], list[tuple[float, float]], list[float], list[float], float, tuple[float, float]]:
    """Return `(times, ego_xy_plan, ego_yaw_plan, global_yaw, yaw0, rear0)`."""
    t0 = float(frames[0]["timestamp"])
    times = [(float(f["timestamp"]) - t0) / 1e6 for f in frames]
    raw_yaws = [math.atan2(float(f["ego2global"][1][0]), float(f["ego2global"][0][0])) for f in frames]
    global_yaw = _unwrap_angles(raw_yaws)
    yaw0 = float(global_yaw[0])
    rear0 = (float(frames[0]["ego2global"][0][3]), float(frames[0]["ego2global"][1][3]))
    c0, s0 = math.cos(yaw0), math.sin(yaw0)
    ego_xy_plan: list[tuple[float, float]] = []
    for f in frames:
        dx = float(f["ego2global"][0][3]) - rear0[0]
        dy = float(f["ego2global"][1][3]) - rear0[1]
        # row-vector (dx, dy) @ [[c0, -s0], [s0, c0]] = (dx*c0 + dy*s0, -dx*s0 + dy*c0)
        ego_xy_plan.append((dx * c0 + dy * s0, -dx * s0 + dy * c0))
    ego_yaw_plan = [gy - yaw0 for gy in global_yaw]
    return times, ego_xy_plan, ego_yaw_plan, global_yaw, yaw0, rear0


def _actor_plan_pose(
    frame: dict[str, Any],
    box: list[float],
    ego_xy_i: tuple[float, float],
    ego_yaw_i: float,
) -> tuple[float, float, float, float, float]:
    """Read `(plan_x, plan_y, plan_yaw, length, width)` matching `scene_from_frames`."""
    l2e = frame["lidar2ego"]
    lidar_yaw = math.atan2(float(l2e[1][0]), float(l2e[0][0]))
    bx, by, bz = float(box[0]), float(box[1]), float(box[2])
    pt_ego_x = float(l2e[0][0]) * bx + float(l2e[0][1]) * by + float(l2e[0][2]) * bz + float(l2e[0][3])
    pt_ego_y = float(l2e[1][0]) * bx + float(l2e[1][1]) * by + float(l2e[1][2]) * bz + float(l2e[1][3])
    c, s = math.cos(ego_yaw_i), math.sin(ego_yaw_i)
    plan_x = ego_xy_i[0] + c * pt_ego_x - s * pt_ego_y
    plan_y = ego_xy_i[1] + s * pt_ego_x + c * pt_ego_y
    plan_yaw = float(ego_yaw_i + lidar_yaw + float(box[6]))
    return plan_x, plan_y, plan_yaw, float(box[3]), float(box[4])


def _boxes_overlap_2d(
    cx1: float, cy1: float, yaw1: float, l1: float, w1: float,
    cx2: float, cy2: float, yaw2: float, l2: float, w2: float,
    margin_m: float = 0.05,
) -> bool:
    """Exact 2D Separating Axis Theorem check for two oriented rectangles."""
    r1 = 0.5 * math.hypot(l1, w1)
    r2 = 0.5 * math.hypot(l2, w2)
    dx, dy = cx2 - cx1, cy2 - cy1
    if dx * dx + dy * dy > (r1 + r2 + margin_m) ** 2:
        return False

    def _corners(cx: float, cy: float, yaw: float, length: float, width: float) -> list[tuple[float, float]]:
        c, s = math.cos(yaw), math.sin(yaw)
        hl, hw = 0.5 * length + 0.5 * margin_m, 0.5 * width + 0.5 * margin_m
        ux, uy = c * hl, s * hl
        vx, vy = -s * hw, c * hw
        return [
            (cx + ux + vx, cy + uy + vy),
            (cx + ux - vx, cy + uy - vy),
            (cx - ux - vx, cy - uy - vy),
            (cx - ux + vx, cy - uy + vy),
        ]

    p1 = _corners(cx1, cy1, yaw1, l1, w1)
    p2 = _corners(cx2, cy2, yaw2, l2, w2)
    axes = (
        (math.cos(yaw1), math.sin(yaw1)),
        (-math.sin(yaw1), math.cos(yaw1)),
        (math.cos(yaw2), math.sin(yaw2)),
        (-math.sin(yaw2), math.cos(yaw2)),
    )
    for ax, ay in axes:
        proj1 = [px * ax + py * ay for px, py in p1]
        proj2 = [px * ax + py * ay for px, py in p2]
        if max(proj1) < min(proj2) or max(proj2) < min(proj1):
            return False
    return True


def track_motion_stats(frames: list[dict[str, Any]], track_id: str) -> dict[str, Any] | None:
    """Measure observed frames, displacement, peak speed, and dimensions of one track."""
    if not frames:
        return None
    if not all(isinstance(f, dict) and "ego2global" in f and "timestamp" in f for f in frames):
        return None
    times, ego_xy_plan, ego_yaw_plan, _, _, _ = _ego_plan_frames(frames)
    obs_indices: list[int] = []
    obs_xy: list[tuple[float, float]] = []
    label: str | None = None
    size_m: list[float] | None = None

    for i, frame in enumerate(frames):
        anns = frame.get("anns") or {}
        tokens = anns.get("track_tokens") or []
        boxes = anns.get("gt_boxes") or []
        if "lidar2ego" not in frame or len(boxes) < len(tokens):
            continue
        for j, tok in enumerate(tokens):
            if str(tok) == str(track_id):
                box = boxes[j]
                px, py, _, _, _ = _actor_plan_pose(frame, box, ego_xy_plan[i], float(ego_yaw_plan[i]))
                obs_indices.append(i)
                obs_xy.append((px, py))
                if label is None:
                    names = anns.get("gt_names") or []
                    label = str(names[j]) if j < len(names) else "vehicle"
                    size_m = [round(float(box[3]), 2), round(float(box[4]), 2), round(float(box[5]), 2)]
                break

    if not obs_indices:
        return None

    path_length_m = 0.0
    peak_speed_mps = 0.0
    if len(obs_indices) >= 2:
        for k in range(len(obs_indices) - 1):
            d = math.hypot(obs_xy[k + 1][0] - obs_xy[k][0], obs_xy[k + 1][1] - obs_xy[k][1])
            dt = max(times[obs_indices[k + 1]] - times[obs_indices[k]], 1e-3)
            path_length_m += d
            peak_speed_mps = max(peak_speed_mps, d / dt)
        net_disp_m = math.hypot(obs_xy[-1][0] - obs_xy[0][0], obs_xy[-1][1] - obs_xy[0][1])
    else:
        net_disp_m = 0.0

    is_moving = (
        max(path_length_m, net_disp_m) >= MIN_MOVING_DISPLACEMENT_M
        or peak_speed_mps >= MIN_MOVING_PEAK_SPEED_MPS
    )
    return {
        "track_id": str(track_id),
        "label": label or "vehicle",
        "size_m": size_m or [4.5, 2.0, 1.6],
        "obs_indices": obs_indices,
        "first_frame": obs_indices[0],
        "last_frame": obs_indices[-1],
        "first_t_s": round(float(times[obs_indices[0]]), 2),
        "last_t_s": round(float(times[obs_indices[-1]]), 2),
        "path_length_m": round(path_length_m, 2),
        "net_displacement_m": round(net_disp_m, 2),
        "peak_speed_mps": round(peak_speed_mps, 2),
        "is_moving": bool(is_moving),
    }


def _box_ego_xy(frame: dict[str, Any], box: list[float]) -> tuple[float, float]:
    l2e = frame.get("lidar2ego")
    bx, by, bz = float(box[0]), float(box[1]), float(box[2])
    if isinstance(l2e, list) and len(l2e) >= 3:
        ex = float(l2e[0][0]) * bx + float(l2e[0][1]) * by + float(l2e[0][2]) * bz + float(l2e[0][3])
        ey = float(l2e[1][0]) * bx + float(l2e[1][1]) * by + float(l2e[1][2]) * bz + float(l2e[1][3])
        return ex, ey
    return bx, by


def is_front_center_occluder(frames: list[dict[str, Any]], track_id: str) -> bool:
    """Detect close lead vehicles sitting directly in front of CAM_F0 whose removal exposes poorly reconstructed 3DGS behind them."""
    if not frames:
        return False
    check_frames = frames[:min(12, len(frames))]
    close_front_hits = 0
    occluding_behind_hits = 0
    for fr in check_frames:
        anns = fr.get("anns") or {}
        toks = [str(t) for t in (anns.get("track_tokens") or ())]
        names = anns.get("gt_names") or ()
        boxes = anns.get("gt_boxes") or ()
        if track_id not in toks:
            continue
        i = toks.index(track_id)
        if i >= len(boxes):
            continue
        ex, ey = _box_ego_xy(fr, boxes[i])
        if 3.0 <= ex <= 26.0 and abs(ey) <= 2.2:
            close_front_hits += 1
            for j, (otok, oname) in enumerate(zip(toks, names)):
                if j == i or oname != "vehicle" or j >= len(boxes):
                    continue
                ox, oy = _box_ego_xy(fr, boxes[j])
                if ex + 2.0 <= ox <= 70.0 and abs(oy - ey) <= 2.5:
                    occluding_behind_hits += 1
                    break
    if occluding_behind_hits >= 3:
        return True
    if close_front_hits >= 6:
        return True
    return False


def eligible_background_tracks(
    sample_root: str | Path | None,
    frames: list[dict[str, Any]],
    *,
    exclude_tracks: set[str] | list[str] | tuple[str, ...] | None = None,
    require_ckpt: bool = True,
) -> dict[str, dict[str, Any]]:
    """Return `{track_id: stats}` for background vehicles eligible for 3DGS-safe remove/delay."""
    excluded = {str(t) for t in (exclude_tracks or ()) if t}
    ckpt_tokens = ckpt_rigid_vehicle_tokens(sample_root)
    if require_ckpt and ckpt_tokens is None:
        return {}

    seen_vehicles: set[str] = set()
    for frame in frames:
        anns = frame.get("anns") or {}
        for tok, name in zip(anns.get("track_tokens") or (), anns.get("gt_names") or ()):
            if name == "vehicle":
                seen_vehicles.add(str(tok))

    out: dict[str, dict[str, Any]] = {}
    for tid in sorted(seen_vehicles):
        if tid in excluded or tid == "ego":
            continue
        if ckpt_tokens is not None and tid not in ckpt_tokens:
            continue
        stats = track_motion_stats(frames, tid)
        if stats is None or stats["label"] != "vehicle":
            continue
        stats["has_ckpt_rigid_model"] = bool(ckpt_tokens is not None and tid in ckpt_tokens)
        front_occ = is_front_center_occluder(frames, tid)
        stats["is_front_occluder"] = bool(front_occ)
        stats["can_remove"] = bool(stats["is_moving"] and not front_occ)
        stats["can_delay"] = bool(stats["is_moving"] and len(stats["obs_indices"]) >= 2)
        if stats["can_remove"] or stats["can_delay"]:
            out[tid] = stats
    return out


def normalize_background_edits(raw_edits: Any) -> list[dict[str, Any]]:
    """Validate and normalize a list of background-vehicle edit requests."""
    if not raw_edits:
        return []
    if not isinstance(raw_edits, list):
        raise ValueError("background_edits must be a list of edit objects")
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw_edits:
        if not isinstance(item, dict):
            raise ValueError("Each background_edit entry must be a dict")
        tid = str(item.get("track_id") or item.get("track") or "").strip()
        action = str(item.get("action") or "").strip().lower()
        if not tid:
            raise ValueError("background_edit missing track_id")
        if action not in ("remove", "delay"):
            raise ValueError(f"Unsupported background_edit action: {action!r}")
        if tid in seen:
            continue
        seen.add(tid)
        entry: dict[str, Any] = {"track_id": tid, "action": action}
        if action == "delay":
            spd = item.get("speed_scale")
            dly = item.get("delay_s")
            if spd is not None:
                spd_f = float(spd)
                if not math.isfinite(spd_f) or not (0.0 <= spd_f <= 0.95):
                    raise ValueError(f"background_edit speed_scale must be in [0.0, 0.95], got {spd!r}")
                entry["speed_scale"] = round(spd_f, 4)
            if dly is not None:
                dly_f = float(dly)
                if not math.isfinite(dly_f) or not (0.0 <= dly_f <= 8.0):
                    raise ValueError(f"background_edit delay_s must be in [0.0, 8.0], got {dly!r}")
                entry["delay_s"] = round(dly_f, 3)
            if "speed_scale" not in entry and "delay_s" not in entry:
                entry["speed_scale"] = 0.25
        if item.get("reason"):
            entry["reason"] = str(item["reason"])[:240]
        if item.get("source"):
            entry["source"] = str(item["source"])[:60]
        out.append(entry)
    if len(out) > MAX_BACKGROUND_EDITS:
        raise ValueError(f"At most {MAX_BACKGROUND_EDITS} background edits are allowed per scene, got {len(out)}")
    return out


def _write_actor_plan_pose(
    frame: dict[str, Any],
    idx: int,
    plan_x: float,
    plan_y: float,
    plan_yaw: float,
    ego_xy_i: tuple[float, float],
    ego_yaw_i: float,
) -> None:
    """Inverse of `_actor_plan_pose`: write `(plan_x, plan_y, plan_yaw)` into `gt_boxes[idx]`."""
    l2e = frame["lidar2ego"]
    lidar_yaw = math.atan2(float(l2e[1][0]), float(l2e[0][0]))
    box = [float(v) for v in frame["anns"]["gt_boxes"][idx]]
    dx = plan_x - ego_xy_i[0]
    dy = plan_y - ego_xy_i[1]
    c, s = math.cos(ego_yaw_i), math.sin(ego_yaw_i)
    obj_ego_x = c * dx + s * dy
    obj_ego_y = -s * dx + c * dy
    rhs0 = obj_ego_x - float(l2e[0][3]) - float(l2e[0][2]) * box[2]
    rhs1 = obj_ego_y - float(l2e[1][3]) - float(l2e[1][2]) * box[2]
    bx, by = _solve_2x2(float(l2e[0][0]), float(l2e[0][1]), float(l2e[1][0]), float(l2e[1][1]), rhs0, rhs1)
    box[0] = float(bx)
    box[1] = float(by)
    box[6] = float(plan_yaw - ego_yaw_i - lidar_yaw)
    frame["anns"]["gt_boxes"][idx] = box


def apply_background_edits_to_frames(
    frames: list[dict[str, Any]],
    edits: list[dict[str, Any]],
    *,
    sample_root: str | Path | None = None,
    exclude_tracks: set[str] | list[str] | tuple[str, ...] | None = None,
    require_ckpt: bool = True,
    check_collisions: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply validated `remove` and `delay` edits to a copy of `frames` and return `(frames, report)`."""
    norm_edits = normalize_background_edits(edits)
    if not norm_edits:
        return deepcopy(frames), {
            "version": "background_edits.v1",
            "edits": [],
            "removed_tracks": [],
            "delayed_tracks": [],
        }

    excluded = {str(t) for t in (exclude_tracks or ()) if t}
    ckpt_tokens = ckpt_rigid_vehicle_tokens(sample_root)
    if require_ckpt and sample_root is not None and ckpt_tokens is None:
        raise ValueError(f"Cannot verify ckpt rigid_object submodels under {sample_root}")

    for ed in norm_edits:
        tid = ed["track_id"]
        if tid in excluded or tid == "ego":
            raise ValueError(f"Background edit refused for protected/target track {tid}")
        if ckpt_tokens is not None and tid not in ckpt_tokens:
            raise ValueError(
                f"Track {tid} has no independent rigid_object submodel in scene.ckpt (baked into background)"
            )
        stats = track_motion_stats(frames, tid)
        if stats is None:
            raise ValueError(f"Track {tid} not found in metadata/frames.json")
        if stats["label"] != "vehicle":
            raise ValueError(f"Track {tid} is not a vehicle (label={stats['label']})")
        if not stats["is_moving"]:
            raise ValueError(
                f"Track {tid} is stationary (disp={stats['net_displacement_m']}m, "
                f"peak_v={stats['peak_speed_mps']}m/s); refusing background edit to avoid 3DGS shadows"
            )
        if ed["action"] == "remove" and is_front_center_occluder(frames, tid):
            raise ValueError(
                f"Track {tid} is a close front-center CAM_F0 occluder; refusing remove to avoid exposing "
                "under-reconstructed 3DGS background vehicles behind it (use action='delay' instead)"
            )
        if ed["action"] == "delay" and len(stats["obs_indices"]) < 2:
            raise ValueError(f"Track {tid} has fewer than 2 observed frames; cannot delay")

    edited = deepcopy(frames)
    times, ego_xy_plan, ego_yaw_plan, global_yaw, yaw0, rear0 = _ego_plan_frames(edited)
    c0, s0 = math.cos(yaw0), math.sin(yaw0)

    removed_tracks: list[str] = []
    delayed_tracks: list[str] = []
    applied_records: list[dict[str, Any]] = []

    # 1. Apply removals first so delayed tracks are checked against remaining traffic.
    for ed in norm_edits:
        if ed["action"] != "remove":
            continue
        tid = ed["track_id"]
        removed_count = 0
        for frame in edited:
            anns = frame["anns"]
            orig_len = len(anns["track_tokens"])
            keep_idxs = [j for j, tok in enumerate(anns["track_tokens"]) if str(tok) != tid]
            removed_count += orig_len - len(keep_idxs)
            if len(keep_idxs) != orig_len:
                for key in list(anns.keys()):
                    val = anns[key]
                    if isinstance(val, list) and len(val) == orig_len:
                        anns[key] = [val[j] for j in keep_idxs]
        removed_tracks.append(tid)
        applied_records.append({
            **ed,
            "frames_removed": removed_count,
            "verified_ckpt_rigid": bool(ckpt_tokens is not None and tid in ckpt_tokens),
        })

    # 2. Apply deterministic slow/delay edits along each track's own recorded centerline.
    for ed in norm_edits:
        if ed["action"] != "delay":
            continue
        tid = ed["track_id"]
        obs_indices: list[int] = []
        obs_box_idx: list[int] = []
        orig_x: list[float] = []
        orig_y: list[float] = []
        orig_yaw: list[float] = []
        orig_lw: tuple[float, float] = (4.5, 2.0)

        for i, frame in enumerate(edited):
            anns = frame["anns"]
            for j, tok in enumerate(anns["track_tokens"]):
                if str(tok) == tid:
                    px, py, pyaw, l, w = _actor_plan_pose(
                        frame, anns["gt_boxes"][j], ego_xy_plan[i], float(ego_yaw_plan[i])
                    )
                    obs_indices.append(i)
                    obs_box_idx.append(j)
                    orig_x.append(px)
                    orig_y.append(py)
                    orig_yaw.append(pyaw)
                    orig_lw = (l, w)
                    break

        obs_t = [times[i] for i in obs_indices]
        t_first = obs_t[0]
        yaw_unwrapped = _unwrap_angles(orig_yaw)
        delay_s = float(ed.get("delay_s", 0.0))
        speed_scale = float(ed.get("speed_scale", 1.0 if "delay_s" in ed else 0.25))

        new_xy: list[tuple[float, float]] = []
        new_yaw: list[float] = []
        for t_cur in obs_t:
            dt_from_first = max(0.0, t_cur - t_first - delay_s)
            t_src = min(obs_t[-1], t_first + dt_from_first * speed_scale)
            nx = _interp1d(t_src, obs_t, orig_x)
            ny = _interp1d(t_src, obs_t, orig_y)
            nyaw = _interp1d(t_src, obs_t, yaw_unwrapped)
            new_xy.append((nx, ny))
            new_yaw.append(nyaw)

        if check_collisions:
            ego_shift = (_EGO_FRONT - _EGO_REAR) / 2.0
            for k, fi in enumerate(obs_indices):
                ex = ego_xy_plan[fi][0] + ego_shift * math.cos(ego_yaw_plan[fi])
                ey = ego_xy_plan[fi][1] + ego_shift * math.sin(ego_yaw_plan[fi])
                if _boxes_overlap_2d(
                    new_xy[k][0], new_xy[k][1], new_yaw[k], orig_lw[0], orig_lw[1],
                    ex, ey, ego_yaw_plan[fi], _EGO_FRONT + _EGO_REAR, _EGO_WIDTH,
                    margin_m=0.10,
                ):
                    raise ValueError(
                        f"background_delay_causes_collision: delaying {tid} collides with ego at t={times[fi]:.2f}s"
                    )
                anns = edited[fi]["anns"]
                for j, other_tok in enumerate(anns["track_tokens"]):
                    if str(other_tok) == tid:
                        continue
                    ox, oy, oyaw, ol, ow = _actor_plan_pose(
                        edited[fi], anns["gt_boxes"][j], ego_xy_plan[fi], ego_yaw_plan[fi]
                    )
                    if _boxes_overlap_2d(
                        new_xy[k][0], new_xy[k][1], new_yaw[k], orig_lw[0], orig_lw[1],
                        ox, oy, oyaw, ol, ow,
                        margin_m=0.05,
                    ):
                        raise ValueError(
                            f"background_delay_causes_collision: delaying {tid} collides with {other_tok} at t={times[fi]:.2f}s"
                        )

        # Recompute global velocity rotated into each frame's ego frame (matching freeze_attack_scene).
        global_xy = [(rear0[0] + c0 * px - s0 * py, rear0[1] + s0 * px + c0 * py) for px, py in new_xy]
        n_obs = len(obs_indices)
        vel_global: list[tuple[float, float]] = [(0.0, 0.0)] * n_obs
        if n_obs >= 2:
            dt0 = max(obs_t[1] - obs_t[0], 1e-3)
            vel_global[0] = ((global_xy[1][0] - global_xy[0][0]) / dt0, (global_xy[1][1] - global_xy[0][1]) / dt0)
            dt_end = max(obs_t[-1] - obs_t[-2], 1e-3)
            vel_global[-1] = ((global_xy[-1][0] - global_xy[-2][0]) / dt_end, (global_xy[-1][1] - global_xy[-2][1]) / dt_end)
            for k in range(1, n_obs - 1):
                dtk = max(obs_t[k + 1] - obs_t[k - 1], 1e-3)
                vel_global[k] = (
                    (global_xy[k + 1][0] - global_xy[k - 1][0]) / dtk,
                    (global_xy[k + 1][1] - global_xy[k - 1][1]) / dtk,
                )

        for k, (fi, bj) in enumerate(zip(obs_indices, obs_box_idx)):
            _write_actor_plan_pose(
                edited[fi], bj, new_xy[k][0], new_xy[k][1], new_yaw[k],
                ego_xy_plan[fi], ego_yaw_plan[fi],
            )
            if "gt_velocity_3d" in edited[fi]["anns"]:
                c, s = math.cos(global_yaw[fi]), math.sin(global_yaw[fi])
                vx_g, vy_g = vel_global[k]
                edited[fi]["anns"]["gt_velocity_3d"][bj] = [
                    float(c * vx_g + s * vy_g),
                    float(-s * vx_g + c * vy_g),
                    0.0,
                ]

        delayed_tracks.append(tid)
        applied_records.append({
            **ed,
            "frames_updated": n_obs,
            "first_t_s": round(t_first, 2),
            "last_t_s": round(obs_t[-1], 2),
            "verified_ckpt_rigid": bool(ckpt_tokens is not None and tid in ckpt_tokens),
        })

    return edited, {
        "version": "background_edits.v1",
        "edits": applied_records,
        "removed_tracks": sorted(set(removed_tracks)),
        "delayed_tracks": sorted(set(delayed_tracks)),
    }


def read_background_edits_manifest(scene_dir: str | Path | None) -> dict[str, Any] | None:
    """Read `background-edits.json` (or `background_edits` embedded in `freeze-info.json`)."""
    if not scene_dir:
        return None
    root = Path(scene_dir)
    manifest = root / BACKGROUND_EDITS_FILENAME
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
    freeze_info = root / "freeze-info.json"
    if freeze_info.is_file():
        try:
            info = json.loads(freeze_info.read_text(encoding="utf-8"))
            if isinstance(info, dict) and isinstance(info.get("background_edits"), dict):
                return info["background_edits"]
        except (OSError, json.JSONDecodeError):
            pass
    return None


def materialize_background_edited_scene(
    scene_dir: str | Path,
    output_dir: str | Path,
    edits: list[dict[str, Any]],
    *,
    orig_source_scene: str | Path | None = None,
    exclude_tracks: set[str] | list[str] | tuple[str, ...] | None = None,
    require_ckpt: bool = True,
    check_collisions: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Create a lightweight scene directory with validated background edits applied."""
    src = Path(scene_dir).resolve()
    out = Path(output_dir).resolve()
    orig = Path(orig_source_scene).resolve() if orig_source_scene else src
    frames_path = src / "metadata" / "frames.json"
    raw_bytes = frames_path.read_bytes()
    frames = json.loads(raw_bytes.decode("utf-8"))

    edited_frames, report = apply_background_edits_to_frames(
        frames,
        edits,
        sample_root=orig,
        exclude_tracks=exclude_tracks,
        require_ckpt=require_ckpt,
        check_collisions=check_collisions,
    )

    prior = read_background_edits_manifest(src)
    if prior:
        merged_removed = sorted(set(prior.get("removed_tracks") or []) | set(report.get("removed_tracks") or []))
        merged_delayed = sorted(
            (set(prior.get("delayed_tracks") or []) | set(report.get("delayed_tracks") or [])) - set(merged_removed)
        )
        merged_edits = list(prior.get("edits") or []) + list(report.get("edits") or [])
        report["removed_tracks"] = merged_removed
        report["delayed_tracks"] = merged_delayed
        report["edits"] = merged_edits

    out.mkdir(parents=True, exist_ok=True)
    meta_out = out / "metadata"
    meta_out.mkdir(parents=True, exist_ok=True)
    edited_text = json.dumps(edited_frames)
    (meta_out / "frames.json").write_text(edited_text, encoding="utf-8")

    for name in (
        "cameras.json",
        "map_features.json",
        "map_reference.json",
        "map_drivable_official.json",
        "no_cross_lines.json",
        "image_manifest.csv",
    ):
        cand = src / "metadata" / name
        if cand.is_file():
            shutil.copyfile(cand, meta_out / name)

    for link_name in ("source_asset", "original_images"):
        cand = src / link_name
        dst = out / link_name
        if cand.exists() and not dst.exists():
            dst.symlink_to(cand.resolve(), target_is_directory=True)

    ego_hist = src / "ego-history.json"
    if ego_hist.is_file():
        shutil.copyfile(ego_hist, out / "ego-history.json")

    report.update(
        parent_scene=str(src),
        orig_source_scene=str(orig),
        source_frames_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        edited_frames_sha256=hashlib.sha256(edited_text.encode("utf-8")).hexdigest(),
    )
    (out / BACKGROUND_EDITS_FILENAME).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return out, report
