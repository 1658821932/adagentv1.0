#!/usr/bin/env python3
"""Build static structural catalog for data/navtrain_ep_per1 scenes.

Run with the GIS/simulator interpreter:
    environments/simengine/bin/python scripts/build_scene_catalog.py
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.scene_catalog import DEFAULT_CATALOG_PATH, classify_ego_maneuver
from tools.tool01_failure_analyzer.structure_facts import (
    _kinematics,
    _load_3dgs_coverage_grid,
    actor_body,
    actor_sequences,
    detect_utm_crs,
    ego_body,
    ego_heading,
    map_file,
    map_layer,
    metric_crs,
)

DEFAULT_DATASET = PROJECT_ROOT / "data" / "navtrain_ep_per1"
DEFAULT_CACHE_DIR = DEFAULT_DATASET / "vad_baseline_cache" / "e2e_vadv2_50pct_ep8"
DEFAULT_RECON_MAX_DIST_M = 5.0

_MAP_CACHE: dict[str, dict[str, Any]] = {}


def _get_city_map(map_loc: str) -> dict[str, Any]:
    cached = _MAP_CACHE.get(map_loc)
    if cached is not None:
        return cached
    import geopandas as gpd

    path = map_file(map_loc)
    layers = {
        name: map_layer(gpd, path, name)
        for name in ("baseline_paths", "intersections", "lanes_polygons")
    }
    extent = layers["lanes_polygons"].to_crs("EPSG:4326").total_bounds
    entry = {"layers": layers, "extent": extent}
    _MAP_CACHE[map_loc] = entry
    return entry


def _nearest_segment(point: tuple[float, float], segments: list[tuple[tuple[float, float], tuple[float, float]]]):
    best = (math.inf, None, None)
    x, y = point
    for (ax, ay), (bx, by) in segments:
        dx, dy = bx - ax, by - ay
        length = math.hypot(dx, dy)
        if length < 1e-6:
            continue
        ux, uy = dx / length, dy / length
        s = min(length, max(0.0, (x - ax) * ux + (y - ay) * uy))
        px, py = ax + s * ux, ay + s * uy
        dist = math.hypot(x - px, y - py)
        if dist < best[0]:
            best = (dist, (px, py), (ux, uy))
    return best


def _extract_placeable_lanes(
    baseline_gdf,
    cov_affine: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    low: np.ndarray,
    high: np.ndarray,
) -> list[list[tuple[float, float]]]:
    lanes: list[list[tuple[float, float]]] = []
    if baseline_gdf is None or baseline_gdf.empty:
        return lanes
    if cov_affine is not None:
        origin_c00, mat_inv, valid_grid = cov_affine
        g_rows, g_cols = valid_grid.shape

    def _iter_lines(geom_obj):
        if geom_obj is None or geom_obj.is_empty:
            return
        if geom_obj.geom_type == "LineString":
            yield geom_obj
        elif geom_obj.geom_type == "MultiLineString":
            for sub in geom_obj.geoms:
                yield sub

    for raw_geom in baseline_gdf.geometry:
        for line in _iter_lines(raw_geom):
            bx0, by0, bx1, by1 = line.bounds
            if bx1 < low[0] or bx0 > high[0] or by1 < low[1] or by0 > high[1]:
                continue
            length = float(line.length)
            if length < 3.0:
                continue
            dists = np.arange(0.0, length, 1.0)
            if dists[-1] < length - 0.1:
                dists = np.append(dists, length)
            pts = np.array([[p.x, p.y] for p in (line.interpolate(float(d)) for d in dists)], dtype=float)
            in_view = (
                (pts[:, 0] >= low[0]) & (pts[:, 0] <= high[0])
                & (pts[:, 1] >= low[1]) & (pts[:, 1] <= high[1])
            )
            if cov_affine is not None:
                uv = (pts - origin_c00[None, :]) @ mat_inv.T
                ix = np.rint(uv[:, 0] * (g_cols - 1)).astype(int)
                iy = np.rint(uv[:, 1] * (g_rows - 1)).astype(int)
                in_grid = (ix >= 0) & (ix < g_cols) & (iy >= 0) & (iy < g_rows)
                has_h = np.zeros(len(pts), dtype=bool)
                has_h[in_grid] = valid_grid[iy[in_grid], ix[in_grid]]
                ok_mask = in_view & has_h
            else:
                ok_mask = in_view
            if not np.any(ok_mask):
                continue
            idx_start = None
            runs: list[tuple[int, int]] = []
            for k, flag in enumerate(ok_mask):
                if flag and idx_start is None:
                    idx_start = k
                elif not flag and idx_start is not None:
                    runs.append((idx_start, k))
                    idx_start = None
            if idx_start is not None:
                runs.append((idx_start, len(ok_mask)))
            for r0, r1 in runs:
                if r1 - r0 < 2:
                    continue
                seg = pts[r0:r1]
                seg_steps = np.linalg.norm(np.diff(seg, axis=0), axis=1)
                if float(seg_steps.sum()) < 3.0:
                    continue
                lanes.append([(float(x), float(y)) for x, y in seg])
    return lanes


def _analyze_roles_and_contexts(
    ego_pts: list[tuple[float, float]],
    placeable_lanes: list[list[tuple[float, float]]],
    intersections_gdf,
    ego_maneuver: str,
    lanes_union=None,
) -> tuple[list[str], list[str], bool, list[str], bool]:
    from shapely.geometry import LineString

    ego_all = list(zip(ego_pts, ego_pts[1:]))
    ego_future = list(zip(ego_pts[3:], ego_pts[4:])) or ego_all
    ego_init = ego_pts[:3]

    has_intersection = False
    if intersections_gdf is not None and not intersections_gdf.empty and len(ego_pts) >= 2:
        ego_line = LineString(ego_pts).buffer(12.0)
        has_intersection = bool(intersections_gdf.geometry.intersects(ego_line).any())

    roles_found: set[str] = set()
    adj_sides: set[str] = set()
    crossing_arms = 0
    merge_lanes = 0
    oncoming_unseparated = False

    for lane in placeable_lanes:
        if len(lane) < 2:
            continue
        segs = list(zip(lane, lane[1:]))
        lane_oncoming = False
        lane_crossing = False
        lane_adj = False
        lane_lead = False
        lane_stationary = False

        # Sample points every ~3 steps along the lane polyline
        sample_indices = sorted({0, len(lane) // 2, len(lane) - 1, *range(0, len(lane), 3)})
        for si in sample_indices:
            pt = lane[si]
            if min(math.hypot(pt[0] - ex, pt[1] - ey) for ex, ey in ego_init) < 8.0:
                continue
            seg_idx = min(si, len(segs) - 1)
            ax, ay = segs[seg_idx][0]
            bx, by = segs[seg_idx][1]
            d = math.hypot(bx - ax, by - ay)
            if d < 1e-6:
                continue
            ux, uy = (bx - ax) / d, (by - ay) / d

            _, _, ego_dir = _nearest_segment(pt, ego_all)
            if ego_dir is None:
                continue
            cos_ang = max(-1.0, min(1.0, ux * ego_dir[0] + uy * ego_dir[1]))
            ang_deg = math.degrees(math.acos(cos_ang))

            gap_future, proj_pt, ego_f_dir = _nearest_segment(pt, ego_future)
            if gap_future > 25.0:
                continue

            # Trace forward up to 25m along this directed lane
            fwd_pts = []
            cur = pt
            traveled = 0.0
            for j in range(seg_idx, len(segs)):
                nxt = segs[j][1]
                sd = math.hypot(nxt[0] - cur[0], nxt[1] - cur[1])
                if sd > 1e-6:
                    rem = 25.0 - traveled
                    if sd >= rem:
                        ratio = rem / sd
                        fwd_pts.append((cur[0] + ratio * (nxt[0] - cur[0]), cur[1] + ratio * (nxt[1] - cur[1])))
                        break
                    fwd_pts.append(nxt)
                    traveled += sd
                cur = nxt
            min_ahead_gap = min((_nearest_segment(fp, ego_future)[0] for fp in fwd_pts), default=gap_future)
            behind_pt = (pt[0] - 5.0 * ux, pt[1] - 5.0 * uy)
            behind_gap, _, _ = _nearest_segment(behind_pt, ego_future)
            approaching = not (min_ahead_gap > gap_future + 2.0 and behind_gap < gap_future)

            if gap_future <= 4.5:
                lane_stationary = True
            if ang_deg >= 90.0 and approaching and min_ahead_gap <= 12.0:
                lane_oncoming = True
                if (
                    not oncoming_unseparated
                    and lanes_union is not None
                    and ang_deg >= 120.0
                    and gap_future <= 8.5
                    and proj_pt is not None
                ):
                    if lanes_union.covers(LineString([pt, proj_pt])):
                        oncoming_unseparated = True
            if 45.0 <= ang_deg <= 135.0 and approaching and min_ahead_gap <= 10.0:
                lane_crossing = True
            if ang_deg <= 60.0:
                if 1.6 <= gap_future <= 7.5:
                    lane_adj = True
                    if proj_pt is not None and ego_f_dir is not None:
                        lat_signed = (pt[0] - proj_pt[0]) * (-ego_f_dir[1]) + (pt[1] - proj_pt[1]) * ego_f_dir[0]
                        if lat_signed >= 1.6:
                            adj_sides.add("left")
                        elif lat_signed <= -1.6:
                            adj_sides.add("right")
                    if min_ahead_gap < gap_future - 0.8 and min_ahead_gap <= 3.0:
                        merge_lanes += 1
                if gap_future <= 2.5:
                    # Ahead of E0 along ego_dir
                    if (pt[0] - ego_pts[0][0]) * ego_dir[0] + (pt[1] - ego_pts[0][1]) * ego_dir[1] >= 8.0:
                        lane_lead = True

        if lane_stationary:
            roles_found.add("stationary")
        if lane_oncoming:
            roles_found.add("oncoming")
        if lane_crossing:
            roles_found.add("crossing")
            crossing_arms += 1
        if lane_adj:
            roles_found.add("adjacent_cut_in")
        if lane_lead:
            roles_found.add("lead_vehicle")

    map_contexts: set[str] = set()
    if has_intersection:
        map_contexts.add("t_junction")
        if crossing_arms >= 2 or "crossing" in roles_found:
            map_contexts.add("cross_intersection")
    if ego_maneuver in ("curve_left", "curve_right", "left_turn", "right_turn"):
        map_contexts.add("curve")
    if ego_maneuver == "straight":
        map_contexts.add("straight_road")
    if merge_lanes >= 1:
        map_contexts.add("merge")
    if has_intersection and ego_maneuver in ("left_turn", "right_turn") and len(ego_pts) >= 8:
        map_contexts.add("roundabout")
    if not map_contexts:
        map_contexts.add("straight_road")

    return sorted(roles_found), sorted(map_contexts), has_intersection, sorted(adj_sides), oncoming_unseparated


def _eval_exact_recon_coverage(
    sample_dir: Path,
    orig_frames: list[dict[str, Any]],
    baseline_frames: list[dict[str, Any]] | None,
    cov_grid: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    *,
    max_dist_m: float = DEFAULT_RECON_MAX_DIST_M,
) -> dict[str, Any] | None:
    """Evaluate 3DGS reconstruction trajectory & road-height coverage on actual frames."""
    dict_path = sample_dir / "asset" / "video_scene_dict.pkl"
    if not dict_path.is_file():
        return None
    try:
        with dict_path.open("rb") as fh:
            scene_dict = pickle.load(fh)
    except Exception:
        return None
    if not isinstance(scene_dict, dict):
        return None

    recon_chunks: list[np.ndarray] = []
    for val in scene_dict.values():
        if isinstance(val, dict) and "trajectory" in val:
            traj = np.asarray(val["trajectory"], dtype=float)
            if traj.ndim != 2 or traj.shape[1] < 2 or len(traj) == 0:
                continue
            raw_g2w = val.get("global2world_translation")
            g2w = np.asarray([0.0, 0.0, 0.0] if raw_g2w is None else raw_g2w, dtype=float)[:2]
            recon_chunks.append(traj[:, :2] + g2w)
    if not recon_chunks:
        return None
    rxy = np.vstack(recon_chunks)

    def _max_dist(frame_slice: list[dict[str, Any]]) -> float:
        exy = np.array(
            [[float(f["ego2global"][0][3]), float(f["ego2global"][1][3])] for f in frame_slice],
            dtype=float,
        )
        return float(np.linalg.norm(exy[:, None, :] - rxy[None, :, :], axis=-1).min(axis=1).max())

    if not orig_frames:
        return None
    orig_16_max = round(_max_dist(orig_frames[:16]), 3)
    orig_24_max = round(_max_dist(orig_frames), 3)
    base_16_max = round(_max_dist(baseline_frames[:16]), 3) if baseline_frames else orig_16_max

    rhm_16_covered = False
    if cov_grid is not None:
        ux, uy, valid = cov_grid
        g_rows, g_cols = valid.shape
        c00 = np.array([float(ux[0, 0]), float(uy[0, 0])], dtype=float)
        c01 = np.array([float(ux[0, -1]), float(uy[0, -1])], dtype=float)
        c10 = np.array([float(ux[-1, 0]), float(uy[-1, 0])], dtype=float)
        mat = np.array([[c01[0] - c00[0], c10[0] - c00[0]], [c01[1] - c00[1], c10[1] - c00[1]]], dtype=float)
        if abs(float(np.linalg.det(mat))) > 1e-9:
            inv = np.linalg.inv(mat)
            f16 = np.array(
                [[float(f["ego2global"][0][3]), float(f["ego2global"][1][3])] for f in orig_frames[:16]],
                dtype=float,
            )
            uv = (f16 - c00[None, :]) @ inv.T
            ix = np.rint(uv[:, 0] * (g_cols - 1)).astype(int)
            iy = np.rint(uv[:, 1] * (g_rows - 1)).astype(int)
            in_grid = (ix >= 0) & (ix < g_cols) & (iy >= 0) & (iy < g_rows)
            has_h = np.zeros(len(f16), dtype=bool)
            has_h[in_grid] = valid[iy[in_grid], ix[in_grid]]
            rhm_16_covered = bool(has_h.all())

    covered = bool(orig_16_max < max_dist_m and base_16_max < max_dist_m and rhm_16_covered)
    return {
        "covered": covered,
        "orig_16_max_dist_m": orig_16_max,
        "orig_24_max_dist_m": orig_24_max,
        "baseline_16_max_dist_m": base_16_max,
        "rhm_16_covered": rhm_16_covered,
    }


def _process_scene(args: tuple[str, str, str, float]) -> tuple[str, dict[str, Any]]:
    sample_str, cache_dir_str, multicam_dir_str, recon_max_dist_m = args
    sample_dir = Path(sample_str)
    token = sample_dir.name
    cache_dir = Path(cache_dir_str)
    multicam_dir = Path(multicam_dir_str)

    ver_path = sample_dir / "verification.json"
    ver = json.loads(ver_path.read_text(encoding="utf-8")) if ver_path.is_file() else {}
    recon = (ver.get("checks") or {}).get("recon_coverage") or {}
    ver_recon_covered = bool(recon.get("covered", True))
    max_recon_dist = recon.get("max_dist_to_recon_traj_m")
    img_chk = (ver.get("checks") or {}).get("images") or {}
    images_complete = int(img_chk.get("missing") or 0) == 0 and int(img_chk.get("bad") or 0) == 0

    frames_path = sample_dir / "metadata" / "frames.json"
    baseline_frames_path = cache_dir / token / "baseline_frames.json"
    metrics_path = cache_dir / token / "metrics.json"
    use_baseline = baseline_frames_path.is_file() and baseline_frames_path.stat().st_size > 100
    active_frames_path = baseline_frames_path if use_baseline else frames_path

    frames = json.loads(active_frames_path.read_text(encoding="utf-8"))
    orig_frames = json.loads(frames_path.read_text(encoding="utf-8")) if use_baseline else frames

    cov = _load_3dgs_coverage_grid(sample_dir)
    exact_recon = _eval_exact_recon_coverage(
        sample_dir,
        orig_frames,
        frames if use_baseline else None,
        cov,
        max_dist_m=recon_max_dist_m,
    )
    exact_covered = bool(exact_recon and exact_recon["covered"])
    recon_covered = bool(ver_recon_covered or exact_covered)
    recon_recovered = bool((not ver_recon_covered) and exact_covered)

    baseline_pdm = None
    if metrics_path.is_file():
        try:
            mdata = json.loads(metrics_path.read_text(encoding="utf-8"))
            sc = (mdata.get("pdm_subscores") or {}).get("score")
            if isinstance(sc, (int, float)):
                baseline_pdm = round(float(sc), 4)
        except Exception:
            pass

    end_frame = min(15, len(frames) - 1)
    map_loc = next((str(f.get("map_location")) for f in frames if f.get("map_location")), "")
    if not map_loc:
        map_loc = next((str(f.get("map_location")) for f in orig_frames if f.get("map_location")), "")

    from pyproj import Transformer

    city = _get_city_map(map_loc)
    pose0 = np.asarray(frames[0]["ego2global"], dtype=float)
    utm_epsg, lonlat = detect_utm_crs(float(pose0[0, 3]), float(pose0[1, 3]), city["extent"])
    metric = metric_crs(city["layers"]["lanes_polygons"].crs, *lonlat)
    utm_to_metric = Transformer.from_crs(utm_epsg, metric, always_xy=True)

    def to_metric(x: float, y: float) -> tuple[float, float]:
        mx, my = utm_to_metric.transform(float(x), float(y))
        return float(mx), float(my)

    def to_heading(x: float, y: float, yaw: float) -> tuple[float, float, float]:
        x0, y0 = to_metric(x, y)
        x1, y1 = to_metric(x + math.cos(yaw), y + math.sin(yaw))
        return x0, y0, math.atan2(y1 - y0, x1 - x0)

    t0 = frames[0]["timestamp"]
    frame_times = [(f["timestamp"] - t0) / 1e6 for f in frames]
    indices = list(range(0, end_frame + 1))

    ego_pts: list[tuple[float, float]] = []
    ego_yaws: list[float] = []
    for idx in indices:
        p = frames[idx]["ego2global"]
        x, y, yaw = to_heading(float(p[0][3]), float(p[1][3]), ego_heading(frames[idx], idx))
        ego_pts.append((x, y))
        ego_yaws.append(yaw)

    ego_kin = _kinematics(indices, [frame_times[i] for i in indices], ego_pts, ego_yaws, end_frame)
    if len(frames) >= 4:
        p2, p3 = ego_pts[2], ego_pts[3]
        dt_15 = max(0.1, frame_times[3] - frame_times[2])
        speed_15s = round(math.hypot(p3[0] - p2[0], p3[1] - p2[1]) / dt_15, 2)
    else:
        speed_15s = ego_kin["speed_start_mps"]
    ego_maneuver = classify_ego_maneuver(ego_kin["displacement_m"], ego_kin["yaw_change_deg"])

    # Count ahead vs behind vehicles on frames 0..end_frame
    tracks = actor_sequences(frames[: end_frame + 1])
    ahead_count = 0
    behind_count = 0
    for obs in tracks.values():
        rows = {item["index"]: item for item in obs if 0 <= item["index"] <= end_frame}
        if not rows:
            continue
        min_d = math.inf
        ever_ahead = False
        for idx, item in rows.items():
            d = ego_body(frames[idx], idx).distance(actor_body(item, frames[idx], idx))
            if math.isfinite(d):
                min_d = min(min_d, d)
                if item["x"] > -5.0 and d <= 35.0:
                    ever_ahead = True
        if ever_ahead:
            ahead_count += 1
        elif min_d <= 35.0:
            behind_count += 1

    # Clip cached EPSG:4326 layers locally around lonlat (~160m box) before projecting
    lon, lat = lonlat
    pad_deg = 0.0022
    local_bp = city["layers"]["baseline_paths"].cx[lon - pad_deg : lon + pad_deg, lat - pad_deg : lat + pad_deg].to_crs(metric)
    local_ix = city["layers"]["intersections"].cx[lon - pad_deg : lon + pad_deg, lat - pad_deg : lat + pad_deg].to_crs(metric)
    local_lanes = city["layers"]["lanes_polygons"].cx[lon - pad_deg : lon + pad_deg, lat - pad_deg : lat + pad_deg].to_crs(metric)
    from shapely.ops import unary_union
    lanes_geoms = [g for g in local_lanes.geometry if g is not None and not g.is_empty]
    lanes_union = unary_union(lanes_geoms).buffer(0.30) if lanes_geoms else None

    cov_affine = None
    if cov is not None:
        ux, uy, valid = cov
        c00 = to_metric(float(ux[0, 0]), float(uy[0, 0]))
        c01 = to_metric(float(ux[0, -1]), float(uy[0, -1]))
        c10 = to_metric(float(ux[-1, 0]), float(uy[-1, 0]))
        mat = np.array([[c01[0] - c00[0], c10[0] - c00[0]], [c01[1] - c00[1], c10[1] - c00[1]]], dtype=float)
        if abs(float(np.linalg.det(mat))) > 1e-9:
            cov_affine = (np.array(c00, dtype=float), np.linalg.inv(mat), valid)

    ego_arr = np.asarray(ego_pts, dtype=float)
    low = ego_arr.min(axis=0) - 45.0
    high = ego_arr.max(axis=0) + 45.0
    placeable_lanes = _extract_placeable_lanes(local_bp, cov_affine, low, high)
    available_roles, map_contexts, has_intersection, adjacent_sides, oncoming_unseparated = _analyze_roles_and_contexts(
        ego_pts, placeable_lanes, local_ix, ego_maneuver, lanes_union=lanes_union
    )

    video_indexed = (multicam_dir / token / "CAM_F0.mp4").is_file() and (
        multicam_dir / token / "CAM_F0.scene.json"
    ).is_file()
    eligible = bool(recon_covered and images_complete and len(orig_frames) >= 24 and video_indexed)

    entry = {
        "scene_id": ver.get("scene_id") or token,
        "scene_token": token,
        "map_location": map_loc,
        "frame_count": len(orig_frames),
        "recon_covered": recon_covered,
        "recon_recovered": recon_recovered,
        "max_dist_to_recon_traj_m": max_recon_dist,
        "recon_orig16_max_dist_m": exact_recon["orig_16_max_dist_m"] if exact_recon else None,
        "recon_baseline16_max_dist_m": exact_recon["baseline_16_max_dist_m"] if exact_recon else None,
        "recon_rhm16_covered": exact_recon["rhm_16_covered"] if exact_recon else None,
        "images_complete": images_complete,
        "video_indexed": video_indexed,
        "eligible": eligible,
        "ego_trajectory_source": "policy_simulation" if use_baseline else "recorded_replay",
        "baseline_pdm": baseline_pdm,
        "ego_speed_start_mps": ego_kin["speed_start_mps"],
        "ego_speed_15s_mps": speed_15s,
        "ego_speed_end_mps": ego_kin["speed_violation_mps"],
        "ego_displacement_m": ego_kin["displacement_m"],
        "ego_yaw_change_deg": ego_kin["yaw_change_deg"],
        "ego_maneuver": ego_maneuver,
        "ahead_vehicle_count": ahead_count,
        "behind_only_count": behind_count,
        "clear_ahead": ahead_count == 0,
        "has_intersection": has_intersection,
        "placeable_lane_count": len(placeable_lanes),
        "available_roles": available_roles,
        "adjacent_sides": adjacent_sides,
        "oncoming_unseparated": bool(oncoming_unseparated),
        "map_contexts": map_contexts,
    }
    return token, entry


def build_catalog(
    *,
    dataset_dir: Path = DEFAULT_DATASET,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    multicam_dir: Path = PROJECT_ROOT / "mcp_servers/sentry_video_search/data/navtrain_ep_per1_multicam",
    out_path: Path = DEFAULT_CATALOG_PATH,
    recon_max_dist_m: float = DEFAULT_RECON_MAX_DIST_M,
    workers: int = 8,
    limit: int | None = None,
) -> dict[str, Any]:
    samples_dir = dataset_dir / "samples"
    samples = sorted(p for p in samples_dir.iterdir() if p.is_dir() and (p / "metadata/frames.json").is_file())
    if limit is not None:
        samples = samples[:limit]

    tasks = [(str(p), str(cache_dir), str(multicam_dir), float(recon_max_dist_m)) for p in samples]
    scenes: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, str]] = []
    started = time.perf_counter()

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_process_scene, t): Path(t[0]).name for t in tasks}
        for idx, fut in enumerate(concurrent.futures.as_completed(futures), start=1):
            tok = futures[fut]
            try:
                res_tok, entry = fut.result()
                scenes[res_tok] = entry
            except Exception as exc:
                errors.append({"scene_token": tok, "error": f"{type(exc).__name__}: {exc}"})
            if idx % 100 == 0 or idx == len(tasks):
                print(f"[{idx}/{len(tasks)}] cataloged ({len(errors)} errors)", flush=True)

    if not scenes:
        raise RuntimeError(f"Catalog build produced 0 scenes ({len(errors)} errors): {errors[:5]}")

    role_counts: dict[str, int] = {}
    side_counts: dict[str, int] = {}
    maneuver_counts: dict[str, int] = {}
    map_counts: dict[str, int] = {}
    eligible_count = 0
    recovered_count = 0
    eligible_oncoming_count = 0
    eligible_oncoming_unseparated_count = 0
    for entry in scenes.values():
        if entry.get("eligible"):
            eligible_count += 1
            if entry.get("recon_recovered"):
                recovered_count += 1
            if "oncoming" in (entry.get("available_roles") or []):
                eligible_oncoming_count += 1
                if entry.get("oncoming_unseparated"):
                    eligible_oncoming_unseparated_count += 1
            for r in entry.get("available_roles") or []:
                role_counts[r] = role_counts.get(r, 0) + 1
            sides = entry.get("adjacent_sides") or []
            side_key = "+".join(sides) if sides else "none"
            side_counts[side_key] = side_counts.get(side_key, 0) + 1
            m = entry.get("ego_maneuver") or "unknown"
            maneuver_counts[m] = maneuver_counts.get(m, 0) + 1
            for mc in entry.get("map_contexts") or []:
                map_counts[mc] = map_counts.get(mc, 0) + 1

    payload = {
        "version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "stats": {
            "total_scenes": len(scenes),
            "eligible_scenes": eligible_count,
            "recovered_recon_scenes": recovered_count,
            "recon_max_dist_m": float(recon_max_dist_m),
            "ineligible_scenes": len(scenes) - eligible_count,
            "errors": len(errors),
            "eligible_role_counts": dict(sorted(role_counts.items())),
            "eligible_oncoming_count": eligible_oncoming_count,
            "eligible_oncoming_unseparated_count": eligible_oncoming_unseparated_count,
            "eligible_adjacent_side_counts": dict(sorted(side_counts.items())),
            "eligible_maneuver_counts": dict(sorted(maneuver_counts.items())),
            "eligible_map_context_counts": dict(sorted(map_counts.items())),
        },
        "errors": errors[:20],
        "scenes": dict(sorted(scenes.items())),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_CATALOG_PATH)
    parser.add_argument("--recon-max-dist-m", type=float, default=DEFAULT_RECON_MAX_DIST_M)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    payload = build_catalog(
        dataset_dir=args.dataset,
        cache_dir=args.cache_dir,
        out_path=args.out,
        recon_max_dist_m=args.recon_max_dist_m,
        workers=args.workers,
        limit=args.limit,
    )
    print(json.dumps(payload["stats"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
