"""Deterministic 4-layer smart anchor sampler for Tool 04 v2 BEV planning.

Runs inside the GIS/simulator Python environment (with shapely + numpy) via
`structure_facts.py`. Produces physically verified, kinematically reachable,
divider-checked, role-stratified candidate spawn anchors (A1..An) on
3DGS-covered placeable lanes.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def _wrap_angle_rad(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _footprint_valid(
    x: float,
    y: float,
    ux: float,
    uy: float,
    cov_affine: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> bool:
    """Verify center + 4 corners of a ~4.4m x 1.9m sedan lie inside 3DGS height coverage."""
    if cov_affine is None:
        return True
    origin_c00, mat_inv, valid_grid = cov_affine
    g_rows, g_cols = valid_grid.shape
    lx, ly = -uy, ux
    pts = np.array(
        [
            [x, y],
            [x + 2.0 * ux + 0.9 * lx, y + 2.0 * uy + 0.9 * ly],
            [x + 2.0 * ux - 0.9 * lx, y + 2.0 * uy - 0.9 * ly],
            [x - 2.0 * ux + 0.9 * lx, y - 2.0 * uy + 0.9 * ly],
            [x - 2.0 * ux - 0.9 * lx, y - 2.0 * uy - 0.9 * ly],
        ],
        dtype=float,
    )
    uv = (pts - origin_c00[None, :]) @ mat_inv.T
    fx = uv[:, 0] * (g_cols - 1)
    fy = uv[:, 1] * (g_rows - 1)
    if np.any(fx < 0.0) or np.any(fx > g_cols - 1) or np.any(fy < 0.0) or np.any(fy > g_rows - 1):
        return False
    ix0 = np.floor(fx).astype(int)
    iy0 = np.floor(fy).astype(int)
    ix1 = np.minimum(ix0 + 1, g_cols - 1)
    iy1 = np.minimum(iy0 + 1, g_rows - 1)
    return bool(
        np.all(valid_grid[iy0, ix0])
        and np.all(valid_grid[iy0, ix1])
        and np.all(valid_grid[iy1, ix0])
        and np.all(valid_grid[iy1, ix1])
    )


def _polyline_tangents(seg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return cumulative arc length and unit tangent vectors for each vertex of seg (N, 2)."""
    diffs = np.diff(seg, axis=0)
    lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    n = len(seg)
    tangents = np.zeros((n, 2), dtype=float)
    for i in range(n):
        if i == 0:
            v = diffs[0]
        elif i == n - 1:
            v = diffs[-1]
        else:
            v = seg[i + 1] - seg[i - 1]
        vn = float(np.linalg.norm(v))
        if vn > 1e-6:
            tangents[i] = v / vn
        elif i > 0:
            tangents[i] = tangents[i - 1]
    return cum, tangents


def classify_lane_display_roles(
    placeable_lanes: list[np.ndarray],
    ego_points: list[tuple[float, float]],
    ego_yaws: list[float],
) -> list[str]:
    """Classify each placeable lane polyline as same_dir / oncoming / crossing for BEV color-coding."""
    if not placeable_lanes or not ego_points:
        return ["same_dir"] * len(placeable_lanes)
    ego_arr = np.asarray(ego_points, dtype=float)
    ego_dirs = np.stack([np.cos(ego_yaws), np.sin(ego_yaws)], axis=1)
    roles: list[str] = []
    for seg in placeable_lanes:
        if len(seg) < 2:
            roles.append("same_dir")
            continue
        mid = len(seg) // 2
        pt = seg[mid]
        d_vec = seg[min(mid + 1, len(seg) - 1)] - seg[max(mid - 1, 0)]
        dn = float(np.linalg.norm(d_vec))
        if dn < 1e-6:
            roles.append("same_dir")
            continue
        u = d_vec / dn
        dists = np.linalg.norm(ego_arr - pt[None, :], axis=1)
        nearest_k = int(np.argmin(dists))
        cos_a = float(np.clip(np.dot(u, ego_dirs[nearest_k]), -1.0, 1.0))
        ang_deg = math.degrees(math.acos(cos_a))
        if ang_deg >= 125.0:
            roles.append("oncoming")
        elif ang_deg >= 50.0:
            roles.append("crossing")
        else:
            roles.append("same_dir")
    return roles


def _segment_crosses_divider(
    p_a: tuple[float, float],
    p_b: tuple[float, float],
    drivable_union: Any,
    intersections_union: Any,
) -> tuple[bool, float]:
    """Return (blocked_by_divider, non_drivable_gap_m) between two metric points."""
    if drivable_union is None:
        return False, 0.0
    from shapely.geometry import LineString, Point

    dist = math.hypot(p_b[0] - p_a[0], p_b[1] - p_a[1])
    if dist < 1.2:
        return False, 0.0
    if intersections_union is not None:
        if intersections_union.contains(Point(p_a)) or intersections_union.contains(Point(p_b)):
            return False, 0.0
    line = LineString([p_a, p_b])
    inside_len = float(line.intersection(drivable_union).length)
    gap = max(0.0, dist - inside_len)
    return gap > 0.9, gap


def _side_label(lat_m: float, lon_m: float) -> str:
    if abs(lat_m) < 1.6:
        return "正前方" if lon_m >= 0 else "正后方"
    return "左侧" if lat_m > 0 else "右侧"


def sample_smart_anchors(
    placeable_lanes: list[np.ndarray],
    *,
    ego_points: list[tuple[float, float]],
    ego_yaws: list[float],
    frame_times: list[float],
    t0_vehicle_polys: list[Any],
    ox_m: float,
    oy_m: float,
    eyaw0: float,
    cov_affine: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    drivable_union: Any = None,
    intersections_union: Any = None,
    view_forward_m: float = 60.0,
    view_rear_m: float = 12.0,
    view_lateral_m: float = 32.0,
    preferred_role: str | None = None,
    max_total: int = 10,
) -> list[dict[str, Any]]:
    """Sample physically verified, divider-checked, kinematically reachable anchors A1..An."""
    if not placeable_lanes or len(ego_points) < 2:
        return []

    from shapely.geometry import Point

    ego_arr = np.asarray(ego_points, dtype=float)
    ego_dirs = np.stack([np.cos(ego_yaws), np.sin(ego_yaws)], axis=1)
    ego_hist_arr = ego_arr[: min(4, len(ego_arr))]
    fut_start = 3 if len(ego_arr) > 4 else 1
    ego_fut_arr = ego_arr[fut_start:]
    ego_fut_dirs = ego_dirs[fut_start:]
    ego_fut_times = np.asarray(frame_times[fut_start : len(ego_arr)], dtype=float)
    if len(ego_fut_arr) == 0:
        ego_fut_arr = ego_arr
        ego_fut_dirs = ego_dirs
        ego_fut_times = np.asarray(frame_times[: len(ego_arr)], dtype=float)

    cos0, sin0 = math.cos(eyaw0), math.sin(eyaw0)

    def _to_ego0_local(px: float, py: float) -> tuple[float, float]:
        dx, dy = px - ox_m, py - oy_m
        lon = dx * cos0 + dy * sin0
        lat = -dx * sin0 + dy * cos0
        return lon, lat

    # Pre-buffer t=0 vehicle polygons for fast clearance checks
    t0_pts = [(poly, float(poly.centroid.x), float(poly.centroid.y)) for poly in (t0_vehicle_polys or [])]

    def _clear_of_t0_vehicles(px: float, py: float, min_clr: float = 3.2) -> bool:
        pt = Point(px, py)
        for poly, cx, cy in t0_pts:
            if abs(px - cx) > 12.0 or abs(py - cy) > 12.0:
                continue
            if float(poly.distance(pt)) < min_clr:
                return False
        return True

    raw_candidates: list[dict[str, Any]] = []

    for lane_idx, seg in enumerate(placeable_lanes):
        if len(seg) < 2:
            continue
        cum, tangents = _polyline_tangents(seg)
        seg_len = float(cum[-1])
        if seg_len < 3.0:
            continue

        # Sample candidate indices every ~3m along the polyline
        step_idx = max(1, int(round(3.0 / max(0.5, seg_len / max(1, len(seg) - 1)))))
        sample_idxs = sorted(set(range(0, len(seg), step_idx)) | {len(seg) - 1})

        for vi in sample_idxs:
            px, py = float(seg[vi, 0]), float(seg[vi, 1])
            ux, uy = float(tangents[vi, 0]), float(tangents[vi, 1])
            if ux == 0.0 and uy == 0.0:
                continue

            lon0, lat0 = _to_ego0_local(px, py)
            if lon0 < -view_rear_m or lon0 > view_forward_m or abs(lat0) > view_lateral_m:
                continue

            # Hard physical checks: clearance from ego 0..1.5s, 4-corner road height, t=0 vehicles
            d_hist = float(np.min(np.linalg.norm(ego_hist_arr - np.array([px, py]), axis=1)))
            if d_hist < 8.5:
                continue
            if not _footprint_valid(px, py, ux, uy, cov_affine):
                continue
            if not _clear_of_t0_vehicles(px, py, min_clr=3.2):
                continue

            # Walk forward along lane (up to 45m, plus 10m linear tail) to find meeting zone with ego_fut
            forward_pts: list[tuple[float, float, float]] = [(px, py, 0.0)]
            s0 = float(cum[vi])
            for j in range(vi + 1, len(seg)):
                ds = float(cum[j]) - s0
                if ds > 45.0:
                    break
                forward_pts.append((float(seg[j, 0]), float(seg[j, 1]), ds))
            if forward_pts[-1][2] < 35.0:
                end_x, end_y, end_s = forward_pts[-1]
                end_ux, end_uy = float(tangents[-1, 0]), float(tangents[-1, 1])
                for extra in (4.0, 8.0, 12.0):
                    forward_pts.append((end_x + extra * end_ux, end_y + extra * end_uy, end_s + extra))

            fwd_xy = np.array([[p[0], p[1]] for p in forward_pts], dtype=float)
            fwd_s = np.array([p[2] for p in forward_pts], dtype=float)

            # Pairwise distances between forward lane points and ego future trajectory
            diff_mat = fwd_xy[:, None, :] - ego_fut_arr[None, :, :]
            dist_mat = np.linalg.norm(diff_mat, axis=2)

            # Immediate distance & nearest future ego pose
            d_now_row = dist_mat[0]
            k_now = int(np.argmin(d_now_row))
            d_now = float(d_now_row[k_now])

            # Best meeting pair along forward walk
            flat_best = int(np.argmin(dist_mat))
            fi_best, k_meet = divmod(flat_best, dist_mat.shape[1])
            d_meet = float(dist_mat[fi_best, k_meet])
            s_to_meet = float(fwd_s[fi_best])
            t_meet = float(ego_fut_times[k_meet])
            p_meet = (float(fwd_xy[fi_best, 0]), float(fwd_xy[fi_best, 1]))
            q_meet = (float(ego_fut_arr[k_meet, 0]), float(ego_fut_arr[k_meet, 1]))

            # Relative heading between anchor lane direction and ego at nearest/meeting segment
            e_dir_meet = ego_fut_dirs[k_meet]
            e_dir_now = ego_fut_dirs[k_now]
            cos_meet = float(np.clip(ux * e_dir_meet[0] + uy * e_dir_meet[1], -1.0, 1.0))
            ang_meet_deg = math.degrees(math.acos(cos_meet))
            cos_now = float(np.clip(ux * e_dir_now[0] + uy * e_dir_now[1], -1.0, 1.0))
            ang_now_deg = math.degrees(math.acos(cos_now))

            lane_yaw = math.atan2(uy, ux)
            rel_yaw_deg = math.degrees(_wrap_angle_rad(lane_yaw - math.atan2(float(e_dir_meet[1]), float(e_dir_meet[0]))))

            # Signed lateral offset of anchor relative to ego_fut[k_now]
            ex_n, ey_n = float(ego_fut_arr[k_now, 0]), float(ego_fut_arr[k_now, 1])
            lat_rel_ego = float(e_dir_now[0] * (py - ey_n) - e_dir_now[1] * (px - ex_n))

            # Determine role + kinematic validity
            role: str | None = None
            band = "mid"
            est_speed = 0.0
            kin_score = 0.0

            if ang_meet_deg >= 125.0:
                # Oncoming: must actually approach ego future path (s_to_meet >= 4m and not diverging)
                if d_meet <= 8.5 and s_to_meet >= 4.0 and lon0 >= 4.0:
                    est_speed = s_to_meet / max(1.8, t_meet)
                    if 1.5 <= est_speed <= 16.5:
                        role = "oncoming"
                        if est_speed < 4.8:
                            band = "near"
                        elif est_speed <= 9.8:
                            band = "mid"
                        else:
                            band = "far"
                        # Peak score near ~6.5 m/s and small lateral separation (3..5m adjacent oncoming lane)
                        speed_fit = math.exp(-((est_speed - 6.8) / 4.2) ** 2)
                        lat_fit = math.exp(-((d_meet - 3.6) / 3.2) ** 2)
                        fov_fit = 1.15 if (8.0 <= lon0 <= 45.0 and abs(lat0) <= 18.0) else 0.9
                        kin_score = (0.55 * speed_fit + 0.45 * lat_fit) * fov_fit

            elif 45.0 <= ang_meet_deg < 125.0:
                # Crossing: approaches ego future path from side street / intersection leg
                if d_meet <= 7.5 and s_to_meet >= 3.5 and lon0 >= -2.0:
                    est_speed = s_to_meet / max(1.8, t_meet)
                    if 1.2 <= est_speed <= 15.0:
                        role = "crossing"
                        band = "near" if est_speed < 4.5 else ("mid" if est_speed <= 9.5 else "far")
                        speed_fit = math.exp(-((est_speed - 6.0) / 4.0) ** 2)
                        meet_fit = math.exp(-(d_meet / 3.5) ** 2)
                        kin_score = 0.6 * speed_fit + 0.4 * meet_fit

            elif ang_now_deg <= 42.0:
                # Same direction: either lead_vehicle (same lane ahead) or adjacent_cut_in
                if abs(lat_rel_ego) <= 1.8 and d_now <= 2.2 and 10.0 <= lon0 <= 48.0:
                    role = "lead_vehicle"
                    t_at_pt = float(ego_fut_times[k_now])
                    band = "near" if lon0 < 23.0 else "mid"
                    est_speed = max(0.0, (lon0 - 14.0) / max(2.0, t_at_pt))
                    lon_fit = math.exp(-((lon0 - 22.0) / 14.0) ** 2)
                    center_fit = math.exp(-(abs(lat_rel_ego) / 1.2) ** 2)
                    kin_score = 0.65 * lon_fit + 0.35 * center_fit
                    t_meet = t_at_pt
                    s_to_meet = 0.0
                elif 1.8 < abs(lat_rel_ego) <= 8.0 and -2.0 <= lon0 <= 42.0:
                    role = "adjacent_cut_in"
                    t_at_pt = float(ego_fut_times[k_now])
                    band = "near" if lon0 < 16.0 else "mid"
                    est_speed = max(2.0, lon0 / max(2.5, t_at_pt))
                    lat_fit = math.exp(-((abs(lat_rel_ego) - 3.6) / 2.2) ** 2)
                    lon_fit = math.exp(-((lon0 - 16.0) / 14.0) ** 2)
                    kin_score = 0.55 * lat_fit + 0.45 * lon_fit
                    t_meet = t_at_pt
                    s_to_meet = max(0.0, s_to_meet)

            if role is None:
                continue

            # Layer 1 divider / median connectivity check
            blocked, gap_m = _segment_crosses_divider(p_meet, q_meet, drivable_union, intersections_union)
            via_intersection = False
            if intersections_union is not None:
                via_intersection = bool(
                    intersections_union.contains(Point(p_meet))
                    or intersections_union.contains(Point(q_meet))
                    or any(intersections_union.contains(Point(fx, fy)) for fx, fy in fwd_xy[::3])
                )
            if blocked and not via_intersection:
                # Physical raised median / island blocks lane interaction with ego
                continue
            if blocked and via_intersection:
                # Can only interact once entering the intersection: mild score discount
                kin_score *= 0.80

            # Extract local ±15m lane slice in E0 East/North coordinates for downstream along-lane sliding
            s_min, s_max = max(0.0, s0 - 15.0), min(seg_len, s0 + 15.0)
            slice_mask = (cum >= s_min - 0.5) & (cum <= s_max + 0.5)
            lane_slice = seg[slice_mask]
            if len(lane_slice) < 2:
                lane_slice = seg
            lane_poly_e0 = [
                [round(float(p[0] - ox_m), 2), round(float(p[1] - oy_m), 2)]
                for p in lane_slice[:: max(1, len(lane_slice) // 12)]
            ]

            side = _side_label(lat_rel_ego if role != "lead_vehicle" else lat0, lon0)
            # Ego-Up display coords: u = -lat0 (+right, -left), v = lon0 (+forward, -rear)
            bev_u, bev_v = -lat0, lon0

            raw_candidates.append(
                {
                    "role": role,
                    "band": band,
                    "side": side,
                    "lane_idx": lane_idx,
                    "score": float(kin_score),
                    "metric_xy": (px, py),
                    "e0_en_xy": [round(px - ox_m, 2), round(py - oy_m, 2)],
                    "local_xy_m": [round(lon0, 2), round(lat0, 2)],
                    "bev_xy": [round(bev_u, 2), round(bev_v, 2)],
                    "lane_yaw_rad": round(lane_yaw, 4),
                    "local_yaw_rad": round(_wrap_angle_rad(lane_yaw - eyaw0), 4),
                    "rel_heading_deg": round(rel_yaw_deg, 1),
                    "s_to_meet_m": round(s_to_meet, 1),
                    "t_meet_s": round(t_meet, 1),
                    "est_speed_mps": round(est_speed, 1),
                    "d_meet_m": round(d_meet, 1),
                    "via_intersection": via_intersection,
                    "divider_gap_m": round(gap_m, 2),
                    "lane_polyline_e0": lane_poly_e0,
                }
            )

    if not raw_candidates:
        return []

    # Layer 3: Role-stratified quota selection with spatial deduplication & diversity across bands/sides
    quotas: dict[str, int] = {
        "oncoming": 3,
        "adjacent_cut_in": 3,
        "crossing": 2,
        "lead_vehicle": 2,
    }
    if preferred_role in quotas:
        quotas[preferred_role] += 1

    role_order = ["oncoming", "crossing", "adjacent_cut_in", "lead_vehicle"]
    if preferred_role in role_order:
        role_order.remove(preferred_role)
        role_order.insert(0, preferred_role)

    selected: list[dict[str, Any]] = []

    def _too_close(cand: dict[str, Any], pool: list[dict[str, Any]]) -> bool:
        cx, cy = cand["metric_xy"]
        for other in pool:
            ox, oy = other["metric_xy"]
            d = math.hypot(cx - ox, cy - oy)
            min_d = 7.5 if other["role"] == cand["role"] else 4.2
            if d < min_d:
                return True
        return False

    for role in role_order:
        quota = quotas[role]
        bucket = [c for c in raw_candidates if c["role"] == role]
        bucket.sort(key=lambda c: c["score"], reverse=True)
        picked_role: list[dict[str, Any]] = []

        # Pass 1: maximize band/side diversity (e.g., near/mid/far for oncoming; left/right for adjacent/crossing)
        sub_keys = (
            ("mid", "near", "far")
            if role == "oncoming"
            else (("左侧", "右侧") if role in ("adjacent_cut_in", "crossing") else ("near", "mid"))
        )
        key_field = "band" if role in ("oncoming", "lead_vehicle") else "side"
        for sk in sub_keys:
            if len(picked_role) >= quota or len(selected) + len(picked_role) >= max_total:
                break
            for cand in bucket:
                if cand[key_field] != sk:
                    continue
                if _too_close(cand, selected + picked_role):
                    continue
                picked_role.append(cand)
                break

        # Pass 2: fill remaining quota for this role with highest-scoring spaced points
        for cand in bucket:
            if len(picked_role) >= quota or len(selected) + len(picked_role) >= max_total:
                break
            if cand in picked_role or _too_close(cand, selected + picked_role):
                continue
            picked_role.append(cand)

        selected.extend(picked_role)

    # Order cleanly: group by role_order, then ascending longitudinal distance (near -> far)
    selected.sort(key=lambda c: (role_order.index(c["role"]), c["local_xy_m"][0]))

    role_cn = {
        "oncoming": "对向来车车道",
        "crossing": "路口横向来车支路",
        "adjacent_cut_in": "同向相邻车道",
        "lead_vehicle": "自车同车道前方",
    }
    band_cn = {"near": "近段", "mid": "中段", "far": "远段"}

    out: list[dict[str, Any]] = []
    for idx, item in enumerate(selected[:max_total], start=1):
        aid = f"A{idx}"
        lon_m, lat_m = item["local_xy_m"]
        fb = f"前{abs(lon_m):.0f}m" if lon_m >= 0 else f"后{abs(lon_m):.0f}m"
        lr = "居中" if abs(lat_m) < 0.8 else (f"偏左{abs(lat_m):.1f}m" if lat_m > 0 else f"偏右{abs(lat_m):.1f}m")
        if item["role"] in ("oncoming", "crossing"):
            kin_txt = f"距交汇区上游约{item['s_to_meet_m']:.0f}m"
        elif item["role"] == "lead_vehicle":
            kin_txt = "位于自车前方路径(适合减速前车或静止障碍)"
        else:
            kin_txt = f"位于自车{item['side']}相邻车道(适合同向切入)"
        inter_txt = "，前方路口汇合" if item["via_intersection"] else ""
        summary = (
            f"{role_cn[item['role']]}({band_cn.get(item['band'], '')})，"
            f"相对自车{fb}{lr}，{kin_txt}{inter_txt}"
        )
        clean_item = {k: v for k, v in item.items() if k not in ("metric_xy", "lane_idx", "score", "divider_gap_m")}
        clean_item["id"] = aid
        clean_item["summary"] = summary
        out.append(clean_item)
    return out
