"""Render a 3-keyframe CAM_F0 strip with 2D projected V1..Vn boxes and A1..An ground pins.

Pure Python + Pillow (no GPU / heavy GIS dependency), runs in ~0.08s inside any venv.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


def _quat_wxyz_to_rot(q: list[float]) -> tuple[tuple[float, float, float], ...]:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    w, x, y, z = w / n, x / n, y / n, z / n
    return (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)),
        (2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)),
        (2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)),
    )


def _ego_to_cam(
    p_ego: tuple[float, float, float],
    rot_s2e: tuple[tuple[float, float, float], ...],
    t_s2e: tuple[float, float, float],
) -> tuple[float, float, float]:
    dx = p_ego[0] - t_s2e[0]
    dy = p_ego[1] - t_s2e[1]
    dz = p_ego[2] - t_s2e[2]
    # R_s2e^T @ (p_ego - t_s2e)
    cx = rot_s2e[0][0] * dx + rot_s2e[1][0] * dy + rot_s2e[2][0] * dz
    cy = rot_s2e[0][1] * dx + rot_s2e[1][1] * dy + rot_s2e[2][1] * dz
    cz = rot_s2e[0][2] * dx + rot_s2e[1][2] * dy + rot_s2e[2][2] * dz
    return cx, cy, cz


def _project_cam_point(
    p_cam: tuple[float, float, float],
    intrinsic: list[list[float]],
    distortion: list[float] | None = None,
    *,
    use_distortion: bool = True,
) -> tuple[float, float] | None:
    cx, cy, cz = p_cam
    if cz <= 0.5:
        return None
    xn = cx / cz
    yn = cy / cz
    if use_distortion and distortion and len(distortion) >= 4:
        r2 = xn * xn + yn * yn
        if r2 < 1.8:
            k1 = float(distortion[0])
            k2 = float(distortion[1])
            p1 = float(distortion[2])
            p2 = float(distortion[3])
            k3 = float(distortion[4]) if len(distortion) >= 5 else 0.0
            radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
            yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
            xn, yn = xd, yd
    fx = float(intrinsic[0][0])
    fy = float(intrinsic[1][1])
    px0 = float(intrinsic[0][2])
    py0 = float(intrinsic[1][2])
    return fx * xn + px0, fy * yn + py0


def _resolve_cam_f0_image(sample_root: Path, frame: dict[str, Any], fidx: int, fallback_jpgs: list[Path]) -> Path | None:
    c0 = (frame.get("cams") or {}).get("CAM_F0") or {}
    rel = str(c0.get("data_path") or c0.get("path") or "").strip()
    if rel:
        bname = Path(rel).name
        for cand in (
            sample_root / rel,
            sample_root / "images" / "CAM_F0" / bname,
            sample_root / "sensor_blobs" / rel,
        ):
            if cand.is_file():
                return cand
        for p in fallback_jpgs:
            if p.name == bname:
                return p
    if 0 <= fidx < len(fallback_jpgs):
        return fallback_jpgs[fidx]
    return None


def _estimate_ground_z_ego(frame: dict[str, Any]) -> float:
    anns = frame.get("anns") or {}
    boxes = anns.get("gt_boxes") or []
    names = anns.get("gt_names") or []
    zs: list[float] = []
    for box, name in zip(boxes, names):
        if name not in ("vehicle", "bus", "truck"):
            continue
        if len(box) >= 6:
            dist = math.hypot(float(box[0]), float(box[1]))
            if 3.0 <= dist <= 45.0:
                zs.append(float(box[2]) - 0.5 * float(box[5]))
    if not zs:
        return 0.0
    zs.sort()
    return float(zs[len(zs) // 2])


def _region_label(u_norm: float) -> str:
    if u_norm < 0.30:
        return "画面左侧"
    if u_norm < 0.45:
        return "画面左中"
    if u_norm <= 0.55:
        return "画面中央"
    if u_norm <= 0.70:
        return "画面右中"
    return "画面右侧"


def _load_font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


def render_cam_f0_strip(
    *,
    sample_root: Path,
    frames_path: Path,
    cameras_path: Path,
    out_path: Path,
    vehicles: list[dict[str, Any]] | None = None,
    anchors: list[dict[str, Any]] | None = None,
    keyframe_indices: tuple[int, ...] = (0, 5, 10),
    tile_width: int = 560,
    use_distortion: bool = True,
) -> dict[str, Any] | None:
    """Build a 3-frame CAM_F0 horizontal strip annotated with 2D projected V1..Vn and A1..An."""
    if not frames_path.is_file() or not cameras_path.is_file():
        return None
    try:
        frames = json.loads(frames_path.read_text(encoding="utf-8"))
        cams = json.loads(cameras_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(frames, list) or not frames or not isinstance(cams, dict):
        return None
    cam = cams.get("CAM_F0")
    if not isinstance(cam, dict):
        return None
    rot_raw = cam.get("sensor2ego_rotation")
    trans_raw = cam.get("sensor2ego_translation")
    intrinsic = cam.get("intrinsic")
    if not (isinstance(rot_raw, list) and len(rot_raw) == 4 and isinstance(trans_raw, list) and len(trans_raw) == 3 and isinstance(intrinsic, list)):
        return None

    rot_s2e = _quat_wxyz_to_rot(rot_raw)
    t_s2e = (float(trans_raw[0]), float(trans_raw[1]), float(trans_raw[2]))
    distortion = cam.get("distortion") if isinstance(cam.get("distortion"), list) else None
    src_w = float(cam.get("width") or 1920)
    src_h = float(cam.get("height") or 1080)

    fallback_jpgs = sorted(sample_root.rglob("*CAM_F0*/*.jpg")) or sorted(sample_root.rglob("*.jpg"))
    t0_us = float(frames[0].get("timestamp") or 0.0)

    # Track -> vehicle info map
    track_to_vehicle: dict[str, dict[str, Any]] = {}
    for v in vehicles or []:
        trk = str(v.get("track") or "").strip()
        if trk:
            track_to_vehicle[trk] = v

    anchor_colors = {
        "oncoming": (225, 29, 72),      # coral crimson
        "crossing": (124, 58, 237),     # vivid violet
        "adjacent_cut_in": (13, 148, 136),  # teal
        "lead_vehicle": (5, 150, 105),  # emerald
    }

    tiles: list[Image.Image] = []
    kf_meta: list[dict[str, Any]] = []
    vehicle_vis: dict[str, dict[str, Any]] = {}
    anchor_vis: dict[str, dict[str, Any]] = {}

    font_tag = _load_font(14)
    font_hdr = _load_font(15)
    header_h = 28

    valid_kfs: list[int] = []
    for raw_i in keyframe_indices:
        fi = max(0, min(len(frames) - 1, int(raw_i)))
        if fi not in valid_kfs:
            valid_kfs.append(fi)

    for fi in valid_kfs:
        frame = frames[fi]
        img_p = _resolve_cam_f0_image(sample_root, frame, fi, fallback_jpgs)
        if img_p is None or not img_p.is_file():
            continue
        with Image.open(img_p) as raw_im:
            im_rgb = raw_im.convert("RGB")
            orig_w, orig_h = im_rgb.size
            tile_h = max(1, int(round(orig_h * tile_width / orig_w)))
            tile = im_rgb.resize((tile_width, tile_h), Image.Resampling.LANCZOS)

        sx = tile_width / max(1.0, src_w)
        sy = tile_h / max(1.0, src_h)

        canvas = Image.new("RGB", (tile_width, tile_h + header_h), (15, 23, 42))
        canvas.paste(tile, (0, header_h))
        draw = ImageDraw.Draw(canvas)

        t_s = round((float(frame.get("timestamp") or t0_us) - t0_us) * 1e-6, 1)
        vis_v: list[str] = []
        vis_a: list[str] = []
        used_label_rects: list[tuple[float, float, float, float]] = []

        def _claim_label_pos(lx: float, ly: float, lw: float, lh: float) -> tuple[float, float]:
            for dy_try in (0, -18, 18, -34, 34):
                cy = max(header_h + 2, min(header_h + tile_h - lh - 2, ly + dy_try))
                cx = max(2, min(tile_width - lw - 2, lx))
                rect = (cx, cy, cx + lw, cy + lh)
                overlap = any(
                    not (rect[2] < r[0] or rect[0] > r[2] or rect[3] < r[1] or rect[1] > r[3])
                    for r in used_label_rects
                )
                if not overlap:
                    used_label_rects.append(rect)
                    return cx, cy
            cx = max(2, min(tile_width - lw - 2, lx))
            cy = max(header_h + 2, min(header_h + tile_h - lh - 2, ly))
            used_label_rects.append((cx, cy, cx + lw, cy + lh))
            return cx, cy

        # 1. Project V1..Vn 3D bounding boxes on all keyframes
        anns = frame.get("anns") or {}
        tokens = anns.get("track_tokens") or []
        boxes = anns.get("gt_boxes") or []
        # Draw farther vehicles first so closer vehicle labels stay on top
        draw_items: list[tuple[float, dict[str, Any], list[float]]] = []
        for trk, box in zip(tokens, boxes):
            vinfo = track_to_vehicle.get(str(trk))
            if vinfo is None or len(box) < 7:
                continue
            # Emphasize editable 3DGS vehicles; if editable flag is None (non-labeled mode), show all listed vehicles
            if vinfo.get("editable_3dgs") is False:
                continue
            dist_e = math.hypot(float(box[0]), float(box[1]))
            if dist_e > 75.0:
                continue
            draw_items.append((dist_e, vinfo, box))
        draw_items.sort(key=lambda item: item[0], reverse=True)

        for dist_e, vinfo, box in draw_items:
            bx, by, bz = float(box[0]), float(box[1]), float(box[2])
            bl, bw, bh, byaw = float(box[3]), float(box[4]), float(box[5]), float(box[6])
            hl, hw, hh = 0.5 * bl, 0.5 * bw, 0.5 * bh
            cyaw, syaw = math.cos(byaw), math.sin(byaw)
            proj_pts: list[tuple[float, float]] = []
            front_corners = 0
            for dx_c in (-hl, hl):
                for dy_c in (-hw, hw):
                    for dz_c in (-hh, hh):
                        pe = (
                            bx + dx_c * cyaw - dy_c * syaw,
                            by + dx_c * syaw + dy_c * cyaw,
                            bz + dz_c,
                        )
                        pc = _ego_to_cam(pe, rot_s2e, t_s2e)
                        if pc[2] > 1.2:
                            front_corners += 1
                            uv = _project_cam_point(pc, intrinsic, distortion, use_distortion=use_distortion)
                            if uv is not None:
                                proj_pts.append((uv[0] * sx, uv[1] * sy + header_h))
            if front_corners < 2 or len(proj_pts) < 2:
                continue
            xs = [p[0] for p in proj_pts]
            ys = [p[1] for p in proj_pts]
            x0, x1 = max(0.0, min(xs)), min(float(tile_width - 1), max(xs))
            y0, y1 = max(float(header_h), min(ys)), min(float(header_h + tile_h - 1), max(ys))
            if (x1 - x0) < 10.0 or (y1 - y0) < 8.0:
                continue
            vid = str(vinfo["vehicle"])
            vis_v.append(vid)
            # Draw vivid blue 2D box + capsule label
            draw.rectangle([x0, y0, x1, y1], outline=(59, 130, 246), width=2)
            tb = draw.textbbox((0, 0), vid, font=font_tag)
            tw, th = tb[2] - tb[0] + 8, tb[3] - tb[1] + 4
            lx, ly = _claim_label_pos(x0, y0 - th - 2, tw, th)
            draw.rectangle([lx, ly, lx + tw, ly + th], fill=(29, 78, 216), outline=(255, 255, 255), width=1)
            draw.text((lx + 4, ly + 1), vid, fill=(255, 255, 255), font=font_tag)

            u_mid = 0.5 * (x0 + x1) / max(1.0, float(tile_width))
            entry = vehicle_vis.setdefault(vid, {"seen_at_s": [], "first_region": _region_label(u_mid), "first_dist_m": round(dist_e, 1)})
            entry["seen_at_s"].append(t_s)
            if fi == valid_kfs[0]:
                entry["t0_region"] = _region_label(u_mid)
                entry["t0_dist_m"] = round(dist_e, 1)
                entry["box_px"] = [round(x0), round(y0 - header_h), round(x1), round(y1 - header_h)]

        # 2. Project A1..An ground pins ONLY on t=0 frame (spawn positions!)
        if fi == valid_kfs[0] and anchors:
            z_ground = _estimate_ground_z_ego(frame)
            for anc in anchors:
                loc = anc.get("local_xy_m")
                if not (isinstance(loc, list) and len(loc) == 2):
                    continue
                lon_m, lat_m = float(loc[0]), float(loc[1])
                if lon_m < 3.0 or lon_m > 70.0:
                    continue
                pc = _ego_to_cam((lon_m, lat_m, z_ground), rot_s2e, t_s2e)
                if pc[2] <= 2.0 or pc[2] > 72.0:
                    continue
                uv = _project_cam_point(pc, intrinsic, distortion, use_distortion=use_distortion)
                if uv is None:
                    continue
                px = uv[0] * sx
                py = uv[1] * sy + header_h
                if not (6.0 <= px <= tile_width - 6.0 and header_h + 6.0 <= py <= header_h + tile_h - 6.0):
                    continue
                aid = str(anc["id"])
                role = str(anc.get("role") or "")
                col = anchor_colors.get(role, (15, 118, 110))
                vis_a.append(aid)
                r = 6
                # Diamond marker on the road surface
                diamond = [(px, py - r), (px + r, py), (px, py + r), (px - r, py)]
                draw.polygon(diamond, fill=(255, 255, 255), outline=col)
                draw.line(diamond + [diamond[0]], fill=col, width=2)
                tb = draw.textbbox((0, 0), aid, font=font_tag)
                tw, th = tb[2] - tb[0] + 8, tb[3] - tb[1] + 4
                lx, ly = _claim_label_pos(px - tw / 2.0, py - r - th - 3, tw, th)
                draw.rectangle([lx, ly, lx + tw, ly + th], fill=(255, 255, 255), outline=col, width=2)
                draw.text((lx + 4, ly + 1), aid, fill=col, font=font_tag)
                anchor_vis[aid] = {
                    "t0_region": _region_label(px / max(1.0, float(tile_width))),
                    "t0_dist_m": round(math.hypot(lon_m, lat_m), 1),
                    "px": [round(px), round(py - header_h)],
                }

        hdr_extra = " | V=Editable 3DGS  A=Anchors" if fi == valid_kfs[0] else " | Track V1..Vn Motion"
        draw.text((8, 6), f"CAM_F0 t={t_s:.1f}s (F{fi}){hdr_extra}", fill=(241, 245, 249), font=font_hdr)
        tiles.append(canvas)
        kf_meta.append({
            "frame_idx": fi,
            "t_s": t_s,
            "visible_vehicles": vis_v,
            "visible_anchors": vis_a,
        })

    if not tiles:
        return None

    gap = 4
    total_w = sum(t.width for t in tiles) + gap * (len(tiles) - 1)
    total_h = max(t.height for t in tiles)
    strip = Image.new("RGB", (total_w, total_h), (15, 23, 42))
    x_cur = 0
    for t in tiles:
        strip.paste(t, (x_cur, 0))
        x_cur += t.width + gap

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() in (".jpg", ".jpeg"):
        strip.save(out_path, format="JPEG", quality=86, optimize=True)
    else:
        strip.save(out_path, format="PNG", optimize=True)

    return {
        "strip_path": str(out_path),
        "keyframes": kf_meta,
        "vehicle_cam_visibility": vehicle_vis,
        "anchor_cam_visibility": anchor_vis,
    }
