#!/usr/bin/env python3
"""Export a self-contained, interactive HTML visual inspection gallery for a relay run.

Includes per-trajectory:
  - 16-frame interactive 3DGS front-camera (CAM_F0) playback (Play/Pause + frame scrubber)
  - Synchronized 2D closed-loop BEV Canvas replay from real annotations.pkl (ego + synthetic attacker + traffic)
  - Deduplicated Tool 01 source failure BEV and Tool 05 selected candidate inspection BEV
  - Synchronized 8192-vocab dense reward SVG curve (vocab_max vs actual_plan + Advantage area)
  - Interactive filters, sorting, keyboard-navigable side-by-side detail modal, QA review tags (localStorage),
    and one-click filtered RLFT training manifest JSON export
  - Relative symlinks in gallery/media/ to original full-res camera_view_*.mp4 videos for http.server viewing

Run with scene_editing Python (has PIL + numpy):
  environments/scene_editing/bin/python scripts/export_relay_gallery_html.py
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RELAY_DIR = PROJECT_ROOT / "outputs" / "scaling_loop_v2" / "relay_prod_20261206"
DEFAULT_MEMORY_FILE = PROJECT_ROOT / "outputs" / "retrieval_index" / "trajectory_memory.json"


def _resolve_ffmpeg_bin() -> str | None:
    env_ff = (os.getenv("WORLDENGINE_FFMPEG") or "").strip()
    if env_ff and Path(env_ff).is_file():
        return env_ff
    settings_p = PROJECT_ROOT / "mcp_servers/worldengine/adapter/settings.json"
    if settings_p.is_file():
        try:
            cfg_ff = ((json.loads(settings_p.read_text(encoding="utf-8")).get("paths") or {}).get("ffmpeg") or "").strip()
            if cfg_ff and Path(cfg_ff).is_file():
                return cfg_ff
        except Exception:
            pass
    return shutil.which("ffmpeg")


def _export_browser_h264_mp4(src_mp4: Path, dst_mp4: Path) -> bool:
    """Materialize a real, browser-compatible H.264 (avc1 + yuv420p + faststart) MP4 inside gallery/media."""
    if dst_mp4.is_symlink():
        dst_mp4.unlink()
    elif dst_mp4.is_file() and dst_mp4.stat().st_size > 4096:
        try:
            dhead = dst_mp4.read_bytes()[:4096]
            if (b"moov" in dhead) and (b"avc1" in dhead):
                return True
        except OSError:
            pass
        dst_mp4.unlink()
    elif dst_mp4.exists():
        dst_mp4.unlink()
    try:
        head = src_mp4.read_bytes()[:4096]
        tail = src_mp4.read_bytes()[-65536:] if src_mp4.stat().st_size > 4096 else b""
        already_h264 = (b"avc1" in head) or (b"avc1" in tail)
    except OSError:
        return False
    if already_h264 and (b"moov" in head):
        shutil.copy2(src_mp4, dst_mp4)
        return True
    ff = _resolve_ffmpeg_bin()
    if ff:
        proc = subprocess.run(
            [
                ff, "-y", "-loglevel", "error",
                "-i", str(src_mp4),
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
                str(dst_mp4),
            ],
            capture_output=True,
            timeout=90,
        )
        if proc.returncode == 0 and dst_mp4.is_file() and dst_mp4.stat().st_size > 0:
            return True
    shutil.copy2(src_mp4, dst_mp4)
    return True


def _tier(rec: dict[str, Any]) -> str:
    t = rec.get("pdm_tier")
    if t:
        return str(t)
    sc = rec.get("pdm_score")
    if sc is None:
        return "unknown"
    v = float(sc)
    if v <= 0.0:
        return "hard_0"
    if v < 0.5:
        return "nearmiss_lt05"
    if v < 0.75:
        return "freeze_lt075"
    return "yield_ge075"


def _img_to_data_uri(path: Path | None, *, max_width: int, quality: int) -> str | None:
    if path is None or not path.is_file():
        return None
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            if w > max_width:
                nh = max(1, int(round(h * (max_width / float(w)))))
                im = im.resize((max_width, nh), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=quality, optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return None


def _find_tool01_info(relay_dir: Path, source_token: str) -> dict[str, Any]:
    candidates = list(sorted(relay_dir.glob(f"wave_*/{source_token}/tool01_result.json")))
    direct = relay_dir / source_token / "tool01_result.json"
    if direct.is_file():
        candidates.append(direct)
    for p in candidates:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            res = d.get("result") or {}
            if res:
                return res
        except Exception:
            continue
    return {}


def _find_t5_visual_and_reason(scenario_pkl: Path) -> tuple[Path | None, str, str]:
    """Return (inspection_png_path, candidate_id, submit_reason)."""
    try:
        t5_root = scenario_pkl.parents[2]
    except IndexError:
        return None, "", ""
    te = t5_root / "output" / "attack" / "trajectory_editing"
    cand_id = ""
    reason = ""
    sub_p = te / "accepted-submission.json"
    if sub_p.is_file():
        try:
            sub = json.loads(sub_p.read_text(encoding="utf-8"))
            cand_id = str(sub.get("candidate_id") or "")
            reason = str(sub.get("reason") or "")
        except Exception:
            pass
    insp_dir = te / "inspections"
    chosen: Path | None = None
    if insp_dir.is_dir():
        if cand_id:
            matches = sorted(insp_dir.glob(f"{cand_id}*.png"))
            if matches:
                chosen = matches[-1]
        if chosen is None:
            all_pngs = sorted(insp_dir.glob("candidate_*.png"))
            if all_pngs:
                chosen = all_pngs[-1]
    if chosen is None:
        ov = te / "scene-overview.png"
        if ov.is_file():
            chosen = ov
    return chosen, cand_id, reason


def _extract_bev_replay(annotation_file: Path, target_track: str) -> dict[str, Any] | None:
    """Extract compact 16-frame 2D BEV replay in frame-0 ego-centric coordinates."""
    if not annotation_file.is_file():
        return None
    try:
        with annotation_file.open("rb") as fh:
            rows = pickle.load(fh)
        if not rows:
            return None
        rows.sort(key=lambda r: int(r["frame_idx"]))
        ego0 = np.asarray(rows[0]["ego2global"], dtype=float)
        inv_ego0 = np.linalg.inv(ego0)
        frames: list[dict[str, Any]] = []
        ego_trail: list[list[float]] = []
        target_trail: list[list[float] | None] = []

        for r in rows:
            et = np.asarray(r["ego2global"], dtype=float)
            rel = inv_ego0 @ et
            ex, ey = float(rel[0, 3]), float(rel[1, 3])
            eyaw = math.atan2(float(rel[1, 0]), float(rel[0, 0]))
            ego_trail.append([round(ex, 2), round(ey, 2)])

            raw_l2e = r.get("lidar2ego")
            l2e = np.eye(4) if raw_l2e is None else np.asarray(raw_l2e, dtype=float)
            l_to_e0 = rel @ l2e
            rot_yaw = math.atan2(float(l_to_e0[1, 0]), float(l_to_e0[0, 0]))

            anns = r.get("anns") or {}
            raw_tracks = anns.get("track_tokens")
            tracks = [] if raw_tracks is None else [str(x) for x in raw_tracks]
            raw_boxes = anns.get("gt_boxes")
            boxes = np.zeros((0, 7), dtype=float) if raw_boxes is None else np.asarray(raw_boxes, dtype=float)
            raw_names = anns.get("gt_names")
            names = [] if raw_names is None else [str(x) for x in raw_names]
            if boxes.size == 0:
                boxes = boxes.reshape(0, 7)

            tgt_box = None
            others: list[list[float]] = []
            for idx, b in enumerate(boxes):
                bx, by, _, bl, bw, _, byaw = [float(v) for v in b[:7]]
                pt = l_to_e0 @ np.array([bx, by, 0.0, 1.0])
                gx, gy = float(pt[0]), float(pt[1])
                gyaw = byaw + rot_yaw
                trk = tracks[idx] if idx < len(tracks) else ""
                nm = names[idx].lower() if idx < len(names) else ""
                if trk == target_track or "synthetic" in trk:
                    tgt_box = [round(gx, 2), round(gy, 2), round(bl, 2), round(bw, 2), round(gyaw, 3)]
                else:
                    # Keep nearby actors within 45m of ego at frame t to keep JSON tiny
                    if (gx - ex) ** 2 + (gy - ey) ** 2 <= 45.0 ** 2:
                        is_veh = 1 if ("veh" in nm or "car" in nm or "truck" in nm or "bus" in nm or bl >= 2.2) else 0
                        others.append([round(gx, 2), round(gy, 2), round(bl, 2), round(bw, 2), round(gyaw, 3), is_veh])
            target_trail.append([tgt_box[0], tgt_box[1]] if tgt_box else None)
            frames.append({
                "e": [round(ex, 2), round(ey, 2), round(eyaw, 3)],
                "t": tgt_box,
                "o": others,
            })

        # Compute smart bounding box focused on ego & target trails with padding
        xs = [p[0] for p in ego_trail] + [p[0] for p in target_trail if p is not None]
        ys = [p[1] for p in ego_trail] + [p[1] for p in target_trail if p is not None]
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
        span = max(max(xs) - min(xs), max(ys) - min(ys), 28.0) + 18.0
        span = min(span, 110.0)
        return {
            "cx": round(cx, 2),
            "cy": round(cy, 2),
            "span": round(span, 2),
            "et": ego_trail,
            "tt": target_trail,
            "f": frames,
        }
    except Exception:
        return None


def build_gallery_data(
    relay_dir: Path,
    out_dir: Path,
    *,
    cam_width: int = 448,
    cam_quality: int = 60,
    bev_width: int = 760,
    bev_quality: int = 74,
    include_all_frames: bool = True,
) -> dict[str, Any]:
    manifest_file = relay_dir / "relay_manifest.json"
    if not manifest_file.is_file():
        manifest_file = relay_dir / "pipeline_summary.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    vers = list(manifest.get("verified_trajectories") or [])

    # Enrich with trajectory_memory.json
    mem_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    if DEFAULT_MEMORY_FILE.is_file():
        mem = json.loads(DEFAULT_MEMORY_FILE.read_text(encoding="utf-8"))
        for ep in mem.get("episodes") or []:
            if ep.get("stage") == "tool06" and ep.get("accepted"):
                mem_by_pair[(str(ep.get("source_token") or ""), str(ep.get("base_scene_token") or ""))] = ep

    media_dir = out_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    for old_f in list(media_dir.glob("*.mp4")):
        if old_f.is_symlink():
            old_f.unlink()

    source_bevs: dict[str, str] = {}
    source_meta: dict[str, dict[str, Any]] = {}
    items: list[dict[str, Any]] = []

    for idx, rec in enumerate(vers, start=1):
        src = str(rec.get("source_token") or "")
        bt = str(rec.get("base_scene_token") or "")
        tier = _tier(rec)
        pdm = float(rec.get("pdm_score") or 0.0)
        ep = mem_by_pair.get((src, bt), {})
        em = ep.get("metrics") or {}

        if src not in source_meta:
            t1 = _find_tool01_info(relay_dir, src)
            fail = t1.get("failure") or {}
            source_meta[src] = {
                "summary": str(fail.get("summary") or ""),
                "ego_behavior": str(fail.get("ego_behavior") or ""),
                "other_behavior": str(fail.get("other_behavior") or ""),
                "target_class": str(fail.get("target_class") or ""),
                "map_context": str(fail.get("map_context") or ep.get("map_context") or ""),
                "src_map": str(t1.get("map_location") or ""),
                "src_vstep": t1.get("violation_step"),
            }
            bev_path = Path(str(t1.get("bev_image") or "")) if t1.get("bev_image") else None
            uri = _img_to_data_uri(bev_path, max_width=700, quality=72)
            if uri:
                source_bevs[src] = uri

        smeta = source_meta[src]
        scen_pkl = Path(str(rec.get("scenario_pkl") or ""))
        city_map = ""
        log_len = None
        if scen_pkl.is_file():
            try:
                d = pickle.load(scen_pkl.open("rb"))
                sc = d[0] if isinstance(d, list) else next(iter(d.values()))
                if isinstance(sc, dict):
                    city_map = str(sc.get("map") or "")
                    log_len = sc.get("log_length")
            except Exception:
                pass

        city_short = (
            "singapore" if "sg-" in city_map
            else "pittsburgh" if "pittsburgh" in city_map
            else "las-vegas" if "vegas" in city_map
            else "boston" if "boston" in city_map
            else (city_map or "unknown")
        )

        # Native collision report + live PDM subscores CSV + symlink mp4 video
        sdir = Path(str(rec.get("tool06_result_dir") or ""))
        target_hit = None
        crep = sdir / "WE_output" / "native_collision_report.json"
        if crep.is_file():
            try:
                cd = json.loads(crep.read_text(encoding="utf-8"))
                target_hit = cd.get("target_collision_detected")
            except Exception:
                pass
        live_nc = em.get("collision_score")
        live_dac = em.get("dac_score")
        live_ttc = em.get("ttc_score")
        live_ep = em.get("ego_progress")
        pcsv = sdir / "WE_output" / "openscene_format" / "all_scenes_pdm_averages_NR.csv"
        if pcsv.is_file():
            try:
                import csv
                with pcsv.open("r", encoding="utf-8") as cf:
                    rows = list(csv.DictReader(cf))
                pick = next((r for r in rows if str(r.get("token") or "").strip().split("-")[-1] == bt), None)
                if pick is None and rows:
                    pick = rows[0]
                if pick:
                    if pick.get("no_at_fault_collisions") not in (None, ""):
                        live_nc = float(pick["no_at_fault_collisions"])
                    if pick.get("drivable_area_compliance") not in (None, ""):
                        live_dac = float(pick["drivable_area_compliance"])
                    if pick.get("time_to_collision_within_bound") not in (None, ""):
                        live_ttc = float(pick["time_to_collision_within_bound"])
                    if pick.get("ego_progress") not in (None, ""):
                        live_ep = float(pick["ego_progress"])
            except Exception:
                pass

        branch_id = str(rec.get("branch_id") or "")
        mp4_rel = None
        mp4s = sorted(sdir.rglob("*.mp4")) if sdir.is_dir() else []
        if mp4s:
            b_suffix = f"_{branch_id}" if branch_id else ""
            link_name = f"{idx:02d}_w{rec.get('wave_index', 0)}_{src[:8]}_{bt[:8]}{b_suffix}.mp4"
            link_path = media_dir / link_name
            if _export_browser_h264_mp4(mp4s[0].resolve(), link_path):
                mp4_rel = f"media/{link_name}"

        # Tool 05 edited BEV & submission reason
        t5_png, cand_id, t5_reason = _find_t5_visual_and_reason(scen_pkl)
        t5_bev_uri = _img_to_data_uri(t5_png, max_width=bev_width, quality=bev_quality)

        # RLFT manifest: 16 CAM_F0 frames + per-frame 8192-vocab rewards + 2D BEV replay
        rlft_data = rec.get("rlft_training_data") or {}
        rm_path = Path(str(rlft_data.get("manifest_path") or ""))
        cam_frames: list[str] = []
        frame_indices: list[int] = []
        reward_curve: list[dict[str, Any]] = []
        bev_replay = None
        rlft_max_pdm = None
        rlft_status = "missing"

        if rm_path.is_file():
            rm = json.loads(rm_path.read_text(encoding="utf-8"))
            rlft_status = str(rm.get("status") or "")
            rlft_max_pdm = rm.get("max_pdm_score", 0.5)
            samples = sorted(rm.get("samples") or [], key=lambda s: int(s.get("frame_idx", 0)))
            vstep = rec.get("first_violation_step")
            key_idxs = sorted({
                0, 4, 8, 12, len(samples) - 1,
                *([max(0, min(len(samples) - 1, int(round(float(vstep)))))] if vstep is not None else []),
            })
            chosen_idxs = list(range(len(samples))) if include_all_frames else key_idxs
            for s in samples:
                fidx = int(s.get("frame_idx", 0))
                if fidx in chosen_idxs:
                    f0 = (s.get("cameras") or {}).get("CAM_F0")
                    uri = _img_to_data_uri(Path(f0) if f0 else None, max_width=cam_width, quality=cam_quality)
                    if uri:
                        cam_frames.append(uri)
                        frame_indices.append(fidx)
                rf = s.get("reward_file")
                pidx = s.get("actual_plan_idx")
                if rf and pidx is not None and Path(rf).is_file():
                    try:
                        rw = pickle.load(open(rf, "rb"))
                        scv = np.asarray(rw["score"], dtype=float)
                        act_sc = float(scv[int(pidx)])
                        vmax = float(scv.max())
                        vmed = float(np.median(scv))
                        vsafe = int(s.get("vocab_safe_count") or 0)
                        reward_curve.append({
                            "f": fidx,
                            "act": round(act_sc, 3),
                            "max": round(vmax, 3),
                            "med": round(vmed, 3),
                            "adv": round(vmax - act_sc, 3),
                            "safe": vsafe,
                        })
                    except Exception:
                        pass
            ann_p = Path(str(rm.get("annotation_file") or ""))
            bev_replay = _extract_bev_replay(ann_p, str(rec.get("target_track") or "synthetic_vehicle_001"))

        mean_act = round(float(np.mean([c["act"] for c in reward_curve])), 3) if reward_curve else None
        mean_max = round(float(np.mean([c["max"] for c in reward_curve])), 3) if reward_curve else None
        mean_adv = round(float(np.mean([c["adv"] for c in reward_curve])), 3) if reward_curve else None
        peak_adv = round(float(np.max([c["adv"] for c in reward_curve])), 3) if reward_curve else None
        max_safe = int(rec.get("max_safe_vocab_count") or (max((c["safe"] for c in reward_curve), default=0)))

        # Compact flags for quick visual QA spotting
        warnings: list[str] = []
        if max_safe < 300:
            warnings.append(f"窄安全走廊(safe={max_safe})")
        if tier == "hard_0" and target_hit is False:
            warnings.append("非目标车碰撞/冲路")
        if em.get("spawn_auto_snapped"):
            warnings.append("auto-snap贴路")

        item_id = f"{idx:03d}__{src}__{bt}" + (f"__{branch_id}" if branch_id else "")
        items.append({
            "idx": idx,
            "id": item_id,
            "branch_id": branch_id,
            "wave": int(rec.get("wave_index") or 0),
            "session": "4h_075" if idx > 4 else "pre_050",
            "source_token": src,
            "base_token": bt,
            "scene_id": str(rec.get("scene_id") or ""),
            "attempt": int(rec.get("attempt") or 0),
            "rank": rec.get("rank"),
            "operation": str(rec.get("operation") or "add_vehicle"),
            "pdm_score": round(pdm, 4),
            "pdm_tier": tier,
            "outcome_tag": str(ep.get("outcome_tag") or ""),
            "vstep": rec.get("first_violation_step"),
            "nc": live_nc,
            "dac": live_dac,
            "ttc": live_ttc,
            "ep": round(float(live_ep), 3) if live_ep is not None else None,
            "max_safe": max_safe,
            "mean_act": mean_act,
            "mean_max": mean_max,
            "mean_adv": mean_adv,
            "peak_adv": peak_adv,
            "target_hit": target_hit,
            "city": city_short,
            "city_full": city_map,
            "log_length": log_len,
            "conflict_role": str(ep.get("conflict_role") or "unknown"),
            "map_context": str(ep.get("map_context") or smeta["map_context"] or "unknown"),
            "auto_snap": bool(em.get("spawn_auto_snapped")),
            "ego_speedup": bool(em.get("prepare_ego_history")),
            "init_speed": em.get("attack_init_speed_mps"),
            "ego_rec_speed": em.get("ego_recorded_init_speed_mps"),
            "t1_summary": smeta["summary"],
            "t1_ego": smeta["ego_behavior"],
            "t1_other": smeta["other_behavior"],
            "t1_class": smeta["target_class"],
            "t1_vstep": smeta["src_vstep"],
            "t5_cand": cand_id,
            "t5_reason": t5_reason[:600],
            "rlft_status": rlft_status,
            "rlft_max_pdm": rlft_max_pdm,
            "manifest_path": str(rm_path) if rm_path else "",
            "scenario_pkl": str(scen_pkl),
            "rollout_dir": str(rlft_data.get("rollout_dir") or ""),
            "mp4_rel": mp4_rel,
            "warnings": warnings,
            "t5_bev": t5_bev_uri,
            "cam_frames": cam_frames,
            "frame_indices": frame_indices,
            "reward_curve": reward_curve,
            "bev_replay": bev_replay,
        })
        print(f"  [{idx:02d}/{len(vers):02d}] w{rec.get('wave_index')} {src[:8]}/{bt[:8]} pdm={pdm:.3f} ({tier}) frames={len(cam_frames)} rew={len(reward_curve)}", flush=True)

    tier_counts = dict(Counter(x["pdm_tier"] for x in items))
    city_counts = dict(Counter(x["city"] for x in items))
    role_counts = dict(Counter(x["conflict_role"] for x in items))
    map_counts = dict(Counter(x["map_context"] for x in items))
    wave_counts = dict(sorted(Counter(f"wave_{x['wave']:02d}" for x in items).items()))

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "relay_dir": str(relay_dir),
        "relay_name": relay_dir.name,
        "status": manifest.get("status"),
        "pdm_threshold": manifest.get("pdm_threshold"),
        "elapsed_minutes": round(float(manifest.get("elapsed_seconds") or 0.0) / 60.0, 1),
        "total": len(items),
        "tier_counts": tier_counts,
        "city_counts": city_counts,
        "role_counts": role_counts,
        "map_counts": map_counts,
        "wave_counts": wave_counts,
        "all_24f": sum(1 for x in items if x["log_length"] == 24),
        "all_ready": sum(1 for x in items if x["rlft_status"] == "ready"),
        "source_bevs": source_bevs,
        "items": items,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>AdaAgent 对抗轨迹质检画廊 — __RELAY_NAME__</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #121826;
    --panel2: #182032;
    --border: #263147;
    --text: #e6edf7;
    --muted: #8ea0bd;
    --hard: #ef4444;
    --hard-bg: rgba(239,68,68,.15);
    --near: #f59e0b;
    --near-bg: rgba(245,158,11,.15);
    --freeze: #38bdf8;
    --freeze-bg: rgba(56,189,248,.15);
    --ok: #22c55e;
    --ok-bg: rgba(34,197,94,.16);
    --accent: #6366f1;
    --radius: 12px;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Noto Sans SC", sans-serif;
    line-height: 1.45; font-size: 13px;
  }
  a { color: #7dd3fc; text-decoration: none; }
  a:hover { text-decoration: underline; }
  .wrap { max-width: 1620px; margin: 0 auto; padding: 18px 20px 60px; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
    gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 16px;
  }
  h1 { margin: 0; font-size: 21px; font-weight: 700; letter-spacing: .2px; }
  .sub { color: var(--muted); font-size: 12px; margin-top: 4px; }
  .header-actions { display: flex; gap: 8px; flex-wrap: wrap; }
  button, select, input[type="text"] {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 11px; font-size: 12px; cursor: pointer;
    transition: border-color .15s, background .15s;
  }
  input[type="text"] { cursor: text; min-width: 190px; }
  button:hover, select:hover { border-color: #4b5e85; background: #1e2840; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }
  button.primary:hover { background: #4f46e5; }
  button.active { border-color: #818cf8; background: rgba(99,102,241,.22); color: #fff; }

  .kpis {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 10px; margin-bottom: 14px;
  }
  .kpi {
    background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 12px 14px;
  }
  .kpi .lbl { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: .4px; }
  .kpi .val { font-size: 24px; font-weight: 700; margin-top: 2px; }
  .kpi .hint { color: var(--muted); font-size: 11px; margin-top: 2px; }

  .charts {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 10px; margin-bottom: 14px;
  }
  .chart-card {
    background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 11px 14px;
  }
  .chart-title { font-size: 12px; font-weight: 600; color: #cbd5e1; margin-bottom: 8px; }
  .bar-row { display: flex; align-items: center; gap: 8px; margin-bottom: 5px; font-size: 11.5px; }
  .bar-lbl { width: 102px; color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .bar-track { flex: 1; height: 10px; background: #1c2538; border-radius: 5px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 5px; }
  .bar-num { width: 58px; text-align: right; font-variant-numeric: tabular-nums; color: #cbd5e1; }

  .toolbar {
    position: sticky; top: 0; z-index: 20;
    background: rgba(11,15,23,.92); backdrop-filter: blur(8px);
    border: 1px solid var(--border); border-radius: var(--radius);
    padding: 10px 12px; margin-bottom: 16px;
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
  }
  .toolbar .spacer { flex: 1; }
  .pill-group { display: flex; gap: 4px; flex-wrap: wrap; }
  .pill { padding: 5px 10px; border-radius: 999px; font-size: 11.5px; }
  .count-note { color: var(--muted); font-size: 12px; font-variant-numeric: tabular-nums; }

  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(460px, 1fr));
    gap: 14px;
  }
  @media (max-width: 520px) { .grid { grid-template-columns: 1fr; } }

  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
    overflow: hidden; display: flex; flex-direction: column;
    transition: border-color .15s, transform .12s;
  }
  .card:hover { border-color: #3f5278; }
  .card.qa-keep { border-color: rgba(34,197,94,.65); }
  .card.qa-flag { border-color: rgba(245,158,11,.7); }
  .card.qa-drop { opacity: .55; border-color: rgba(239,68,68,.6); }

  .card-head {
    padding: 9px 12px; display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
    background: #141c2c; border-bottom: 1px solid var(--border);
  }
  .idx-tag { font-weight: 700; color: #cbd5e1; font-variant-numeric: tabular-nums; }
  .tok { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px; color: #dbeafe; }
  .badge {
    display: inline-flex; align-items: center; padding: 2px 7px; border-radius: 999px;
    font-size: 10.5px; font-weight: 600; letter-spacing: .15px;
  }
  .b-hard { background: var(--hard-bg); color: #fca5a5; border: 1px solid rgba(239,68,68,.4); }
  .b-near { background: var(--near-bg); color: #fcd34d; border: 1px solid rgba(245,158,11,.4); }
  .b-freeze { background: var(--freeze-bg); color: #7dd3fc; border: 1px solid rgba(56,189,248,.4); }
  .b-wave { background: #1e293b; color: #cbd5e1; border: 1px solid #334155; }
  .b-hit { background: rgba(244,63,94,.2); color: #fda4af; }
  .b-feat { background: rgba(99,102,241,.18); color: #c7d2fe; }
  .b-warn { background: rgba(245,158,11,.2); color: #fde68a; border: 1px solid rgba(245,158,11,.4); }

  .view-tabs {
    display: flex; border-bottom: 1px solid var(--border); background: #0f1522;
  }
  .view-tabs button {
    flex: 1; border: none; border-radius: 0; background: transparent; color: var(--muted);
    padding: 6px 4px; font-size: 11px; border-bottom: 2px solid transparent;
  }
  .view-tabs button.active { color: #fff; border-bottom-color: var(--accent); background: rgba(99,102,241,.1); }

  .stage {
    position: relative; background: #06090f; height: 256px;
    display: flex; align-items: center; justify-content: center; overflow: hidden;
    cursor: zoom-in;
  }
  .stage img { width: 100%; height: 100%; object-fit: contain; display: block; }
  .stage canvas { width: 100%; height: 100%; display: block; }
  .frame-hud {
    position: absolute; top: 8px; left: 8px; pointer-events: none;
    background: rgba(6,9,15,.76); border: 1px solid rgba(255,255,255,.14);
    padding: 2px 7px; border-radius: 6px; font-size: 11px; font-family: ui-monospace, monospace;
  }
  .frame-hud.viol { background: rgba(185,28,28,.88); border-color: #fca5a5; color: #fff; }
  .hud-right {
    position: absolute; top: 8px; right: 8px; pointer-events: none;
    background: rgba(6,9,15,.76); border: 1px solid rgba(255,255,255,.14);
    padding: 2px 7px; border-radius: 6px; font-size: 10.5px; color: #cbd5e1;
  }

  .scrubber {
    display: flex; align-items: center; gap: 8px; padding: 6px 10px;
    background: #0f1522; border-top: 1px solid var(--border); border-bottom: 1px solid var(--border);
  }
  .scrubber button { padding: 3px 9px; font-size: 11px; min-width: 52px; }
  .scrubber input[type="range"] { flex: 1; accent-color: var(--accent); cursor: pointer; }
  .scrubber .ftxt { font-family: ui-monospace, monospace; font-size: 11px; color: var(--muted); width: 70px; text-align: right; }

  .card-body { padding: 9px 12px; display: flex; flex-direction: column; gap: 7px; flex: 1; }
  .metrics-row {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px;
    font-size: 11px; background: #0f1522; border: 1px solid #1e293b; border-radius: 8px; padding: 6px 8px;
  }
  .m-cell .ml { color: var(--muted); font-size: 10px; }
  .m-cell .mv { font-weight: 600; font-variant-numeric: tabular-nums; }
  .meta-line { color: var(--muted); font-size: 11.5px; display: flex; gap: 8px; flex-wrap: wrap; }
  .summary-txt {
    font-size: 11.5px; color: #cbd5e1;
    display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;
  }
  .rew-wrap { background: #0d1320; border: 1px solid #1e293b; border-radius: 8px; padding: 4px 6px 2px; }
  .rew-cap { display: flex; justify-content: space-between; font-size: 10px; color: var(--muted); margin-bottom: 1px; }
  .rew-svg { width: 100%; height: 54px; display: block; }

  .card-foot {
    padding: 7px 10px; border-top: 1px solid var(--border); background: #141c2c;
    display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
  }
  .qa-btn { padding: 3px 8px; font-size: 11px; }
  .qa-btn.sel-keep { background: var(--ok-bg); border-color: var(--ok); color: #86efac; }
  .qa-btn.sel-flag { background: var(--near-bg); border-color: var(--near); color: #fde68a; }
  .qa-btn.sel-drop { background: var(--hard-bg); border-color: var(--hard); color: #fca5a5; }
  .card-foot .spacer { flex: 1; }

  /* Modal */
  .modal-bg {
    display: none; position: fixed; inset: 0; z-index: 100;
    background: rgba(4,7,13,.86); backdrop-filter: blur(6px);
    padding: 18px; overflow-y: auto;
  }
  .modal-bg.open { display: flex; justify-content: center; align-items: flex-start; }
  .modal {
    width: 100%; max-width: 1420px; background: var(--panel); border: 1px solid #3c4d70;
    border-radius: 14px; overflow: hidden; margin: auto;
  }
  .modal-head {
    padding: 12px 16px; background: #141c2c; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
  }
  .modal-head .spacer { flex: 1; }
  .modal-body { padding: 14px 16px; display: flex; flex-direction: column; gap: 12px; }
  .modal-grid-top { display: grid; grid-template-columns: 1.35fr 1fr; gap: 12px; }
  .modal-grid-bev { display: grid; grid-template-columns: 1fr 1.15fr; gap: 12px; }
  @media (max-width: 960px) { .modal-grid-top, .modal-grid-bev { grid-template-columns: 1fr; } }
  .box {
    background: #0b101b; border: 1px solid var(--border); border-radius: 10px; overflow: hidden;
  }
  .box-title {
    padding: 6px 10px; font-size: 11.5px; font-weight: 600; color: #cbd5e1;
    background: #111827; border-bottom: 1px solid var(--border);
    display: flex; justify-content: space-between; align-items: center;
  }
  .box-media { height: 320px; display: flex; align-items: center; justify-content: center; position: relative; background: #05080e; }
  .box-media img { width: 100%; height: 100%; object-fit: contain; }
  .box-media canvas { width: 100%; height: 100%; }
  .kv-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 8px;
    font-size: 12px;
  }
  .kv { background: #0f1522; border: 1px solid #1e293b; border-radius: 8px; padding: 8px 10px; }
  .kv .k { color: var(--muted); font-size: 10.5px; margin-bottom: 2px; }
  .mono-path {
    font-family: ui-monospace, monospace; font-size: 10.5px; color: #93c5fd;
    word-break: break-all; background: #0a0f1a; padding: 5px 8px; border-radius: 6px;
    border: 1px solid #1e293b;
  }
  textarea.note-box {
    width: 100%; min-height: 50px; background: #0a0f1a; color: var(--text);
    border: 1px solid var(--border); border-radius: 8px; padding: 6px 9px; font-size: 12px;
    font-family: inherit;
  }
  .legend { display: flex; gap: 12px; font-size: 10.5px; color: var(--muted); }
  .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>AdaAgent 对抗轨迹质检画廊 · <span style="color:#818cf8" id="hName"></span></h1>
      <div class="sub" id="hSub"></div>
    </div>
    <div class="header-actions">
      <button id="btnPlayAll">▶ 播放全部可见</button>
      <button id="btnResetFilters">重置筛选</button>
      <button id="btnClearQa">清空标注</button>
      <button class="primary" id="btnExport">⬇ 导出筛选 RLFT 清单 JSON</button>
    </div>
  </header>

  <section class="kpis" id="kpiStrip"></section>
  <section class="charts" id="chartsStrip"></section>

  <section class="toolbar">
    <div class="pill-group" id="tierPills"></div>
    <select id="fWave"><option value="">全部波次</option></select>
    <select id="fRole"><option value="">全部冲突角色</option></select>
    <select id="fCity"><option value="">全部城市</option></select>
    <select id="fTag">
      <option value="">全部特性/告警</option>
      <option value="target_hit">直接撞击合成车</option>
      <option value="no_hit_hard">hard_0 非目标车/冲路</option>
      <option value="a1">二轮 refine (a1)</option>
      <option value="speedup">自车提速 (ego_speedup)</option>
      <option value="autosnap">auto-snap 贴路</option>
      <option value="narrow">窄走廊 (safe &lt; 300)</option>
      <option value="4h_075">仅本轮 4h (PDM&lt;0.75)</option>
    </select>
    <select id="fQa">
      <option value="">全部标注</option>
      <option value="keep">✓ 已保留</option>
      <option value="flag">⚠ 待复查</option>
      <option value="drop">✕ 已剔除</option>
      <option value="unreviewed">未标注</option>
    </select>
    <select id="fSort">
      <option value="idx_asc">排序：生成顺序</option>
      <option value="pdm_asc">排序：PDMS 从低到高</option>
      <option value="pdm_desc">排序：PDMS 从高到低</option>
      <option value="adv_desc">排序：帧均 Advantage 最高</option>
      <option value="safe_asc">排序：安全候选数最少(先查死局)</option>
      <option value="safe_desc">排序：安全候选数最多</option>
      <option value="vs_asc">排序：违规帧最早</option>
    </select>
    <input type="text" id="fSearch" placeholder="搜索 source / base / 描述..." />
    <span class="spacer"></span>
    <span class="count-note" id="countNote"></span>
  </section>

  <main class="grid" id="cardGrid"></main>
</div>

<div class="modal-bg" id="modalBg">
  <div class="modal" id="modalBox">
    <div class="modal-head" id="modalHead"></div>
    <div class="modal-body" id="modalBody"></div>
  </div>
</div>

<script id="galleryData" type="application/json">__DATA_JSON__</script>
<script>
const DATA = JSON.parse(document.getElementById('galleryData').textContent);
const QA_KEY = 'adagent_qa_' + DATA.relay_name;
let qaState = {};
try { qaState = JSON.parse(localStorage.getItem(QA_KEY) || '{}'); } catch {}
function saveQa() { try { localStorage.setItem(QA_KEY, JSON.stringify(qaState)); } catch {} }

const TIER_META = {
  hard_0: { label: 'hard_0 (PDM=0)', cls: 'b-hard', color: '#ef4444' },
  nearmiss_lt05: { label: 'nearmiss (<0.5)', cls: 'b-near', color: '#f59e0b' },
  freeze_lt075: { label: 'freeze (<0.75)', cls: 'b-freeze', color: '#38bdf8' },
  yield_ge075: { label: 'yield (≥0.75)', cls: 'b-wave', color: '#94a3b8' },
};

const state = {
  tier: '', wave: '', role: '', city: '', tag: '', qa: '', sort: 'idx_asc', q: '',
  playAll: false, modalIdx: -1, visibleIds: [],
  cardFrame: {}, cardTab: {}, cardPlaying: {},
  modalFrame: 0, modalPlaying: false,
};
DATA.items.forEach(it => { state.cardFrame[it.id] = 0; state.cardTab[it.id] = 'cam'; });

// Header
document.getElementById('hName').textContent = DATA.relay_name;
document.getElementById('hSub').textContent =
  `状态: ${DATA.status} · 阈值: PDM < ${DATA.pdm_threshold} · 累计耗时: ${DATA.elapsed_minutes}m · 生成于 ${DATA.generated_at} · 提示: 点击画面进入四图同步对比，快捷键 ←/→ 切条，Space 播放/暂停`;

// KPIs
const meanAdv = (arr) => {
  const vs = arr.map(x => x.mean_adv).filter(v => v != null);
  return vs.length ? '+' + (vs.reduce((a,b)=>a+b,0)/vs.length).toFixed(3) : '-';
};
const hardItems = DATA.items.filter(x => x.pdm_tier === 'hard_0');
const nearItems = DATA.items.filter(x => x.pdm_tier === 'nearmiss_lt05');
const frzItems = DATA.items.filter(x => x.pdm_tier === 'freeze_lt075');
const kpis = [
  { lbl: '有效唯一轨迹', val: DATA.total, hint: `本轮4h: ${DATA.items.filter(x=>x.session==='4h_075').length} · 切换前: ${DATA.items.filter(x=>x.session==='pre_050').length}`, col: '#e6edf7' },
  { lbl: 'hard_0 (硬碰撞/冲路)', val: hardItems.length, hint: `占比 ${(100*hardItems.length/DATA.total).toFixed(1)}% · 均Adv ${meanAdv(hardItems)}`, col: '#f87171' },
  { lbl: 'nearmiss (<0.5)', val: nearItems.length, hint: `占比 ${(100*nearItems.length/DATA.total).toFixed(1)}% · 均Adv ${meanAdv(nearItems)}`, col: '#fbbf24' },
  { lbl: 'freeze (0.5–0.75)', val: frzItems.length, hint: `占比 ${(100*frzItems.length/DATA.total).toFixed(1)}% · 均Adv ${meanAdv(frzItems)}`, col: '#38bdf8' },
  { lbl: '24帧 & RLFT Ready', val: `${DATA.all_ready}/${DATA.total}`, hint: `24帧合规 ${DATA.all_24f}/${DATA.total} · 13奖励帧/条`, col: '#4ade80' },
  { lbl: '质检标注进度', val: '0/' + DATA.total, hint: '✓0 · ⚠0 · ✕0', col: '#c4b5fd', id: 'kpiQa' },
];
document.getElementById('kpiStrip').innerHTML = kpis.map(k => `
  <div class="kpi" ${k.id ? `id="${k.id}"` : ''}>
    <div class="lbl">${k.lbl}</div>
    <div class="val" style="color:${k.col}">${k.val}</div>
    <div class="hint">${k.hint}</div>
  </div>`).join('');

function updateQaKpi() {
  let keep=0, flag=0, drop=0;
  DATA.items.forEach(it => {
    const s = (qaState[it.id] || {}).status;
    if (s==='keep') keep++; else if (s==='flag') flag++; else if (s==='drop') drop++;
  });
  const el = document.getElementById('kpiQa');
  if (el) {
    el.querySelector('.val').textContent = `${keep+flag+drop}/${DATA.total}`;
    el.querySelector('.hint').textContent = `✓${keep} 保留 · ⚠${flag} 复查 · ✕${drop} 剔除`;
  }
}

// Distribution bar charts
function renderBarCard(title, obj, colorFn) {
  const entries = Object.entries(obj).sort((a,b) => b[1]-a[1]);
  const mx = Math.max(1, ...entries.map(e => e[1]));
  return `<div class="chart-card"><div class="chart-title">${title}</div>${
    entries.map(([k,v]) => `
      <div class="bar-row">
        <div class="bar-lbl" title="${k}">${k}</div>
        <div class="bar-track"><div class="bar-fill" style="width:${(100*v/mx).toFixed(1)}%;background:${colorFn(k)}"></div></div>
        <div class="bar-num">${v} (${(100*v/DATA.total).toFixed(0)}%)</div>
      </div>`).join('')
  }</div>`;
}
document.getElementById('chartsStrip').innerHTML = [
  renderBarCard('PDMS 分桶分布', DATA.tier_counts, k => (TIER_META[k]||{}).color || '#6366f1'),
  renderBarCard('城市分布', DATA.city_counts, () => '#6366f1'),
  renderBarCard('冲突角色分布', DATA.role_counts, () => '#10b981'),
  renderBarCard('道路拓扑分布', DATA.map_counts, () => '#0ea5e9'),
].join('');

// Filter controls
const tierPills = document.getElementById('tierPills');
[['', `全部 (${DATA.total})`], ['hard_0', `hard_0 (${hardItems.length})`], ['nearmiss_lt05', `nearmiss (${nearItems.length})`], ['freeze_lt075', `freeze (${frzItems.length})`]].forEach(([val, txt]) => {
  const b = document.createElement('button');
  b.className = 'pill' + (val === '' ? ' active' : '');
  b.textContent = txt;
  b.onclick = () => {
    state.tier = val;
    tierPills.querySelectorAll('button').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    renderGrid();
  };
  tierPills.appendChild(b);
});
function fillSel(id, values) {
  const sel = document.getElementById(id);
  values.forEach(v => { const o = document.createElement('option'); o.value = v; o.textContent = v; sel.appendChild(o); });
}
fillSel('fWave', [...new Set(DATA.items.map(x => String(x.wave)))].sort().map(w => w));
[...document.getElementById('fWave').options].forEach(o => { if (o.value) o.textContent = `wave_0${o.value}`; });
fillSel('fRole', Object.keys(DATA.role_counts).sort());
fillSel('fCity', Object.keys(DATA.city_counts).sort());

['fWave','fRole','fCity','fTag','fQa','fSort'].forEach(id => {
  document.getElementById(id).onchange = (e) => {
    state[id.slice(1).toLowerCase()] = e.target.value;
    renderGrid();
  };
});
document.getElementById('fSearch').oninput = (e) => { state.q = e.target.value.trim().toLowerCase(); renderGrid(); };
document.getElementById('btnResetFilters').onclick = () => {
  state.tier = state.wave = state.role = state.city = state.tag = state.qa = state.q = '';
  state.sort = 'idx_asc';
  ['fWave','fRole','fCity','fTag','fQa'].forEach(id => document.getElementById(id).value = '');
  document.getElementById('fSort').value = 'idx_asc';
  document.getElementById('fSearch').value = '';
  tierPills.querySelectorAll('button').forEach((x,i) => x.classList.toggle('active', i===0));
  renderGrid();
};
document.getElementById('btnClearQa').onclick = () => {
  if (!confirm('确认清空浏览器中保存的所有人工质检标注吗？')) return;
  qaState = {}; saveQa(); updateQaKpi(); renderGrid();
};
document.getElementById('btnPlayAll').onclick = (e) => {
  state.playAll = !state.playAll;
  e.target.textContent = state.playAll ? '⏸ 暂停全部' : '▶ 播放全部可见';
  e.target.classList.toggle('active', state.playAll);
};
document.getElementById('btnExport').onclick = () => {
  const filtered = getFiltered().filter(it => (qaState[it.id]||{}).status !== 'drop');
  const payload = {
    exported_at: new Date().toISOString(),
    relay_dir: DATA.relay_dir,
    count: filtered.length,
    excluded_dropped_count: getFiltered().length - filtered.length,
    filters: { tier: state.tier, wave: state.wave, role: state.role, city: state.city, tag: state.tag, qa: state.qa, q: state.q },
    rlft_manifests: filtered.map(it => it.manifest_path).filter(Boolean),
    trajectories: filtered.map(it => ({
      idx: it.idx, wave: it.wave, source_token: it.source_token, base_scene_token: it.base_token,
      pdm_score: it.pdm_score, pdm_tier: it.pdm_tier, first_violation_step: it.vstep,
      max_safe_vocab_count: it.max_safe, mean_advantage: it.mean_adv,
      city: it.city_full, conflict_role: it.conflict_role, map_context: it.map_context,
      target_collision_detected: it.target_hit,
      qa_status: (qaState[it.id]||{}).status || 'unreviewed',
      qa_note: (qaState[it.id]||{}).note || '',
      manifest_path: it.manifest_path, scenario_pkl: it.scenario_pkl, rollout_dir: it.rollout_dir,
    })),
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `${DATA.relay_name}_selected_${filtered.length}.json`;
  a.click();
  URL.revokeObjectURL(a.href);
};

// Reward SVG builder
function buildRewardSvg(it, curFidx, big=false) {
  const W = big ? 580 : 400, H = big ? 92 : 52;
  const padL = 22, padR = 6, padT = 6, padB = 12;
  const pw = W - padL - padR, ph = H - padT - padB;
  const rc = it.reward_curve || [];
  if (!rc.length) return `<svg class="rew-svg" viewBox="0 0 ${W} ${H}"><text x="${W/2}" y="${H/2}" fill="#64748b" font-size="10" text-anchor="middle">无奖励曲线</text></svg>`;
  const xOf = f => padL + (f / 15) * pw;
  const yOf = v => padT + (1 - Math.max(0, Math.min(1, v))) * ph;
  const maxPts = rc.map(p => `${xOf(p.f).toFixed(1)},${yOf(p.max).toFixed(1)}`).join(' ');
  const actPts = rc.map(p => `${xOf(p.f).toFixed(1)},${yOf(p.act).toFixed(1)}`).join(' ');
  const polyPts = rc.map(p => `${xOf(p.f).toFixed(1)},${yOf(p.max).toFixed(1)}`).concat(
    [...rc].reverse().map(p => `${xOf(p.f).toFixed(1)},${yOf(p.act).toFixed(1)}`)
  ).join(' ');
  const vline = it.vstep != null ? `<line x1="${xOf(it.vstep).toFixed(1)}" y1="${padT}" x2="${xOf(it.vstep).toFixed(1)}" y2="${H-padB}" stroke="#ef4444" stroke-dasharray="3,2" stroke-width="1.3"/>` : '';
  const curX = xOf(curFidx).toFixed(1);
  return `<svg class="rew-svg" style="height:${H}px" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
    <line x1="${padL}" y1="${yOf(1)}" x2="${W-padR}" y2="${yOf(1)}" stroke="#1e293b" stroke-width=".7"/>
    <line x1="${padL}" y1="${yOf(0.5)}" x2="${W-padR}" y2="${yOf(0.5)}" stroke="#1e293b" stroke-dasharray="2,3" stroke-width=".7"/>
    <line x1="${padL}" y1="${yOf(0)}" x2="${W-padR}" y2="${yOf(0)}" stroke="#1e293b" stroke-width=".7"/>
    <text x="2" y="${yOf(1)+3}" fill="#64748b" font-size="8">1.0</text>
    <text x="2" y="${yOf(0.5)+3}" fill="#64748b" font-size="8">0.5</text>
    <text x="2" y="${yOf(0)+3}" fill="#64748b" font-size="8">0.0</text>
    <polygon points="${polyPts}" fill="rgba(52,211,153,0.16)"/>
    <polyline points="${maxPts}" fill="none" stroke="#34d399" stroke-width="1.7"/>
    <polyline points="${actPts}" fill="none" stroke="#fb923c" stroke-width="1.7"/>
    ${vline}
    <line class="rew-cursor" x1="${curX}" y1="${padT}" x2="${curX}" y2="${H-padB}" stroke="#818cf8" stroke-width="1.5"/>
    <text x="${xOf(3)}" y="${H-2}" fill="#64748b" font-size="7.5" text-anchor="middle">f3</text>
    <text x="${xOf(9)}" y="${H-2}" fill="#64748b" font-size="7.5" text-anchor="middle">f9</text>
    <text x="${xOf(15)}" y="${H-2}" fill="#64748b" font-size="7.5" text-anchor="middle">f15</text>
  </svg>`;
}

// 2D Closed-loop BEV Canvas renderer (+x forward = UP, +y left = LEFT)
function drawBev(canvas, it, frameIdx) {
  const rep = it.bev_replay;
  if (!canvas || !rep || !rep.f || !rep.f.length) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cw = canvas.clientWidth || 440;
  const ch = canvas.clientHeight || 256;
  if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
    canvas.width = Math.round(cw * dpr);
    canvas.height = Math.round(ch * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#070b13';
  ctx.fillRect(0, 0, cw, ch);

  const f = Math.max(0, Math.min(rep.f.length - 1, frameIdx));
  const scale = Math.min(cw, ch) / rep.span;
  // Map ego0-local (x forward -> screen up, y left -> screen left)
  const sx = (x, y) => cw * 0.5 - (y - rep.cy) * scale;
  const sy = (x, y) => ch * 0.5 - (x - rep.cx) * scale;

  // Grid (10m)
  ctx.strokeStyle = 'rgba(148,163,184,0.09)';
  ctx.lineWidth = 1;
  const step = 10;
  const xMin = Math.floor((rep.cx - rep.span) / step) * step;
  const xMax = Math.ceil((rep.cx + rep.span) / step) * step;
  const yMin = Math.floor((rep.cy - rep.span) / step) * step;
  const yMax = Math.ceil((rep.cy + rep.span) / step) * step;
  ctx.beginPath();
  for (let gx = xMin; gx <= xMax; gx += step) {
    const py = sy(gx, rep.cy); ctx.moveTo(0, py); ctx.lineTo(cw, py);
  }
  for (let gy = yMin; gy <= yMax; gy += step) {
    const px = sx(rep.cx, gy); ctx.moveTo(px, 0); ctx.lineTo(px, ch);
  }
  ctx.stroke();

  // Trails (full dashed + elapsed solid)
  function drawTrail(pts, colFaint, colSolid) {
    ctx.strokeStyle = colFaint; ctx.lineWidth = 1.6; ctx.setLineDash([4, 3]);
    ctx.beginPath();
    let started = false;
    pts.forEach(p => {
      if (!p) { started = false; return; }
      const px = sx(p[0], p[1]), py = sy(p[0], p[1]);
      if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
    });
    ctx.stroke(); ctx.setLineDash([]);

    ctx.strokeStyle = colSolid; ctx.lineWidth = 2.4;
    ctx.beginPath(); started = false;
    for (let i = 0; i <= f && i < pts.length; i++) {
      const p = pts[i]; if (!p) { started = false; continue; }
      const px = sx(p[0], p[1]), py = sy(p[0], p[1]);
      if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
    }
    ctx.stroke();
  }
  drawTrail(rep.et, 'rgba(56,189,248,0.28)', '#38bdf8');
  drawTrail(rep.tt, 'rgba(239,68,68,0.28)', '#ef4444');

  // Violation marker on ego trail
  if (it.vstep != null) {
    const vi = Math.max(0, Math.min(rep.et.length - 1, Math.round(it.vstep)));
    const vp = rep.et[vi];
    if (vp) {
      ctx.strokeStyle = '#fca5a5'; ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.arc(sx(vp[0], vp[1]), sy(vp[0], vp[1]), 8, 0, Math.PI * 2); ctx.stroke();
    }
  }

  function drawBox(x, y, l, w, yaw, fill, stroke, arrow=false) {
    ctx.save();
    ctx.translate(sx(x, y), sy(x, y));
    // In screen coords: +x (yaw=0) points UP (0, -1); +y (yaw=pi/2) points LEFT (-1, 0) -> rotate(-yaw)
    ctx.rotate(-yaw);
    const pw = w * scale, pl = l * scale;
    ctx.fillStyle = fill; ctx.strokeStyle = stroke; ctx.lineWidth = 1.5;
    ctx.fillRect(-pw/2, -pl/2, pw, pl);
    ctx.strokeRect(-pw/2, -pl/2, pw, pl);
    if (arrow) {
      ctx.fillStyle = stroke;
      ctx.beginPath();
      ctx.moveTo(0, -pl/2 - 1);
      ctx.lineTo(-Math.min(4.5, pw*0.35), -pl/2 + Math.min(7, pl*0.35));
      ctx.lineTo(Math.min(4.5, pw*0.35), -pl/2 + Math.min(7, pl*0.35));
      ctx.closePath(); ctx.fill();
    }
    ctx.restore();
  }

  const fd = rep.f[f];
  // Other traffic
  (fd.o || []).forEach(o => {
    const isVeh = o[5] === 1;
    drawBox(o[0], o[1], o[2], o[3], o[4],
      isVeh ? 'rgba(148,163,184,0.28)' : 'rgba(250,204,21,0.25)',
      isVeh ? '#64748b' : '#ca8a04', false);
  });
  // Synthetic attacker (crimson)
  if (fd.t) {
    drawBox(fd.t[0], fd.t[1], fd.t[2], fd.t[3], fd.t[4], 'rgba(239,68,68,0.48)', '#f87171', true);
  }
  // Ego vehicle (rear-axle offset +1.46m forward along yaw)
  const [ex, ey, eyaw] = fd.e;
  const ecx = ex + 1.46 * Math.cos(eyaw), ecy = ey + 1.46 * Math.sin(eyaw);
  const isViol = it.vstep != null && f >= Math.round(it.vstep);
  drawBox(ecx, ecy, 5.18, 2.30, eyaw,
    isViol ? 'rgba(251,146,60,0.55)' : 'rgba(56,189,248,0.45)',
    isViol ? '#fde047' : '#7dd3fc', true);

  // Scale bar & legend
  ctx.fillStyle = 'rgba(148,163,184,0.75)';
  ctx.font = '10px ui-monospace, monospace';
  const barPx = 10 * scale;
  ctx.fillRect(10, ch - 14, barPx, 2);
  ctx.fillText('10m', 10, ch - 18);
  ctx.fillStyle = '#7dd3fc'; ctx.fillText('■ 自车(VADv2)', cw - 158, ch - 10);
  ctx.fillStyle = '#f87171'; ctx.fillText('■ 攻击车', cw - 68, ch - 10);
}

function getFiltered() {
  let arr = DATA.items.filter(it => {
    if (state.tier && it.pdm_tier !== state.tier) return false;
    if (state.wave && String(it.wave) !== state.wave) return false;
    if (state.role && it.conflict_role !== state.role) return false;
    if (state.city && it.city !== state.city) return false;
    if (state.tag === 'target_hit' && it.target_hit !== true) return false;
    if (state.tag === 'no_hit_hard' && !(it.pdm_tier === 'hard_0' && it.target_hit === false)) return false;
    if (state.tag === 'a1' && it.attempt !== 1) return false;
    if (state.tag === 'speedup' && !it.ego_speedup) return false;
    if (state.tag === 'autosnap' && !it.auto_snap) return false;
    if (state.tag === 'narrow' && !(it.max_safe < 300)) return false;
    if (state.tag === '4h_075' && it.session !== '4h_075') return false;
    const qs = (qaState[it.id] || {}).status || 'unreviewed';
    if (state.qa && qs !== state.qa) return false;
    if (state.q) {
      const hay = `${it.source_token} ${it.base_token} ${it.city_full} ${it.conflict_role} ${it.map_context} ${it.t1_summary} ${it.t5_reason} ${(qaState[it.id]||{}).note||''}`.toLowerCase();
      if (!hay.includes(state.q)) return false;
    }
    return true;
  });
  const cmp = {
    idx_asc: (a,b) => a.idx - b.idx,
    pdm_asc: (a,b) => a.pdm_score - b.pdm_score || a.idx - b.idx,
    pdm_desc: (a,b) => b.pdm_score - a.pdm_score || a.idx - b.idx,
    adv_desc: (a,b) => (b.mean_adv ?? -9) - (a.mean_adv ?? -9),
    safe_asc: (a,b) => a.max_safe - b.max_safe,
    safe_desc: (a,b) => b.max_safe - a.max_safe,
    vs_asc: (a,b) => (a.vstep ?? 99) - (b.vstep ?? 99) || a.pdm_score - b.pdm_score,
  }[state.sort] || ((a,b) => a.idx - b.idx);
  return arr.sort(cmp);
}

const byId = Object.fromEntries(DATA.items.map(it => [it.id, it]));
const fmtSub = v => (v == null ? '-' : Number(v).toFixed(2));
const esc = s => String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');

function updateCardFrame(id, pos) {
  const it = byId[id]; if (!it) return;
  const maxPos = Math.max(0, (it.frame_indices.length || 16) - 1);
  const p = ((pos % (maxPos + 1)) + (maxPos + 1)) % (maxPos + 1);
  state.cardFrame[id] = p;
  const card = document.querySelector(`.card[data-id="${id}"]`);
  if (!card) return;
  const fidx = it.frame_indices[p] ?? p;
  const tab = state.cardTab[id] || 'cam';
  const img = card.querySelector('.stage-img');
  const cvs = card.querySelector('.stage-cvs');
  const vid = card.querySelector('.stage-vid');
  const hud = card.querySelector('.frame-hud');
  const range = card.querySelector('.frame-range');
  const ftxt = card.querySelector('.ftxt');
  if (range) range.value = p;
  const tSec = (fidx * 0.5).toFixed(1);
  const isViol = it.vstep != null && fidx >= Math.round(it.vstep);
  if (ftxt) ftxt.textContent = `f${String(fidx).padStart(2,'0')} · ${tSec}s`;
  if (vid && tab !== 'mp4') { vid.pause(); vid.style.display = 'none'; }
  if (tab === 'cam' && img) {
    img.style.display = 'block'; cvs.style.display = 'none';
    if (it.cam_frames[p]) img.src = it.cam_frames[p];
    hud.style.display = 'block';
    hud.textContent = `CAM_F0 · f${fidx}/15 (${tSec}s)` + (isViol ? ' · ⚠ 违规后' : '');
    hud.classList.toggle('viol', isViol);
  } else if (tab === 'mp4' && vid) {
    img.style.display = 'none'; cvs.style.display = 'none';
    vid.style.display = 'block';
    if (vid.getAttribute('src') !== it.mp4_rel) vid.setAttribute('src', it.mp4_rel || '');
    hud.style.display = 'none';
  } else if (tab === 'bev2d' && cvs) {
    img.style.display = 'none'; cvs.style.display = 'block';
    drawBev(cvs, it, fidx);
    hud.style.display = 'block';
    hud.textContent = `闭环 BEV · f${fidx}/15 (${tSec}s)` + (isViol ? ' · ⚠ 违规后' : '');
    hud.classList.toggle('viol', isViol);
  } else if (tab === 't5' && img) {
    img.style.display = 'block'; cvs.style.display = 'none';
    img.src = it.t5_bev || '';
    hud.style.display = 'block';
    hud.textContent = `编辑后 BEV (${it.t5_cand || 'overview'})`;
    hud.classList.remove('viol');
  } else if (tab === 't1' && img) {
    img.style.display = 'block'; cvs.style.display = 'none';
    img.src = DATA.source_bevs[it.source_token] || '';
    hud.style.display = 'block';
    hud.textContent = `源故障 BEV (${it.source_token.slice(0,8)}, vs=${it.t1_vstep ?? '-'})`;
    hud.classList.remove('viol');
  }
  const cur = card.querySelector('.rew-cursor');
  if (cur) {
    const x = 22 + (fidx / 15) * (400 - 22 - 6);
    cur.setAttribute('x1', x.toFixed(1));
    cur.setAttribute('x2', x.toFixed(1));
  }
}

function setQa(id, status) {
  const cur = qaState[id] || {};
  cur.status = (cur.status === status) ? undefined : status;
  if (!cur.status && !cur.note) delete qaState[id]; else qaState[id] = cur;
  saveQa(); updateQaKpi();
  const card = document.querySelector(`.card[data-id="${id}"]`);
  if (card) {
    card.classList.remove('qa-keep','qa-flag','qa-drop');
    if (cur.status) card.classList.add('qa-' + cur.status);
    card.querySelectorAll('.qa-btn').forEach(b => {
      const s = b.dataset.qa;
      b.classList.toggle('sel-' + s, cur.status === s);
    });
  }
}

function renderGrid() {
  const list = getFiltered();
  state.visibleIds = list.map(x => x.id);
  document.getElementById('countNote').textContent = `显示 ${list.length} / ${DATA.total} 条`;
  const grid = document.getElementById('cardGrid');
  if (!list.length) {
    grid.innerHTML = `<div style="grid-column:1/-1;text-align:center;color:var(--muted);padding:60px 0;">没有匹配当前筛选条件的轨迹。</div>`;
    return;
  }
  grid.innerHTML = list.map(it => {
    const tm = TIER_META[it.pdm_tier] || TIER_META.yield_ge075;
    const qs = (qaState[it.id] || {}).status;
    const p = state.cardFrame[it.id] || 0;
    const fidx = it.frame_indices[p] ?? p;
    const maxPos = Math.max(0, (it.frame_indices.length || 16) - 1);
    const tab = state.cardTab[it.id] || 'cam';
    const warnBadges = it.warnings.map(w => `<span class="badge b-warn">⚠ ${w}</span>`).join('');
    return `
    <article class="card ${qs ? 'qa-'+qs : ''}" data-id="${it.id}">
      <div class="card-head">
        <span class="idx-tag">#${String(it.idx).padStart(2,'0')}</span>
        <span class="badge b-wave">w${it.wave}</span>
        <span class="badge ${tm.cls}">PDM ${it.pdm_score.toFixed(3)}</span>
        <span class="tok" title="src=${it.source_token} | base=${it.base_token}">${it.source_token.slice(0,8)} / ${it.base_token.slice(0,8)}</span>
        ${it.branch_id ? `<span class="badge b-feat">${esc(it.branch_id)}</span>` : ''}
        ${it.attempt ? `<span class="badge b-feat">a${it.attempt}</span>` : ''}
        ${it.vstep != null ? `<span class="badge b-wave">vs=${it.vstep}</span>` : ''}
        ${it.target_hit ? `<span class="badge b-hit">撞击目标车</span>` : ''}
        ${it.ego_speedup ? `<span class="badge b-feat">提速</span>` : ''}
        ${warnBadges}
      </div>
      <div class="view-tabs">
        <button data-tab="cam" class="${tab==='cam'?'active':''}">前视 3DGS</button>
        <button data-tab="bev2d" class="${tab==='bev2d'?'active':''}">闭环 BEV 动画</button>
        ${it.mp4_rel ? `<button data-tab="mp4" class="${tab==='mp4'?'active':''}">全景8路视频</button>` : ''}
        <button data-tab="t5" class="${tab==='t5'?'active':''}">编辑 BEV</button>
        <button data-tab="t1" class="${tab==='t1'?'active':''}">源故障 BEV</button>
      </div>
      <div class="stage" data-open="${it.id}">
        <img class="stage-img" alt="frame" />
        <canvas class="stage-cvs" style="display:none"></canvas>
        <video class="stage-vid" controls loop muted playsinline preload="metadata" style="display:none;max-width:100%;max-height:100%;" onclick="event.stopPropagation()"></video>
        <div class="frame-hud"></div>
        <div class="hud-right">${it.city} · ${it.conflict_role}</div>
      </div>
      <div class="scrubber">
        <button class="btn-play">${state.cardPlaying[it.id] ? '⏸' : '▶ 播放'}</button>
        <input class="frame-range" type="range" min="0" max="${maxPos}" value="${p}" />
        <span class="ftxt">f${String(fidx).padStart(2,'0')} · ${(fidx*0.5).toFixed(1)}s</span>
      </div>
      <div class="card-body">
        <div class="metrics-row">
          <div class="m-cell"><div class="ml">NC / DAC</div><div class="mv">${fmtSub(it.nc)} / ${fmtSub(it.dac)}</div></div>
          <div class="m-cell"><div class="ml">TTC / EP</div><div class="mv">${fmtSub(it.ttc)} / ${fmtSub(it.ep)}</div></div>
          <div class="m-cell"><div class="ml">安全候选(最优帧)</div><div class="mv" style="color:${it.max_safe<300?'#fbbf24':'#e6edf7'}">${it.max_safe.toLocaleString()}</div></div>
          <div class="m-cell"><div class="ml">帧均 Adv (峰值)</div><div class="mv" style="color:#4ade80">${it.mean_adv!=null?'+'+it.mean_adv.toFixed(3):'-'} <span style="color:var(--muted);font-weight:400">(${it.peak_adv!=null?'+'+it.peak_adv.toFixed(2):'-'})</span></div></div>
        </div>
        <div class="rew-wrap">
          <div class="rew-cap">
            <span>8192-vocab 奖励 · <span style="color:#34d399">━ max(${it.mean_max ?? '-'})</span> <span style="color:#fb923c">━ actual(${it.mean_act ?? '-'})</span></span>
            <span>${it.map_context} · ${it.t1_class || 'car'}</span>
          </div>
          ${buildRewardSvg(it, fidx, false)}
        </div>
        <div class="summary-txt" title="${esc(it.t1_summary)}"><b>源故障：</b>${esc(it.t1_summary) || '-'}</div>
      </div>
      <div class="card-foot">
        <button class="qa-btn ${qs==='keep'?'sel-keep':''}" data-qa="keep">✓ 保留</button>
        <button class="qa-btn ${qs==='flag'?'sel-flag':''}" data-qa="flag">⚠ 复查</button>
        <button class="qa-btn ${qs==='drop'?'sel-drop':''}" data-qa="drop">✕ 剔除</button>
        <span class="spacer"></span>
        ${it.mp4_rel ? `<a href="${it.mp4_rel}" target="_blank" style="font-size:11px;margin-right:4px;" title="需通过 http.server 打开或在本地同级目录查看">原MP4</a>` : ''}
        <button class="btn-detail">四图详情</button>
      </div>
    </article>`;
  }).join('');

  grid.querySelectorAll('.card').forEach(card => {
    const id = card.dataset.id;
    updateCardFrame(id, state.cardFrame[id] || 0);
    card.querySelectorAll('.view-tabs button').forEach(btn => {
      btn.onclick = () => {
        state.cardTab[id] = btn.dataset.tab;
        card.querySelectorAll('.view-tabs button').forEach(x => x.classList.toggle('active', x===btn));
        updateCardFrame(id, state.cardFrame[id] || 0);
      };
    });
    card.querySelector('.frame-range').oninput = (e) => {
      state.cardPlaying[id] = false;
      card.querySelector('.btn-play').textContent = '▶ 播放';
      updateCardFrame(id, Number(e.target.value));
    };
    card.querySelector('.btn-play').onclick = (e) => {
      state.cardPlaying[id] = !state.cardPlaying[id];
      e.target.textContent = state.cardPlaying[id] ? '⏸' : '▶ 播放';
      if (state.cardPlaying[id] && state.cardTab[id] !== 'cam' && state.cardTab[id] !== 'bev2d') {
        state.cardTab[id] = 'cam';
        card.querySelectorAll('.view-tabs button').forEach(x => x.classList.toggle('active', x.dataset.tab==='cam'));
      }
    };
    card.querySelectorAll('.qa-btn').forEach(btn => {
      btn.onclick = () => setQa(id, btn.dataset.qa);
    });
    card.querySelector('.stage').onclick = () => openModal(id);
    card.querySelector('.btn-detail').onclick = () => openModal(id);
  });
}

// Detail modal
const modalBg = document.getElementById('modalBg');
function openModal(id) {
  const pos = state.visibleIds.indexOf(id);
  state.modalIdx = pos >= 0 ? pos : 0;
  state.modalFrame = state.cardFrame[id] || 0;
  state.modalPlaying = true;
  renderModal();
  modalBg.classList.add('open');
}
function closeModal() {
  state.modalPlaying = false;
  modalBg.classList.remove('open');
}
modalBg.onclick = (e) => { if (e.target === modalBg) closeModal(); };

function updateModalFrame(pos) {
  const id = state.visibleIds[state.modalIdx];
  const it = byId[id]; if (!it) return;
  const maxPos = Math.max(0, (it.frame_indices.length || 16) - 1);
  const p = ((pos % (maxPos + 1)) + (maxPos + 1)) % (maxPos + 1);
  state.modalFrame = p;
  const fidx = it.frame_indices[p] ?? p;
  const tSec = (fidx * 0.5).toFixed(1);
  const isViol = it.vstep != null && fidx >= Math.round(it.vstep);
  const mImg = document.getElementById('mCamImg');
  const mCvs = document.getElementById('mBevCvs');
  const mRng = document.getElementById('mRange');
  const mTxt = document.getElementById('mFtxt');
  const mHud = document.getElementById('mHud');
  if (mImg && it.cam_frames[p]) mImg.src = it.cam_frames[p];
  if (mCvs) drawBev(mCvs, it, fidx);
  if (mRng) mRng.value = p;
  const rpt = (it.reward_curve || []).find(c => c.f === fidx);
  const rInfo = rpt ? ` · act=${rpt.act} / max=${rpt.max} (adv=+${rpt.adv}, safe=${rpt.safe})` : '';
  if (mTxt) mTxt.textContent = `f${String(fidx).padStart(2,'0')}/15 · ${tSec}s${rInfo}`;
  if (mHud) {
    mHud.textContent = `f${fidx}/15 (${tSec}s)` + (isViol ? ' · ⚠ 违规后' : '');
    mHud.classList.toggle('viol', isViol);
  }
  const cur = document.querySelector('#modalBody .rew-cursor');
  if (cur) {
    const x = 22 + (fidx / 15) * (580 - 22 - 6);
    cur.setAttribute('x1', x.toFixed(1));
    cur.setAttribute('x2', x.toFixed(1));
  }
}

function renderModal() {
  const id = state.visibleIds[state.modalIdx];
  const it = byId[id]; if (!it) return;
  const tm = TIER_META[it.pdm_tier] || TIER_META.yield_ge075;
  const curQa = qaState[it.id] || {};
  const maxPos = Math.max(0, (it.frame_indices.length || 16) - 1);

  document.getElementById('modalHead').innerHTML = `
    <button id="mPrev">← 上一条</button>
    <button id="mNext">下一条 →</button>
    <span class="idx-tag">#${String(it.idx).padStart(2,'0')} (${state.modalIdx+1}/${state.visibleIds.length})</span>
    <span class="badge b-wave">wave_0${it.wave}</span>
    <span class="badge ${tm.cls}">${tm.label} · ${it.pdm_score.toFixed(4)}</span>
    <span class="tok">${it.source_token} / ${it.base_token}</span>
    ${it.branch_id ? `<span class="badge b-feat">${esc(it.branch_id)}</span>` : ''}
    ${it.target_hit ? `<span class="badge b-hit">直接撞击目标车</span>` : ''}
    ${it.warnings.map(w => `<span class="badge b-warn">⚠ ${w}</span>`).join('')}
    <span class="spacer"></span>
    <button class="qa-btn ${curQa.status==='keep'?'sel-keep':''}" data-mqa="keep">✓ 保留</button>
    <button class="qa-btn ${curQa.status==='flag'?'sel-flag':''}" data-mqa="flag">⚠ 复查</button>
    <button class="qa-btn ${curQa.status==='drop'?'sel-drop':''}" data-mqa="drop">✕ 剔除</button>
    <button id="mClose">✕ 关闭 (Esc)</button>
  `;

  document.getElementById('modalBody').innerHTML = `
    <div class="scrubber" style="border-radius:8px;border:1px solid var(--border);">
      <button id="mPlay">${state.modalPlaying ? '⏸ 暂停' : '▶ 播放'}</button>
      <input id="mRange" type="range" min="0" max="${maxPos}" value="${state.modalFrame}" />
      <span id="mFtxt" style="font-family:ui-monospace,monospace;font-size:11.5px;color:#cbd5e1;min-width:290px;text-align:right;"></span>
    </div>
    <div class="modal-grid-top">
      <div class="box">
        <div class="box-title">
          <span>3DGS 闭环前视 (CAM_F0 · 16帧)</span>
          ${it.mp4_rel ? `<a href="${it.mp4_rel}" target="_blank">打开原始高清 MP4 ↗</a>` : ''}
        </div>
        <div class="box-media">
          <img id="mCamImg" alt="cam" />
          <div class="frame-hud" id="mHud"></div>
        </div>
      </div>
      <div class="box">
        <div class="box-title">
          <span>闭环 2D BEV 轨迹回放 (annotations.pkl 实测)</span>
          <span style="color:var(--muted);font-weight:400">↑ 车头朝向(f0) · 红圈=首次违规帧</span>
        </div>
        <div class="box-media"><canvas id="mBevCvs"></canvas></div>
      </div>
    </div>
    <div class="rew-wrap" style="padding:8px 12px;">
      <div class="rew-cap" style="font-size:11px;">
        <span><b>8192-vocab 逐帧奖励曲线 (f3–f15)</b> · <span style="color:#34d399">━ 词表最优 max (均 ${it.mean_max ?? '-'})</span> · <span style="color:#fb923c">━ VADv2 实选 actual (均 ${it.mean_act ?? '-'})</span> · 阴影 = Advantage (均 +${it.mean_adv ?? '-'}, 峰 +${it.peak_adv ?? '-'})</span>
        <span>最优帧安全候选数: <b>${it.max_safe.toLocaleString()}</b></span>
      </div>
      ${buildRewardSvg(it, it.frame_indices[state.modalFrame] ?? 0, true)}
    </div>
    <div class="modal-grid-bev">
      <div class="box">
        <div class="box-title"><span>源故障 BEV (Tool 01 · ${it.source_token.slice(0,12)})</span><span>源违规帧 vs=${it.t1_vstep ?? '-'}</span></div>
        <div class="box-media" style="height:280px;"><img src="${DATA.source_bevs[it.source_token] || ''}" alt="t1_bev" /></div>
      </div>
      <div class="box">
        <div class="box-title"><span>编辑后 BEV 检验图 (Tool 05 · ${it.t5_cand || 'overview'})</span><span>attempt=a${it.attempt} · init_v=${it.init_speed ?? '-'} m/s (自车原速 ${it.ego_rec_speed ?? '-'})</span></div>
        <div class="box-media" style="height:280px;"><img src="${it.t5_bev || ''}" alt="t5_bev" /></div>
      </div>
    </div>
    <div class="kv-grid">
      <div class="kv"><div class="k">子指标 (NC / DAC / TTC / EP)</div><div><b>${fmtSub(it.nc)} / ${fmtSub(it.dac)} / ${fmtSub(it.ttc)} / ${fmtSub(it.ep)}</b> · tag: ${it.outcome_tag || '-'}</div></div>
      <div class="kv"><div class="k">场景属性</div><div>${it.city_full} · ${it.conflict_role} · ${it.map_context} · 源长度 ${it.log_length} 帧 · RLFT ${it.rlft_status} (thr&lt;${it.rlft_max_pdm})</div></div>
      <div class="kv"><div class="k">源故障脚本 (Tool 01)</div><div>${esc(it.t1_summary) || '-'}</div></div>
      <div class="kv"><div class="k">编辑提交理由 (Tool 05)</div><div style="font-size:11px;color:#cbd5e1;">${esc(it.t5_reason) || '-'}</div></div>
    </div>
    <div>
      <div style="font-size:11px;color:var(--muted);margin-bottom:3px;">人工质检备注（自动保存到本地浏览器 localStorage）：</div>
      <textarea class="note-box" id="mNote" placeholder="例如：3DGS渲染清晰、切入合理 / 远处轻微鬼影 / 走廊太窄...">${esc(curQa.note)}</textarea>
    </div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;">
      <div><div style="font-size:10.5px;color:var(--muted);margin-bottom:2px;">RLFT manifest_path</div><div class="mono-path">${it.manifest_path}</div></div>
      <div><div style="font-size:10.5px;color:var(--muted);margin-bottom:2px;">scenario_pkl</div><div class="mono-path">${it.scenario_pkl}</div></div>
    </div>
  `;

  document.getElementById('mClose').onclick = closeModal;
  document.getElementById('mPrev').onclick = () => { state.modalIdx = (state.modalIdx - 1 + state.visibleIds.length) % state.visibleIds.length; state.modalFrame = 0; renderModal(); };
  document.getElementById('mNext').onclick = () => { state.modalIdx = (state.modalIdx + 1) % state.visibleIds.length; state.modalFrame = 0; renderModal(); };
  document.getElementById('mPlay').onclick = (e) => { state.modalPlaying = !state.modalPlaying; e.target.textContent = state.modalPlaying ? '⏸ 暂停' : '▶ 播放'; };
  document.getElementById('mRange').oninput = (e) => { state.modalPlaying = false; document.getElementById('mPlay').textContent = '▶ 播放'; updateModalFrame(Number(e.target.value)); };
  document.querySelectorAll('[data-mqa]').forEach(b => {
    b.onclick = () => { setQa(it.id, b.dataset.mqa); renderModal(); };
  });
  document.getElementById('mNote').oninput = (e) => {
    const cur = qaState[it.id] || {};
    cur.note = e.target.value;
    if (!cur.status && !cur.note) delete qaState[it.id]; else qaState[it.id] = cur;
    saveQa();
  };
  requestAnimationFrame(() => updateModalFrame(state.modalFrame));
}

// Keyboard shortcuts
document.addEventListener('keydown', (e) => {
  if (!modalBg.classList.contains('open')) return;
  if (e.target && (e.target.tagName === 'TEXTAREA' || e.target.tagName === 'INPUT')) return;
  if (e.key === 'Escape') closeModal();
  else if (e.key === 'ArrowLeft') document.getElementById('mPrev').click();
  else if (e.key === 'ArrowRight') document.getElementById('mNext').click();
  else if (e.key === ' ') { e.preventDefault(); document.getElementById('mPlay').click(); }
});

// Shared 2.5 Hz playback loop (matches 2 Hz native simulation slightly sped up)
setInterval(() => {
  if (modalBg.classList.contains('open')) {
    if (state.modalPlaying) updateModalFrame(state.modalFrame + 1);
    return;
  }
  state.visibleIds.forEach(id => {
    if (state.playAll || state.cardPlaying[id]) {
      const tab = state.cardTab[id] || 'cam';
      if (tab === 'cam' || tab === 'bev2d') {
        updateCardFrame(id, (state.cardFrame[id] || 0) + 1);
      }
    }
  });
}, 380);

updateQaKpi();
renderGrid();
</script>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Export interactive HTML QA gallery for a relay run.")
    parser.add_argument("--relay-dir", default=str(DEFAULT_RELAY_DIR), help="Relay output directory.")
    parser.add_argument("--out-dir", default=None, help="Output gallery directory (default: <relay-dir>/gallery).")
    parser.add_argument("--cam-width", type=int, default=448, help="Max width in px for embedded CAM_F0 JPEGs.")
    parser.add_argument("--cam-quality", type=int, default=60, help="JPEG quality for embedded CAM_F0 frames.")
    parser.add_argument("--bev-width", type=int, default=760, help="Max width in px for embedded Tool 05 BEV PNGs.")
    parser.add_argument("--keyframes-only", action="store_true", help="Embed only 5-6 keyframes per scene for a smaller HTML.")
    args = parser.parse_args()

    relay_dir = Path(args.relay_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (relay_dir / "gallery")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building interactive gallery from {relay_dir} -> {out_dir} ...", flush=True)
    data = build_gallery_data(
        relay_dir,
        out_dir,
        cam_width=args.cam_width,
        cam_quality=args.cam_quality,
        bev_width=args.bev_width,
        include_all_frames=not args.keyframes_only,
    )
    payload_json = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__RELAY_NAME__", data["relay_name"]).replace("__DATA_JSON__", payload_json)
    out_html = out_dir / "index.html"
    out_html.write_text(html, encoding="utf-8")
    size_mb = out_html.stat().st_size / (1024 * 1024)
    print(f"DONE: {out_html} ({size_mb:.2f} MB, {data['total']} trajectories, {len(data['source_bevs'])} source BEVs)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
