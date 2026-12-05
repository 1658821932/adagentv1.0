"""Tool 04: Dual-BEV imitation planner with 3DGS recorded-trajectory constraint and zero fallback."""
from __future__ import annotations

import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from mcp_servers.scene_editing.adapter.schemas import AttackInput
from common.baseline_sim import read_baseline_pdm_score, resolve_baseline_frames_path
from common.scene_pool import get_pdm_failure_threshold
from .schemas import Input, Output

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STRUCTURE_SCRIPT = PROJECT_ROOT / "tools/tool01_failure_analyzer/structure_facts.py"
RECORDS_ROOT = PROJECT_ROOT / "logs/tool04_edit_planner"
EVAL_WINDOW_S = (1.5, 7.5)
GIS_TIMEOUT_S = 180


def _gis_python() -> str | None:
    for rel in ("environments/simengine/bin/python", "environments/algengine/bin/python"):
        cand = PROJECT_ROOT / rel
        if cand.is_file():
            return str(cand)
    return None


def _render_retrieved_bev(frames_path: Path, run_dir: Path, sample_root: Path | None = None) -> dict:
    interpreter = _gis_python()
    if interpreter is None:
        return {"ok": False, "reason": "GIS/simulator Python interpreter is not available to render retrieved BEV."}
    out_bev = run_dir / "retrieved_bev.png"
    out_traj = run_dir / "retrieved_trajectories.json"
    try:
        completed = subprocess.run(
            [
                interpreter, str(STRUCTURE_SCRIPT),
                "--frames-json", str(frames_path),
                "--out-bev", str(out_bev),
                "--out-traj", str(out_traj),
                "--margin-m", "35.0",
                "--max-frames", "16",
                "--highlight-placeable-lanes",
                *(["--sample-root", str(sample_root)] if sample_root is not None else []),
            ],
            capture_output=True, text=True, timeout=GIS_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"ok": False, "reason": f"retrieved BEV renderer failed ({type(error).__name__})"}
    if completed.returncode != 0 or not completed.stdout.strip():
        detail = (completed.stderr or completed.stdout or "").strip()[-300:]
        return {"ok": False, "reason": f"retrieved BEV renderer exited {completed.returncode}: {detail}"}
    try:
        payload = json.loads(completed.stdout)
    except ValueError:
        return {"ok": False, "reason": "retrieved BEV renderer produced invalid JSON"}
    if payload.get("status") != "ok":
        return {"ok": False, "reason": str(payload.get("reason") or "retrieved BEV rendering failed")}
    return {"ok": True, **payload}


def _map_xy_to_local(frames_path: Path, xy: list[float] | None) -> list[float] | None:
    """Convert E0-relative (dx_east, dy_north) from Figure 2 axes into Tool 05 E0-heading local (x_m, y_m)."""
    if not (isinstance(xy, list) and len(xy) == 2 and all(isinstance(v, (int, float)) for v in xy)):
        return None
    try:
        import math
        frames = json.loads(frames_path.read_text())
        m = frames[0]["ego2global"]
        dx, dy = float(xy[0]), float(xy[1])
        # If caller/VLM supplied absolute UTM coords by mistake, subtract E0 origin
        x0, y0 = float(m[0][3]), float(m[1][3])
        if abs(dx) > 1000.0 or abs(dy) > 1000.0:
            dx, dy = dx - x0, dy - y0
        if math.hypot(dx, dy) > 250.0:
            return None
        yaw0 = math.atan2(float(m[1][0]), float(m[0][0]))
        lx = dx * math.cos(yaw0) + dy * math.sin(yaw0)
        ly = -dx * math.sin(yaw0) + dy * math.cos(yaw0)
        return [round(lx, 2), round(ly, 2)]
    except Exception:
        return None



def _load_road_height_checker(sample_root: Path):
    """Pure-Python road_height_map.npy checker (~0.01s, no numpy required)."""
    import ast, re, struct
    cfg_path = sample_root / "asset_config.yaml"
    rhm_dir = None
    for sub in ("source_asset/road_height_map", "asset/road_height_map", "road_height_map"):
        cand = sample_root / sub
        if (cand / "road_height_map.npy").is_file() and (cand / "sim2.json").is_file():
            rhm_dir = cand
            break
    if rhm_dir is None or not cfg_path.is_file():
        return None
    try:
        block = cfg_path.read_text().split("road_block:", 1)
        nums = re.findall(r"-\s+([-0-9.]+)", block[1])[:4] if len(block) == 2 else []
        if len(nums) < 4:
            return None
        x0, y0, x1, y1 = (float(v) for v in nums)
        recon_x, recon_y = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        sim2 = json.loads((rhm_dir / "sim2.json").read_text())
        R = sim2["R"]
        t = sim2["t"]
        scale = float(sim2["s"])
        raw = (rhm_dir / "road_height_map.npy").read_bytes()
        if raw[:6] != b"\x93NUMPY":
            return None
        major = raw[6]
        hlen = struct.unpack("<H", raw[8:10])[0] if major == 1 else struct.unpack("<I", raw[8:12])[0]
        hstart = 10 if major == 1 else 12
        hdr = ast.literal_eval(raw[hstart:hstart + hlen].decode("latin1"))
        shape = hdr["shape"]
        if len(shape) != 2:
            return None
        rows, cols = int(shape[0]), int(shape[1])
        descr = str(hdr["descr"])
        fmt_ch = "f" if "f4" in descr else ("d" if "f8" in descr else None)
        if fmt_ch is None:
            return None
        endian = ">" if descr.startswith(">") else "<"
        data_bytes = raw[hstart + hlen:]
        elem_sz = 4 if fmt_ch == "f" else 8

        def has_bilinear(hx: float, hy: float) -> bool:
            px = scale * (R[0][0] * hx + R[0][1] * hy + t[0])
            py = scale * (R[1][0] * hx + R[1][1] * hy + t[1])
            if not (0.0 <= px <= cols - 1 and 0.0 <= py <= rows - 1):
                return False
            ix0, iy0 = int(math.floor(px)), int(math.floor(py))
            ix1, iy1 = min(ix0 + 1, cols - 1), min(iy0 + 1, rows - 1)
            for iy in (iy0, iy1):
                row_off = iy * cols
                for ix in (ix0, ix1):
                    off = (row_off + ix) * elem_sz
                    val = struct.unpack_from(endian + fmt_ch, data_bytes, off)[0]
                    if not math.isfinite(val):
                        return False
            return True

        def footprint_ok(wx: float, wy: float) -> bool:
            # Align with Tool 05: only require the vehicle center point to have valid road height
            hx, hy = wx - recon_x, wy - recon_y
            return has_bilinear(hx, hy)

        return footprint_ok
    except Exception:
        return None


def _nearest_segment(point, segments):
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
        distance = math.hypot(x - px, y - py)
        if distance < best[0]:
            best = (distance, (px, py), (ux, uy))
    return best


def _check_attack_plans_geometry(frames_path: Path, plans: list[dict], rendered: dict, role: str, scene_dir: Path | None = None):
    """Validate E0-relative starts against the directed centerlines drawn in Figure 2."""
    frames = json.loads(frames_path.read_text())
    e2g0 = frames[0]["ego2global"]
    ox, oy = float(e2g0[0][3]), float(e2g0[1][3])
    rhm_ok = _load_road_height_checker(scene_dir if scene_dir is not None else frames_path.parent.parent)
    ego = rendered.get("ego_bev_xy", [])
    lanes = rendered.get("placeable_lanes", [])
    lane_segments = [list(zip(lane, lane[1:])) for lane in lanes if len(lane) >= 2]
    ego_future = list(zip(ego[3:], ego[4:]))
    if not lane_segments or len(ego) < 3 or (not ego_future and role in ("oncoming", "crossing")):
        return ["缺少图2的可放置车道或自车未来轨迹，无法核验起点。"], []

    issues, ok_points = [], []
    for idx, item in enumerate(plans, 1):
        st = item.get("start_xy") if isinstance(item, dict) else None
        if not (isinstance(st, list) and len(st) == 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in st
        )):
            issues.append(f"S{idx} 坐标格式无效")
            continue
        sx, sy = st
        label = f"S{idx}=[{sx:.1f}, {sy:.1f}]"
        matches = [_nearest_segment(st, segments) for segments in lane_segments]
        best_idx = min(range(len(matches)), key=lambda i: matches[i][0])
        lane_gap, point, direction = matches[best_idx]
        if lane_gap > 2.2:
            issues.append(f"{label} 距图2最近的亮青色车道中心线超过 2.2m，请沿网格重新选点。")
            continue
        if min(math.hypot(sx - ex, sy - ey) for ex, ey in ego[:3]) < 8.0:
            issues.append(f"{label} 距离自车初始位置 E0..E2 不足 8m。")
            continue
        if rhm_ok is not None and not rhm_ok(ox + sx, oy + sy):
            issues.append(f"{label} 中心无有效路面高程，请移到亮青色车道的有效段。")
            continue
        px, py = point
        ux, uy = direction
        # A coarse grid read between opposite lanes cannot establish which flow was selected.
        if any(
            gap <= min(2.2, lane_gap + 0.75) and ux * other_dir[0] + uy * other_dir[1] < -0.5
            for gap, _, other_dir in matches
        ):
            issues.append(
                f"{label} 离两条反向车道都太近，无法确认来向。"
                f"较近的中心线经过 ({px:.1f}, {py:.1f})，"
                f"流向 ({px + 5 * ux:.1f}, {py + 5 * uy:.1f})。"
                "请按冲突角色重读对应亮青色线的坐标，避免落在两条线之间。"
            )
            continue
        if role == "oncoming":
            ego_all = list(zip(ego, ego[1:]))
            if ego_all:
                _, _, ego_dir = _nearest_segment(point, ego_all)
                cos_ang = max(-1.0, min(1.0, ux * ego_dir[0] + uy * ego_dir[1]))
                ang_deg = math.degrees(math.acos(cos_ang))
                if ang_deg < 90.0:
                    issues.append(
                        f"{label} 所在车道的合法流向与自车同段方向夹角仅 {ang_deg:.0f}°（<90°，属于同向追尾车道而非对向来车）。"
                        "对向来车必须放在与自车反向迎面驶来的亮青色车道中心线上；若自车行驶在被隔离带/导流岛隔开的单向匝道、无合法对向交互车道，请改判 unsuitable。"
                    )
                    continue
        if role in ("oncoming", "crossing"):
            # Trace forward along the actual directed lane polyline up to 25m
            # so curved ramps that bend slightly outward before merging are not falsely rejected.
            segs = lane_segments[best_idx]
            best_si = min(
                range(len(segs)),
                key=lambda si: _nearest_segment(st, [segs[si]])[0],
            )
            forward_pts = []
            cur = point
            traveled = 0.0
            for si in range(best_si, len(segs)):
                nxt = segs[si][1]
                seg_d = math.hypot(nxt[0] - cur[0], nxt[1] - cur[1])
                if seg_d > 1e-6:
                    rem = 25.0 - traveled
                    if seg_d >= rem:
                        ratio = rem / seg_d
                        forward_pts.append((cur[0] + ratio * (nxt[0] - cur[0]), cur[1] + ratio * (nxt[1] - cur[1])))
                        traveled = 25.0
                        break
                    forward_pts.append(nxt)
                    traveled += seg_d
                cur = nxt
            if traveled < 5.0:
                forward_pts.append((px + 5.0 * ux, py + 5.0 * uy))
            ahead = forward_pts[0]
            behind = (px - 5.0 * ux, py - 5.0 * uy)
            gap, _, _ = _nearest_segment(point, ego_future)
            min_ahead_gap = min(_nearest_segment(pt, ego_future)[0] for pt in forward_pts)
            behind_gap, _, _ = _nearest_segment(behind, ego_future)
            if min_ahead_gap > gap + 2.0 and behind_gap < gap:
                issues.append(
                    f"{label} 所在车道的合法流向从 ({px:.1f}, {py:.1f}) "
                    f"朝 ({ahead[0]:.1f}, {ahead[1]:.1f})，沿此方向前进会持续远离自车未来轨迹。"
                    "请在图2重新选择朝交汇区行驶的车道，按网格重读起点。"
                )
                continue
        elif role in ("adjacent_cut_in", "lead_vehicle"):
            ego_all = list(zip(ego, ego[1:]))
            if ego_all:
                _, _, ego_dir = _nearest_segment(point, ego_all)
                cos_ang = max(-1.0, min(1.0, ux * ego_dir[0] + uy * ego_dir[1]))
                ang_deg = math.degrees(math.acos(cos_ang))
                if ang_deg > 60.0:
                    issues.append(
                        f"{label} 所在车道的合法流向与自车同段行驶方向夹角约 {ang_deg:.0f}°（>60°），"
                        f"疑似落在了对向或横向车道。冲突角色 {role} 请选择与自车同向行驶的亮青色车道中心线。"
                    )
                    continue
        ok_points.append(label)
    return issues, ok_points


def _render_self_check_overlay(frames_path: Path, plans: list[dict], out_path: Path, sample_root: Path | None = None) -> Path | None:
    """Plot the proposed S1..S3 on the Tool 04 BEV for visual self-correction."""
    import subprocess
    script = f"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
sys.path.insert(0, str(Path({str(Path(__file__).resolve().parents[2] / 'tools/tool01_failure_analyzer')!r})))
import structure_facts as sf

frames = json.loads(Path({str(frames_path)!r}).read_text())
ox, oy = float(frames[0]['ego2global'][0][3]), float(frames[0]['ego2global'][1][3])
plans = {json.dumps(plans, ensure_ascii=False)}
colors = ['#1b5e20', '#0d47a1', '#6a1b9a']

orig_savefig = Figure.savefig
def hooked(self, fname, *args, **kwargs):
    ax = self.axes[0]
    for i, item in enumerate(plans):
        col = colors[i % len(colors)]
        st = item.get('start_xy')
        if isinstance(st, list) and len(st) == 2:
            wx, wy = float(st[0]) + ox, float(st[1]) + oy
            ax.scatter([wx], [wy], s=220, marker='*', color=col, edgecolor='black', linewidth=0.8, zorder=20)
            ax.text(wx + 0.8, wy + 1.2, f'S{{i+1}}', fontsize=9, fontweight='bold', color=col, zorder=21,
                    bbox=dict(boxstyle='round,pad=0.15', fc='white', ec=col, alpha=0.9))
    ax.set_title('SELF-CHECK: Your S1..S3 (stars) on Figure 2')
    return orig_savefig(self, fname, *args, **kwargs)

Figure.savefig = hooked
sys.argv = ['structure_facts.py', '--frames-json', {str(frames_path)!r}, *(['--sample-root', {str(sample_root)!r}] if {sample_root is not None!r} else []),
            '--out-bev', {str(out_path)!r}, '--out-traj', {str(out_path.with_suffix('.json'))!r},
            '--max-frames', '16', '--margin-m', '35.0', '--highlight-placeable-lanes']
sf.main()
"""
    proc = subprocess.run([str(Path(__file__).resolve().parents[2] / "environments/simengine/bin/python"), "-c", script], cwd=str(Path(__file__).resolve().parents[2]), capture_output=True, text=True, timeout=60)
    return out_path if proc.returncode == 0 and out_path.is_file() else None



def _needs_ego_history_edit(strategy: str | None) -> bool:
    if not isinstance(strategy, str) or not strategy.strip():
        return False
    txt = strategy.strip()
    no_edit_markers = ("无需", "不调整", "不修改", "不需要", "保持原", "保持自车沿原", "原采集轨迹即可", "不改")
    return not any(m in txt for m in no_edit_markers)




def _ego_speed_at_15s(frames_path: Path, fallback_mps: float) -> float:
    try:
        frames = json.loads(frames_path.read_text(encoding="utf-8"))
        if isinstance(frames, list) and len(frames) >= 4:
            p2 = frames[2]["ego2global"]
            p3 = frames[3]["ego2global"]
            dx = float(p3[0][3]) - float(p2[0][3])
            dy = float(p3[1][3]) - float(p2[1][3])
            dt = max(0.1, (float(frames[3]["timestamp"]) - float(frames[2]["timestamp"])) * 1e-6)
            return math.hypot(dx, dy) / dt
    except Exception:
        pass
    return float(fallback_mps)


def _compute_ego_speed_alignment(data: Input, rendered: dict, planning_frames_path: Path, single_vehicle: bool) -> dict:
    src_ek = (data.scenario_result.kinematics or {}).get("ego") or {}
    v_src = float(src_ek.get("speed_start_mps") or 0.0)
    traj_ref = (data.scenario_result.kinematics or {}).get("trajectory_ref")
    if traj_ref and Path(str(traj_ref)).is_file():
        try:
            tr = json.loads(Path(str(traj_ref)).read_text(encoding="utf-8"))
            ego_pts = tr.get("EGO") or []
            if len(ego_pts) >= 4:
                p2, p3 = ego_pts[2], ego_pts[3]
                dt = max(0.1, float(p3["t_s"]) - float(p2["t_s"]))
                v_src = math.hypot(float(p3["x"]) - float(p2["x"]), float(p3["y"]) - float(p2["y"])) / dt
        except Exception:
            pass
    v_base = _ego_speed_at_15s(planning_frames_path, float((rendered.get("ego_kinematics") or {}).get("speed_start_mps") or 0.0))
    deficit = v_src - v_base  # positive when base scene is slower than source scene
    threshold = 3.0
    needed = (not single_vehicle) and (deficit > threshold)
    return {
        "needed": needed,
        "base_speed_15s_mps": round(v_base, 2),
        "source_speed_15s_mps": round(v_src, 2),
        "speed_deficit_mps": round(deficit, 2),
        "threshold_mps": threshold,
        "target_speed_mps": round(max(1.5, v_src), 2) if needed else None,
    }


def _build_attack_input(data: Input, rendered: dict, decision: dict) -> dict | None:
    fc = data.scenario_result.failure_context
    if fc.failure_driver in ("departure_ego_only", "collision_non_vehicle"):
        plan = decision.get("adapted_plan") or {}
        ego_strat = plan.get("ego_input_edit_strategy") or ""
        instruction = f"{data.scenario_result.target_scene} {ego_strat}".strip()
        base_pdm = read_baseline_pdm_score(data.scene_ref.scene_token)
        need_ego_edit = True if (base_pdm is None or base_pdm >= get_pdm_failure_threshold()) else False
        request = {
            "scene_ref": data.scene_ref.model_dump(mode="json"),
            "instruction": instruction,
            "operation": "ego_only",
            "prepare_ego_history": need_ego_edit,
            "constraints": {"no_ego_contact_until_s": 0.0, "target_window_s": None},
        }
        if data.scenario_result.kinematics:
            request["reference_kinematics"] = data.scenario_result.kinematics
        if data.scenario_result.source_bev_image:
            request["reference_bev_image"] = data.scenario_result.source_bev_image
        return AttackInput.model_validate(request).model_dump(mode="json")
    cand = data.candidate
    plan = decision["adapted_plan"]
    window = decision["target_window_s"]
    other_kin = (data.scenario_result.kinematics or {}).get("other") or {}

    kin_note = ""
    if other_kin:
        motion_desc = "静止" if other_kin.get("is_stationary") else (
            "左转" if float(other_kin.get("yaw_change_deg", 0.0)) >= 25.0 else (
                "右转" if float(other_kin.get("yaw_change_deg", 0.0)) <= -25.0 else "直行/小幅变向"
            )
        )
        kin_note = f" 目标车定性运动趋势：{motion_desc}（具体速度与轨迹数值由工具5结合当前道路微调）。"
    instruction = f"{data.scenario_result.target_scene} {plan['attack_edit_strategy']}{kin_note}".strip()

    if cand.asset_requirement is not None:
        maneuver = "stationary" if other_kin.get("is_stationary") else "moving"
        request = {
            "scene_ref": data.scene_ref.model_dump(mode="json"),
            "instruction": instruction,
            "operation": "add_vehicle",
            "maneuver": maneuver,
            **({"vehicle": data.vehicle.model_dump(mode="json")} if data.vehicle is not None else
               {"vehicle_catalog_class": data.vehicle_catalog_class or "any"}),
            "prepare_ego_history": False,
            "constraints": {"no_ego_contact_until_s": 3.0, "target_window_s": [3.0, 7.5]},
        }
    else:
        vid = decision.get("target_vehicle_id")
        match = next((v for v in rendered.get("nearby_vehicles") or [] if v["vehicle"] == vid), None)
        if match is None:
            raise ValueError(f"edit_existing candidate requires a valid target_vehicle_id from 图2, got {vid!r}")
        request = {
            "scene_ref": data.scene_ref.model_dump(mode="json"),
            "instruction": instruction,
            "operation": "edit_existing",
            "target_track": match["track"],
            "prepare_ego_history": False,
            "constraints": {"no_ego_contact_until_s": 3.0, "target_window_s": [3.0, 7.5]},
        }
    if data.scenario_result.kinematics:
        request["reference_kinematics"] = data.scenario_result.kinematics
    if data.scenario_result.source_bev_image:
        request["reference_bev_image"] = data.scenario_result.source_bev_image
    frames_p = Path(data.scene_ref.frames_path)
    paired_local = []
    for item in plan.get("attack_plans") or []:
        st_l = _map_xy_to_local(frames_p, item.get("start_xy"))
        if st_l is not None:
            paired_local.append({
                "start_xy_m": st_l,
                "rationale": item.get("rationale", ""),
            })
    if paired_local:
        request["spatial_hint"] = {
            "attack_start_xy_m": paired_local[0]["start_xy_m"],
            "attack_start_candidates_xy_m": [p["start_xy_m"] for p in paired_local],
            "attack_plans_local": paired_local,
        }
    return AttackInput.model_validate(request).model_dump(mode="json")


def _evaluate_one(data: Input, run_dir: Path) -> tuple[dict, str]:
    ref = data.scene_ref
    if data.retrieval_result.mode == "mock":
        raise ValueError("Mock retrieval does not establish a real source scene")
    frames_path = Path(ref.frames_path).expanduser()
    cameras_path = Path(ref.cameras_path).expanduser()
    source_bev = Path(str(data.scenario_result.source_bev_image or ""))
    for label, p in (("frames_path", frames_path), ("cameras_path", cameras_path), ("source_bev_image", source_bev)):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required {label}: {p}")

    baseline_sim_frames = resolve_baseline_frames_path(ref.scene_token)
    planning_frames_path = baseline_sim_frames or frames_path
    ego_traj_source = "policy_simulation" if baseline_sim_frames is not None else "recorded_replay"
    rendered = _render_retrieved_bev(planning_frames_path, run_dir, sample_root=frames_path.parent.parent)
    if not rendered.get("ok"):
        raise RuntimeError(f"BEV render failed: {rendered.get('reason')}")

    single_vehicle = data.scenario_result.failure_context.failure_driver in ("departure_ego_only", "collision_non_vehicle")
    evidence_dict = {
        "source_bev_image": str(source_bev),
        "retrieved_bev_image": rendered["bev_image"],
        "ego_trajectory_source": ego_traj_source,
        "baseline_frames_path": str(baseline_sim_frames) if baseline_sim_frames else None,
        "retrieved_trajectories": rendered["trajectories_path"],
        "eval_frames": rendered["eval_frames"],
        "ahead_or_side_vehicle_count": len(rendered.get("nearby_vehicles") or []),
        "behind_only_vehicle_count": int(rendered.get("behind_only_count") or 0),
        "ego_speed_alignment": _compute_ego_speed_alignment(data, rendered, planning_frames_path, single_vehicle),
    }

    # Mode 1: Inspect & render BEVs for Main Agent side-by-side visual planning (0 LLM calls)
    if data.plan_decision is None:
        return ({
            "suitability": "needs_information",
            "reasons": ["Visual inspection required: inspect source_failure_bev and retrieved_base_bev side-by-side, then call edit_planner again with plan_decision or call video_retriever for another base scene."],
            "checks": {"road": "unknown", "lanes": "unknown", "space": "unknown"},
            "target_window_s": None,
            "adapted_plan": None,
            "retrieval_suggestion": None,
            "retrieved_bev_image": rendered["bev_image"],
            "attack_input": None,
            "evidence": evidence_dict,
        }, "deterministic_inspect")

    # Mode 2: Deterministic hard geometry validation + Tool 05 attack_input handoff (0 LLM calls)
    decision = data.plan_decision.model_dump()
    retrieved_bev_out = rendered["bev_image"]
    if decision["suitability"] == "ready" and not single_vehicle:
        plan = decision.get("adapted_plan") or {}
        role = plan.get("conflict_role")
        plans = plan.get("attack_plans")
        issues = []
        if not plans and data.candidate.asset_requirement is not None:
            issues = ["新增车辆缺少候选起点 attack_plans，无法核验车道流向。"]
        elif plans and role not in ("oncoming", "crossing", "adjacent_cut_in", "lead_vehicle", "stationary"):
            issues = ["缺少有效的冲突角色 conflict_role，无法核验候选起点。"]
        elif plans:
            issues, _ = _check_attack_plans_geometry(planning_frames_path, plans, rendered, role, scene_dir=frames_path.parent.parent)
        if issues:
            overlay_p = _render_self_check_overlay(planning_frames_path, plans or [], run_dir / "self_check_overlay.png", sample_root=frames_path.parent.parent)
            if overlay_p is not None:
                retrieved_bev_out = str(overlay_p)
                evidence_dict["retrieved_bev_image"] = retrieved_bev_out
            return ({
                "suitability": "needs_information",
                "reasons": issues,
                "checks": {**decision["checks"], "lanes": "unknown"},
                "target_window_s": None,
                "adapted_plan": None,
                "retrieval_suggestion": None,
                "retrieved_bev_image": retrieved_bev_out,
                "attack_input": None,
                "evidence": evidence_dict,
            }, "deterministic_geometry_check")

    attack_input = _build_attack_input(data, rendered, decision) if decision["suitability"] == "ready" else None
    return ({
        "suitability": decision["suitability"],
        "reasons": decision["reasons"],
        "checks": decision["checks"],
        "target_window_s": decision["target_window_s"],
        "adapted_plan": decision["adapted_plan"],
        "retrieval_suggestion": decision["retrieval_suggestion"],
        "retrieved_bev_image": retrieved_bev_out,
        "attack_input": attack_input,
        "evidence": evidence_dict,
    }, "deterministic")


def run(input_data: dict) -> dict:
    started = perf_counter()
    clean = {k: v for k, v in input_data.items() if k != "_llm_client"}
    data = Input.model_validate(clean)
    run_dir = RECORDS_ROOT / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid4().hex[:8])
    run_dir.mkdir(parents=True, exist_ok=True)
    evaluated, mode_label = _evaluate_one(data, run_dir)
    result = Output.model_validate({
        **evaluated,
        "scene_id": data.scene_ref.scene_id,
        "scene_token": data.scene_ref.scene_token,
        "candidate_id": data.candidate_id,
        "target_scene": data.scenario_result.target_scene,
        "failure_context": data.scenario_result.failure_context.model_dump(mode="json"),
    }).model_dump(mode="json")
    return {
        "status": "success",
        "tool": "edit_planner",
        "result": result,
        "meta": {"mode": mode_label, "model": None, "attempts": 1,
                 "elapsed_seconds": round(perf_counter() - started, 4), "record_dir": str(run_dir)},
    }
