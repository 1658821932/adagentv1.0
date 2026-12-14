"""Tool 05 internal autonomous editor: unified canonical scene state, native export lifecycle, SE(3) conservation, and verification state machine."""
from __future__ import annotations

import base64
from copy import deepcopy
import json
import math
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from common.llm_audit import record_tool_exchange
from common.native_package import (
    mutate_native_export_package,
    read_native_package_metadata,
    validate_native_simulation_input,
)
from common.scene_pool import evaluate_violation_gate, get_pdm_failure_threshold
from common.se3_frames import (
    box_lidar_to_world,
    box_world_to_lidar,
    frame_l2g,
    lidar_point_to_ego,
)
from common.vehicle_deletion import (
    _filter_frame_anns,
    apply_vehicle_deletion,
    list_deletable_rigid_tracks,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _runtime_root(runtime_dir: str | Path | None = None) -> Path:
    if runtime_dir is not None:
        return Path(runtime_dir).expanduser().resolve()
    env_dir = (os.getenv("ADAGENT_TOOL05_RUNTIME_DIR") or "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return PROJECT_ROOT / "mcp_servers" / "scene_editing" / "runtime"


def _encode_image(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def _extract_world_actor_trajectory(frames_path: Path, track_id: str) -> list[dict[str, Any] | None]:
    """Extract a track's exact per-frame 3D world pose, planar heading, 3D velocity, and parallel anns fields via common.se3_frames."""
    data = json.loads(frames_path.read_text(encoding="utf-8"))
    frames = data if isinstance(data, list) else data.get("frames", [])
    records: list[dict[str, Any] | None] = []
    for f in frames:
        anns = f.get("anns") or {}
        toks = anns.get("track_tokens") or anns.get("track_ids") or []
        idx = next((i for i, tok in enumerate(toks) if str(tok) == str(track_id)), None)
        boxes = anns.get("gt_boxes") or []
        if idx is None or idx >= len(boxes):
            records.append(None)
            continue
        l2g = frame_l2g(f)
        vels = anns.get("gt_velocity_3d")
        vel_in = vels[idx] if (isinstance(vels, list) and idx < len(vels)) else None
        w = box_lidar_to_world(l2g, boxes[idx], vel_in)
        extras: dict[str, Any] = {}
        n_boxes = len(boxes)
        for k, v in anns.items():
            if k in ("gt_boxes", "gt_velocity_3d"):
                continue
            if isinstance(v, list) and len(v) == n_boxes:
                extras[k] = deepcopy(v[idx])
        records.append({
            **w,
            "extras": extras,
            "track_id": str(track_id),
        })
    return records


def _build_canonical_ego_input_scene(
    *,
    orig_scene_dir: Path,
    base_scene_ref: dict[str, Any],
    deleted_tracks: list[str],
    attack_actor: dict[str, Any] | None,
    runtime_root: Path,
) -> dict[str, Any]:
    """Materialize a clean physical scene rooted strictly at immutable orig_scene_dir (original E0 & maps),
    with cumulative deleted_tracks removed and the active attack_actor (if any) reprojected from world SE(3)
    into orig_scene_dir's original LiDAR frame via common.se3_frames."""
    out_dir = runtime_root / f"int_ego_base_{uuid.uuid4().hex[:10]}" / "scene"
    out_dir.mkdir(parents=True, exist_ok=True)
    skip = {"ego-history.json", "freeze-info.json", "official-map-source.json", "metadata", "deleted_tracks.json"}
    for entry in orig_scene_dir.iterdir():
        if entry.name in skip:
            continue
        (out_dir / entry.name).symlink_to(entry.resolve(), target_is_directory=entry.is_dir())

    meta_dst = out_dir / "metadata"
    meta_dst.mkdir(parents=True, exist_ok=True)
    orig_meta = orig_scene_dir / "metadata"
    for entry in orig_meta.iterdir():
        if entry.name == "frames.json":
            continue
        if entry.is_dir():
            shutil.copytree(entry, meta_dst / entry.name)
        else:
            shutil.copy2(entry, meta_dst / entry.name)

    orig_frames = json.loads((orig_meta / "frames.json").read_text(encoding="utf-8"))
    remove_set = {str(t) for t in deleted_tracks}
    if attack_actor is not None:
        remove_set.add(str(attack_actor["track_id"]))

    rebuilt_frames = []
    for f_idx, frame in enumerate(orig_frames):
        f_new = deepcopy(frame)
        anns = f_new.get("anns") or {}
        if remove_set and isinstance(anns, dict):
            anns, _ = _filter_frame_anns(anns, remove_set)
            if "track_tokens" not in anns and isinstance(anns.get("track_ids"), list):
                tids = anns["track_ids"]
                n = len(tids)
                keep = [i for i, tok in enumerate(tids) if str(tok) not in remove_set]
                if len(keep) != n:
                    for k, v in list(anns.items()):
                        if isinstance(v, list) and len(v) == n:
                            anns[k] = [v[i] for i in keep]
        if attack_actor is not None:
            traj = attack_actor["world_traj"]
            tid = str(attack_actor["track_id"])
            if f_idx < len(traj) and traj[f_idx] is not None:
                rec = traj[f_idx]
                l2g = frame_l2g(f_new)
                box_l, vel_l = box_world_to_lidar(
                    l2g, rec["pos_world"], rec["size"], rec["heading_world"], rec.get("vel_world")
                )
                boxes = anns.setdefault("gt_boxes", [])
                n_before = len(boxes)
                boxes.append(box_l)
                if "gt_velocity_3d" in anns or vel_l is not None:
                    vels = anns.setdefault("gt_velocity_3d", [[0.0, 0.0, 0.0]] * n_before)
                    vels.append(vel_l if vel_l is not None else [0.0, 0.0, 0.0])
                extras = rec.get("extras") or {}
                for k, v in list(anns.items()):
                    if k in ("gt_boxes", "gt_velocity_3d"):
                        continue
                    if isinstance(v, list) and len(v) == n_before:
                        if k in extras:
                            v.append(deepcopy(extras[k]))
                        elif k in ("track_tokens", "track_ids", "instance_tokens"):
                            v.append(tid)
                        elif k == "gt_names":
                            v.append("vehicle")
                        else:
                            v.append(None)
                for k, val in extras.items():
                    if k not in anns:
                        anns[k] = [None] * n_before + [deepcopy(val)]
        f_new["anns"] = anns
        rebuilt_frames.append(f_new)

    frames_out = meta_dst / "frames.json"
    frames_out.write_text(json.dumps(rebuilt_frames), encoding="utf-8")
    if deleted_tracks:
        (out_dir / "deleted_tracks.json").write_text(
            json.dumps(sorted({str(t) for t in deleted_tracks}), indent=2) + "\n",
            encoding="utf-8",
        )
    return dict(
        base_scene_ref,
        sample_root=str(out_dir),
        frames_path=str(frames_out),
        cameras_path=str(meta_dst / "cameras.json"),
        manifest_path=str(out_dir / "manifest.json"),
    )


def _strip_track_from_physical_scene(src_scene_dir: Path, track_id: str, runtime_root: Path, base_scene_ref: dict[str, Any]) -> dict[str, Any]:
    """Create a clean physical scene view with a previously added attack track removed (used when replacing an attack vehicle)."""
    out_dir = runtime_root / f"int_strip_atk_{uuid.uuid4().hex[:10]}" / "scene"
    out_dir.mkdir(parents=True, exist_ok=True)
    skip = {"ego-history.json", "freeze-info.json", "official-map-source.json", "metadata"}
    for entry in src_scene_dir.iterdir():
        if entry.name in skip:
            continue
        (out_dir / entry.name).symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
    meta_dst = out_dir / "metadata"
    meta_dst.mkdir(parents=True, exist_ok=True)
    for entry in (src_scene_dir / "metadata").iterdir():
        if entry.name == "frames.json":
            continue
        if entry.is_dir():
            shutil.copytree(entry, meta_dst / entry.name)
        else:
            shutil.copy2(entry, meta_dst / entry.name)
    frames = json.loads((src_scene_dir / "metadata" / "frames.json").read_text(encoding="utf-8"))
    remove_set = {str(track_id)}
    cleaned = []
    for f in frames:
        fc = deepcopy(f)
        if isinstance(fc.get("anns"), dict):
            fc["anns"], _ = _filter_frame_anns(fc["anns"], remove_set)
        cleaned.append(fc)
    fp = meta_dst / "frames.json"
    fp.write_text(json.dumps(cleaned), encoding="utf-8")
    return dict(
        base_scene_ref,
        sample_root=str(out_dir),
        frames_path=str(fp),
        cameras_path=str(meta_dst / "cameras.json"),
        manifest_path=str(out_dir / "manifest.json"),
    )


def _summarize_scene_vehicles(frames_path: Path, deletable_set: set[str], radius_m: float = 35.0) -> list[dict[str, Any]]:
    """Summarize nearby vehicles in EGO rear-axle coordinates (lon_m, lat_m), transforming via frame lidar2ego."""
    data = json.loads(frames_path.read_text(encoding="utf-8"))
    frames = data if isinstance(data, list) else data.get("frames", [])
    if not frames:
        return []
    f0 = frames[0]
    anns = f0.get("anns") or {}
    boxes = anns.get("gt_boxes") or []
    names = anns.get("gt_names") or []
    tids = anns.get("track_tokens") or anns.get("track_ids") or []
    vels = anns.get("gt_velocity_3d") or []
    out: list[dict[str, Any]] = []
    for i, b in enumerate(boxes):
        name = str(names[i]) if i < len(names) else ""
        if name not in ("vehicle", "car", "truck", "bus", "bicycle", "motorcycle", "construction_vehicle"):
            continue
        tid = str(tids[i]) if i < len(tids) else ""
        ego_xyz = lidar_point_to_ego(f0, b[:3])
        lon_m, lat_m = float(ego_xyz[0]), float(ego_xyz[1])
        dist = math.hypot(lon_m, lat_m)
        if dist > radius_m:
            continue
        spd = 0.0
        if i < len(vels) and vels[i] is not None and len(vels[i]) >= 2:
            vx, vy = float(vels[i][0]), float(vels[i][1])
            vz = float(vels[i][2]) if len(vels[i]) >= 3 else 0.0
            if math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz):
                spd = math.sqrt(vx * vx + vy * vy + vz * vz)
        out.append({
            "track_id": tid,
            "label": name,
            "lon_m": round(lon_m, 1),
            "lat_m": round(lat_m, 1),
            "dist_m": round(dist, 1),
            "speed_mps": round(spd, 2),
            "deletable": tid in deletable_set,
        })
    out.sort(key=lambda r: r["dist_m"])
    return out[:14]


def _summarize_ego_history_egoup(frames_path: Path, orig_frames_path: Path) -> dict[str, Any] | None:
    """Measure executed 0-1.5s ego start/end poses and interval chord speeds strictly from edited frames.json."""
    try:
        frs = json.loads(frames_path.read_text(encoding="utf-8"))
        orig = json.loads(orig_frames_path.read_text(encoding="utf-8"))
        if len(frs) < 2 or not orig:
            return None
        m_ref = orig[0]["ego2global"]
        rx, ry = float(m_ref[0][3]), float(m_ref[1][3])
        yaw_ref = math.atan2(float(m_ref[1][0]), float(m_ref[0][0]))
        c0, s0 = math.cos(yaw_ref), math.sin(yaw_ref)

        def _pose_egoup(idx: int) -> tuple[list[float], float]:
            m = frs[idx]["ego2global"]
            dx, dy = float(m[0][3]) - rx, float(m[1][3]) - ry
            lon = c0 * dx + s0 * dy
            lat = -s0 * dx + c0 * dy
            yaw = math.atan2(float(m[1][0]), float(m[0][0]))
            dyaw = math.atan2(math.sin(yaw - yaw_ref), math.cos(yaw - yaw_ref))
            return [round(-lat, 2), round(lon, 2)], round(90.0 + math.degrees(dyaw), 1)

        def _interval_speed(i0: int, i1: int) -> float | None:
            dt = (float(frs[i1]["timestamp"]) - float(frs[i0]["timestamp"])) / 1e6
            if dt <= 0:
                return None
            p0, p1 = frs[i0]["ego2global"], frs[i1]["ego2global"]
            return round(math.hypot(float(p1[0][3]) - float(p0[0][3]), float(p1[1][3]) - float(p0[1][3])) / dt, 2)

        end_i = min(3, len(frs) - 1)
        s_xy, s_hdg = _pose_egoup(0)
        e_xy, e_hdg = _pose_egoup(end_i)
        v_start_interval = _interval_speed(0, 1)
        v_end_interval = _interval_speed(max(0, end_i - 1), end_i)
        return {
            "start_xy_egoup": s_xy,
            "start_heading_deg": s_hdg,
            "start_interval_speed_mps": v_start_interval,
            "end_xy_egoup": e_xy,
            "end_heading_deg": e_hdg,
            "end_interval_speed_mps": v_end_interval,
            # Keep backward-compatible aliases explicitly tied to the measured frame-interval chord speeds
            "start_speed_mps": v_start_interval,
            "end_speed_mps": v_end_interval,
            "speed_definition": "rear_axle_frame_interval_chord_mps",
        }
    except Exception:
        return None


def _ego_speed_t0(frames_path: Path) -> float | None:
    data = json.loads(frames_path.read_text(encoding="utf-8"))
    frames = data if isinstance(data, list) else data.get("frames", [])
    if len(frames) < 2:
        return None
    p0 = frames[0].get("ego2global")
    p1 = frames[1].get("ego2global")
    t0 = frames[0].get("timestamp")
    t1 = frames[1].get("timestamp")
    if p0 and p1 and t0 is not None and t1 is not None and t1 > t0:
        dt = (t1 - t0) / 1e6
        dx = float(p1[0][3]) - float(p0[0][3])
        dy = float(p1[1][3]) - float(p0[1][3])
        return round(math.hypot(dx, dy) / dt, 2)
    return None


def _make_clean_scene_view(
    src_scene_dir: Path,
    orig_scene_dir: Path,
    deleted_tracks: list[str],
    tag: str = "view",
    runtime_root: Path | None = None,
) -> Path:
    """Create a zero-copy symlink physical scene view WITHOUT stale ego-history.json / freeze-info.json."""
    root = runtime_root or _runtime_root()
    out_root = root / f"int_{tag}_{uuid.uuid4().hex[:10]}" / "scene"
    out_root.mkdir(parents=True, exist_ok=True)
    skip = {"ego-history.json", "freeze-info.json", "official-map-source.json", "deleted_tracks.json"}
    present: set[str] = set()
    for entry in src_scene_dir.iterdir():
        if entry.name in skip:
            continue
        (out_root / entry.name).symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
        present.add(entry.name)
    for entry in orig_scene_dir.iterdir():
        if entry.name in present or entry.name in skip:
            continue
        (out_root / entry.name).symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
    if deleted_tracks:
        (out_root / "deleted_tracks.json").write_text(
            json.dumps(sorted({str(t) for t in deleted_tracks}), indent=2) + "\n",
            encoding="utf-8",
        )
    return out_root


def _run_lightweight_sim(
    attack_result: dict[str, Any],
    *,
    target_failure_mode: str | None = None,
) -> dict[str, Any]:
    """Run a fast closed-loop Tool 06 rollout (no video, no 8192 dense reward) with strict exception and metric validity guards."""
    from tools.tool06_policy_runner.real import run as run_t06

    t0 = time.monotonic()
    try:
        r6 = run_t06({
            "attack_result": attack_result,
            "visualize_video": False,
            "with_dense_reward_manager": False,
        })
    except Exception as exc:
        return {
            "status": "error",
            "sim_executed": False,
            "verify_valid": False,
            "triggered_failure": False,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "error_type": type(exc).__name__,
            "error": str(exc)[:300],
        }
    elapsed = round(time.monotonic() - t0, 2)
    if not isinstance(r6, dict) or r6.get("status") != "success" or not isinstance(r6.get("result"), dict):
        err_obj = r6.get("error") if isinstance(r6, dict) else r6
        err_msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
        return {
            "status": "error",
            "sim_executed": False,
            "verify_valid": False,
            "triggered_failure": False,
            "elapsed_s": elapsed,
            "error": str(err_msg or r6)[:300],
        }
    res = r6["result"]
    gate = evaluate_violation_gate(res, target_failure_mode=target_failure_mode)
    if not gate["metrics_valid"]:
        return {
            "status": "error",
            "sim_executed": True,
            "verify_valid": False,
            "triggered_failure": False,
            "elapsed_s": elapsed,
            "ego_sim_frames_path": res.get("ego_sim_frames_path"),
            "rollout_bev_image": res.get("rollout_bev_image"),
            "pdm_score": gate["pdm_score"],
            "no_at_fault_collisions": gate["no_at_fault_collisions"],
            "drivable_area_compliance": gate["drivable_area_compliance"],
            "first_violation_step": gate["first_violation_step"],
            "pdm_threshold": gate["pdm_threshold"],
            "target_failure_mode": gate["target_failure_mode"],
            "early_violation": gate["early_violation"],
            "mode_match": gate["mode_match"],
            "gate_reasons": gate["reasons"],
            "error": "Simulation returned missing or non-finite PDM metrics (score/NC/DAC).",
        }
    return {
        "status": "ok",
        "sim_executed": True,
        "verify_valid": True,
        "elapsed_s": elapsed,
        "ego_sim_frames_path": res.get("ego_sim_frames_path"),
        "rollout_bev_image": res.get("rollout_bev_image"),
        "pdm_score": gate["pdm_score"],
        "no_at_fault_collisions": gate["no_at_fault_collisions"],
        "drivable_area_compliance": gate["drivable_area_compliance"],
        "time_to_collision_within_bound": gate["time_to_collision_within_bound"],
        "ego_progress": gate["ego_progress"],
        "first_violation_step": gate["first_violation_step"],
        "pdm_threshold": gate["pdm_threshold"],
        "target_failure_mode": gate["target_failure_mode"],
        "early_violation": gate["early_violation"],
        "mode_match": gate["mode_match"],
        "gate_reasons": gate["reasons"],
        "triggered_failure": gate["triggered_failure"],
    }


def _check_attack_track_present(frames_path: Path, target_track: str | None) -> dict[str, Any]:
    if not target_track:
        return {"present": False, "frames_present": 0, "total_frames": 0}
    frames = json.loads(frames_path.read_text(encoding="utf-8"))
    n_tot = len(frames)
    n_hit = sum(
        1 for f in frames
        if target_track in (f.get("anns") or {}).get("track_tokens", [])
        or target_track in (f.get("anns") or {}).get("track_ids", [])
    )
    return {"present": n_hit == n_tot and n_tot > 0, "frames_present": n_hit, "total_frames": n_tot}


INTERNAL_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "delete_vehicles",
            "description": (
                "零拷贝删除底场景中妨碍交互的动态背景车（物理框、原生场景 PKL 与 3DGS rigid_object_* 同步删除）。"
                "只允许删除车辆列表中 deletable=true 的 track_id（不可删静态烘焙车）。可在编辑任意阶段调用并累计叠加。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "track_ids": {"type": "array", "items": {"type": "string"}, "description": "要删除的 deletable=true 车辆 track_id 列表"},
                    "reason": {"type": "string", "description": "删除理由"},
                },
                "required": ["track_ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_ego",
            "description": (
                "编辑自车 0-1.5s 历史速度或轨迹（注意：仅修改 t=0~1.5s 的 4 帧历史，1.5s 之后完全由被测闭环策略接管，无法预设 1.5s 后的转向或偏航！）："
                "每次调用均严格从原始 E0 坐标系重新编辑（绝不叠加前一次 edit_ego 偏移），同时完整保留已累计的删车结果与当前攻击车的世界坐标系轨迹及 3DGS 资产！"
                "只传 target_speed_mps（不传 ego_instruction/ego_zone）时沿原车道快速调速（~5 秒）；"
                "若需要引导闭环出界或改变入弯姿态，必须在 ego_instruction 中明确写出 0-1.5s 内部就要完成的横向偏置、航向偏角与 1.5s 末端状态（可配合 ego_zone 与 target_speed_mps），绝不要写“0-1.5s 保持直行、1.5s 后再偏航”。"
                "修改后请调 verify_attack 验证最新闭环效果。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target_speed_mps": {"type": "number", "description": "1.5s 接管目标速度 (m/s)，沿原车道平滑调速"},
                    "ego_instruction": {"type": "string", "description": "需要改轨迹/航向时的自车编辑指令"},
                    "ego_zone": {
                        "type": "object",
                        "description": "可选：在 Ego-Up BEV 上标出自车 0-1.5s 目标区域（注意坐标系与车辆表 lon_m/lat_m 不同！）",
                        "properties": {
                            "center_xy": {
                                "type": "array",
                                "items": {"type": "number"},
                                "description": "Ego-Up BEV 坐标 [x_right, y_fwd]（单位米，+x=自车右侧/-x=自车左侧, +y=自车前方/-y=自车后方；由车辆表换算为 x_right=-lat_m, y_fwd=lon_m）",
                            },
                            "radius_m": {"type": "number", "description": "区域半径（米）"},
                        },
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_attack_vehicle",
            "description": (
                "在当前工作场景中添加一辆攻击车（静止 stationary 或运动 moving；再次调用会自动替换此前添加的攻击车以保持 3DGS 合并资产与物理场景 1-to-1 一致）。"
                "调用前若场景经过删车或改自车，系统会自动先跑一次轻量仿真刷新最新自车闭环轨迹再规划攻击车。"
                "添加成功后请调 verify_attack 验证闭环事故效果。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "attack_maneuver": {"type": "string", "enum": ["stationary", "moving"]},
                    "attack_instruction": {"type": "string", "description": "详细的攻击车位置、方向、速度与交互意图"},
                    "attack_vehicle_class": {"type": "string", "description": "如 car / suv / truck"},
                    "attack_zone": {
                        "type": "object",
                        "description": "可选：在 Ego-Up BEV 上标出攻击车初始区域（注意坐标系与车辆表 lon_m/lat_m 不同！）",
                        "properties": {
                            "center_xy": {
                                "type": "array",
                                "items": {"type": "number"},
                                "description": "Ego-Up BEV 坐标 [x_right, y_fwd]（单位米，+x=自车右侧/-x=自车左侧, +y=自车前方/-y=自车后方；由车辆表换算为 x_right=-lat_m, y_fwd=lon_m，切勿直接填 [lon_m, lat_m]！）",
                            },
                            "radius_m": {"type": "number", "description": "区域半径（米）"},
                        },
                    },
                },
                "required": ["attack_maneuver", "attack_instruction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_attack",
            "description": (
                "独立的攻击验证步骤（~25s 轻量闭环仿真，无视频/无稠密词表开销）："
                "基于当前已叠加的所有编辑（删车 + 自车编辑 + 攻击车），真实运行闭环并按统一违规门禁（PDM < 当前配置阈值、first_violation_step >= 6 且违规类型匹配）检查是否触发合格事故。"
                "若效果不理想（例如自车提前刹停未撞上），可根据返回的 PDM/NC/DAC/EP 与闭环 BEV 图继续微调 edit_ego、delete_vehicles 或 add_attack_vehicle 再验证。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "note": {"type": "string", "description": "本次验证关注的重点"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish_edit",
            "description": "当所有编辑已完成且经 verify_attack 确认闭环有效时，结束本次 Tool 05 编辑并交付最终场景给主 Agent 进行正式评估。",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "简要总结所执行的编辑及验证结论"},
                },
                "required": ["summary"],
            },
        },
    },
]


def _build_system_prompt(pdm_threshold: float, target_failure_mode: str | None) -> str:
    mode_txt = target_failure_mode or "目标违规类型（collision 需 NC < 1.0，road_departure 需 DAC < 1.0）"
    return (
        "你是 Tool 05 内部自主场景编辑协作者。你拥有 5 个原子工具：`delete_vehicles`、`edit_ego`、`add_attack_vehicle`、`verify_attack`、`finish_edit`。\n"
        "核心原则：\n"
        "- 先看清周围车辆表（lon_m>0 在自车前方，lat_m>0 在自车左侧、lat_m<0 在自车右侧，|lat_m|<=1.5m 在同车道）；向 ego_zone/attack_zone 传 center_xy 时必须用 Ego-Up BEV 坐标 [x_right, y_fwd] = [-lat_m, lon_m]（+x右/-x左, +y前/-y后），切勿把 [lon_m, lat_m] 直接填入 center_xy！\n"
        "- 若同车道正前方或目标交互区域有 `deletable=true` 背景车挡路，可先 `delete_vehicles` 清障。\n"
        "- **物理因果铁律（`edit_ego` 只改 0-1.5s 历史）**：`t=1.5s` 后完全由被测闭环模型接管控制，`edit_ego` 无法控制 1.5s 之后的转向/加减速！每次调用 `edit_ego` 都会严格从原始 E0 坐标系重新编辑（绝不叠加前一次偏移）并保留累计删车与攻击车世界轨迹；因此若需构造自车出界或偏航，必须在 `0-1.5s` 内部就已经建立所需的横向偏置、车头偏角和接管速度，禁止写“0-1.5s 严格沿中心线直行，1.5s 后再施加偏航”。\n"
        "- 不需要改自车就不要调 `edit_ego`；但若 `verify_attack` 显示自车太慢提前刹停，完全可以直接补调 `edit_ego` 提速再 `verify_attack`，无需重做攻击车！\n"
        f"- **硬门禁对齐**：合格事故必须同时满足 `PDM < {pdm_threshold}`、`first_violation_step >= 6`（整数步，t>=3.0s）且违规类型匹配（{mode_txt}）；若 `early_violation=true`（`first_violation_step < 6`）或 `mode_match=false` 属不合格，**禁止直接 `finish_edit`**，应继续调整后重新 `verify_attack`。\n"
        "- **无论是否添加攻击车，完成编辑后都应先调 `verify_attack` 确认最新闭环达标再 `finish_edit`**。"
    )


SYSTEM_PROMPT = _build_system_prompt(get_pdm_failure_threshold(), None)


def _safe_error_text(res: Any, inner: Any) -> str:
    if isinstance(inner, dict):
        sh = inner.get("shared_history")
        if isinstance(sh, dict) and sh.get("reason"):
            return str(sh["reason"])
        if inner.get("reason"):
            return str(inner["reason"])
        if inner.get("message"):
            return str(inner["message"])
    if isinstance(res, dict):
        err = res.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if err is not None:
            return str(err)
    return str(res)[:300]


def _normalize_turn_tool_calls(tool_calls: list[Any], step: int, session_seen_ids: set[str]) -> list[dict[str, Any]]:
    """Ensure every tool call has a globally unique, non-empty id across the entire session (collision-free even for adversarial duplicates)."""
    normalized: list[dict[str, Any]] = []
    for idx, raw_tc in enumerate(tool_calls, start=1):
        tc = deepcopy(raw_tc) if isinstance(raw_tc, dict) else {}
        raw_id = tc.get("id")
        base_id = str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else f"tc_{step}_{idx}"
        cand = base_id
        suffix = 2
        while cand in session_seen_ids:
            cand = f"{base_id}__dup{suffix}"
            suffix += 1
        session_seen_ids.add(cand)
        tc["id"] = cand
        normalized.append(tc)
    return normalized


def _call_atomic_safe(run_atomic_fn, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        res = run_atomic_fn(payload)
        return res if isinstance(res, dict) else {"status": "error", "error": {"message": str(res)[:300]}}
    except Exception as exc:
        return {"status": "error", "error": {"type": type(exc).__name__, "message": str(exc)[:300]}}


def run_autonomous_edit(
    *,
    scene_ref: dict[str, Any],
    goal_instruction: str,
    reference_bev_image: str | None = None,
    base_bev_image: str | None = None,
    ego_reference_frames_path: str | None = None,
    target_failure_mode: str | None = None,
    max_steps: int = 8,
    timeout: int = 480,
    llm_client: Any = None,
    runtime_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run Tool 05 internal ReAct coordinator with immutable original-E0 base, atomic native export lifecycle,
    single-source SE(3) conservation, and strict verification state tracking."""
    from agent.llm_client import LLMClient
    from tools.tool05_attack_vehicle_editor.real import run as run_atomic_t05

    client = llm_client or LLMClient(component="attack_editor")
    rt_root = _runtime_root(runtime_dir)
    rt_root.mkdir(parents=True, exist_ok=True)
    pdm_threshold = get_pdm_failure_threshold()

    orig_scene_ref = dict(scene_ref)
    work_scene_ref = dict(scene_ref)
    work_frames = Path(work_scene_ref["frames_path"]).expanduser().resolve()
    orig_scene_dir = work_frames.parent.parent
    orig_frames_path = orig_scene_dir / "metadata" / "frames.json"
    deletable_set = list_deletable_rigid_tracks(orig_scene_dir)

    # Authoritative scene state (single source of truth; no redundant drifting booleans or duplicated copies)
    scene_rev: int = 0
    verified_rev: int | None = None
    deleted_tracks_accum: list[str] = []
    # Single active added attack vehicle binding (physics world traj + merged 3DGS assets + added_vehicle_assets)
    attack_actor: dict[str, Any] | None = None
    # Authoritative current Tool 05 export result (must have distinct frozen_scene_path & native simulation_input!)
    current_export: dict[str, Any] | None = None
    current_export_rev: int | None = None

    current_ego_ref: str | None = ego_reference_frames_path
    current_ego_ref_rev: int | None = 0 if ego_reference_frames_path else None
    last_verify_result: dict[str, Any] | None = None
    attack_budget_exhausted: bool = False
    attack_retry_blocked_rev: int | None = None

    finished: bool = False
    timed_out: bool = False
    trace: list[dict[str, Any]] = []
    verify_bev_msg_refs: list[tuple[int, str]] = []
    session_seen_tc_ids: set[str] = set()

    vehs = _summarize_scene_vehicles(work_frames, deletable_set)
    base_v0 = _ego_speed_t0(work_frames)

    user_text = (
        f"编辑目标:\n{goal_instruction}\n\n"
        f"当前底场景状态:\n"
        "- scene_token: " + str(work_scene_ref.get("scene_token")) + "\n"
        f"- 当前自车初速 base_v0: {base_v0} m/s\n"
        f"- 当前验收阈值 PDM < {pdm_threshold}，目标失败类型: {target_failure_mode or '未显式指定'}\n"
        f"- t=0 附近车辆列表（EGO 后轴系: lon_m>0前方, lat_m>0左侧, lat_m<0右侧; deletable=true 才可删）:\n"
        f"{json.dumps(vehs, ensure_ascii=False, indent=2)}\n\n"
        f"请自主决定编辑步骤；完成编辑后请调 verify_attack 确认闭环效果再 finish_edit。"
    )
    user_content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    if reference_bev_image and Path(reference_bev_image).is_file():
        user_content.append({"type": "image_url", "image_url": {"url": _encode_image(Path(reference_bev_image))}})
    if base_bev_image and Path(base_bev_image).is_file():
        user_content.append({"type": "image_url", "image_url": {"url": _encode_image(Path(base_bev_image))}})

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _build_system_prompt(pdm_threshold, target_failure_mode)},
        {"role": "user", "content": user_content},
    ]

    loop_t0 = time.monotonic()
    cap_raw = (os.getenv("ADAGENT_TOOL05_TIMEOUT_S") or "").strip()
    try:
        budget_s = min(int(timeout), int(cap_raw)) if cap_raw and int(cap_raw) > 0 else int(timeout)
    except ValueError:
        budget_s = int(timeout)

    def _budget_remaining_s() -> float:
        if budget_s <= 0:
            return float(timeout)
        return float(budget_s) - (time.monotonic() - loop_t0)

    def _remaining_timeout() -> int:
        return max(10, int(_budget_remaining_s()))

    def _dehydrate_all_verify_bevs() -> None:
        for _midx, _prev_path in verify_bev_msg_refs:
            _m = messages[_midx]
            if isinstance(_m.get("content"), list) and any(
                isinstance(_p, dict) and _p.get("type") == "image_url" for _p in _m["content"]
            ):
                _m["content"] = [
                    _p for _p in _m["content"] if not (isinstance(_p, dict) and _p.get("type") == "image_url")
                ] + [{"type": "text", "text": f"[Earlier verify_attack Rollout BEV image dehydrated; path={_prev_path}]"}]

    def _bump_scene_rev() -> None:
        nonlocal scene_rev
        scene_rev += 1
        _dehydrate_all_verify_bevs()

    def _active_target_track() -> str | None:
        return str(attack_actor["track_id"]) if attack_actor is not None else None

    def _is_verify_valid() -> bool:
        return (
            isinstance(last_verify_result, dict)
            and last_verify_result.get("status") == "ok"
            and last_verify_result.get("verify_valid") is True
            and verified_rev is not None
            and verified_rev == scene_rev
        )

    def _finalize_native_export_package(
        raw_export: dict[str, Any],
        *,
        deleted_list: list[str],
        actor_binding: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Ensure raw_export has a validated, self-consistent native simulation_input matching deleted_list & actor_binding."""
        out = deepcopy(raw_export)
        sim_in = out.get("simulation_input")
        if not isinstance(sim_in, dict):
            raise ValueError("Atomic export missing simulation_input dict")
        src_dir = sim_in.get("scenario_data_folder_path")
        pkl_name = sim_in.get("scenario_pkl_file_name") or "all_scenarios.pkl"
        if not src_dir or not Path(str(src_dir), str(pkl_name)).is_file():
            raise FileNotFoundError(f"Atomic export missing native PKL: {src_dir}/{pkl_name}")

        need_mutate = bool(deleted_list) or (
            actor_binding is not None
            and (
                actor_binding.get("added_vehicle_assets")
                or (
                    actor_binding.get("merged_asset_folder_path")
                    and Path(str(actor_binding["merged_asset_folder_path"])).resolve()
                    != Path(str(sim_in.get("asset_folder_path") or "")).resolve()
                )
            )
        )
        if need_mutate:
            out_native_dir = rt_root / f"int_native_{uuid.uuid4().hex[:10]}" / "native_attack"
            mutated = mutate_native_export_package(
                prev_export_dir=src_dir,
                pkl_name=str(pkl_name),
                out_export_dir=out_native_dir,
                deleted_tracks=deleted_list,
                added_vehicle_assets=(actor_binding.get("added_vehicle_assets") if actor_binding is not None else []),
                asset_folder_path=(
                    actor_binding.get("merged_asset_folder_path")
                    if (actor_binding is not None and actor_binding.get("merged_asset_folder_path"))
                    else sim_in.get("asset_folder_path")
                ),
                frame_count=sim_in.get("frame_count"),
            )
            out["simulation_input"] = mutated["simulation_input"]
        out["target_track"] = str(actor_binding["track_id"]) if actor_binding is not None else None
        if actor_binding is None and out.get("operation") and out.get("operation") != "ego_only":
            out["operation"] = "ego_only"
        ok_pkg, pkg_errs = validate_native_simulation_input(
            out.get("simulation_input"),
            frozen_scene_path=out.get("frozen_scene_path"),
            deleted_tracks=deleted_list,
            expected_target_track=out.get("target_track"),
        )
        if not ok_pkg:
            raise ValueError(f"Invalid native simulation_input package: {'; '.join(pkg_errs)}")
        return out

    def _ensure_exportable_result() -> dict[str, Any] | None:
        nonlocal current_export, current_export_rev
        if current_export is not None and current_export_rev == scene_rev:
            ok_pkg, _ = validate_native_simulation_input(
                current_export.get("simulation_input"),
                frozen_scene_path=current_export.get("frozen_scene_path"),
                deleted_tracks=deleted_tracks_accum,
                expected_target_track=_active_target_track(),
            )
            if ok_pkg:
                return current_export
        # Materialize delete-only export cleanly via atomic ego_only when only deletions occurred
        if current_export is None and deleted_tracks_accum:
            res = _call_atomic_safe(run_atomic_t05, {
                "scene_ref": orig_scene_ref,
                "delete_vehicle_tracks": deleted_tracks_accum,
                "timeout": _remaining_timeout(),
            })
            inner = res.get("result") if isinstance(res.get("result"), dict) else None
            if (
                res.get("status") == "success"
                and isinstance(inner, dict)
                and inner.get("status") == "completed"
                and isinstance(inner.get("simulation_input"), dict)
            ):
                try:
                    current_export = _finalize_native_export_package(
                        inner, deleted_list=deleted_tracks_accum, actor_binding=attack_actor
                    )
                    current_export_rev = scene_rev
                    return current_export
                except Exception:
                    return None
        return None

    def _record_verify_outcome(v_out: dict[str, Any], *, is_auto: bool = False) -> None:
        nonlocal last_verify_result, verified_rev, current_ego_ref, current_ego_ref_rev
        v_out = dict(v_out)
        v_out["scene_rev"] = scene_rev
        tgt = _active_target_track()
        v_out["attack_track_check"] = _check_attack_track_present(work_frames, tgt) if tgt else None
        is_valid = bool(v_out.get("status") == "ok" and v_out.get("verify_valid") is True)
        v_out["verify_valid"] = is_valid
        last_verify_result = v_out
        if is_valid:
            verified_rev = scene_rev
            if v_out.get("ego_sim_frames_path"):
                current_ego_ref = v_out["ego_sim_frames_path"]
                current_ego_ref_rev = scene_rev
        else:
            if current_ego_ref_rev != scene_rev:
                current_ego_ref = None
                current_ego_ref_rev = None
        if is_auto:
            trace.append({
                "step": step,
                "tool": "auto_verify_attack",
                "args": {},
                "result": v_out,
                "elapsed_s": v_out.get("elapsed_s", 0),
            })

    known_tools = {t["function"]["name"] for t in INTERNAL_TOOLS}

    for step in range(1, max(0, int(max_steps)) + 1):
        if budget_s > 0 and _budget_remaining_s() <= 0:
            timed_out = True
            print(f"  [Tool05-Internal] reached total wall-clock budget ({budget_s}s) before step {step}; stopping cleanly.", flush=True)
            break
        resp = client.call_functions(messages=messages, tools=INTERNAL_TOOLS)
        msg = resp.get("message") if isinstance(resp, dict) and isinstance(resp.get("message"), dict) else (resp if isinstance(resp, dict) else {})
        raw_tool_calls = msg.get("tool_calls") or (resp.get("tool_calls") if isinstance(resp, dict) else None) or []
        content = msg.get("content") if msg.get("content") is not None else ((resp.get("content") if isinstance(resp, dict) else None) or "")
        tool_calls = _normalize_turn_tool_calls(list(raw_tool_calls), step, session_seen_tc_ids) if raw_tool_calls else []
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls
        messages.append(assistant_msg)

        if not tool_calls:
            messages.append({
                "role": "user",
                "content": "请直接调用工具（delete_vehicles / edit_ego / add_attack_vehicle / verify_attack / finish_edit）。",
            })
            continue

        step_verify_bev: tuple[str, int] | None = None
        for tc in tool_calls:
            tc_id = tc["id"]
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            fn_name = str(fn.get("name") or "")
            raw_args = fn.get("arguments", "{}")
            t0 = time.monotonic()

            if finished:
                tool_out = {"status": "skipped", "reason": "finish_edit already invoked earlier in this turn"}
                _el = round(time.monotonic() - t0, 2)
                trace.append({"step": step, "tool": fn_name or "unknown", "args": {}, "result": tool_out, "elapsed_s": _el})
                record_tool_exchange({"id": tc_id, "function": {"name": fn_name, "arguments": {}}}, tool_out, f"internal_t05/{step}/{tc_id}", elapsed_seconds=_el)
                messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name or "unknown", "content": json.dumps(tool_out, ensure_ascii=False)})
                continue

            if fn_name not in known_tools:
                tool_out = {"status": "error", "error": f"Unknown tool: {fn_name!r}. Valid tools: {sorted(known_tools)}"}
                _el = round(time.monotonic() - t0, 2)
                trace.append({"step": step, "tool": fn_name or "unknown", "args": {}, "result": tool_out, "elapsed_s": _el})
                record_tool_exchange({"id": tc_id, "function": {"name": fn_name, "arguments": {}}}, tool_out, f"internal_t05/{step}/{tc_id}", elapsed_seconds=_el)
                messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name or "unknown", "content": json.dumps(tool_out, ensure_ascii=False)})
                continue

            try:
                if isinstance(raw_args, str):
                    parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                elif raw_args is None:
                    parsed_args = {}
                else:
                    parsed_args = raw_args
                if not isinstance(parsed_args, dict):
                    raise ValueError(f"Tool arguments must be a JSON object, got {type(parsed_args).__name__}")
                args: dict[str, Any] = parsed_args
            except Exception as arg_err:
                tool_out = {"status": "error", "error": f"Invalid tool arguments for {fn_name}: {arg_err}"}
                _el = round(time.monotonic() - t0, 2)
                trace.append({"step": step, "tool": fn_name, "args": {"_raw": str(raw_args)[:200]}, "result": tool_out, "elapsed_s": _el})
                record_tool_exchange({"id": tc_id, "function": {"name": fn_name, "arguments": {}}}, tool_out, f"internal_t05/{step}/{tc_id}", elapsed_seconds=_el)
                messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name, "content": json.dumps(tool_out, ensure_ascii=False)})
                continue

            # Enforce total wall-clock budget before launching any expensive sub-operation within a multi-call turn
            if fn_name in ("edit_ego", "add_attack_vehicle", "verify_attack") and budget_s > 0 and _budget_remaining_s() <= 0:
                timed_out = True
                tool_out = {"status": "error", "scene_rev": scene_rev, "error": f"Total wall-clock budget ({budget_s}s) exhausted before {fn_name}."}
                _el = round(time.monotonic() - t0, 2)
                trace.append({"step": step, "tool": fn_name, "args": args, "result": tool_out, "elapsed_s": _el})
                record_tool_exchange({"id": tc_id, "function": {"name": fn_name, "arguments": args}}, tool_out, f"internal_t05/{step}/{tc_id}", elapsed_seconds=_el)
                messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name, "content": json.dumps(tool_out, ensure_ascii=False)})
                continue

            print(f"  [Tool05-Internal step {step}] -> {fn_name}({json.dumps(args, ensure_ascii=False)[:180]})", flush=True)

            if fn_name == "finish_edit":
                if _active_target_track() and not _is_verify_valid():
                    exportable = _ensure_exportable_result()
                    if exportable is not None:
                        print("  [Tool05-Internal] auto-running final verify_attack before finish_edit...", flush=True)
                        v_out = _run_lightweight_sim(exportable, target_failure_mode=target_failure_mode)
                        _record_verify_outcome(v_out, is_auto=True)
                finished = True
                step_verify_bev = None
                tool_out = {
                    "status": "finished",
                    "summary": args.get("summary", ""),
                    "scene_rev": scene_rev,
                    "verified_rev": verified_rev,
                    "verify_valid": _is_verify_valid(),
                    "last_verify": last_verify_result,
                }
                _el = round(time.monotonic() - t0, 2)
                trace.append({"step": step, "tool": fn_name, "args": args, "result": tool_out, "elapsed_s": _el})
                record_tool_exchange({"id": tc_id, "function": {"name": fn_name, "arguments": args}}, tool_out, f"internal_t05/{step}/{tc_id}", elapsed_seconds=_el)
                messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name, "content": json.dumps(tool_out, ensure_ascii=False)})

            elif fn_name == "delete_vehicles":
                req_ids = [str(x) for x in (args.get("track_ids") or []) if str(x).strip()]
                try:
                    # 1) Stage physical scene deletion
                    del_dir = rt_root / f"int_del_{uuid.uuid4().hex[:10]}"
                    del_info = apply_vehicle_deletion(
                        scene_dir=work_frames.parent.parent,
                        out_scene_dir=del_dir / "scene",
                        track_ids=req_ids,
                    )
                    staged_scene = Path(del_info["cleaned_scene_dir"])
                    staged_frames = Path(del_info["frames_path"])
                    staged_deleted_accum = sorted(set(deleted_tracks_accum) | {str(t) for t in del_info["deleted_tracks"]})
                    Path(del_info["deleted_tracks_json"]).write_text(
                        json.dumps(staged_deleted_accum, indent=2) + "\n", encoding="utf-8"
                    )
                    staged_work_scene_ref = dict(
                        work_scene_ref,
                        sample_root=str(staged_scene),
                        frames_path=str(staged_frames),
                        cameras_path=str(staged_scene / "metadata/cameras.json"),
                        manifest_path=str(staged_scene / "manifest.json"),
                    )
                    # If the active added attack track itself was deleted, clear the attack actor cleanly (P1-1!)
                    staged_actor = None if (attack_actor is not None and str(attack_actor["track_id"]) in set(req_ids)) else attack_actor

                    # 2) Stage native export package update in a SEPARATE native_attack dir (P0-1!)
                    staged_export = None
                    if current_export is not None:
                        base_exp = deepcopy(current_export)
                        base_exp["frozen_scene_path"] = str(staged_scene)
                        base_exp["frames_path"] = str(staged_frames)
                        staged_export = _finalize_native_export_package(
                            base_exp,
                            deleted_list=staged_deleted_accum,
                            actor_binding=staged_actor,
                        )

                    # 3) Atomic commit ONLY after both physical scene and native PKL package succeed!
                    work_frames = staged_frames
                    work_scene_ref = staged_work_scene_ref
                    deleted_tracks_accum = staged_deleted_accum
                    attack_actor = staged_actor
                    step_verify_bev = None
                    _bump_scene_rev()
                    if staged_export is not None:
                        current_export = staged_export
                        current_export_rev = scene_rev

                    rem = _summarize_scene_vehicles(work_frames, deletable_set)
                    tool_out = {
                        "status": "ok",
                        "scene_rev": scene_rev,
                        "deleted_tracks": deleted_tracks_accum,
                        "target_track": _active_target_track(),
                        "removed_box_instances": del_info["removed_box_instances"],
                        "remaining_nearby_vehicles": rem[:10],
                    }
                except Exception as exc:
                    tool_out = {"status": "error", "error": str(exc), "scene_rev": scene_rev}
                _el = round(time.monotonic() - t0, 2)
                trace.append({"step": step, "tool": fn_name, "args": args, "result": tool_out, "elapsed_s": _el})
                record_tool_exchange({"id": tc_id, "function": {"name": fn_name, "arguments": args}}, tool_out, f"internal_t05/{step}/{tc_id}", elapsed_seconds=_el)
                messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name, "content": json.dumps(tool_out, ensure_ascii=False)})

            elif fn_name == "edit_ego":
                # ALWAYS materialize canonical original-E0 physical scene (immutable E0 + deleted_tracks + active attack_actor)
                ego_input_ref = _build_canonical_ego_input_scene(
                    orig_scene_dir=orig_scene_dir,
                    base_scene_ref=orig_scene_ref,
                    deleted_tracks=deleted_tracks_accum,
                    attack_actor=attack_actor,
                    runtime_root=rt_root,
                )
                call_in: dict[str, Any] = {
                    "scene_ref": ego_input_ref,
                    "edit_ego": True,
                    "add_attack_vehicle": False,
                    "timeout": _remaining_timeout(),
                }
                if reference_bev_image:
                    call_in["reference_bev_image"] = reference_bev_image
                if args.get("target_speed_mps") is not None:
                    call_in["ego_target_speed_mps"] = float(args["target_speed_mps"])
                if args.get("ego_instruction"):
                    call_in["ego_instruction"] = str(args["ego_instruction"])
                if args.get("ego_zone"):
                    call_in["ego_zone"] = args["ego_zone"]
                res = _call_atomic_safe(run_atomic_t05, call_in)
                inner = res.get("result") if isinstance(res.get("result"), dict) else {}
                if (
                    res.get("status") == "success"
                    and inner.get("status") == "completed"
                    and isinstance(inner.get("simulation_input"), dict)
                ):
                    try:
                        staged_export = _finalize_native_export_package(
                            inner, deleted_list=deleted_tracks_accum, actor_binding=attack_actor
                        )
                        fp = staged_export.get("frozen_scene_path")
                        if not fp or not (Path(fp) / "metadata/frames.json").is_file():
                            raise FileNotFoundError(f"edit_ego missing frozen frames.json: {fp}")
                        clean_dir = _make_clean_scene_view(Path(fp), orig_scene_dir, deleted_tracks_accum, tag="ego_view", runtime_root=rt_root)
                        work_frames = clean_dir / "metadata/frames.json"
                        work_scene_ref = dict(
                            work_scene_ref,
                            sample_root=str(clean_dir),
                            frames_path=str(work_frames),
                            cameras_path=str(clean_dir / "metadata/cameras.json"),
                            manifest_path=str(clean_dir / "manifest.json"),
                        )
                        step_verify_bev = None
                        _bump_scene_rev()
                        current_export = staged_export
                        current_export_rev = scene_rev
                        tgt = _active_target_track()
                        tool_out = {
                            "status": "ok",
                            "scene_rev": scene_rev,
                            "inner_status": inner.get("status"),
                            "new_ego_v0_mps": _ego_speed_t0(work_frames),
                            "executed_route": _summarize_ego_history_egoup(work_frames, orig_frames_path),
                            "attack_vehicle_preserved": attack_actor is not None,
                            "attack_track_check": _check_attack_track_present(work_frames, tgt) if tgt else None,
                        }
                    except Exception as exp_err:
                        tool_out = {
                            "status": "error",
                            "scene_rev": scene_rev,
                            "inner_status": "export_invalid",
                            "error": str(exp_err),
                        }
                else:
                    err_msg = _safe_error_text(res, inner)
                    tool_out = {
                        "status": "error",
                        "scene_rev": scene_rev,
                        "inner_status": inner.get("status") or res.get("status") or "error",
                        "error": err_msg,
                        "hint": "edit_ego 未生成有效可执行场景（已保留上一可用状态）。若因纯调速导致前 1.5s 轻微压线，请改用更贴近原速的 target_speed_mps 或改传 ego_zone + ego_instruction 重新规划路内轨迹；若因背景车阻挡，先 delete_vehicles 清障。",
                    }
                _el = round(time.monotonic() - t0, 2)
                trace.append({"step": step, "tool": fn_name, "args": args, "result": tool_out, "elapsed_s": _el})
                record_tool_exchange({"id": tc_id, "function": {"name": fn_name, "arguments": args}}, tool_out, f"internal_t05/{step}/{tc_id}", elapsed_seconds=_el)
                messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name, "content": json.dumps(tool_out, ensure_ascii=False)})

            elif fn_name == "add_attack_vehicle":
                if attack_budget_exhausted or attack_retry_blocked_rev == scene_rev:
                    tool_out = {
                        "status": "unable_to_complete",
                        "scene_rev": scene_rev,
                        "budget_exhausted": attack_budget_exhausted,
                        "retry_allowed": False,
                        "recovery_action": "stop_and_report",
                        "reason": (
                            "Upstream attack search budget is already exhausted for this base scene; further add_attack_vehicle calls are blocked."
                            if attack_budget_exhausted
                            else "Upstream retry policy blocked repeating add_attack_vehicle on the unchanged scene revision; modify the scene or call finish_edit."
                        ),
                    }
                else:
                    pre_sim_info: dict[str, Any] | None = None
                    if current_ego_ref_rev != scene_rev or not current_ego_ref:
                        current_ego_ref = None
                        current_ego_ref_rev = None
                        exportable = _ensure_exportable_result()
                        if exportable is not None:
                            print("  [Tool05-Internal] running pre-attack lightweight sim to refresh ego trajectory...", flush=True)
                            pre_sim_info = _run_lightweight_sim(exportable, target_failure_mode=target_failure_mode)
                            if pre_sim_info.get("status") == "ok" and pre_sim_info.get("ego_sim_frames_path"):
                                current_ego_ref = pre_sim_info["ego_sim_frames_path"]
                                current_ego_ref_rev = scene_rev
                            trace.append({
                                "step": step,
                                "tool": "pre_attack_sim",
                                "args": {},
                                "result": {k: v for k, v in pre_sim_info.items() if k != "rollout_bev_image"},
                                "elapsed_s": pre_sim_info.get("elapsed_s", 0),
                            })

                    if not current_ego_ref or current_ego_ref_rev != scene_rev:
                        tool_out = {
                            "status": "error",
                            "scene_rev": scene_rev,
                            "error": "Missing fresh ego_reference_frames_path for current scene revision (pre-attack sim failed or unavailable).",
                        }
                    else:
                        # Single-attack 1-to-1 asset integrity (P1-2): if an attack vehicle already exists, strip it before adding the replacement!
                        atk_input_scene_ref = (
                            _strip_track_from_physical_scene(work_frames.parent.parent, str(attack_actor["track_id"]), rt_root, work_scene_ref)
                            if attack_actor is not None
                            else work_scene_ref
                        )
                        call_in = {
                            "scene_ref": atk_input_scene_ref,
                            "edit_ego": False,
                            "add_attack_vehicle": True,
                            "ego_reference_frames_path": current_ego_ref,
                            "attack_maneuver": args["attack_maneuver"],
                            "attack_instruction": args["attack_instruction"],
                            "timeout": _remaining_timeout(),
                        }
                        if reference_bev_image:
                            call_in["reference_bev_image"] = reference_bev_image
                        if args.get("attack_zone"):
                            call_in["attack_zone"] = args["attack_zone"]
                        if args.get("attack_vehicle_class"):
                            call_in["attack_vehicle_class"] = args["attack_vehicle_class"]
                        res = _call_atomic_safe(run_atomic_t05, call_in)
                        inner = res.get("result") if isinstance(res.get("result"), dict) else {}
                        if (
                            res.get("status") == "success"
                            and inner.get("status") == "completed"
                            and isinstance(inner.get("simulation_input"), dict)
                        ):
                            try:
                                new_target_track = str(inner.get("target_track") or "synthetic_vehicle_001")
                                fp = inner.get("frozen_scene_path")
                                if not fp or not (Path(fp) / "metadata/frames.json").is_file():
                                    raise FileNotFoundError(f"add_attack_vehicle missing frozen frames.json: {fp}")
                                frozen_frames_p = Path(fp) / "metadata/frames.json"
                                traj = _extract_world_actor_trajectory(frozen_frames_p, new_target_track)
                                if not any(rec is not None for rec in traj):
                                    raise ValueError(f"Added attack track {new_target_track!r} not found in frozen frames.json")
                                sim_in = inner["simulation_input"]
                                added_assets: list[dict[str, Any]] = []
                                pkl_p = Path(str(sim_in.get("scenario_data_folder_path") or "")) / str(sim_in.get("scenario_pkl_file_name") or "all_scenarios.pkl")
                                if pkl_p.is_file():
                                    try:
                                        meta_pkl = read_native_package_metadata(pkl_p.parent, pkl_p.name)
                                        added_assets = list(meta_pkl.get("added_vehicle_assets") or [])
                                    except Exception:
                                        added_assets = []
                                staged_actor = {
                                    "track_id": new_target_track,
                                    "world_traj": traj,
                                    "merged_asset_folder_path": sim_in.get("asset_folder_path"),
                                    "added_vehicle_assets": added_assets,
                                }
                                staged_export = _finalize_native_export_package(
                                    inner, deleted_list=deleted_tracks_accum, actor_binding=staged_actor
                                )
                                clean_dir = _make_clean_scene_view(Path(fp), orig_scene_dir, deleted_tracks_accum, tag="atk_view", runtime_root=rt_root)
                                work_frames = clean_dir / "metadata/frames.json"
                                work_scene_ref = dict(
                                    work_scene_ref,
                                    sample_root=str(clean_dir),
                                    frames_path=str(work_frames),
                                    cameras_path=str(clean_dir / "metadata/cameras.json"),
                                    manifest_path=str(clean_dir / "manifest.json"),
                                )
                                attack_actor = staged_actor
                                step_verify_bev = None
                                _bump_scene_rev()
                                current_export = staged_export
                                current_export_rev = scene_rev
                                tool_out = {
                                    "status": "ok",
                                    "scene_rev": scene_rev,
                                    "inner_status": "completed",
                                    "target_track": new_target_track,
                                    "used_fresh_ego_sim": pre_sim_info is not None,
                                    "next_hint": "请调用 verify_attack 验证当前攻击车在闭环中的真实事故效果。",
                                }
                            except Exception as atk_err:
                                tool_out = {
                                    "status": "error",
                                    "scene_rev": scene_rev,
                                    "inner_status": "export_invalid",
                                    "error": str(atk_err),
                                }
                        else:
                            detail = inner.get("detail") if isinstance(inner.get("detail"), dict) else {}
                            err_msg = _safe_error_text(res, inner)
                            b_exhausted = detail.get("budget_exhausted") if "budget_exhausted" in detail else None
                            retry_allowed = detail.get("retry_allowed")
                            recovery_action = detail.get("recovery_action")
                            if b_exhausted is True:
                                attack_budget_exhausted = True
                            if retry_allowed is False and recovery_action == "stop_and_report":
                                attack_retry_blocked_rev = scene_rev
                            tool_out = {
                                "status": "unable_to_complete",
                                "scene_rev": scene_rev,
                                "stop_reason": inner.get("stop_reason") if isinstance(inner, dict) else None,
                                "reason": err_msg,
                                "budget_exhausted": b_exhausted,
                                "budget_scope": detail.get("budget_scope"),
                                "retry_allowed": retry_allowed,
                                "recovery_action": recovery_action,
                                "recovery_hint": detail.get("recovery_hint"),
                            }
                _el = round(time.monotonic() - t0, 2)
                trace.append({"step": step, "tool": fn_name, "args": args, "result": tool_out, "elapsed_s": _el})
                record_tool_exchange({"id": tc_id, "function": {"name": fn_name, "arguments": args}}, tool_out, f"internal_t05/{step}/{tc_id}", elapsed_seconds=_el)
                messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name, "content": json.dumps(tool_out, ensure_ascii=False)})

            elif fn_name == "verify_attack":
                _dehydrate_all_verify_bevs()
                step_verify_bev = None
                exportable = _ensure_exportable_result()
                if exportable is None:
                    tool_out = {
                        "status": "error",
                        "scene_rev": scene_rev,
                        "sim_executed": False,
                        "verify_valid": False,
                        "error": "尚无可执行且通过校验的原生导出场景可验证，请先执行编辑操作。",
                    }
                else:
                    v_out = _run_lightweight_sim(exportable, target_failure_mode=target_failure_mode)
                    _record_verify_outcome(v_out, is_auto=False)
                    if (
                        last_verify_result is not None
                        and last_verify_result.get("verify_valid")
                        and last_verify_result.get("rollout_bev_image")
                        and Path(str(last_verify_result["rollout_bev_image"])).is_file()
                    ):
                        step_verify_bev = (str(last_verify_result["rollout_bev_image"]), scene_rev)
                    tool_out = last_verify_result
                _el = round(time.monotonic() - t0, 2)
                trace.append({"step": step, "tool": fn_name, "args": args, "result": tool_out, "elapsed_s": _el})
                record_tool_exchange({"id": tc_id, "function": {"name": fn_name, "arguments": args}}, tool_out, f"internal_t05/{step}/{tc_id}", elapsed_seconds=_el)
                messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name, "content": json.dumps(tool_out, ensure_ascii=False)})

        if finished or timed_out:
            break
        if step_verify_bev is not None:
            bev_path_str, bev_rev = step_verify_bev
            if bev_rev == scene_rev and Path(bev_path_str).is_file():
                _dehydrate_all_verify_bevs()
                verify_bev_msg_refs.append((len(messages), bev_path_str))
                messages.append({
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"上述 verify_attack（scene_rev={bev_rev}）的真实闭环 Rollout BEV 图如下"
                                "（黄线=0-1.5s自车历史，橙线=1.5s+闭环轨迹，红框=违规帧，紫线=违规路沿）。"
                                "请直接观察自车实际走线与偏离/刹停位置，决定是否 finish_edit 或精准调整下一轮参数"
                                "（再次调用 edit_ego 严格从原始 E0 坐标系重新编辑，不会叠加前一次偏移）。"
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": _encode_image(Path(bev_path_str))}},
                    ],
                })

    final_res = _ensure_exportable_result()
    pkg_ok = False
    if final_res is not None:
        pkg_ok, _ = validate_native_simulation_input(
            final_res.get("simulation_input"),
            frozen_scene_path=final_res.get("frozen_scene_path"),
            deleted_tracks=deleted_tracks_accum,
            expected_target_track=_active_target_track(),
        )
    candidate_ready_for_t06 = bool(final_res is not None and pkg_ok)
    sim_executed = bool(isinstance(last_verify_result, dict) and last_verify_result.get("sim_executed") is True)
    verify_valid = _is_verify_valid()
    target_hit = bool(verify_valid and isinstance(last_verify_result, dict) and last_verify_result.get("triggered_failure") is True)
    edit_completed = bool(candidate_ready_for_t06 and scene_rev > 0)
    return {
        "status": "completed" if candidate_ready_for_t06 else "unable_to_complete",
        "scene_rev": scene_rev,
        "verified_rev": verified_rev,
        "edit_completed": edit_completed,
        "sim_executed": sim_executed,
        "verify_valid": verify_valid,
        "last_verify_stale": not verify_valid,
        "target_hit": target_hit,
        "finished": finished,
        "timed_out": timed_out,
        "budget_exhausted": bool(timed_out or attack_budget_exhausted),
        "candidate_ready_for_t06": candidate_ready_for_t06,
        "deleted_tracks": deleted_tracks_accum,
        "target_track": _active_target_track(),
        "last_verify": last_verify_result,
        "result": final_res if candidate_ready_for_t06 else None,
        "trace": trace,
    }
