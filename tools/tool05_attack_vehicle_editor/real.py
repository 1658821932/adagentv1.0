"""Tool 05 real adapter: Pure atomic 2-switch editor (edit_ego / add_attack_vehicle) with unified SubAgent search."""
from __future__ import annotations

import shutil

import base64
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from mcp_servers.scene_editing.adapter.service import EditingError, run_attack_editing
from .schemas import Input, PlacementZone

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ADV_CORE_DIR = PROJECT_ROOT / "mcp_servers" / "scene_editing" / "core" / "adversarial"
STRUCTURE_FACTS_SCRIPT = PROJECT_ROOT / "tools" / "tool01_failure_analyzer" / "structure_facts.py"
GIS_PYTHONS = (PROJECT_ROOT / "environments/simengine/bin/python", Path("/root/miniconda3/envs/simengine/bin/python"))
SCENE_EDITING_PYTHON = PROJECT_ROOT / "environments" / "scene_editing" / "bin" / "python"


def _gis_python() -> str | None:
    for c in GIS_PYTHONS:
        if c.is_file():
            return str(c)
    return None


def _load_tool04_base(attack_input_ref: str | None) -> dict:
    if not attack_input_ref:
        return {}
    p = Path(attack_input_ref).expanduser()
    if not p.is_file():
        raise EditingError("editing_input_invalid", f"attack_input_ref does not exist: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    res = raw.get("result") if isinstance(raw.get("result"), dict) else raw
    base = res.get("attack_input") if isinstance(res.get("attack_input"), dict) else {}
    return dict(base)


def _wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _e0_yaw_and_speed(frames_path: Path) -> tuple[float, float]:
    frames = json.loads(frames_path.read_text())
    m0 = frames[0]["ego2global"]
    yaw0 = math.atan2(float(m0[1][0]), float(m0[0][0]))
    v0 = 0.0
    if len(frames) >= 2:
        dt = (float(frames[1]["timestamp"]) - float(frames[0]["timestamp"])) / 1e6
        if dt > 1e-4:
            dx = float(frames[1]["ego2global"][0][3]) - float(m0[0][3])
            dy = float(frames[1]["ego2global"][1][3]) - float(m0[1][3])
            v0 = math.hypot(dx, dy) / dt
    return yaw0, v0


def _e0_en_to_local(frames_path: Path, xy_en: list[float]) -> list[float] | None:
    """Pure coordinate rotation: E0-relative [x_east, y_north] -> Tool 05 E0-heading local [x_fwd, y_left]."""
    try:
        yaw0, _ = _e0_yaw_and_speed(frames_path)
        dx, dy = float(xy_en[0]), float(xy_en[1])
        c, s = math.cos(yaw0), math.sin(yaw0)
        return [round(c * dx + s * dy, 3), round(-s * dx + c * dy, 3)]
    except Exception:
        return None


def _en_pose_to_local(yaw0: float, xy_en: list[float], yaw_deg_en: float) -> tuple[list[float], float]:
    c0, s0 = math.cos(yaw0), math.sin(yaw0)
    dx, dy = float(xy_en[0]), float(xy_en[1])
    xy_local = [round(c0 * dx + s0 * dy, 3), round(-s0 * dx + c0 * dy, 3)]
    yaw_local = round(_wrap_angle(math.radians(float(yaw_deg_en)) - yaw0), 4)
    return xy_local, yaw_local


def _validate_ego_route_physically(frames_path: Path, route_local: dict) -> tuple[bool, str, dict | None]:
    """Run exact fast physical + official drivable-area + static-actor collision check (<0.3s)."""
    try:
        import scipy  # noqa: F401
        import shapely  # noqa: F401
        has_deps = True
    except Exception:
        has_deps = False

    if not has_deps and SCENE_EDITING_PYTHON.is_file():
        script = f"""
import json, sys
from pathlib import Path
sys.path.insert(0, {str(PROJECT_ROOT)!r})
from tools.tool05_attack_vehicle_editor.real import _validate_ego_route_physically
ok, msg, rep = _validate_ego_route_physically(Path({str(frames_path)!r}), {route_local!r})
print(json.dumps({{"ok": ok, "msg": msg}}, ensure_ascii=False))
"""
        proc = subprocess.run([str(SCENE_EDITING_PYTHON), "-c", script], capture_output=True, text=True, timeout=30)
        if proc.returncode == 0 and proc.stdout.strip():
            for ln in reversed(proc.stdout.splitlines()):
                ln = ln.strip()
                if ln.startswith("{") and ln.endswith("}"):
                    res = json.loads(ln)
                    return bool(res.get("ok")), str(res.get("msg", "")), None
        return False, (proc.stderr.strip() or proc.stdout.strip() or "ego route validation subprocess failed")[-300:], None

    if str(ADV_CORE_DIR) not in sys.path:
        sys.path.insert(0, str(ADV_CORE_DIR))
    try:
        import numpy as np
        import acceptance_policy as ap
        from ego_history import TAKEOVER_S, check_history_actors
        from ego_history_route import generate as generate_route
        from ego_road_checks import check_drivable_area_official, load_official_drivable
        from run_ego_reference import EGO_FRONT, EGO_REAR, EGO_WIDTH, ego_path_from_frames

        scene_dir = frames_path.parent.parent
        frames = json.loads(frames_path.read_text())
        acc = ap.for_new_run()
        xy, yaw, report, dense = generate_route(scene_dir, frames, route_local, acc)

        times, _, _ = ego_path_from_frames(frames)
        history_times = np.unique(np.r_[times[times <= TAKEOVER_S + 0.001], np.linspace(0.0, TAKEOVER_S, 61)])
        history_xy = np.column_stack([np.interp(history_times, times, xy[:, i]) for i in range(2)])
        history_yaw = np.interp(history_times, times, yaw)

        official = load_official_drivable(scene_dir / "metadata" / "map_drivable_official.json")
        relaxed_margin = min(float(acc["official_margin_m"]), -0.35)
        road_args = dict(front=EGO_FRONT, rear=EGO_REAR, width=EGO_WIDTH, min_margin_m=relaxed_margin)
        road = check_drivable_area_official(history_times, history_xy, history_yaw, official, **road_args)
        if road["worst_corner_margin_m"] < relaxed_margin:
            worst_v = max(road["violations"], key=lambda v: v["distance_outside_m"]) if road["violations"] else {}
            return False, (
                f"Leaves drivable area at t={worst_v.get('time_s', 0.0):.2f}s "
                f"(outside by {abs(road['worst_corner_margin_m']):.2f}m, allowed <= {abs(relaxed_margin):.2f}m). "
                "Shift the violating end (t=0 -> start_xy_en, t=1.5s -> end_xy_en) slightly inward onto the road."
            ), None
        dense_road = check_drivable_area_official(*dense, official, **road_args)
        if dense_road["worst_corner_margin_m"] < relaxed_margin:
            worst_v = max(dense_road["violations"], key=lambda v: v["distance_outside_m"]) if dense_road["violations"] else {}
            return False, (
                f"Dense route leaves drivable area at t={worst_v.get('time_s', 0.0):.2f}s "
                f"(outside by {abs(dense_road['worst_corner_margin_m']):.2f}m, allowed <= {abs(relaxed_margin):.2f}m)."
            ), None
        check_history_actors(frames, times, history_times, history_xy, history_yaw)
        return True, "ok", report
    except Exception as err:
        msg = str(err)
        if "acceleration or steering bounds" in msg.lower():
            sx, sy = float(route_local["start_xy_m"][0]), float(route_local["start_xy_m"][1])
            ex, ey = float(route_local["end_xy_m"][0]), float(route_local["end_xy_m"][1])
            dist = ((ex - sx) ** 2 + (ey - sy) ** 2) ** 0.5
            avg_v = 0.5 * (float(route_local["start_speed_mps"]) + float(route_local["end_speed_mps"]))
            dyaw = abs(math.degrees(math.atan2(
                math.sin(float(route_local["end_yaw_rad"]) - float(route_local["start_yaw_rad"])),
                math.cos(float(route_local["end_yaw_rad"]) - float(route_local["start_yaw_rad"])),
            )))
            dv = abs(float(route_local["end_speed_mps"]) - float(route_local["start_speed_mps"]))
            msg += (
                f" [Diagnostic: chord_len={dist:.2f}m vs avg_v*1.5s={avg_v*1.5:.2f}m, "
                f"|dyaw|={dyaw:.1f}deg, |dv|={dv:.2f}m/s. "
                "Fix: make chord_len match avg_v*1.5s within +-1.0m, align chord direction between start_yaw and end_yaw, keep |dyaw|<=22deg and |dv|<=4.5m/s.]"
            )
        return False, msg, None


def _lane_hints_near(placeable_lanes: list[list[list[float]]], center_xy: list[float], radius_m: float) -> list[dict]:
    """Summarize nearby directed lane centerlines in E0 East-North coordinates as soft visual hints."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    hints = []
    for ln in (placeable_lanes or []):
        if not isinstance(ln, list) or len(ln) < 2:
            continue
        best_d, best_i = 1e9, 0
        for i, pt in enumerate(ln):
            d = math.hypot(float(pt[0]) - cx, float(pt[1]) - cy)
            if d < best_d:
                best_d, best_i = d, i
        if best_d <= radius_m + 6.0:
            j = min(best_i + 1, len(ln) - 1)
            k = max(0, j - 1)
            yaw_deg = round(math.degrees(math.atan2(ln[j][1] - ln[k][1], ln[j][0] - ln[k][0])), 1)
            hints.append({
                "dist_m": round(best_d, 1),
                "nearest_pt_en": [round(float(ln[best_i][0]), 1), round(float(ln[best_i][1]), 1)],
                "lane_heading_deg": yaw_deg,
                "lane_end_pt_en": [round(float(ln[-1][0]), 1), round(float(ln[-1][1]), 1)],
            })
    hints.sort(key=lambda h: h["dist_m"])
    return hints[:4]


def _extract_json_obj(text: str) -> dict:
    raw = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.S)
    if m:
        raw = m.group(1)
    else:
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end > start:
            raw = raw[start : end + 1]
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("SubAgent response is not a JSON object")
    return obj


def search_ego_route_with_subagent(
    frames_path: Path,
    bev_image_path: Path | None,
    placeable_lanes: list[list[list[float]]],
    *,
    ego_zone: PlacementZone | None = None,
    ego_instruction: str | None = None,
    target_speed_mps: float | None = None,
    revision_feedback: str | None = None,
    llm_client=None,
    max_iters: int = 4,
) -> tuple[dict | None, list[dict]]:
    """Unified SubAgent search for free-form ego 0-1.5s route (no forced lane-centerline lock)."""
    yaw0, v0 = _e0_yaw_and_speed(frames_path)
    yaw0_deg = round(math.degrees(yaw0), 1)
    if llm_client is None:
        from agent.llm_client import LLMClient
        llm_client = LLMClient()

    zone_center = ego_zone.center_xy if ego_zone is not None else [0.0, 0.0]
    zone_radius = ego_zone.radius_m if ego_zone is not None else 10.0
    lane_hints = _lane_hints_near(placeable_lanes, zone_center, zone_radius)

    sys_prompt = (
        "You are Tool 05's Ego Trajectory SubAgent. Your job is to propose a physically valid 0-1.5s ego history "
        "route (start pose at t=0 -> takeover pose at t=1.5s) matching the Main Agent's high-level intent.\n"
        "Coordinate system on the BEV image:\n"
        "- Origin (0, 0) is original E0; +x is East (right), +y is North (up), 5m major grid ticks.\n"
        "- Heading yaw_deg: 0=East, +90=North, +/-180=West, -90=South.\n"
        "Freedom & rules:\n"
        "- You are NOT locked to a lane centerline! If the instruction asks for an off-center start (e.g. pulling out "
        "from the right road edge toward the lane center, or shifting lanes), place start_xy_en and end_xy_en freely "
        "inside the drivable road / light-green 3DGS area.\n"
        "- Physics: distance between start_xy_en and end_xy_en must roughly equal avg_speed * 1.5s "
        "(0.5*(start_speed_mps + end_speed_mps)*1.5). Keep steering smooth (<= ~35 deg turn in 1.5s) and avoid other vehicles.\n"
        "Reply ONLY with a single JSON object:\n"
        '{"start_xy_en": [x, y], "start_yaw_deg": deg, "start_speed_mps": v0, '
        '"end_xy_en": [x, y], "end_yaw_deg": deg, "end_speed_mps": v1, "reason": "brief explanation"}'
    )

    user_text = (
        f"Original E0 pose: xy=[0.0, 0.0], heading={yaw0_deg} deg, speed={v0:.2f} m/s.\n"
        f"Requested ego_zone (yellow dashed circle, soft guide): {ego_zone.model_dump() if ego_zone else 'none'}\n"
        f"Requested ego_instruction: {ego_instruction or 'Follow ego_zone naturally along the road'}\n"
        f"Requested target speed at 1.5s: {target_speed_mps if target_speed_mps is not None else 'keep natural / per instruction'}\n"
        f"Revision feedback: {revision_feedback or 'none'}\n"
        f"Nearby directed lane references (soft reference only, NOT mandatory snap): {json.dumps(lane_hints, ensure_ascii=False)}"
    )

    user_content: list[dict] = [{"type": "text", "text": user_text}]
    if bev_image_path is not None and bev_image_path.is_file():
        b64 = base64.b64encode(bev_image_path.read_bytes()).decode("ascii")
        user_content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})

    messages: list[dict] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]

    attempts: list[dict] = []
    for it in range(1, max_iters + 1):
        reply = llm_client.chat(messages)
        messages.append({"role": "assistant", "content": reply})
        try:
            proposal = _extract_json_obj(reply)
            s_xy, s_yaw = _en_pose_to_local(yaw0, proposal["start_xy_en"], proposal["start_yaw_deg"])
            e_xy, e_yaw = _en_pose_to_local(yaw0, proposal["end_xy_en"], proposal["end_yaw_deg"])
            s_spd = max(0.0, float(proposal["start_speed_mps"]))
            e_spd = max(0.0, float(proposal["end_speed_mps"]))
            route_local = {
                "start_xy_m": s_xy,
                "start_yaw_rad": s_yaw,
                "start_speed_mps": round(s_spd, 2),
                "end_xy_m": e_xy,
                "end_yaw_rad": e_yaw,
                "end_speed_mps": round(e_spd, 2),
            }
        except Exception as parse_err:
            attempts.append({"iter": it, "status": "parse_error", "error": str(parse_err)})
            messages.append({"role": "user", "content": f"JSON parse error: {parse_err}. Reply ONLY with valid JSON."})
            continue

        ok, msg, report = _validate_ego_route_physically(frames_path, route_local)
        attempts.append({
            "iter": it,
            "status": "passed" if ok else "rejected",
            "proposal_en": proposal,
            "route_local": route_local,
            "message": msg,
        })
        if ok:
            return route_local, attempts

        messages.append({
            "role": "user",
            "content": (
                f"Physical check rejected attempt {it}: {msg}\n"
                "Adjust start_xy_en, start_yaw_deg, start_speed_mps, end_xy_en, end_yaw_deg, or end_speed_mps "
                "so the 1.5s trajectory is physically feasible and stays inside the drivable road. Reply ONLY with JSON."
            ),
        })

    return None, attempts


def render_zone_overlay_bev(
    frames_path: Path,
    out_path: Path,
    *,
    ego_zone: PlacementZone | None = None,
    attack_zone: PlacementZone | None = None,
    sample_root: Path | None = None,
) -> tuple[Path | None, list[list[list[float]]]]:
    """Render static base BEV with translucent dashed circles for ego_zone (yellow) and attack_zone (purple).

    Also returns 3DGS-covered directed placeable_lanes in E0-relative [x_east, y_north] coordinates.
    """
    py = _gis_python()
    if not py:
        return None, []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ez = ego_zone.model_dump() if ego_zone is not None else None
    az = attack_zone.model_dump() if attack_zone is not None else None
    script = f"""
import importlib.util, json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure
from matplotlib.patches import Circle
_spec = importlib.util.spec_from_file_location('sf', {str(STRUCTURE_FACTS_SCRIPT)!r})
sf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sf)

frames = json.loads(Path({str(frames_path)!r}).read_text())
ox, oy = float(frames[0]['ego2global'][0][3]), float(frames[0]['ego2global'][1][3])
ez = {ez!r}
az = {az!r}

orig_savefig = Figure.savefig
def hooked(self, fname, *args, **kwargs):
    ax = self.axes[0]
    if ez is not None:
        cx, cy = ox + float(ez['center_xy'][0]), oy + float(ez['center_xy'][1])
        r = float(ez['radius_m'])
        ax.add_patch(Circle((cx, cy), r, facecolor='#facc15', edgecolor='#ca8a04', linestyle='--', linewidth=2.4, alpha=0.22, zorder=15))
        ax.add_patch(Circle((cx, cy), r, facecolor='none', edgecolor='#ca8a04', linestyle='--', linewidth=2.4, alpha=0.92, zorder=16))
        ax.text(cx, cy + r + 1.0, f"EGO zone (r={{r:.0f}}m)", color='#854d0e', fontsize=9, fontweight='bold', ha='center', zorder=17,
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='#ca8a04', alpha=0.88))
    if az is not None:
        cx, cy = ox + float(az['center_xy'][0]), oy + float(az['center_xy'][1])
        r = float(az['radius_m'])
        ax.add_patch(Circle((cx, cy), r, facecolor='#9333ea', edgecolor='#7e22ce', linestyle='--', linewidth=2.4, alpha=0.20, zorder=15))
        ax.add_patch(Circle((cx, cy), r, facecolor='none', edgecolor='#7e22ce', linestyle='--', linewidth=2.4, alpha=0.92, zorder=16))
        ax.text(cx, cy + r + 1.0, f"Attack zone (r={{r:.0f}}m)", color='#581c87', fontsize=9, fontweight='bold', ha='center', zorder=17,
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='#7e22ce', alpha=0.88))
    ax.set_title('PLANNED ZONES ON STATIC BASE BEV (E0 + lanes + 3DGS)')
    return orig_savefig(self, fname, *args, **kwargs)

Figure.savefig = hooked
sys.argv = [
    'structure_facts.py', '--frames-json', {str(frames_path)!r},
    *(['--sample-root', {str(sample_root)!r}] if {sample_root is not None!r} else []),
    '--out-bev', {str(out_path)!r}, '--out-traj', {str(out_path.with_suffix('.json'))!r},
    '--max-frames', '1', '--margin-m', '35.0', '--highlight-placeable-lanes',
    '--e0-radius-m', '35.0', '--other-max-frames', '1',
]
sf.main()
"""
    proc = subprocess.run([py, "-c", script], cwd=str(PROJECT_ROOT), env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)}, capture_output=True, text=True, timeout=90)
    lanes: list[list[list[float]]] = []
    if proc.returncode == 0 and proc.stdout:
        for line in reversed(proc.stdout.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    payload = json.loads(line)
                    if isinstance(payload.get("placeable_lanes"), list):
                        lanes = payload["placeable_lanes"]
                    break
                except Exception:
                    pass
    return (out_path if proc.returncode == 0 and out_path.is_file() else None), lanes


def run(input_data: dict) -> dict:
    try:
        llm_client = input_data.get("_llm_client")
        clean = {k: v for k, v in input_data.items() if k != "_llm_client"}
        data = Input.model_validate(clean)
        base = _load_tool04_base(data.attack_input_ref)
        scene_ref = data.scene_ref.model_dump(mode="json") if hasattr(data.scene_ref, "model_dump") else (data.scene_ref or base.get("scene_ref"))
        ref_bev = data.reference_bev_image or base.get("reference_bev_image")
        if not scene_ref:
            raise EditingError("editing_input_invalid", "Missing scene_ref (neither supplied nor found in attack_input_ref).")
        if not isinstance(scene_ref, dict) or not scene_ref.get("frames_path"):
            raise EditingError(
                "editing_input_invalid",
                f"scene_ref must be a dict with frames_path (got {type(scene_ref).__name__}); omit scene_ref when passing attack_input_ref from Tool 04.",
            )

        if data.autonomous_goal is not None:
            from tools.tool05_attack_vehicle_editor.internal_orchestrator import run_autonomous_edit
            base_bev = None
            if data.attack_input_ref:
                _ref_obj = json.loads(Path(data.attack_input_ref).expanduser().read_text(encoding="utf-8"))
                base_bev = (_ref_obj.get("result") or _ref_obj).get("retrieved_bev_image")
            auto_out = run_autonomous_edit(
                scene_ref=scene_ref,
                goal_instruction=data.autonomous_goal,
                reference_bev_image=ref_bev,
                base_bev_image=base_bev,
                ego_reference_frames_path=data.ego_reference_frames_path,
                timeout=data.timeout,
                llm_client=llm_client,
            )
            if auto_out.get("status") != "completed" or not auto_out.get("result"):
                n_steps = len(auto_out.get("trace") or [])
                raise EditingError(
                    "autonomous_edit_unable_to_complete",
                    f"Tool 05 autonomous edit did not produce a valid scene (steps={n_steps}).",
                )
            return {
                "status": "success",
                "tool": "attack_vehicle_editor",
                "result": auto_out["result"],
                "meta": {
                    "mode": "autonomous_4tool",
                    "deleted_tracks": auto_out.get("deleted_tracks"),
                    "target_track": auto_out.get("target_track"),
                    "last_verify": auto_out.get("last_verify"),
                    "trace": auto_out.get("trace"),
                },
            }

        frames_path = Path(scene_ref["frames_path"]).expanduser()
        deleted_tracks_info = None
        if data.delete_vehicle_tracks:
            from common.vehicle_deletion import apply_vehicle_deletion
            import uuid
            del_out_dir = (
                PROJECT_ROOT / "mcp_servers" / "scene_editing" / "runtime"
                / f"deleted_{uuid.uuid4().hex[:12]}" / "scene"
            )
            try:
                deleted_tracks_info = apply_vehicle_deletion(
                    frames_path.parent.parent, del_out_dir, list(data.delete_vehicle_tracks)
                )
            except ValueError as err:
                raise EditingError("editing_input_invalid", str(err)) from None
            scene_ref = dict(
                scene_ref,
                sample_root=deleted_tracks_info["cleaned_scene_dir"],
                frames_path=deleted_tracks_info["frames_path"],
                cameras_path=str(Path(deleted_tracks_info["cleaned_scene_dir"]) / "metadata" / "cameras.json"),
                manifest_path=str(Path(deleted_tracks_info["cleaned_scene_dir"]) / "manifest.json"),
            )
            frames_path = Path(deleted_tracks_info["frames_path"])
            if not data.edit_ego and not data.add_attack_vehicle:
                exported = run_attack_editing({
                    "scene_ref": scene_ref,
                    "operation": "ego_only",
                    "prepare_ego_history": False,
                    "instruction": f"delete_vehicles: {deleted_tracks_info['deleted_tracks']}",
                    "timeout": data.timeout,
                })
                if isinstance(exported, dict):
                    for _k in ("frozen_scene_path",):
                        if exported.get(_k) and Path(exported[_k]).is_dir():
                            Path(exported[_k]).joinpath("deleted_tracks.json").write_text(Path(deleted_tracks_info["deleted_tracks_json"]).read_text(encoding="utf-8"), encoding="utf-8")
                    _sim_in = exported.get("simulation_input")
                    if isinstance(_sim_in, dict) and _sim_in.get("scenario_data_folder_path"):
                        _sd = Path(_sim_in["scenario_data_folder_path"])
                        if _sd.is_dir():
                            _sd.joinpath("deleted_tracks.json").write_text(Path(deleted_tracks_info["deleted_tracks_json"]).read_text(encoding="utf-8"), encoding="utf-8")
                return {"status": "success", "tool": "attack_vehicle_editor", "result": exported}
        need_ego_subagent = bool(data.edit_ego and data.ego_route is None and (data.ego_zone is not None or (data.ego_instruction is not None and data.ego_target_speed_mps is None)))
        zone_overlay_path = None
        placeable_lanes: list[list[list[float]]] = []
        if data.ego_zone is not None or data.attack_zone is not None or need_ego_subagent:
            zone_dir = Path(data.attack_input_ref).expanduser().parent if data.attack_input_ref else (PROJECT_ROOT / "logs" / "tool05_zones")
            zone_overlay_path, placeable_lanes = render_zone_overlay_bev(
                frames_path,
                zone_dir / "planned_zones_bev.png",
                ego_zone=data.ego_zone,
                attack_zone=data.attack_zone,
                sample_root=frames_path.parent.parent,
            )

        ego_route_dict = data.ego_route.model_dump(exclude_none=True) if data.ego_route is not None else None
        ego_search_attempts: list[dict] = []
        if need_ego_subagent:
            searched_route, ego_search_attempts = search_ego_route_with_subagent(
                frames_path,
                zone_overlay_path,
                placeable_lanes,
                ego_zone=data.ego_zone,
                ego_instruction=data.ego_instruction,
                target_speed_mps=data.ego_target_speed_mps,
                revision_feedback=data.revision_feedback,
                llm_client=llm_client,
            )
            if searched_route is None:
                last_err = (ego_search_attempts[-1].get("message") or ego_search_attempts[-1].get("error")) if ego_search_attempts else "ego SubAgent search failed"
                raise EditingError(
                    "ego_subagent_no_valid_route",
                    f"Ego SubAgent could not find a physically valid 0-1.5s route after {len(ego_search_attempts)} attempts: {last_err}",
                    details={"ego_search_attempts": ego_search_attempts[-2:]},
                )
            ego_route_dict = searched_route

        ego_desc = (
            data.ego_instruction
            or (f"ego_history_route(end={ego_route_dict['end_xy_m']})" if ego_route_dict is not None else None)
            or (f"ego_history_target_speed_mps={data.ego_target_speed_mps}" if data.ego_target_speed_mps is not None else "ego_history_prepare")
        )

        # Atomic edit A: edit_ego only
        if data.edit_ego and not data.add_attack_vehicle:
            backend_args = {
                "scene_ref": scene_ref,
                "operation": "ego_only",
                "prepare_ego_history": True,
                "instruction": ego_desc,
                "timeout": data.timeout,
            }
            if ego_route_dict is not None:
                backend_args["ego_history_route"] = ego_route_dict
            elif data.ego_target_speed_mps is not None:
                backend_args["ego_history_target_speed_mps"] = data.ego_target_speed_mps
            if ref_bev:
                backend_args["reference_bev_image"] = ref_bev
            if data.revision_feedback:
                backend_args["revision_feedback"] = {"summary": data.revision_feedback}
            result = run_attack_editing(backend_args)
            pass  # keep AttackResult schema-strict (extra=forbid)
            if deleted_tracks_info and isinstance(result, dict):
                if result.get("frozen_scene_path") and Path(result["frozen_scene_path"]).is_dir():
                    Path(result["frozen_scene_path"]).joinpath("deleted_tracks.json").write_text(Path(deleted_tracks_info["deleted_tracks_json"]).read_text(encoding="utf-8"), encoding="utf-8")
                _sim_in = result.get("simulation_input")
                if isinstance(_sim_in, dict) and _sim_in.get("scenario_data_folder_path") and Path(_sim_in["scenario_data_folder_path"]).is_dir():
                    Path(_sim_in["scenario_data_folder_path"]).joinpath("deleted_tracks.json").write_text(Path(deleted_tracks_info["deleted_tracks_json"]).read_text(encoding="utf-8"), encoding="utf-8")
            return {"status": "success", "tool": "attack_vehicle_editor", "result": result}

        # Atomic edit B: add_attack_vehicle (against real current-policy ego_reference_frames_path from Tool 06!)
        ref_frames = Path(str(data.ego_reference_frames_path)).expanduser()
        if not ref_frames.is_file():
            raise EditingError("editing_input_invalid", f"ego_reference_frames_path does not exist: {ref_frames}")
        stage_b_args = {
            "scene_ref": scene_ref,
            "operation": "add_vehicle",
            "prepare_ego_history": bool(data.edit_ego),
            "ego_reference_frames_path": str(ref_frames.resolve()),
            "maneuver": data.attack_maneuver,
            "instruction": data.attack_instruction,
            "timeout": data.timeout,
        }
        if data.attack_zone is not None:
            local_xy = _e0_en_to_local(frames_path, data.attack_zone.center_xy)
            if local_xy is not None:
                stage_b_args["spatial_hint"] = {
                    "attack_start_xy_m": local_xy,
                    "zone_radius_m": data.attack_zone.radius_m,
                }
        if data.edit_ego and ego_route_dict is not None:
            stage_b_args["ego_history_route"] = ego_route_dict
        elif data.edit_ego and data.ego_target_speed_mps is not None:
            stage_b_args["ego_history_target_speed_mps"] = data.ego_target_speed_mps
        vcls = data.attack_vehicle_class or "car"
        if vcls == "bus":
            vcls = "car"  # asset catalog has no verified bus class; avoid hard crash
        stage_b_args["vehicle_catalog_class"] = vcls
        if ref_bev:
            stage_b_args["reference_bev_image"] = ref_bev
        if data.revision_feedback:
            stage_b_args["revision_feedback"] = {"summary": data.revision_feedback}

        result = run_attack_editing(stage_b_args)
        pass  # keep AttackResult schema-strict
        return {"status": "success", "tool": "attack_vehicle_editor", "result": result}
    except EditingError as error:
        details = getattr(error, "details", {})
        return {
            "status": "error",
            "tool": "attack_vehicle_editor",
            "error": {**(details if isinstance(details, dict) else {}), "type": error.code, "message": str(error)},
        }
    except Exception as error:
        return {
            "status": "error",
            "tool": "attack_vehicle_editor",
            "error": {"type": type(error).__name__, "message": str(error)},
        }
