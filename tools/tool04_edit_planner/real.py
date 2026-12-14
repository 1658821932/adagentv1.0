"""Tool 04: Pure-static base-scene BEV inspector & Tool 05 base handoff packager (1 call, 0 LLM, 0 rule patches)."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
from time import perf_counter
from uuid import uuid4

from mcp_servers.runtime import write_json
from .schemas import Input, Output

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RECORDS_ROOT = PROJECT_ROOT / "logs" / "tool04_edit_planner"
STRUCTURE_FACTS_SCRIPT = PROJECT_ROOT / "tools" / "tool01_failure_analyzer" / "structure_facts.py"
GIS_PYTHONS = (PROJECT_ROOT / "environments/simengine/bin/python", Path("/root/miniconda3/envs/simengine/bin/python"))


def _gis_python() -> str | None:
    for candidate in GIS_PYTHONS:
        if candidate.is_file():
            return str(candidate)
    return None


def _render_retrieved_bev(
    frames_path: Path,
    run_dir: Path,
    sample_root: Path | None = None,
    *,
    max_frames: int = 1,
    other_max_frames: int = 1,
    e0_radius_m: float = 35.0,
    violation_step: int | None = None,
) -> dict:
    """Render base scene BEV (default pure static t=0; Tool 07 passes max_frames=16 for dynamic rollout BEV)."""
    python_bin = _gis_python()
    if not python_bin:
        return {"ok": False, "reason": "GIS/simulator Python interpreter is not available to render BEV."}
    out_bev = run_dir / ("static_base_bev.png" if max_frames == 1 else "rollout_bev.png")
    out_traj = run_dir / ("static_base_trajectories.json" if max_frames == 1 else "rollout_trajectories.json")
    cmd = [
        python_bin, str(STRUCTURE_FACTS_SCRIPT),
        "--frames-json", str(frames_path),
        *(["--sample-root", str(sample_root)] if sample_root is not None else []),
        "--out-bev", str(out_bev),
        "--out-traj", str(out_traj),
        "--max-frames", str(max_frames),
        "--margin-m", "35.0",
        "--highlight-placeable-lanes",
        "--e0-radius-m", str(e0_radius_m),
        "--other-max-frames", str(other_max_frames),
        *(["--violation-step", str(int(violation_step))] if violation_step is not None else []),
    ]
    try:
        completed = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"ok": False, "reason": f"BEV renderer failed ({type(error).__name__})"}
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()[-1:] or ["unknown"]
        return {"ok": False, "reason": f"BEV renderer exited {completed.returncode}: {detail[0]}"}
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return {"ok": False, "reason": "BEV renderer produced invalid JSON"}
    if payload.get("status") != "ok":
        return {"ok": False, "reason": str(payload.get("reason") or "BEV rendering failed")}
    return {"ok": True, **payload}


def _t0_speed_mps(frames_path: Path) -> float | None:
    """Compute objective t=0 initial speed from first two recorded frames (static initial state only)."""
    try:
        frames = json.loads(frames_path.read_text())
        if len(frames) < 2:
            return None
        dt = (frames[1]["timestamp"] - frames[0]["timestamp"]) / 1e6
        if dt <= 0:
            return None
        x0, y0 = float(frames[0]["ego2global"][0][3]), float(frames[0]["ego2global"][1][3])
        x1, y1 = float(frames[1]["ego2global"][0][3]), float(frames[1]["ego2global"][1][3])
        return round(math.hypot(x1 - x0, y1 - y0) / dt, 2)
    except Exception:
        return None


def _build_base_attack_input(data: Input, source_bev: Path, static_base_bev: str) -> dict:
    """Pure objective context pack for Tool 05 (Main Agent decides edit_ego & add_attack_vehicle)."""
    return {
        "scene_ref": data.scene_ref.model_dump(mode="json"),
        "reference_bev_image": str(source_bev),
        "static_base_bev_image": str(static_base_bev),
        "target_failure_mode": str(data.scenario_result.failure_context.outcome),
    }


def run(input_data: dict) -> dict:
    started = perf_counter()
    clean = {k: v for k, v in input_data.items() if k != "_llm_client"}
    data = Input.model_validate(clean)
    run_dir = RECORDS_ROOT / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid4().hex[:8])
    run_dir.mkdir(parents=True, exist_ok=True)

    ref = data.scene_ref
    frames_path = Path(ref.frames_path).expanduser()
    source_bev = Path(str(data.scenario_result.source_bev_image or ""))
    for label, p in (("frames_path", frames_path), ("source_bev_image", source_bev)):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required {label}: {p}")

    rendered = _render_retrieved_bev(
        frames_path,
        run_dir,
        sample_root=frames_path.parent.parent,
        max_frames=1,
        other_max_frames=1,
        e0_radius_m=35.0,
    )
    if not rendered.get("ok"):
        raise RuntimeError(f"Static base BEV render failed: {rendered.get('reason')}")

    src_ego_v0 = (data.scenario_result.kinematics.get("ego") or {}).get("speed_start_mps")
    base_ego_v0 = _t0_speed_mps(frames_path)
    from common.vehicle_deletion import list_deletable_rigid_tracks
    deletable_tracks = list_deletable_rigid_tracks(frames_path.parent.parent)
    deletable_nearby = []
    for nv in (rendered.get("nearby_vehicles") or []):
        trk = str(nv.get("track") or "")
        if trk and trk in deletable_tracks:
            deletable_nearby.append({
                "track_id": trk,
                "label": nv.get("label", "vehicle"),
                "rel_lon_m": nv.get("rel_lon_at_start_m"),
                "rel_lat_m": nv.get("rel_lat_at_start_m"),
            })
    n_nearby = len(rendered.get("nearby_vehicles") or [])
    static_summary = {
        "source_ego_speed_start_mps": src_ego_v0,
        "base_ego_speed_start_mps": base_ego_v0,
        "nearby_vehicles_t0": n_nearby,
        "deletable_nearby_count": len(deletable_nearby),
        "static_non_deletable_count": max(0, n_nearby - len(deletable_nearby)),
        "deletable_nearby_vehicles_t0": deletable_nearby,
    }
    from memory.scene_memory import SceneMemory, extract_ego_facts_from_frames, is_scene_memory_enabled
    if is_scene_memory_enabled():
        _sm = SceneMemory()
        _ego_facts = extract_ego_facts_from_frames(frames_path)
        if base_ego_v0 is not None and "ego_v0_mps" not in _ego_facts:
            _ego_facts["ego_v0_mps"] = round(float(base_ego_v0), 2)
        _scene_facts = {
            **_ego_facts,
            "map_location": getattr(ref, "map_location", None) or (ref.model_dump().get("map_location") if hasattr(ref, "model_dump") else None),
            "nearby_vehicles_t0": n_nearby,
            "deletable_nearby_count": len(deletable_nearby),
            "static_non_deletable_count": max(0, n_nearby - len(deletable_nearby)),
        }
        _sm.record_scene_facts(base_token=ref.scene_token, scene_facts=_scene_facts)
        _sm_note = _sm.lookup_for_selection(ref.scene_token)
        if _sm_note and _sm_note.get("recent_history"):
            static_summary["scene_memory"] = _sm_note
    evidence_dict = {
        "source_bev_image": str(source_bev),
        "retrieved_bev_image": rendered["bev_image"],
        "static_summary": static_summary,
    }
    attack_input = _build_base_attack_input(data, source_bev, rendered["bev_image"])

    output = Output.model_validate({
        "scene_id": ref.scene_id,
        "scene_token": ref.scene_token,
        "candidate_id": data.candidate_id,
        "minimal_script": data.scenario_result.minimal_script,
        "failure_context": data.scenario_result.failure_context.model_dump(mode="json"),
        "source_bev_image": str(source_bev),
        "retrieved_bev_image": rendered["bev_image"],
        "static_summary": static_summary,
        "attack_input": attack_input,
        "evidence": evidence_dict,
    })

    write_json(run_dir / "input.json", data.model_dump(mode="json"))
    result = {
        "status": "success",
        "tool": "edit_planner",
        "result": output.model_dump(mode="json"),
        "meta": {
            "mode": "deterministic_static_inspect",
            "model": None,
            "elapsed_seconds": round(perf_counter() - started, 4),
            "record_dir": str(run_dir),
        },
    }
    write_json(run_dir / "output.json", result)
    return result
