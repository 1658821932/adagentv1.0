"""Single canonical lifecycle helper for WorldEngine native scenario export packages (all_scenarios.pkl + assets + deleted_tracks.json).

Separates physical scene edits (metadata/frames.json) from native simulation packages (all_scenarios.pkl + assets),
keeping object_track, openscene_data_infos_dict, added_vehicle_assets, and deleted_tracks.json strictly synchronized.
Automatically dispatches pickle/NumPy work to scene_editing/simengine Python when invoked from agent/.venv (no numpy).
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCENE_EDITING_PYTHON = PROJECT_ROOT / "environments" / "scene_editing" / "bin" / "python"
SIMENGINE_PYTHON = PROJECT_ROOT / "environments" / "simengine" / "bin" / "python"


def _numpy_python() -> Path | None:
    for cand in (SCENE_EDITING_PYTHON, SIMENGINE_PYTHON):
        if cand.is_file():
            return cand
    return None


def _has_numpy() -> bool:
    try:
        import numpy  # noqa: F401
        return True
    except ImportError:
        return False


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_native_scenes(pkl_path: Path) -> dict[str, Any]:
    from mcp_servers.scene_editing.core.adversarial.native_pickle import SceneDataUnpickler

    with pkl_path.open("rb") as fh:
        scenes = SceneDataUnpickler(fh).load()
    if not isinstance(scenes, dict) or not scenes:
        raise ValueError(f"Expected non-empty native scenario dict in {pkl_path}")
    return scenes


def read_native_package_metadata(export_dir: str | Path, pkl_name: str = "all_scenarios.pkl") -> dict[str, Any]:
    """Read authoritative track IDs and added_vehicle_assets bindings from an existing native all_scenarios.pkl."""
    exp_dir = Path(export_dir).expanduser().resolve()
    pkl_path = exp_dir / pkl_name
    if not pkl_path.is_file():
        raise FileNotFoundError(f"Native scenario PKL not found: {pkl_path}")
    if not _has_numpy():
        py = _numpy_python()
        if py is None:
            raise RuntimeError("NumPy Python environment unavailable to inspect native PKL")
        script = (
            "import json, sys; sys.path.insert(0, sys.argv[1]); "
            "from common.native_package import read_native_package_metadata; "
            "print(json.dumps(read_native_package_metadata(sys.argv[2], sys.argv[3]), ensure_ascii=False))"
        )
        out = subprocess.check_output([str(py), "-c", script, str(PROJECT_ROOT), str(exp_dir), pkl_name], text=True, timeout=60)
        return json.loads(out.strip().splitlines()[-1])

    scenes = _load_native_scenes(pkl_path)
    scene_id, scene = next(iter(scenes.items()))
    tracks = sorted(str(k) for k in (scene.get("object_track") or {}).keys())
    ne = (scene.get("metadata") or {}).get("native_export") or {}
    added_assets = list(ne.get("added_vehicle_assets") or [])
    return {
        "scene_id": str(scene_id),
        "frame_count": int(scene.get("log_length") or len((scene.get("metadata") or {}).get("nuplan_lidar_pc_tokens") or [])),
        "object_tracks": tracks,
        "added_vehicle_assets": added_assets,
        "scenario_sha256": _sha256_file(pkl_path),
    }


def mutate_native_export_package(
    prev_export_dir: str | Path,
    pkl_name: str,
    out_export_dir: str | Path,
    *,
    deleted_tracks: list[str] | None = None,
    added_vehicle_assets: list[dict[str, Any]] | None = None,
    asset_folder_path: str | Path | None = None,
    frame_count: int | None = None,
) -> dict[str, Any]:
    """Derive a clean, self-consistent native WorldEngine export directory from an existing native package.

    Updates all_scenarios.pkl (object_track, openscene_data_infos_dict, added_vehicle_assets),
    writes cumulative deleted_tracks.json for MTGS 3DGS rigid_object_* hiding, and links assets cleanly.
    """
    src_dir = Path(prev_export_dir).expanduser().resolve()
    dst_dir = Path(out_export_dir).expanduser().resolve()
    src_pkl = src_dir / pkl_name
    if not src_pkl.is_file():
        raise FileNotFoundError(f"Source native scenario PKL not found: {src_pkl}")

    if not _has_numpy():
        py = _numpy_python()
        if py is None:
            raise RuntimeError("NumPy Python environment unavailable to update native PKL")
        payload = json.dumps({
            "prev_export_dir": str(src_dir),
            "pkl_name": pkl_name,
            "out_export_dir": str(dst_dir),
            "deleted_tracks": list(deleted_tracks) if deleted_tracks is not None else None,
            "added_vehicle_assets": list(added_vehicle_assets) if added_vehicle_assets is not None else None,
            "asset_folder_path": str(asset_folder_path) if asset_folder_path is not None else None,
            "frame_count": frame_count,
        }, ensure_ascii=False)
        script = (
            "import json, sys; sys.path.insert(0, sys.argv[1]); "
            "from common.native_package import mutate_native_export_package; "
            "kw = json.loads(sys.argv[2]); "
            "print(json.dumps(mutate_native_export_package(**kw), ensure_ascii=False))"
        )
        out = subprocess.check_output([str(py), "-c", script, str(PROJECT_ROOT), payload], text=True, timeout=120)
        return json.loads(out.strip().splitlines()[-1])

    from common.vehicle_deletion import _filter_frame_anns, load_deleted_tracks

    prior_deleted = load_deleted_tracks(src_dir)
    remove_set = set(prior_deleted) | {str(t) for t in (deleted_tracks or []) if str(t).strip()}
    remove_set.discard("ego")

    scenes = _load_native_scenes(src_pkl)
    actual_frame_count = frame_count
    final_added_assets: list[dict[str, Any]] = []
    for scene in scenes.values():
        obj_tracks = scene.get("object_track")
        if isinstance(obj_tracks, dict):
            for tok in list(obj_tracks.keys()):
                if str(tok) in remove_set and str(tok) != "ego":
                    obj_tracks.pop(tok, None)
        meta = scene.get("metadata") or {}
        odi = meta.get("openscene_data_infos_dict")
        if isinstance(odi, dict) and remove_set:
            for f_obj in odi.values():
                if isinstance(f_obj, dict) and isinstance(f_obj.get("anns"), dict):
                    cleaned_anns, _ = _filter_frame_anns(f_obj["anns"], remove_set)
                    f_obj["anns"] = cleaned_anns
        ne = meta.setdefault("native_export", {})
        base_added = added_vehicle_assets if added_vehicle_assets is not None else list(ne.get("added_vehicle_assets") or [])
        live_track_keys = {str(k) for k in (obj_tracks or {}).keys()} if isinstance(obj_tracks, dict) else set()
        kept_added = [
            dict(item) for item in base_added
            if isinstance(item, dict)
            and str(item.get("track_id") or "") not in remove_set
            and (not live_track_keys or str(item.get("track_id") or "") in live_track_keys)
        ]
        if kept_added:
            ne["added_vehicle_assets"] = kept_added
            final_added_assets = kept_added
        else:
            ne.pop("added_vehicle_assets", None)
        if actual_frame_count is None:
            actual_frame_count = int(scene.get("log_length") or len(meta.get("nuplan_lidar_pc_tokens") or []))

    # Resolve authoritative asset directory BEFORE creating output directory
    resolved_assets = Path(asset_folder_path).expanduser().resolve() if asset_folder_path else (src_dir / "assets").resolve()
    if not resolved_assets.is_dir():
        raise FileNotFoundError(f"Native asset_folder_path not found: {resolved_assets}")

    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_pkl = dst_dir / pkl_name
    tmp_pkl = dst_dir / f".{pkl_name}.{os.getpid()}.tmp"
    with tmp_pkl.open("wb") as fh:
        pickle.dump(scenes, fh, protocol=4)
    os.replace(tmp_pkl, dst_pkl)

    assets_link = dst_dir / "assets"
    if assets_link.is_symlink() or assets_link.exists():
        if assets_link.is_symlink() or assets_link.is_file():
            assets_link.unlink()
    if not assets_link.exists():
        assets_link.symlink_to(resolved_assets, target_is_directory=True)

    deleted_list = sorted(remove_set)
    deleted_json_path = dst_dir / "deleted_tracks.json"
    if deleted_list:
        deleted_json_path.write_text(json.dumps(deleted_list, indent=2) + "\n", encoding="utf-8")
    elif deleted_json_path.exists():
        deleted_json_path.unlink()

    sha = _sha256_file(dst_pkl)
    report = {
        "version": "native_export.v1",
        "status": "exported",
        "derived_from": str(src_dir),
        "scenario_sha256": sha,
        "deleted_tracks": deleted_list,
        "added_vehicle_assets": final_added_assets,
        "simulation_input": {
            "scenario_data_folder_path": str(dst_dir),
            "asset_folder_path": str(resolved_assets),
            "scenario_pkl_file_name": pkl_name,
            "frame_count": int(actual_frame_count or 24),
        },
    }
    (dst_dir / "export-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return {
        "simulation_input": report["simulation_input"],
        "scenario_sha256": sha,
        "deleted_tracks": deleted_list,
        "deleted_tracks_json": str(deleted_json_path) if deleted_list else None,
        "added_vehicle_assets": final_added_assets,
    }


def validate_native_simulation_input(
    sim_in: Any,
    *,
    frozen_scene_path: str | Path | None = None,
    deleted_tracks: list[str] | None = None,
    expected_target_track: str | None = None,
) -> tuple[bool, list[str]]:
    """Verify a Tool 05 simulation_input is structurally complete and executable by Tool 06."""
    errors: list[str] = []
    if not isinstance(sim_in, dict):
        return False, ["simulation_input must be a dict"]
    folder_raw = sim_in.get("scenario_data_folder_path")
    pkl_name = sim_in.get("scenario_pkl_file_name")
    asset_raw = sim_in.get("asset_folder_path")
    if not folder_raw or not str(folder_raw).strip():
        errors.append("missing simulation_input.scenario_data_folder_path")
    if not pkl_name or not str(pkl_name).strip():
        errors.append("missing simulation_input.scenario_pkl_file_name")
    if not asset_raw or not str(asset_raw).strip():
        errors.append("missing simulation_input.asset_folder_path")
    if errors:
        return False, errors

    folder = Path(str(folder_raw)).expanduser().resolve()
    pkl_path = folder / str(pkl_name)
    assets = Path(str(asset_raw)).expanduser().resolve()
    if not folder.is_dir():
        errors.append(f"scenario_data_folder_path is not a directory: {folder}")
    if not pkl_path.is_file() or pkl_path.stat().st_size <= 0:
        errors.append(f"native scenario PKL missing or empty: {pkl_path}")
    if not assets.is_dir():
        errors.append(f"asset_folder_path is not a directory: {assets}")
    if frozen_scene_path is not None:
        fp = Path(str(frozen_scene_path)).expanduser().resolve()
        if fp == folder:
            errors.append(f"frozen_scene_path and scenario_data_folder_path must be distinct directories ({folder})")
    if deleted_tracks:
        dt_path = folder / "deleted_tracks.json"
        if not dt_path.is_file():
            errors.append(f"deleted_tracks.json missing in native export dir: {dt_path}")
        else:
            try:
                stored = set(json.loads(dt_path.read_text(encoding="utf-8")))
                missing_dt = set(str(t) for t in deleted_tracks) - stored
                if missing_dt:
                    errors.append(f"deleted_tracks.json missing tracks: {sorted(missing_dt)}")
            except Exception as exc:
                errors.append(f"unreadable deleted_tracks.json: {exc}")
    if expected_target_track and deleted_tracks and str(expected_target_track) in {str(t) for t in deleted_tracks}:
        errors.append(f"target_track {expected_target_track!r} is in deleted_tracks")
    return len(errors) == 0, errors
