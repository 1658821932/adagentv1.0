"""Zero-copy dynamic vehicle deletion (physics frames.json + MTGS 3DGS rigid_object_*)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SIMENGINE_PYTHON = PROJECT_ROOT / "environments" / "simengine" / "bin" / "python"


def find_background_ckpt(scene_dir: Path) -> Path | None:
    """Locate the single MTGS background checkpoint for a scene directory."""
    for sub in ("source_asset/background", "asset/background", "runtime_asset/background"):
        d = scene_dir / sub
        if d.is_dir():
            ckpts = sorted(d.glob("*.ckpt"))
            if ckpts:
                return ckpts[0].resolve()
    return None


def list_deletable_rigid_tracks(scene_dir: Path) -> set[str]:
    """Return track_tokens that have an independent rigid_object_<track> Gaussian node in the MTGS ckpt.

    Uses a tiny sidecar JSON cache (<ckpt>.rigid_tracks.json) next to the ckpt so repeated
    lookups take <1ms instead of loading a 337MB torch checkpoint.
    """
    ckpt = find_background_ckpt(scene_dir)
    if ckpt is None or not ckpt.is_file():
        return set()

    cache_path = ckpt.with_suffix(ckpt.suffix + ".rigid_tracks.json")
    if cache_path.is_file():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return {str(x) for x in data}
        except Exception:
            pass

    # Extract top-level rigid_object_* keys from ckpt (using torch directly or via simengine python)
    tracks: list[str] = []
    try:
        import torch  # type: ignore
        obj = torch.load(ckpt, map_location="cpu", weights_only=False)
        tracks = sorted(k[len("rigid_object_"):] for k in obj.keys() if isinstance(k, str) and k.startswith("rigid_object_"))
    except Exception:
        if not SIMENGINE_PYTHON.is_file():
            raise RuntimeError(f"torch unavailable and {SIMENGINE_PYTHON} not found to inspect {ckpt}")
        cmd = [
            str(SIMENGINE_PYTHON),
            "-c",
            (
                "import json, sys, torch; "
                "d = torch.load(sys.argv[1], map_location='cpu', weights_only=False); "
                "print(json.dumps(sorted(k[len('rigid_object_'):] for k in d.keys() if isinstance(k, str) and k.startswith('rigid_object_'))))"
            ),
            str(ckpt),
        ]
        out = subprocess.check_output(cmd, text=True, timeout=60).strip()
        tracks = json.loads(out)

    try:
        cache_path.write_text(json.dumps(tracks, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass
    return set(tracks)


def load_deleted_tracks(scene_dir: Path) -> set[str]:
    """Load existing deleted_tracks.json if present in scene_dir."""
    p = scene_dir / "deleted_tracks.json"
    if not p.is_file():
        return set()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return {str(x) for x in raw} if isinstance(raw, list) else set()
    except Exception:
        return set()


def _filter_frame_anns(anns: dict[str, Any], remove_set: set[str]) -> tuple[dict[str, Any], int]:
    """Remove all entries matching remove_set from a single frame's anns dict."""
    if not isinstance(anns, dict):
        return anns, 0
    tokens = anns.get("track_tokens")
    if not isinstance(tokens, list) or not tokens:
        return anns, 0
    n = len(tokens)
    keep_idx = [i for i, tok in enumerate(tokens) if str(tok) not in remove_set]
    removed = n - len(keep_idx)
    if removed == 0:
        return anns, 0
    out = dict(anns)
    for k, v in anns.items():
        if isinstance(v, list) and len(v) == n:
            out[k] = [v[i] for i in keep_idx]
    return out, removed


def apply_vehicle_deletion(
    scene_dir: Path,
    out_scene_dir: Path,
    track_ids: list[str],
) -> dict[str, Any]:
    """Create a zero-copy cleaned scene directory with specified rigid_object vehicles deleted.

    Strictly validates that EVERY requested track_id is a deletable rigid_object_* node in the
    MTGS ckpt (refuses to delete static vehicles baked into the background point cloud).
    """
    scene_dir = Path(scene_dir).resolve()
    out_scene_dir = Path(out_scene_dir).resolve()
    req_tracks = sorted({str(t).strip() for t in track_ids if str(t).strip()})
    if not req_tracks:
        raise ValueError("delete_vehicle_tracks must be a non-empty list of track_ids")

    deletable = list_deletable_rigid_tracks(scene_dir)
    not_deletable = [t for t in req_tracks if t not in deletable]
    if not_deletable:
        raise ValueError(
            f"Cannot delete static/non-rigid vehicles (would leave 3DGS ghosts): {not_deletable}. "
            f"Only dynamic rigid_object tracks from Tool 04 deletable_nearby_vehicles_t0 may be deleted."
        )

    if out_scene_dir.exists():
        shutil.rmtree(out_scene_dir)
    out_scene_dir.mkdir(parents=True, exist_ok=True)

    # Zero-copy symlink all top-level entries except metadata/ and deleted_tracks.json
    for child in scene_dir.iterdir():
        if child.name in ("metadata", "deleted_tracks.json"):
            continue
        dst = out_scene_dir / child.name
        os.symlink(child.resolve(), dst)

    # Copy metadata/ with frames.json filtered
    src_meta = scene_dir / "metadata"
    dst_meta = out_scene_dir / "metadata"
    dst_meta.mkdir(parents=True, exist_ok=True)
    for mchild in src_meta.iterdir():
        if mchild.name == "frames.json":
            continue
        os.symlink(mchild.resolve(), dst_meta / mchild.name)

    remove_set = set(req_tracks)
    frames = json.loads((src_meta / "frames.json").read_text(encoding="utf-8"))
    total_removed_boxes = 0
    for fr in frames:
        if isinstance(fr, dict) and isinstance(fr.get("anns"), dict):
            fr["anns"], rem = _filter_frame_anns(fr["anns"], remove_set)
            total_removed_boxes += rem
    (dst_meta / "frames.json").write_text(json.dumps(frames, ensure_ascii=False), encoding="utf-8")

    # Accumulate deleted_tracks.json
    merged_deleted = sorted(load_deleted_tracks(scene_dir) | remove_set)
    deleted_json = out_scene_dir / "deleted_tracks.json"
    deleted_json.write_text(json.dumps(merged_deleted, indent=2) + "\n", encoding="utf-8")

    return {
        "cleaned_scene_dir": str(out_scene_dir),
        "frames_path": str(dst_meta / "frames.json"),
        "deleted_tracks_json": str(deleted_json),
        "deleted_tracks": merged_deleted,
        "removed_box_instances": total_removed_boxes,
    }
