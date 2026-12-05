"""Visual checks for Tool 01: BEV scenario classification and 8-camera environment."""
from __future__ import annotations

import base64
import shutil
from pathlib import Path

from tools.llm_runtime import parse_json_object

CAMERAS = ("CAM_L0", "CAM_F0", "CAM_R0", "CAM_L1", "CAM_R1", "CAM_L2", "CAM_B0", "CAM_R2")
LAYOUT = (
    ("CAM_L0", "CAM_F0", "CAM_R0"),
    ("CAM_L1", None, "CAM_R1"),
    ("CAM_L2", "CAM_B0", "CAM_R2"),
)
TILE_W, TILE_H, LABEL_H = 320, 180, 18
IMAGE_QUALITY = 82
WEATHER = ("clear", "cloudy", "rainy", "foggy", "snowy", "unknown")
MAP_CONTEXTS = ("straight_road", "curve", "t_junction", "cross_intersection", "merge", "roundabout")
FAILURE_DRIVERS = ("collision_with_vehicle", "collision_non_vehicle", "departure_by_other", "departure_ego_only")
BEV_REQUIRED_FIELDS = ("map_context", "failure_driver", "ego_behavior", "other_behavior", "summary")
REQUIRED_FIELDS = ("weather", "extra", "notes")
ENVIRONMENT_FORBIDDEN = ("直路", "弯道", "丁字", "十字", "路口", "汇流", "车道",
                         "自车", "他车", "车辆", "左转", "右转", "直行")
NEARBY_PROMPT_LIMIT_M = 10.0
COLLISION_LOCK_M = 0.5



class VisualCheckError(RuntimeError):
    """Images could not be prepared or the model returned an invalid answer."""

    def __init__(self, message, *, stage="images", timeout=False):
        super().__init__(message)
        self.stage = stage
        self.timeout = timeout


def _yaw_text(deg):
    """Explicit direction wording so VLM never misreads math signs."""
    val = abs(float(deg))
    if val < 2.0:
        return f"直行（偏转{val:.1f}°）"
    if val < 5.0:
        return f"微左偏{val:.1f}°" if deg > 0 else f"微右偏{val:.1f}°"
    return f"左转{val:.1f}°" if deg > 0 else f"右转{val:.1f}°"





def select_prompt_vehicles(facts):
    """Select the exact nearby vehicles passed to BEV VLM (no silent fallback)."""
    outcome = facts["outcome"]
    candidates = []
    for v in facts.get("nearby_vehicles") or []:
        vd = v.get("violation_distance_m")
        if vd is None or vd > NEARBY_PROMPT_LIMIT_M or not v.get("kinematics"):
            continue
        candidates.append((float(vd), v))
    candidates.sort(key=lambda item: (item[0], str(item[1].get("track") or "")))
    if outcome == "collision" and candidates and candidates[0][0] <= COLLISION_LOCK_M:
        return [candidates[0][1]]
    return [v for _, v in candidates[:3]]



PROJECT_ROOT = Path(__file__).resolve().parents[2]
ORIGINAL_DATASET_ROOTS = (
    PROJECT_ROOT / "data" / "navtest_failures" / "samples",
    PROJECT_ROOT / "data" / "navtrain_ep_per1" / "samples",
)


def resolve_original_frame_images(token, target_index, *, roots=ORIGINAL_DATASET_ROOTS):
    """Resolve original real-camera 8-view images at target_index from local dataset samples."""
    if not token:
        return None
    raw_tok = str(token).strip()
    short_tok = raw_tok.split("-")[-1]
    sample_dir = None
    for root in roots:
        root_p = Path(root)
        if not root_p.is_dir():
            continue
        for cand_name in (raw_tok, short_tok):
            cand = root_p / cand_name
            if cand.is_dir() and (cand / "metadata" / "frames.json").is_file():
                sample_dir = cand
                break
        if sample_dir is not None:
            break
        matches = sorted(root_p.glob(f"*-{short_tok}"))
        for cand in matches:
            if cand.is_dir() and (cand / "metadata" / "frames.json").is_file():
                sample_dir = cand
                break
        if sample_dir is not None:
            break
    if sample_dir is None:
        return None

    import json
    try:
        frames = json.loads((sample_dir / "metadata" / "frames.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(frames, list) or not frames:
        return None
    idx = max(0, min(int(target_index), len(frames) - 1))
    orig_root = sample_dir / "original_images"
    frame = frames[idx]
    cams = frame.get("cams") or {}
    per_cam = {}
    for cam in CAMERAS:
        rel = (cams.get(cam) or {}).get("data_path")
        if not rel:
            return None
        img_p = orig_root / rel
        if not img_p.is_file():
            return None
        per_cam[cam] = img_p
    t0 = float(frames[0].get("timestamp") or 0.0)
    ti = float(frame.get("timestamp") or 0.0)
    time_s = round((ti - t0) / 1e6, 2) if t0 and ti >= t0 else round(idx * 0.5, 2)
    return {"index": idx, "time_s": time_s, "images": per_cam, "sample_dir": str(sample_dir)}


def camera_images(facts, indices=None):
    rows = facts.get("frame_images")
    if not rows:
        raise VisualCheckError("facts carry no frame_images mapping")
    check_set = set(indices) if indices is not None else None
    images = {camera: [] for camera in CAMERAS}
    for idx, row in enumerate(rows):
        for camera in CAMERAS:
            path = Path((row.get("images") or {}).get(camera) or "")
            if check_set is None or idx in check_set:
                if not path.is_file():
                    raise VisualCheckError(f"missing image for {camera} frame {row['index']}: {path}")
            images[camera].append(path)
    return images, rows


def frame_time(rows, index):
    return float(rows[index]["time_s"])



def contact_sheet(images, index, target, rows):
    from PIL import Image, ImageDraw, ImageFont

    sheet = Image.new("RGB", (TILE_W * 3, (TILE_H + LABEL_H) * 3), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    for row, cells in enumerate(LAYOUT):
        for column, camera in enumerate(cells):
            if camera is None:
                continue
            left, top = column * TILE_W, row * (TILE_H + LABEL_H)
            with Image.open(images[camera][index]) as tile:
                sheet.paste(tile.convert("RGB").resize((TILE_W, TILE_H)), (left, top))
            draw.text((left + 6, top + TILE_H + 1),
                      f"{camera} frame {index} ({frame_time(rows, index):.1f}s)",
                      fill=(0, 0, 0), font=font)
    target.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(target, format="JPEG", quality=IMAGE_QUALITY)
    return target



def export_bev(facts, run_dir):
    """Deterministic BEV export + nearby vehicle selection (0 LLM calls, fail-fast)."""
    from tools.tool01_failure_analyzer import evidence

    source = Path(str(facts.get("bev_image") or ""))
    if not source.is_file():
        raise VisualCheckError("facts do not contain a readable BEV evidence image", stage="bev")
    run_dir = Path(run_dir)
    target = run_dir / "bev_overview.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copyfile(source, target)
    finally:
        if source.exists():
            source.unlink()
    selected = select_prompt_vehicles(facts)
    evidence.write_manifest(run_dir, stage="bev", bev_image=str(target))
    return {
        "bev_image": str(target),
        "selected_vehicle": selected[0] if selected else None,
        "nearby_vehicles": selected,
    }


def export_camera_grid(archive, token, facts, run_dir):
    """Deterministic 8-camera pre-violation contact sheet export (0 LLM calls, fail-fast)."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    violation = int(facts["violation_step"])
    target_idx = max(0, violation - 1)
    orig = resolve_original_frame_images(facts.get("token") or token, target_idx)
    sheet_dir = run_dir / "sheets"
    if orig is not None:
        actual_idx = int(orig["index"])
        images = {cam: {actual_idx: orig["images"][cam]} for cam in CAMERAS}
        rows = {actual_idx: {"index": actual_idx, "time_s": orig["time_s"]}}
        sheet = contact_sheet(images, actual_idx, sheet_dir / f"step_{actual_idx:02d}.jpg", rows)
        source_label = "原数据集违规前一帧"
        target_time_s = float(orig["time_s"])
    else:
        raw_rows = facts.get("frame_images") or []
        actual_idx = max(0, min(target_idx, len(raw_rows) - 1)) if raw_rows else 0
        images, rows = camera_images(facts, indices=[actual_idx])
        sheet = contact_sheet(images, actual_idx, sheet_dir / f"step_{actual_idx:02d}.jpg", rows)
        source_label = "违规前一帧"
        target_time_s = frame_time(rows, actual_idx)
    if not Path(sheet).is_file():
        raise VisualCheckError(f"contact sheet not created: {sheet}", stage="images")
    return {
        "camera_grid_image": str(sheet),
        "sample_frames": [{"index": actual_idx, "time_s": target_time_s, "source": source_label}],
    }
