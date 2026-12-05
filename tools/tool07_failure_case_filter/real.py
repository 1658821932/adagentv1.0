"""Agent tool contract for failure_case_filter: score filtering + single-scene visual acceptance export."""
from __future__ import annotations

from pathlib import Path
from PIL import Image

from mcp_servers.worldengine.adapter.service import filter_failure_cases


def _export_keyframe_strip(result_dir: Path) -> str | None:
    cams = sorted(result_dir.glob("**/CAM_F0/*.jpg")) + sorted(result_dir.glob("**/CAM_F0/*.png"))
    if not cams:
        return None
    idxs = sorted({0, len(cams) // 2, len(cams) - 1})
    imgs = [Image.open(cams[i]).convert("RGB") for i in idxs]
    w, h = imgs[0].size
    tw, th = min(w, 640), int(h * min(w, 640) / w)
    resized = [im.resize((tw, th)) for im in imgs]
    strip = Image.new("RGB", (tw * len(resized), th))
    for i, im in enumerate(resized):
        strip.paste(im, (i * tw, 0))
    out = result_dir / "acceptance_keyframes.jpg"
    strip.save(out, format="JPEG", quality=85)
    return str(out)


def _export_rollout_bev(result_dir: Path) -> str | None:
    existing = sorted(result_dir.glob("*rollout*bev*.png"))
    if existing:
        return str(existing[-1])
    frames_candidates = sorted(result_dir.glob("**/ego_sim_frames.json")) + sorted(result_dir.glob("**/frames.json"))
    if not frames_candidates:
        return None
    from tools.tool04_edit_planner.real import _render_retrieved_bev
    rendered = _render_retrieved_bev(frames_candidates[0], result_dir)
    if rendered.get("ok") and Path(str(rendered.get("bev_image", ""))).is_file():
        return str(rendered["bev_image"])
    return None


def run(input_data: dict) -> dict:
    res = filter_failure_cases(input_data)
    if res.get("scene_count") == 1 and input_data.get("result_dir"):
        rdir = Path(str(input_data["result_dir"])).expanduser()
        if rdir.is_dir():
            res["keyframe_grid_image"] = _export_keyframe_strip(rdir)
            res["rollout_bev_image"] = _export_rollout_bev(rdir)
    return {
        "status": "success",
        "tool": "failure_case_filter",
        "result": res,
    }
