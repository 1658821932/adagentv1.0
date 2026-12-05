"""Agent tool contract for failure_case_filter: score filtering + single-scene visual acceptance export."""
from __future__ import annotations

import json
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


def _export_rollout_bev(result_dir: Path, scenario_pkl: str | None) -> str | None:
    sim_path = result_dir.parent / "ego_sim_frames.json"
    if not sim_path.is_file() or not scenario_pkl:
        return None
    report_path = Path(str(scenario_pkl)).expanduser().parent / "export-report.json"
    if not report_path.is_file():
        return None
    src_frames_path = Path(str(json.loads(report_path.read_text()).get("source_frames", "")))
    if not src_frames_path.is_file():
        return None
    sim_frames = json.loads(sim_path.read_text())
    src_frames = json.loads(src_frames_path.read_text())
    if not isinstance(sim_frames, list) or not isinstance(src_frames, list) or not sim_frames:
        return None
    merged = []
    for i, sf in enumerate(sim_frames):
        if i >= len(src_frames):
            break
        item = dict(src_frames[i])
        mat = sf.get("ego2global")
        if mat is not None:
            item["ego2global"] = mat
            item["ego2global_translation"] = [mat[0][3], mat[1][3], mat[2][3]]
        merged.append(item)
    rollout_json = result_dir / "acceptance_rollout_frames.json"
    rollout_json.write_text(json.dumps(merged))
    from tools.tool04_edit_planner.real import _render_retrieved_bev
    rendered = _render_retrieved_bev(rollout_json, result_dir)
    bev = Path(str(rendered.get("bev_image", "")))
    if rendered.get("ok") and bev.is_file():
        out = result_dir / "acceptance_rollout_bev.png"
        bev.replace(out)
        return str(out)
    return None


def run(input_data: dict) -> dict:
    res = filter_failure_cases(input_data)
    if res.get("scene_count") == 1 and input_data.get("result_dir"):
        rdir = Path(str(input_data["result_dir"])).expanduser()
        if rdir.is_dir():
            res["keyframe_grid_image"] = _export_keyframe_strip(rdir)
            res["rollout_bev_image"] = _export_rollout_bev(rdir, input_data.get("scenario_pkl"))
    return {
        "status": "success",
        "tool": "failure_case_filter",
        "result": res,
    }
