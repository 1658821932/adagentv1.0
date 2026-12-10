"""Agent tool contract for failure_case_filter: score filtering + single-scene visual acceptance export."""
from __future__ import annotations

import json
from pathlib import Path
from PIL import Image

from mcp_servers.worldengine.adapter.service import filter_failure_cases


def _export_keyframe_strip(result_dir: Path) -> str | None:
    cams = []
    meta_pkls = sorted(result_dir.glob("**/meta_datas/*.pkl"))
    if meta_pkls:
        try:
            import pickle
            frs = pickle.loads(meta_pkls[0].read_bytes())
            blobs_root = meta_pkls[0].parents[1] / "sensor_blobs"
            for fr in frs:
                dp = (fr.get("cams") or {}).get("CAM_F0", {}).get("data_path")
                if dp and (blobs_root / dp).is_file():
                    cams.append(blobs_root / dp)
        except Exception:
            cams = []
    if not cams:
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


def _read_first_violation_step(result_dir: Path) -> int | None:
    import csv, math
    for pat in ("**/all_scenes_pdm_averages_NR.csv", "**/all_scenes_pdm_averages_R.csv"):
        for csv_p in sorted(result_dir.glob(pat)):
            try:
                with csv_p.open("r", newline="") as f:
                    for row in csv.DictReader(f):
                        raw = (row.get("first_violation_step") or "").strip()
                        if not raw or raw.lower() in ("none", "nan", "null"):
                            continue
                        val = float(raw)
                        if math.isfinite(val) and val >= 0:
                            return int(round(val))
            except Exception:
                continue
    return None


def _export_rollout_bev(
    result_dir: Path,
    scenario_pkl: str | None = None,
    *,
    violation_step: int | None = None,
) -> str | None:
    from tools.tool04_edit_planner.real import _render_retrieved_bev
    vstep = violation_step if violation_step is not None else _read_first_violation_step(result_dir)
    # Prefer the true simulated openscene_format/meta_datas/*.pkl so ego2global and all actor gt_boxes share the exact same closed-loop frame!
    meta_pkls = [p for p in sorted(result_dir.glob("**/meta_datas/*.pkl")) if p.name != "combined.pkl"]
    sample_root = None
    if scenario_pkl:
        report_path = Path(str(scenario_pkl)).expanduser().parent / "export-report.json"
        if report_path.is_file():
            try:
                src_fp = Path(str(json.loads(report_path.read_text()).get("source_frames", "")))
                if src_fp.is_file():
                    sample_root = src_fp.parent.parent
            except Exception:
                pass
    if meta_pkls:
        rendered = _render_retrieved_bev(
            meta_pkls[0],
            result_dir,
            sample_root=sample_root,
            max_frames=16,
            other_max_frames=16,
            violation_step=vstep,
        )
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
