#!/usr/bin/env python3
"""Standalone validation & ablation harness for Tool 04 v2 (zero rendering).

Runs Tool 04 across fixed real benchmark scenes (imitate + corner_case) in parallel
across configured API keys, compares speed / LLM call count / multi-branch yield
against the v1 MiniMax-M4(max) baseline, and exports a Markdown report + visual HTML.

Usage:
  environments/agent/.venv/bin/python scripts/validate_tool04_v2.py \
      --out-dir outputs/benchmarks/tool04_v2_val_20261209 --preset v2_full
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import html
import io
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.tool04_edit_planner import real as t4_real

PRESETS: dict[str, dict[str, bool]] = {
    "v2_full": {"enable_ego_up": True, "enable_smart_anchors": True, "enable_cam_f0": True},
    "no_cam_f0": {"enable_ego_up": True, "enable_smart_anchors": True, "enable_cam_f0": False},
    "no_ego_up": {"enable_ego_up": False, "enable_smart_anchors": True, "enable_cam_f0": True},
    "v1_legacy": {"enable_ego_up": False, "enable_smart_anchors": False, "enable_cam_f0": False},
}

DEFAULT_CASES: list[dict[str, Any]] = [
    {
        "case_id": "add_oncoming_tjunc",
        "mode": "imitate",
        "operation": "add_vehicle",
        "source_token": "2d578825c3a8565f",
        "base_token": "84966a8ba23a5d33",
        "baseline_case_id": "add_oncoming_tjunc",
    },
    {
        "case_id": "add_oncoming_straight",
        "mode": "imitate",
        "operation": "add_vehicle",
        "source_token": "23d647e77f2d515e",
        "base_token": "429bbb65947e59c8",
        "baseline_case_id": "add_oncoming_straight",
    },
    {
        "case_id": "multi_oncoming_tjunc",
        "mode": "imitate",
        "operation": "auto_multi",
        "source_token": "2d578825c3a8565f",
        "base_token": "d023b77af22c51a3",
        "baseline_case_id": "edit_ex_oncoming_tjunc",
    },
    {
        "case_id": "multi_lead_straight",
        "mode": "imitate",
        "operation": "auto_multi",
        "source_token": "76a0c83f0b6453a0",
        "base_token": "691e351832a75fd6",
        "baseline_case_id": "edit_ex_lead_straight",
    },
    {
        "case_id": "corner_case_vegas_left",
        "mode": "corner_case",
        "operation": "auto_multi",
        "source_token": None,
        "base_token": "a4c587ca759359a2",
        "baseline_case_id": None,
    },
]

V1_BASELINE_SUMMARY = PROJECT_ROOT / "outputs/benchmarks/effort_ab_20261208_v2/benchmark_summary.json"


def _find_cached_t01(source_token: str) -> dict[str, Any]:
    matches = sorted((PROJECT_ROOT / "outputs").rglob(f"{source_token}/tool01_result.json"))
    if not matches:
        raise FileNotFoundError(f"No cached tool01_result.json for {source_token}")
    return json.loads(matches[-1].read_text(encoding="utf-8"))


def _build_retrieval_for_token(base_token: str, source_token: str | None = None) -> dict[str, Any]:
    # First check cached tool03 envelopes so scene_ref carries all exact metadata
    if source_token:
        for p in reversed(sorted((PROJECT_ROOT / "outputs").rglob(f"{source_token}/tool03_round*.json"))):
            try:
                env = json.loads(p.read_text(encoding="utf-8"))
                res = env.get("result") or {}
                refs = [res.get("scene_ref")] + [a.get("scene_ref") for a in (res.get("alternatives") or []) if isinstance(a, dict)]
                for ref in refs:
                    if isinstance(ref, dict) and str(ref.get("scene_token") or "").split("-")[-1] == base_token:
                        return {**env, "result": {**res, "scene_ref": ref, "alternatives": []}}
            except Exception:
                pass
    # Direct filesystem construction from data/navtrain_ep_per1/samples/<base_token>
    sr = PROJECT_ROOT / "data/navtrain_ep_per1/samples" / base_token
    if not sr.is_dir():
        raise FileNotFoundError(f"Sample directory not found: {sr}")
    manifest_p = sr / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.is_file() else {}
    frames_p = sr / "metadata/frames.json"
    cams_p = sr / "metadata/cameras.json"
    scene_id = str(manifest.get("scene_id") or base_token)
    return {
        "mode": "real",
        "scene_ref": {
            "scene_id": scene_id,
            "scene_token": base_token,
            "sample_root": str(sr),
            "dataset": "navtrain_ep_per1",
            "matched_camera": "CAM_F0",
            "frame_count": int(manifest.get("frames") or 24),
            "fps": 2.0,
            "manifest_path": str(manifest_p),
            "frames_path": str(frames_p),
            "cameras_path": str(cams_p),
            "images_complete": True,
            "cameras": {},
        },
    }


def _load_v1_baseline() -> dict[str, dict[str, Any]]:
    if not V1_BASELINE_SUMMARY.is_file():
        return {}
    try:
        raw = json.loads(V1_BASELINE_SUMMARY.read_text(encoding="utf-8"))
        rows = raw.get("runs") if isinstance(raw, dict) else raw
    except Exception:
        return {}
    if not isinstance(rows, list):
        return {}
    by_case: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if isinstance(row, dict) and row.get("effort") == "max":
            by_case.setdefault(str(row.get("case_id") or ""), []).append(row)
    summary: dict[str, dict[str, Any]] = {}
    for cid, items in by_case.items():
        t4_times = [float(x["t04_elapsed_s"]) for x in items if isinstance(x.get("t04_elapsed_s"), (int, float))]
        t4_out = [int(x["t04_completion_tokens"]) for x in items if isinstance(x.get("t04_completion_tokens"), (int, float))]
        ready_n = sum(1 for x in items if x.get("t04_suitability") == "ready")
        summary[cid] = {
            "n": len(items),
            "ready_n": ready_n,
            "t4_p50_s": round(statistics.median(t4_times), 1) if t4_times else None,
            "t4_mean_s": round(sum(t4_times) / len(t4_times), 1) if t4_times else None,
            "t4_out_p50": int(statistics.median(t4_out)) if t4_out else None,
        }
    return summary


def _run_one_case(case: dict[str, Any], preset_name: str, slot: int, out_dir: Path) -> dict[str, Any]:
    flags = PRESETS[preset_name]
    cid = case["case_id"]
    t0 = time.perf_counter()
    try:
        retrieval = _build_retrieval_for_token(case["base_token"], case.get("source_token"))
        payload: dict[str, Any] = {
            "mode": case["mode"],
            "retrieval_result": retrieval,
            "operation": case["operation"],
            "max_branches": 3,
            **flags,
            "_key_slot": slot,
        }
        if case["mode"] == "imitate":
            payload["failure_analysis"] = _find_cached_t01(case["source_token"])
        env = t4_real.run(payload)
        elapsed_s = round(time.perf_counter() - t0, 2)
    except Exception as exc:
        return {
            "case_id": cid,
            "preset": preset_name,
            "mode": case["mode"],
            "operation": case["operation"],
            "base_token": case["base_token"],
            "status": "exception",
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    case_dir = out_dir / cid
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "tool04_envelope.json").write_text(json.dumps(env, ensure_ascii=False, indent=2), encoding="utf-8")

    res = env.get("result") or {}
    ev = res.get("evidence") or {}
    v2f = ev.get("v2_features") or {}
    usage = v2f.get("usage") or {}
    branches = res.get("branches") or []
    return {
        "case_id": cid,
        "baseline_case_id": case.get("baseline_case_id"),
        "preset": preset_name,
        "mode": case["mode"],
        "operation": case["operation"],
        "base_token": case["base_token"],
        "status": env.get("status"),
        "suitability": res.get("suitability"),
        "elapsed_s": elapsed_s,
        "vlm_elapsed_s": v2f.get("vlm_elapsed_s"),
        "llm_calls": v2f.get("llm_calls"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "editable_3dgs_count": ev.get("editable_3dgs_vehicle_count"),
        "anchor_count": ev.get("anchor_count"),
        "branch_count": len(branches),
        "branch_ops": [b.get("operation") for b in branches],
        "branch_summary": [
            {
                "branch_id": b.get("branch_id"),
                "operation": b.get("operation"),
                "conflict_role": b.get("conflict_role"),
                "target_vehicle_id": b.get("target_vehicle_id"),
                "anchor_ids": b.get("anchor_ids"),
                "along_lane_shift_m": b.get("along_lane_shift_m"),
                "maneuver": b.get("maneuver"),
                "target_window_s": b.get("target_window_s"),
                "attack_edit_strategy": b.get("attack_edit_strategy"),
                "rationale": b.get("rationale"),
            }
            for b in branches
        ],
        "dropped_branches": ev.get("dropped_branches") or [],
        "scene_understanding": res.get("scene_understanding"),
        "reasons": res.get("reasons") or [],
        "retrieved_bev_image": res.get("retrieved_bev_image"),
        "cam_f0_strip_image": res.get("cam_f0_strip_image"),
        "source_bev_image": ev.get("source_bev_image"),
        "error": env.get("error"),
    }


def _img_b64(path_str: str | None, *, max_width: int = 960, quality: int = 82) -> str | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        return None
    with Image.open(p) as im:
        im = im.convert("RGB")
        if im.width > max_width:
            nh = max(1, int(round(im.height * max_width / im.width)))
            im = im.resize((max_width, nh), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _write_reports(rows: list[dict[str, Any]], baseline: dict[str, dict[str, Any]], out_dir: Path, preset: str) -> None:
    (out_dir / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown report
    md = [
        f"# Tool 04 v2 独立验证报告（preset=`{preset}`）",
        "",
        f"生成时间：{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "| Case | Mode / Op | Suitability | Tool 04 v2 耗时 | v1(max) P50 耗时 | 提速 | LLM调用 | 分支数 & 操作分布 | 锚点 / 可编辑车 |",
        "|---|---|---|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        binfo = baseline.get(r.get("baseline_case_id") or "")
        v1_s = binfo["t4_p50_s"] if binfo and binfo.get("t4_p50_s") else None
        v2_s = r.get("elapsed_s")
        speedup = f"{v1_s / v2_s:.2f}x" if (v1_s and v2_s and v2_s > 0) else "-"
        ops_txt = ", ".join(r.get("branch_ops") or []) or "-"
        md.append(
            f"| `{r['case_id']}` | `{r['mode']}` / `{r['operation']}` | **{r.get('suitability')}** "
            f"| **{v2_s}s** | {f'{v1_s}s' if v1_s else '-'} | {speedup} "
            f"| {r.get('llm_calls') or '-'} | {r.get('branch_count', 0)} ({ops_txt}) "
            f"| A={r.get('anchor_count')} / V={r.get('editable_3dgs_count')} |"
        )
    md.append("")
    for r in rows:
        md.append(f"## `{r['case_id']}` (`{r['base_token']}`)")
        su = r.get("scene_understanding") or {}
        if su:
            md.append(f"- **视觉隐患 (CAM_F0)**: {su.get('visual_hazards')}")
            md.append(f"- **道路拓扑**: {su.get('road_summary')}")
        md.append(f"- **判定理由**: {'；'.join(r.get('reasons') or [])}")
        for b in r.get("branch_summary") or []:
            tgt = f"vehicle={b['target_vehicle_id']}" if b["operation"] == "edit_existing" else f"anchors={b['anchor_ids']} (shift={b['along_lane_shift_m']}m)"
            md.append(f"  - **{b['branch_id']}** [`{b['operation']}` / `{b['conflict_role']}` / {tgt} / win={b['target_window_s']}]: {b['attack_edit_strategy']} — *{b['rationale']}*")
        if r.get("dropped_branches"):
            md.append(f"- **被过滤分支**: {r['dropped_branches']}")
        md.append("")
    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")

    # Self-contained visual inspection HTML
    cards = []
    for r in rows:
        bev_uri = _img_b64(r.get("retrieved_bev_image"), max_width=880)
        cam_uri = _img_b64(r.get("cam_f0_strip_image"), max_width=1360)
        src_uri = _img_b64(r.get("source_bev_image"), max_width=600)
        binfo = baseline.get(r.get("baseline_case_id") or "")
        v1_txt = f"v1(max) P50={binfo['t4_p50_s']}s" if (binfo and binfo.get("t4_p50_s")) else "无v1对照(自主Corner Case)"
        su = r.get("scene_understanding") or {}
        br_html = []
        for b in r.get("branch_summary") or []:
            badge_cls = "op-edit" if b["operation"] == "edit_existing" else "op-add"
            tgt = f"Target: {b['target_vehicle_id']}" if b["operation"] == "edit_existing" else f"Anchors: {b['anchor_ids']} (shift {b['along_lane_shift_m']}m)"
            br_html.append(
                f"<div class='branch'><div class='bhead'><span class='bid'>{html.escape(str(b['branch_id']))}</span>"
                f"<span class='badge {badge_cls}'>{html.escape(str(b['operation']))}</span>"
                f"<span class='badge role'>{html.escape(str(b['conflict_role']))}</span>"
                f"<span class='meta'>{html.escape(tgt)} | win={html.escape(str(b['target_window_s']))}</span></div>"
                f"<p><b>策略：</b>{html.escape(str(b['attack_edit_strategy']))}</p>"
                f"<p class='rat'><b>依据：</b>{html.escape(str(b['rationale']))}</p></div>"
            )
        cards.append(
            f"<section class='card'>"
            f"<div class='chead'><h2>{html.escape(r['case_id'])} <span>({html.escape(r['base_token'])})</span></h2>"
            f"<div class='kpis'><span class='pill {html.escape(str(r.get('suitability')))}'>{html.escape(str(r.get('suitability')))}</span>"
            f"<span class='pill'>v2: {r.get('elapsed_s')}s ({v1_txt})</span>"
            f"<span class='pill'>LLM calls: {r.get('llm_calls')} | out={r.get('completion_tokens')} tok</span>"
            f"<span class='pill'>Branches: {r.get('branch_count', 0)}</span></div></div>"
            + (f"<div class='cam'><img src='{cam_uri}' alt='CAM_F0 strip'/></div>" if cam_uri else "")
            + "<div class='grid'>"
            + (f"<div class='bev'><div class='cap'>Tool 04 v2 Ego-Up BEV (V=可编辑3DGS, A=合法锚点)</div><img src='{bev_uri}'/></div>" if bev_uri else "")
            + "<div class='side'>"
            + (f"<div class='src'><div class='cap'>图1 原失败仿真 BEV</div><img src='{src_uri}'/></div>" if src_uri else "")
            + f"<div class='su'><b>CAM_F0 视觉线索：</b>{html.escape(str(su.get('visual_hazards') or '无'))}<br/>"
            + f"<b>道路拓扑：</b>{html.escape(str(su.get('road_summary') or '无'))}</div>"
            + "".join(br_html)
            + "</div></div></section>"
        )

    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"/>
<title>Tool 04 v2 Validation ({html.escape(preset)})</title>
<style>
body{{margin:0;background:#0f172a;color:#e2e8f0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;padding:24px;}}
h1{{margin:0 0 18px;font-size:22px;}}
.card{{background:#1e293b;border:1px solid #334155;border-radius:14px;padding:18px;margin-bottom:22px;}}
.chead{{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:12px;}}
.chead h2{{margin:0;font-size:18px;}} .chead h2 span{{color:#94a3b8;font-weight:400;font-size:14px;}}
.kpis{{display:flex;gap:8px;flex-wrap:wrap;}}
.pill{{background:#334155;padding:4px 10px;border-radius:999px;font-size:12px;}}
.pill.ready{{background:#14532d;color:#86efac;font-weight:600;}} .pill.unsuitable{{background:#7f1d1d;color:#fca5a5;}}
.cam img{{width:100%;border-radius:10px;border:1px solid #475569;margin-bottom:12px;}}
.grid{{display:grid;grid-template-columns:1.1fr 1fr;gap:16px;align-items:start;}}
.bev img,.src img{{width:100%;border-radius:10px;border:1px solid #475569;background:#fff;}}
.src img{{max-height:260px;object-fit:contain;margin-bottom:10px;}}
.cap{{font-size:12px;color:#94a3b8;margin-bottom:4px;}}
.su{{background:#0f172a;border:1px solid #334155;border-radius:8px;padding:10px;font-size:13px;line-height:1.55;margin-bottom:10px;}}
.branch{{background:#0f172a;border-left:4px solid #38bdf8;border-radius:8px;padding:10px 12px;margin-bottom:8px;font-size:13px;}}
.bhead{{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin-bottom:6px;}}
.bid{{font-weight:700;color:#f8fafc;}}
.badge{{padding:2px 8px;border-radius:6px;font-size:11px;font-weight:600;}}
.op-edit{{background:#1d4ed8;color:#dbeafe;}} .op-add{{background:#be123c;color:#ffe4e6;}} .role{{background:#334155;color:#e2e8f0;}}
.meta{{color:#94a3b8;font-size:12px;}} .branch p{{margin:4px 0;line-height:1.45;}} .rat{{color:#cbd5e1;}}
</style></head><body>
<h1>Tool 04 v2 独立验证与视觉审查报告（preset={html.escape(preset)}）</h1>
{''.join(cards)}
</body></html>"""
    (out_dir / "index.html").write_text(page, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="v2_full")
    parser.add_argument("--effort", choices=("max", "high", "low"), default="max", help="MiniMax-M4 API reasoning_effort.")
    parser.add_argument("--max-workers", type=int, default=5)
    parser.add_argument("--cases", default=None, help="Optional comma-separated case_ids subset.")
    args = parser.parse_args()

    # Map desired MiniMax-M4 API reasoning_effort -> ADAGENT_REASONING_EFFORT config level
    effort_map = {"max": "high", "high": "medium", "low": "low"}
    os.environ["ADAGENT_REASONING_EFFORT"] = effort_map[args.effort]

    selected = DEFAULT_CASES
    if args.cases:
        want = {c.strip() for c in args.cases.split(",") if c.strip()}
        selected = [c for c in DEFAULT_CASES if c["case_id"] in want]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    baseline = _load_v1_baseline()

    print(f"[validate_tool04_v2] Running {len(selected)} cases with preset={args.preset} effort={args.effort} (max_workers={args.max_workers})", flush=True)
    results_by_id: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=min(args.max_workers, len(selected))) as pool:
        futs = {
            pool.submit(_run_one_case, case, args.preset, idx % 5, args.out_dir): case
            for idx, case in enumerate(selected)
        }
        for fut in as_completed(futs):
            row = fut.result()
            results_by_id[row["case_id"]] = row
            print(
                f"  -> {row['case_id']}: suit={row.get('suitability')} elapsed={row.get('elapsed_s')}s "
                f"calls={row.get('llm_calls')} branches={row.get('branch_count')} ops={row.get('branch_ops')}",
                flush=True,
            )

    ordered = [results_by_id[c["case_id"]] for c in selected]
    _write_reports(ordered, baseline, args.out_dir, args.preset)
    print(f"[validate_tool04_v2] Done! Report: {args.out_dir / 'report.md'} | HTML: {args.out_dir / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
