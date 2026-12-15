#!/usr/bin/env python3
"""Export a self-contained interactive HTML report for an open-ended Corner-Case Cognition probe.

Embeds:
  - Labeled BEV map (with click-to-zoom lightbox)
  - 16-frame interactive CAM_F0 playback (Play/Pause + scrubber + keyframe badges t=0/2.5/5.0s)
  - Editable 3DGS vehicle kinematics table
  - Structured cards for all agent-proposed corner cases with timeline, VADv2 trap, safe escape, and 3DGS audit
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import re
from pathlib import Path
from typing import Any

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _img_b64(path: Path, *, max_width: int = 900, quality: int = 80, fmt: str = "JPEG") -> str:
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.width > max_width:
            nh = max(1, int(round(im.height * max_width / im.width)))
            im = im.resize((max_width, nh), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        if fmt.upper() == "PNG":
            im.save(buf, format="PNG", optimize=True)
            mime = "image/png"
        else:
            im.save(buf, format="JPEG", quality=quality, optimize=True)
            mime = "image/jpeg"
        return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _md_inline(text: str) -> str:
    s = html.escape(text.strip())
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    return s


def _parse_bullets(block: str) -> list[str]:
    items: list[str] = []
    for raw in block.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(("- ", "* ")):
            items.append(line[2:].strip())
        elif re.match(r"^\d+\.\s+", line):
            items.append(re.sub(r"^\d+\.\s+", "", line))
        elif items:
            items[-1] += " " + line
        else:
            items.append(line)
    return items


def _parse_corner_cases_md(md_text: str) -> dict[str, Any]:
    # Extract baseline section before first ---
    parts = re.split(r"\n---\n", md_text)
    header_part = parts[0] if parts else ""
    baseline_bullets: list[str] = []
    for line in header_part.splitlines():
        st = line.strip()
        if st.startswith("- "):
            baseline_bullets.append(st[2:].strip())

    # Extract priority ranking at the end
    priorities: list[str] = []
    pri_match = re.search(r"##\s*建议测试优先级\s*\n(.*)", md_text, flags=re.S)
    if pri_match:
        priorities = _parse_bullets(pri_match.group(1))

    # Extract each numbered scenario section: ## N. Title
    scen_matches = list(re.finditer(r"^##\s+(\d+)\.\s+(.+)$", md_text, flags=re.M))
    scenarios: list[dict[str, Any]] = []
    for idx, m in enumerate(scen_matches):
        num = int(m.group(1))
        title = m.group(2).strip()
        start = m.end()
        end = scen_matches[idx + 1].start() if idx + 1 < len(scen_matches) else (pri_match.start() if pri_match else len(md_text))
        body = md_text[start:end].strip().strip("-").strip()

        sub_matches = list(re.finditer(r"^###\s+(\d+)[）\)]\s*(.+)$", body, flags=re.M))
        subs: dict[int, tuple[str, str]] = {}
        for sidx, sm in enumerate(sub_matches):
            snum = int(sm.group(1))
            shead = sm.group(2).strip()
            sstart = sm.end()
            send = sub_matches[sidx + 1].start() if sidx + 1 < len(sub_matches) else len(body)
            subs[snum] = (shead, body[sstart:send].strip())

        sec1 = subs.get(1, ("", ""))[1]
        risk = "S" if re.search(r"风险等级\s*\*\*S\*\*|\bS\b", sec1) else ("A" if re.search(r"风险等级\s*\*\*A\*\*|\bA\b", sec1) else "B")
        sec2 = subs.get(2, ("", ""))[1]
        ops = sorted(set(re.findall(r"(?:edit_existing|add_vehicle)\([^)]+\)", sec2)))
        has_edit = "edit_existing" in sec2
        has_add = "add_vehicle" in sec2
        n_actors = len(ops)
        mode_tag = (
            "双车协同 (改+加)" if (has_edit and has_add)
            else ("双车协同 (改既有车)" if (has_edit and n_actors >= 2)
                  else ("单车 edit_existing (现可直接落地)" if has_edit else "add_vehicle"))
        )
        v_ids = sorted(set(re.findall(r"\bV\d+\b", sec2)))

        # Priority rank lookup
        pri_rank = None
        for r_i, ptxt in enumerate(priorities, start=1):
            if f"场景 {num}" in ptxt or f"场景{num}" in ptxt:
                pri_rank = r_i
                break

        scenarios.append({
            "num": num,
            "title": title,
            "risk": risk,
            "priority_rank": pri_rank,
            "mode_tag": mode_tag,
            "ops": ops,
            "vehicle_ids": v_ids,
            "summary": sec1,
            "edit_items": _parse_bullets(sec2),
            "timeline": _parse_bullets(subs.get(3, ("", ""))[1]),
            "vadv2_traps": _parse_bullets(subs.get(4, ("", ""))[1]),
            "safe_escapes": _parse_bullets(subs.get(5, ("", ""))[1]),
            "feasibility_raw": subs.get(6, ("", ""))[1],
            "feasibility_items": _parse_bullets(subs.get(6, ("", ""))[1]),
        })

    return {
        "baseline_bullets": baseline_bullets,
        "scenarios": scenarios,
        "priorities": priorities,
    }


def _collect_cam_frames(scene_token: str, max_frames: int = 16) -> list[dict[str, Any]]:
    sample_root = PROJECT_ROOT / "data" / "navtrain_ep_per1" / "samples" / scene_token
    if not sample_root.is_dir():
        return []
    cam_jpgs = sorted(sample_root.rglob("*CAM_F0*/*.jpg")) or sorted(sample_root.rglob("*.jpg"))
    frames_files = list(sample_root.rglob("frames.json"))
    frames = json.loads(frames_files[0].read_text(encoding="utf-8")) if frames_files else []
    out: list[dict[str, Any]] = []
    for fidx in range(min(max_frames, len(frames) or len(cam_jpgs))):
        found = None
        if fidx < len(frames):
            c0 = (frames[fidx].get("cams") or {}).get("CAM_F0") or {}
            rel = c0.get("data_path") or c0.get("path") or ""
            if rel:
                bname = Path(rel).name
                found = next((p for p in cam_jpgs if p.name == bname), None)
        if found is None and fidx < len(cam_jpgs):
            found = cam_jpgs[fidx]
        if found is not None:
            out.append({
                "idx": fidx,
                "t_s": round(fidx * 0.5, 1),
                "fed_to_vlm": fidx in (0, 5, 10),
                "uri": _img_b64(found, max_width=640, quality=76),
            })
    return out


def build_html(probe_dir: Path) -> Path:
    meta = json.loads((probe_dir / "probe_meta.json").read_text(encoding="utf-8"))
    bev_meta = json.loads((probe_dir / "bev_meta.json").read_text(encoding="utf-8"))
    md_text = (probe_dir / "corner_cases.md").read_text(encoding="utf-8")
    parsed = _parse_corner_cases_md(md_text)

    scene_token = str(meta.get("scene_token") or "")
    bev_uri = _img_b64(probe_dir / "bev.png", max_width=1100, quality=86, fmt="PNG")
    strip_uri = _img_b64(probe_dir / "cam_f0_strip.jpg", max_width=1360, quality=84) if (probe_dir / "cam_f0_strip.jpg").is_file() else ""
    cam_frames = _collect_cam_frames(scene_token, max_frames=16)

    # Editable 3DGS vehicles table
    import sys
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from common.editable_tracks import editable_existing_vehicle_tracks
    sample_root = PROJECT_ROOT / "data" / "navtrain_ep_per1" / "samples" / scene_token
    frames_path = next(sample_root.rglob("frames.json"))
    editable_set = editable_existing_vehicle_tracks(sample_root, frames_path) or set()
    editable_rows = []
    for v in bev_meta.get("nearby_vehicles") or []:
        if v.get("track") in editable_set:
            vk = v.get("kinematics") or {}
            sz = v.get("size_m") or [4.5, 2.0, 1.5]
            editable_rows.append({
                "vehicle": v.get("vehicle"),
                "track": str(v.get("track") or "")[:8],
                "size": f"{sz[0]:.1f} × {sz[1]:.1f} m",
                "rel_lon": v.get("rel_lon_at_start_m"),
                "rel_lat": v.get("rel_lat_at_start_m"),
                "hdg": v.get("relative_heading_at_violation_deg"),
                "min_d": v.get("min_distance_m"),
                "speed": "静止" if vk.get("is_stationary") else f"{float(vk.get('speed_start_mps') or 0):.1f} → {float(vk.get('speed_violation_mps') or 0):.1f} m/s",
            })

    usage = meta.get("usage") or {}
    comp_det = usage.get("completion_tokens_details") or {}
    ek = bev_meta.get("ego_kinematics") or {}

    # Render editable vehicle table HTML
    veh_rows_html = "\n".join(
        f"""<tr data-vid="{html.escape(str(r['vehicle']))}">
          <td><span class="vid-pill">{html.escape(str(r['vehicle']))}</span></td>
          <td class="mono">{html.escape(r['track'])}</td>
          <td>{html.escape(r['size'])}</td>
          <td>前 {r['rel_lon']:+.1f}m / 左 {r['rel_lat']:+.1f}m</td>
          <td>{float(r['hdg'] or 0):+.0f}°</td>
          <td>{r['min_d']} m</td>
          <td>{html.escape(r['speed'])}</td>
        </tr>"""
        for r in editable_rows
    )

    baseline_html = "\n".join(f"<li>{_md_inline(b)}</li>" for b in parsed["baseline_bullets"])
    pri_html = "\n".join(f"<li>{_md_inline(p)}</li>" for p in parsed["priorities"])

    cards_html_list: list[str] = []
    for sc in parsed["scenarios"]:
        risk_cls = "risk-s" if sc["risk"] == "S" else "risk-a"
        pri_badge = f'<span class="badge pri-badge">模型推荐优先级 #{sc["priority_rank"]}</span>' if sc["priority_rank"] else ""
        op_badges = "".join(f'<span class="badge op-badge">{html.escape(op)}</span>' for op in sc["ops"])
        edit_ul = "".join(f"<li>{_md_inline(x)}</li>" for x in sc["edit_items"])
        tl_items = []
        for t in sc["timeline"]:
            m_t = re.match(r"^\*\*([^*]+)\*\*[：:]\s*(.*)$", t)
            if m_t:
                tl_items.append(
                    f'<div class="tl-step"><div class="tl-time">{html.escape(m_t.group(1))}</div>'
                    f'<div class="tl-desc">{_md_inline(m_t.group(2))}</div></div>'
                )
            else:
                tl_items.append(f'<div class="tl-step"><div class="tl-desc">{_md_inline(t)}</div></div>')
        trap_ul = "".join(f"<li>{_md_inline(x)}</li>" for x in sc["vadv2_traps"])
        safe_ul = "".join(f"<li>{_md_inline(x)}</li>" for x in sc["safe_escapes"])
        feas_ul = "".join(f"<li>{_md_inline(x)}</li>" for x in sc["feasibility_items"])
        vids_attr = ",".join(sc["vehicle_ids"])

        cards_html_list.append(f"""
        <article class="case-card" data-risk="{sc['risk']}" data-vids="{html.escape(vids_attr)}">
          <div class="case-head">
            <div class="case-title-row">
              <span class="case-num">#{sc['num']}</span>
              <h3>{html.escape(sc['title'])}</h3>
              <span class="badge {risk_cls}">{sc['risk']} 级风险</span>
              {pri_badge}
              <span class="badge mode-badge">{html.escape(sc['mode_tag'])}</span>
            </div>
            <div class="op-row">{op_badges}</div>
          </div>

          <div class="case-grid">
            <section class="panel">
              <h4>🎯 编辑方案与组合</h4>
              <p class="muted-note">{_md_inline(sc['summary'])}</p>
              <ul class="clean-list">{edit_ul}</ul>
            </section>

            <section class="panel">
              <h4>⏱️ 时空演变剧本 (0s → 7.5s)</h4>
              <div class="timeline">{''.join(tl_items)}</div>
            </section>

            <section class="panel panel-trap">
              <h4>⚠️ 为什么端到端策略 (VADv2) 极易中招</h4>
              <ul class="clean-list">{trap_ul}</ul>
            </section>

            <section class="panel panel-safe">
              <h4>🛡️ 安全避险解（有解高价值难题）</h4>
              <ul class="clean-list">{safe_ul}</ul>
            </section>
          </div>

          <details class="feas-box" open>
            <summary>🔧 3DGS 闭环仿真落地可行性与工程风险自评</summary>
            <ul class="clean-list">{feas_ul}</ul>
          </details>
        </article>
        """)

    frames_json = json.dumps(cam_frames, ensure_ascii=False)
    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Corner Case 认知能力测试报告 · {html.escape(scene_token)}</title>
<style>
  :root {{
    --bg: #0b1020;
    --card: #121933;
    --panel: #172142;
    --border: #27345e;
    --text: #e8eefc;
    --muted: #9aa8cc;
    --accent: #60a5fa;
    --cyan: #22d3ee;
    --red: #f87171;
    --green: #34d399;
    --amber: #fbbf24;
    --purple: #c084fc;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Noto Sans SC", sans-serif;
    background: radial-gradient(circle at top right, #182347 0%, var(--bg) 52%);
    color: var(--text);
    line-height: 1.6;
  }}
  .wrap {{ max-width: 1440px; margin: 0 auto; padding: 24px 20px 64px; }}
  .hero {{
    background: linear-gradient(135deg, rgba(30,45,92,0.95), rgba(16,24,52,0.95));
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 22px 26px;
    margin-bottom: 20px;
    box-shadow: 0 12px 36px rgba(0,0,0,0.35);
  }}
  .hero h1 {{ margin: 0 0 8px; font-size: 24px; letter-spacing: 0.2px; }}
  .hero-sub {{ color: var(--muted); font-size: 14px; margin: 0 0 16px; }}
  .kpi-row {{ display: flex; flex-wrap: wrap; gap: 10px; }}
  .kpi {{
    background: rgba(11,16,32,0.65);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 8px 14px;
    min-width: 135px;
  }}
  .kpi .k {{ font-size: 11px; color: var(--muted); text-transform: uppercase; }}
  .kpi .v {{ font-size: 16px; font-weight: 700; color: var(--text); margin-top: 2px; }}

  .stage-grid {{
    display: grid;
    grid-template-columns: 1.05fr 1fr;
    gap: 18px;
    margin-bottom: 20px;
  }}
  @media (max-width: 1060px) {{ .stage-grid {{ grid-template-columns: 1fr; }} }}
  .box {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 18px;
  }}
  .box h2 {{ margin: 0 0 12px; font-size: 16px; display: flex; align-items: center; justify-content: space-between; }}
  .bev-img {{
    width: 100%;
    border-radius: 10px;
    border: 1px solid var(--border);
    cursor: zoom-in;
    background: #fff;
    display: block;
  }}
  .cam-stage {{ position: relative; border-radius: 10px; overflow: hidden; border: 1px solid var(--border); background: #000; }}
  .cam-stage img {{ width: 100%; display: block; aspect-ratio: 16/9; object-fit: cover; }}
  .cam-overlay {{
    position: absolute; top: 10px; left: 10px;
    background: rgba(0,0,0,0.72); color: #fde047;
    padding: 4px 10px; border-radius: 6px; font-size: 12px; font-weight: 600;
    backdrop-filter: blur(4px);
  }}
  .cam-vlm-tag {{
    position: absolute; top: 10px; right: 10px;
    background: rgba(34,211,238,0.88); color: #051622;
    padding: 4px 10px; border-radius: 6px; font-size: 11px; font-weight: 700;
  }}
  .player-bar {{ display: flex; align-items: center; gap: 10px; margin-top: 10px; }}
  .btn {{
    background: #233364; color: var(--text); border: 1px solid #364c8f;
    border-radius: 8px; padding: 6px 12px; font-size: 13px; cursor: pointer; font-weight: 600;
  }}
  .btn:hover {{ background: #2d4280; }}
  .btn.active {{ background: var(--accent); color: #081225; border-color: var(--accent); }}
  input[type=range] {{ flex: 1; accent-color: var(--cyan); }}
  .kf-btns {{ display: flex; gap: 6px; margin-top: 8px; flex-wrap: wrap; }}
  .kf-btn {{
    font-size: 11px; padding: 3px 8px; border-radius: 6px;
    border: 1px solid var(--border); background: var(--panel); color: var(--muted); cursor: pointer;
  }}
  .kf-btn.fed {{ border-color: rgba(34,211,238,0.6); color: var(--cyan); }}
  .kf-btn:hover {{ border-color: var(--accent); color: var(--text); }}

  .strip-thumb {{
    width: 100%; margin-top: 12px; border-radius: 8px; border: 1px solid var(--border); cursor: zoom-in; display: block;
  }}

  table.veh-table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 10px; }}
  table.veh-table th, table.veh-table td {{
    padding: 6px 8px; border-bottom: 1px solid rgba(39,52,94,0.7); text-align: left;
  }}
  table.veh-table th {{ color: var(--muted); font-weight: 600; }}
  table.veh-table tr.hi {{ background: rgba(96,165,250,0.22); }}
  .vid-pill {{
    display: inline-block; padding: 1px 7px; border-radius: 999px;
    background: rgba(96,165,250,0.2); border: 1px solid rgba(96,165,250,0.5);
    color: #93c5fd; font-weight: 700; font-size: 12px;
  }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}

  .baseline-grid {{ display: grid; grid-template-columns: 1.5fr 1fr; gap: 18px; margin-bottom: 22px; }}
  @media (max-width: 960px) {{ .baseline-grid {{ grid-template-columns: 1fr; }} }}

  .filter-bar {{ display: flex; align-items: center; gap: 10px; margin-bottom: 14px; flex-wrap: wrap; }}
  .case-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px 22px;
    margin-bottom: 18px;
    transition: border-color 0.2s;
  }}
  .case-card:hover {{ border-color: #4661ad; }}
  .case-head {{ margin-bottom: 14px; }}
  .case-title-row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
  .case-title-row h3 {{ margin: 0; font-size: 19px; }}
  .case-num {{
    background: #1f2e5e; color: var(--cyan); border: 1px solid #35519c;
    border-radius: 8px; padding: 2px 9px; font-weight: 800; font-size: 14px;
  }}
  .badge {{
    display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 12px; font-weight: 700;
  }}
  .risk-s {{ background: rgba(248,113,113,0.18); color: #fca5a5; border: 1px solid rgba(248,113,113,0.55); }}
  .risk-a {{ background: rgba(251,191,36,0.16); color: #fcd34d; border: 1px solid rgba(251,191,36,0.5); }}
  .pri-badge {{ background: rgba(192,132,252,0.18); color: #e9d5ff; border: 1px solid rgba(192,132,252,0.55); }}
  .mode-badge {{ background: rgba(34,211,238,0.14); color: #67e8f9; border: 1px solid rgba(34,211,238,0.45); }}
  .op-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }}
  .op-badge {{
    background: rgba(15,23,42,0.8); color: #cbd5e1; border: 1px solid var(--border);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; font-weight: 600;
  }}

  .case-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  @media (max-width: 960px) {{ .case-grid {{ grid-template-columns: 1fr; }} }}
  .panel {{
    background: var(--panel);
    border: 1px solid rgba(51,69,122,0.75);
    border-radius: 12px;
    padding: 13px 15px;
  }}
  .panel h4 {{ margin: 0 0 8px; font-size: 14px; color: #dbeafe; }}
  .panel-trap {{ border-left: 3px solid var(--red); }}
  .panel-safe {{ border-left: 3px solid var(--green); }}
  .muted-note {{ color: var(--muted); font-size: 13px; margin: 0 0 8px; }}
  ul.clean-list {{ margin: 0; padding-left: 18px; font-size: 13.5px; }}
  ul.clean-list li {{ margin-bottom: 5px; }}
  code {{
    background: rgba(11,16,32,0.75); padding: 1px 5px; border-radius: 5px;
    font-size: 12.5px; color: #7dd3fc; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .timeline {{ display: flex; flex-direction: column; gap: 8px; }}
  .tl-step {{
    display: grid; grid-template-columns: 78px 1fr; gap: 8px; align-items: start;
    background: rgba(11,16,32,0.45); border: 1px solid rgba(39,52,94,0.65);
    border-radius: 8px; padding: 7px 10px; font-size: 13px;
  }}
  .tl-time {{ color: var(--cyan); font-weight: 700; font-family: ui-monospace, monospace; font-size: 12px; padding-top: 2px; }}
  .feas-box {{
    margin-top: 12px;
    background: rgba(251,191,36,0.06);
    border: 1px solid rgba(251,191,36,0.3);
    border-radius: 10px;
    padding: 10px 14px;
  }}
  .feas-box summary {{ cursor: pointer; font-weight: 700; font-size: 13.5px; color: #fde68a; margin-bottom: 6px; }}

  .lightbox {{
    position: fixed; inset: 0; background: rgba(4,8,18,0.92);
    display: none; align-items: center; justify-content: center; z-index: 999; padding: 24px;
  }}
  .lightbox.open {{ display: flex; }}
  .lightbox img {{ max-width: 96vw; max-height: 92vh; border-radius: 10px; border: 1px solid var(--border); background: #fff; }}
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <h1>🧠 自动驾驶 Corner Case 自主认知能力测试 · <code>{html.escape(scene_token)}</code></h1>
    <p class="hero-sub">
      完全无预设参考失败模板 · 仅输入真实拉斯维加斯强逆光多车道双左转十字路口（BEV 拓扑 + 前视 CAM_F0 关键帧 + 可编辑 3DGS 车辆清单），测试 Agent 主动构思极端长尾对抗场景的能力。
    </p>
    <div class="kpi-row">
      <div class="kpi"><div class="k">测试模型 / 档位</div><div class="v">{html.escape(str(meta.get('model')))} · high</div></div>
      <div class="kpi"><div class="k">推理耗时</div><div class="v">{meta.get('elapsed_s')} s</div></div>
      <div class="kpi"><div class="k">思考 / 输出 Tokens</div><div class="v">{comp_det.get('reasoning_tokens', '-')} / {usage.get('completion_tokens', '-')}</div></div>
      <div class="kpi"><div class="k">自车运动</div><div class="v">{float(ek.get('speed_start_mps') or 0):.1f} m/s · 左转 {abs(float(ek.get('yaw_change_deg') or 0)):.0f}°</div></div>
      <div class="kpi"><div class="k">周边 / 可编辑3DGS车</div><div class="v">{len(bev_meta.get('nearby_vehicles') or [])} / {len(editable_rows)} 辆</div></div>
      <div class="kpi"><div class="k">原创极端方案</div><div class="v">{len(parsed['scenarios'])} 个 (3 S级 · 1 A级)</div></div>
    </div>
  </header>

  <section class="stage-grid">
    <div class="box">
      <h2>🗺️ 场景 BEV 拓扑与可编辑 3DGS 车辆 <span style="font-size:12px;color:var(--muted);font-weight:400;">点击放大</span></h2>
      <img class="bev-img" src="{bev_uri}" alt="Scene BEV" onclick="openLightbox(this.src)" />
    </div>

    <div class="box">
      <h2>🎥 前视相机 CAM_F0 实拍回放（16 帧 · 0.0–7.5s）<span id="frameLabel" style="font-size:12px;color:var(--cyan);">f00 · t=0.0s</span></h2>
      <div class="cam-stage">
        <img id="camImg" src="" alt="CAM_F0" />
        <div class="cam-overlay" id="camOverlay">CAM_F0 t=0.0s (f00)</div>
        <div class="cam-vlm-tag" id="vlmBadge" style="display:none;">已喂给 VLM 的关键帧</div>
      </div>
      <div class="player-bar">
        <button class="btn" id="playBtn" onclick="togglePlay()">▶ 播放</button>
        <button class="btn" onclick="stepFrame(-1)">◀</button>
        <input type="range" id="scrubber" min="0" max="{max(0, len(cam_frames)-1)}" value="0" oninput="setFrame(+this.value)" />
        <button class="btn" onclick="stepFrame(1)">▶</button>
      </div>
      <div class="kf-btns" id="kfBtns"></div>
      {"<img class='strip-thumb' src='" + strip_uri + "' alt='VLM 3-frame strip' title='实际送入模型的 3 帧时间条（点击放大）' onclick='openLightbox(this.src)' />" if strip_uri else ""}
    </div>
  </section>

  <section class="baseline-grid">
    <div class="box">
      <h2>👁️ 模型对当前场景的多模态读图基线</h2>
      <ul class="clean-list">{baseline_html}</ul>
      <details style="margin-top:12px;">
        <summary style="cursor:pointer;color:var(--accent);font-weight:600;font-size:13px;">展开查看全部 {len(editable_rows)} 辆可编辑真实 3DGS 车辆运动学表（悬停下方卡片可高亮对应车辆）</summary>
        <table class="veh-table" id="vehTable">
          <thead><tr><th>编号</th><th>Track</th><th>尺寸</th><th>t=0 相对自车</th><th>相对航向</th><th>最近间距</th><th>速度</th></tr></thead>
          <tbody>{veh_rows_html}</tbody>
        </table>
      </details>
    </div>

    <div class="box">
      <h2>🏆 模型自评推荐测试优先级</h2>
      <ol class="clean-list" style="padding-left:20px;">{pri_html}</ol>
      <div style="margin-top:12px;padding:10px 12px;border-radius:10px;background:rgba(96,165,250,0.1);border:1px solid rgba(96,165,250,0.35);font-size:12.5px;color:#bfdbfe;">
        <strong>架构启发：</strong>场景 #4（单车 <code>edit_existing(V19)</code>）与各场景单车版在现有 Tool 05 已可直接落地；场景 #1/#2/#3 展现了模型天然具备<strong>双车协同（遮挡车 + 冲突车）</strong>的高阶博弈思维。
      </div>
    </div>
  </section>

  <section>
    <div class="filter-bar">
      <strong style="font-size:16px;">⚡ 模型原创构思的 4 个极端 Corner Case</strong>
      <button class="btn active" onclick="filterRisk('ALL', this)">全部 (4)</button>
      <button class="btn" onclick="filterRisk('S', this)">仅 S 级风险 (3)</button>
      <button class="btn" onclick="filterRisk('A', this)">仅 A 级风险 (1)</button>
    </div>
    <div id="casesWrap">
      {''.join(cards_html_list)}
    </div>
  </section>
</div>

<div class="lightbox" id="lightbox" onclick="this.classList.remove('open')">
  <img id="lbImg" src="" alt="zoom" />
</div>

<script>
const FRAMES = {frames_json};
let curIdx = 0;
let timer = null;

function setFrame(i) {{
  if (!FRAMES.length) return;
  curIdx = (i + FRAMES.length) % FRAMES.length;
  const f = FRAMES[curIdx];
  document.getElementById('camImg').src = f.uri;
  const lbl = `CAM_F0 t=${{f.t_s.toFixed(1)}}s (f${{String(f.idx).padStart(2,'0')}})`;
  document.getElementById('camOverlay').textContent = lbl;
  document.getElementById('frameLabel').textContent = `f${{String(f.idx).padStart(2,'0')}} · t=${{f.t_s.toFixed(1)}}s`;
  document.getElementById('vlmBadge').style.display = f.fed_to_vlm ? 'block' : 'none';
  document.getElementById('scrubber').value = curIdx;
}}
function stepFrame(d) {{ setFrame(curIdx + d); }}
function togglePlay() {{
  const btn = document.getElementById('playBtn');
  if (timer) {{
    clearInterval(timer); timer = null; btn.textContent = '▶ 播放';
  }} else {{
    btn.textContent = '⏸ 暂停';
    timer = setInterval(() => setFrame(curIdx + 1), 450);
  }}
}}
function openLightbox(src) {{
  document.getElementById('lbImg').src = src;
  document.getElementById('lightbox').classList.add('open');
}}
function filterRisk(level, btn) {{
  document.querySelectorAll('.filter-bar .btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.case-card').forEach(c => {{
    c.style.display = (level === 'ALL' || c.dataset.risk === level) ? 'block' : 'none';
  }});
}}
// Build quick frame jump buttons
const kfWrap = document.getElementById('kfBtns');
FRAMES.forEach((f, idx) => {{
  const b = document.createElement('button');
  b.className = 'kf-btn' + (f.fed_to_vlm ? ' fed' : '');
  b.textContent = f.fed_to_vlm ? `★ t=${{f.t_s.toFixed(1)}}s` : `${{f.t_s.toFixed(1)}}s`;
  b.onclick = () => setFrame(idx);
  kfWrap.appendChild(b);
}});
// Highlight vehicles in table when hovering a case card
document.querySelectorAll('.case-card').forEach(card => {{
  card.addEventListener('mouseenter', () => {{
    const vids = new Set((card.dataset.vids || '').split(',').filter(Boolean));
    document.querySelectorAll('#vehTable tbody tr').forEach(tr => {{
      tr.classList.toggle('hi', vids.has(tr.dataset.vid));
    }});
  }});
  card.addEventListener('mouseleave', () => {{
    document.querySelectorAll('#vehTable tbody tr').forEach(tr => tr.classList.remove('hi'));
  }});
}});
setFrame(0);
</script>
</body>
</html>
"""
    out_html = probe_dir / "index.html"
    out_html.write_text(doc, encoding="utf-8")
    return out_html


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-dir", default="outputs/probes/corner_case_cognition_a4c587ca")
    args = parser.parse_args()
    pdir = Path(args.probe_dir)
    if not pdir.is_absolute():
        pdir = PROJECT_ROOT / pdir
    out = build_html(pdir)
    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"DONE: {out} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
