#!/usr/bin/env python3
"""Run Tool 04 v2 branches (B1..B3) via MCTS parallel runner (accept-all + cooperative graceful shrinking).

Usage:
  environments/agent/.venv/bin/python scripts/test_branches_in_tool05.py \
      --tool04-envelope outputs/benchmarks/.../tool04_envelope.json \
      --out-dir outputs/benchmarks/mcts_test_d023b77a --grace-s 120
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mcp_servers.scene_editing.adapter.service import run_attack_branches
from scripts.benchmark_reasoning_effort import _extract_tool05_metrics


def _is_fast_selected(run_dir_raw: str | None) -> bool | None:
    if not run_dir_raw:
        return None
    p = Path(run_dir_raw) / "output" / "attack" / "object_selection" / "output.json"
    if not p.is_file():
        return None
    try:
        return bool(json.loads(p.read_text(encoding="utf-8")).get("fast_selected"))
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tool04-envelope", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--effort", choices=("max", "high"), default="max")
    parser.add_argument("--grace-s", type=float, default=120.0)
    parser.add_argument("--start-slot", type=int, default=0)
    args = parser.parse_args()

    effort_map = {"max": "high", "high": "medium"}
    os.environ["ADAGENT_REASONING_EFFORT"] = effort_map[args.effort]

    env = json.loads(args.tool04_envelope.read_text(encoding="utf-8"))
    res = env.get("result") or {}
    branches = res.get("branches") or []
    if not branches and isinstance(res.get("attack_input"), dict):
        branches = [{"branch_id": "B1", "operation": res["attack_input"].get("operation"), "attack_input": res["attack_input"]}]
    assert branches, f"No branches found in {args.tool04_envelope}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(
        f"[mcts_tool05] Launching {len(branches)} branches ({[b.get('operation') for b in branches]}) "
        f"effort={args.effort} grace_after_first={args.grace_s}s",
        flush=True,
    )
    summary = run_attack_branches(
        branches,
        grace_after_first_s=args.grace_s,
        start_slot=args.start_slot,
        shared_state_dir=args.out_dir,
    )
    wall_s = round(time.perf_counter() - t0, 2)

    enriched_rows: list[dict[str, Any]] = []
    for row in summary["branch_results"]:
        m = _extract_tool05_metrics(row.get("run_dir"))
        fs = _is_fast_selected(row.get("run_dir"))
        clean_row = {k: v for k, v in row.items() if k != "result"}
        clean_row["fast_selected"] = fs
        clean_row["metrics"] = m
        enriched_rows.append(clean_row)
        print(
            f"  -> {clean_row['branch_id']} ({clean_row.get('operation')} {clean_row.get('target_vehicle_id') or clean_row.get('anchor_ids')}): "
            f"status={clean_row['status']} stop={clean_row.get('stop_reason')} elapsed={clean_row.get('elapsed_s')}s "
            f"fast_select={fs} obj_turns={m.get('object_turns')} edit_turns={m.get('edit_turns')} "
            f"margin={m.get('official_road_worst_margin_m')}m gap={m.get('min_ego_clearance_m')}m",
            flush=True,
        )

    out_payload = {
        "scene_token": res.get("scene_token"),
        "wall_elapsed_s": wall_s,
        "completed_count": summary["completed_count"],
        "total_branches": summary["total_branches"],
        "first_completed_branch_id": summary["first_completed_branch_id"],
        "mcts_grace_triggered": summary["mcts_grace_triggered"],
        "grace_after_first_s": summary["grace_after_first_s"],
        "branches": enriched_rows,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        f"# MCTS 多分支并行专一 Tool 05 验证报告 (`{res.get('scene_token')}`)",
        "",
        f"- 来源 Tool 04 包：`{args.tool04_envelope}`",
        f"- 总耗时（墙钟）：**{wall_s}s** | 完成数：**{summary['completed_count']}/{summary['total_branches']}**",
        f"- 首个完成分支：`{summary['first_completed_branch_id']}` | 触发优雅缩时：`{summary['mcts_grace_triggered']}` (grace={args.grace_s}s)",
        "",
        "| Branch | Op / Target | Status | Stop Reason | Fast Stage1 | Obj/Edit 轮次 | 耗时 (s) | 道路余量 (m) | 间隙 (m) | 路面残差 (m) | 输出 Tokens |",
        "|---|---|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in enriched_rows:
        m = r["metrics"]
        tgt = r.get("target_vehicle_id") or r.get("anchor_ids")
        md.append(
            f"| **{r['branch_id']}** | `{r.get('operation')}` {tgt} | **{r['status']}** | {r.get('stop_reason') or '-'} "
            f"| {r.get('fast_selected')} | {m.get('object_turns')}/{m.get('edit_turns')} | {r.get('elapsed_s')} "
            f"| {m.get('official_road_worst_margin_m')} | {m.get('min_ego_clearance_m')} "
            f"| {m.get('road_surface_max_residual_m')} | {m.get('total_completion_tokens')} |"
        )
    (args.out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[mcts_tool05] Done ({summary['completed_count']}/{summary['total_branches']} in {wall_s}s) -> {args.out_dir / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
