#!/usr/bin/env python3
"""Deterministic end-to-end rescue verification on 429bbb65 (Zero-LLM, full Tool 05 -> Review -> Export -> Tool 06 3DGS).

Replays the real 429bbb65 candidate_001 from run_20261209_152536_23f9a57e8733 (which passed all
checks except observed_others due to the late-entering 12.5m bus 6d05d91d188354e6 at t=8.4s) through:
  1. Automatic Tool 05 deterministic fallback (`resolve_blocking_background_vehicles`: delay -> remove).
  2. Explicit 3DGS removal (`background_edits=[{track_id: 6d05d91d188354e6, action: remove}]`).
Both paths run real `add_vehicle_scene`, `ego_history.attach`, independent `review_attack_workflow`,
`native_scene_export`, and full Tool 06 WorldEngine + VADv2 closed-loop 3DGS rendering.
"""
from __future__ import annotations

import json
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mcp_servers.worldengine.adapter.client import run_policy
from mcp_servers.worldengine.adapter.config import runtime_env as we_runtime_env

DEC9_RUN = PROJECT_ROOT / "mcp_servers/scene_editing/runtime/run_20261209_152536_23f9a57e8733/output/attack"
OUT_ROOT = PROJECT_ROOT / "outputs/benchmarks/bg_edit_429bbb65_rescue_e2e_20261212"
BUS_TRACK = "6d05d91d188354e6"


def _run_scene_editing_stage(mode: str, work_dir: Path) -> dict:
    """Run AttackEditor -> fallback/explicit bg edit -> freeze -> independent review -> native_export in scene_editing venv."""
    se_py = PROJECT_ROOT / "environments/scene_editing/bin/python"
    script = f"""
import json, pickle, shutil, sys
from pathlib import Path
sys.path.insert(0, {str(PROJECT_ROOT)!r})
sys.path.insert(0, {str(PROJECT_ROOT / 'mcp_servers/scene_editing/core/adversarial')!r})

from attack_editor import AttackEditor, atomic_json
from add_vehicle_scene import add_vehicle
from ego_history import attach, source_scene
from native_scene_export import export as export_native
from post_contact_continuation import resolve_blocking_background_vehicles
from review_attack_workflow import review
from common.background_edits import materialize_background_edited_scene

dec9 = Path({str(DEC9_RUN)!r})
work = Path({str(work_dir)!r})
if work.exists():
    shutil.rmtree(work)
attack_dir = work / 'attack'
attack_dir.mkdir(parents=True, exist_ok=True)

orig_input = json.loads((dec9 / 'input.json').read_text())
selection = json.loads((dec9 / 'object_selection/output.json').read_text())
te_input = json.loads((dec9 / 'trajectory_editing/input.json').read_text())
cand_op = json.loads((dec9 / 'trajectory_editing/candidates/candidate_001/operation.json').read_text())['operation']['input']
constraints = te_input['constraints']
scene_with_map = Path(selection['editing_scene'])
orig_source = source_scene(scene_with_map)
mode = {mode!r}

# Copy object_selection so review_attack_workflow finds the full attack directory contract
shutil.copytree(dec9 / 'object_selection', attack_dir / 'object_selection')

if mode == 'explicit_remove':
    bg_scene, bg_report = materialize_background_edited_scene(
        scene_with_map,
        attack_dir / 'background_edited_scene',
        [{{'track_id': {BUS_TRACK!r}, 'action': 'remove', 'source': 'e2e_verify', 'reason': 'Clear 12.5m bus'}}],
        orig_source_scene=orig_source,
        exclude_tracks=[selection['target']['track_id']],
        require_ckpt=True,
        check_collisions=True,
    )
    edit_scene = bg_scene
else:
    edit_scene = scene_with_map
    bg_report = None

selection_run = dict(selection, scene=str(edit_scene), editing_scene=str(edit_scene))
atomic_json(attack_dir / 'object_selection/output.json', selection_run)
input_record = dict(orig_input, scene=str(edit_scene), editing_scene=str(edit_scene), constraints=constraints)
atomic_json(attack_dir / 'input.json', input_record)

editor = AttackEditor(edit_scene, selection_run, attack_dir / 'trajectory_editing', constraints)
initial_eval = editor.construct_controls(cand_op, persist=False)

fallback_tag = None
if mode == 'auto_fallback':
    assert not initial_eval['reference_screen_passed'], 'Expected initial candidate to fail observed_others on bus'
    assert 'observed_others' in initial_eval['failed_checks'], f"Unexpected failed_checks: {{initial_eval['failed_checks']}}"
    rec = dict(attempt_id='a1', parent_id='seed_000', op=cand_op)
    verified = [dict(initial_eval, attempt_id='a1', guidance_cost=0.0)]
    resolved = resolve_blocking_background_vehicles(
        editor, verified, {{'a1': rec}}, lambda r: r['op'], {{}}
    )
    assert resolved is not None, 'resolve_blocking_background_vehicles returned None!'
    _aid, _new_rec, _rechecked, fallback_tag = resolved
    persisted = editor.construct_controls(cand_op, persist=True)
    assert persisted['reference_screen_passed'], f"Persisted candidate failed: {{persisted['failed_checks']}}"
    selected = persisted['candidate_id']
    mat_scene, bg_report = materialize_background_edited_scene(
        edit_scene,
        attack_dir / 'background_edited_stage2',
        editor._dynamic_background_edits,
        orig_source_scene=orig_source,
        exclude_tracks=[selection['target']['track_id']],
        require_ckpt=True,
        check_collisions=True,
    )
else:
    assert initial_eval['reference_screen_passed'], f"Expected explicit remove to pass immediately: {{initial_eval['failed_checks']}}"
    persisted = editor.construct_controls(cand_op, persist=True)
    selected = persisted['candidate_id']
    mat_scene = edit_scene

# Write trajectory_editing/output.json contract for review_attack_workflow
atomic_json(attack_dir / 'trajectory_editing/output.json', dict(
    schema_version='attack_trajectory.v1',
    status='submitted',
    selected_candidate_id=selected,
    target_track=selection['target']['track_id'],
    reason=f'429bbb65 E2E rescue verification ({{mode}})',
))

node = editor.nodes[selected]
target = selection['target']
detail = add_vehicle(
    mat_scene, attack_dir / 'materialized', 0, target['track_id'], target['size_m'],
    trajectory_xy=node['xy'], trajectory_yaw=node['yaw'],
    official_min_margin_m=constraints['official_margin_m'],
)
atomic_json(attack_dir / 'materialized/asset.json', dict(asset_path=target['asset_path']))
detail['asset_path'] = target['asset_path']
detail['candidate_id'] = selected
atomic_json(attack_dir / 'materialized/summary.json', detail)
frozen = attack_dir / 'materialized/frozen_scene'
atomic_json(frozen / 'freeze-info.json', detail)
attach(mat_scene, frozen)

attack_out = dict(
    schema_version='attack_workflow.v1',
    status='reference_candidate_submitted',
    scene=str(edit_scene),
    target=target,
    selected_candidate_id=selected,
    frozen_scene_path=str(frozen),
    trajectory_path=str(attack_dir / 'trajectory_editing/candidates' / selected / 'trajectory.csv'),
    object_output=str(attack_dir / 'object_selection/output.json'),
    trajectory_output=str(attack_dir / 'trajectory_editing/output.json'),
    background_edits=bg_report,
)
atomic_json(attack_dir / 'output.json', attack_out)

# Independent review (recomputes road, motion, surface, ego-history, background_edits consistency!)
ind = review(attack_dir, work / 'attack-independent.json')
assert ind['status'] == 'passed', f"Independent review failed: {{json.dumps(ind, indent=2)}}"

# Native WorldEngine scene export
source_ref = dict(
    sample_root=str(orig_source),
    scene_id='2021.09.16.15.12.03_veh-42_01037_01434-429bbb65947e59c8',
    scene_token='429bbb65947e59c8',
    asset_id=next((orig_source / 'source_asset/background').glob('*.ckpt')).stem,
)
native = export_native(
    source_ref, frozen, work / 'native_attack',
    attack_result=dict(operation=target['operation'], target_track=target['track_id']),
)

# Verify exported all_scenarios.pkl carries removed_tracks / delayed_tracks and omits removed track from object_track
pkl_path = work / 'native_attack/all_scenarios.pkl'
raw_pkl = pickle.loads(pkl_path.read_bytes())
sc = raw_pkl[0] if isinstance(raw_pkl, list) else next(iter(raw_pkl.values()))
md = sc.get('metadata') or {{}}
rem_tracks = list(md.get('removed_tracks') or [])
del_tracks = list(md.get('delayed_tracks') or [])
for rt in rem_tracks:
    assert rt not in (sc.get('object_track') or {{}}), f"Removed track {{rt}} still in object_track!"

print(json.dumps({{
    'mode': mode,
    'initial_failed_checks': initial_eval.get('failed_checks'),
    'fallback_tag': fallback_tag,
    'selected_candidate_id': selected,
    'persisted_passed': persisted['reference_screen_passed'],
    'first_contact_time_s': persisted.get('first_contact_time_s'),
    'official_margin_m': persisted.get('official_margin_m'),
    'independent_review_status': ind['status'],
    'independent_bg_audit': ind.get('background_edits'),
    'background_edits': bg_report,
    'exported_removed_tracks': rem_tracks,
    'exported_delayed_tracks': del_tracks,
    'target_track': target['track_id'],
    'simulation_input': native['simulation_input'],
    'frozen_scene_path': str(frozen),
}}))
"""
    env = dict(os.environ, ADVERSARIAL_EXPERIMENTS_ROOT=str(OUT_ROOT.resolve()))
    proc = subprocess.run([str(se_py), "-c", script], capture_output=True, text=True, env=env, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f"[{mode}] scene_editing stage failed:\nSTDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-2000:]}")
    for line in reversed(proc.stdout.strip().splitlines()):
        if line.strip().startswith("{"):
            return json.loads(line.strip())
    raise RuntimeError(f"[{mode}] No JSON output:\n{proc.stdout[-1000:]}")


def _extract_keyframes(result_dir: Path, out_dir: Path, tag: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    videos = sorted(result_dir.rglob("*.mp4"))
    if not videos:
        return []
    sim_py = PROJECT_ROOT / "environments/simengine/bin/python"
    script = f"""
import json
from pathlib import Path
import imageio.v2 as imageio
from PIL import Image
vid = Path({str(videos[0])!r})
out = Path({str(out_dir)!r})
reader = imageio.get_reader(vid)
frames = list(reader)
reader.close()
saved = []
if frames:
    for idx in sorted(set([0, len(frames)//3, (2*len(frames))//3, len(frames)-1])):
        p = out / f'{tag}_f{{idx:02d}}.png'
        Image.fromarray(frames[idx]).save(p)
        saved.append(str(p))
print(json.dumps(saved))
"""
    env = we_runtime_env(dict(os.environ))
    proc = subprocess.run([str(sim_py), "-c", script], capture_output=True, text=True, env=env, timeout=60)
    if proc.returncode != 0:
        return []
    for line in reversed(proc.stdout.strip().splitlines()):
        if line.strip().startswith("["):
            return json.loads(line.strip())
    return []


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    report: dict = {"scene": "429bbb65947e59c8", "bus_track": BUS_TRACK, "paths": {}}

    for mode in ("auto_fallback", "explicit_remove"):
        print(f"=== [{mode}] Stage 1: Deterministic Rescue -> Freeze -> Independent Review -> Export ===", flush=True)
        t0 = time.perf_counter()
        se_out = _run_scene_editing_stage(mode, OUT_ROOT / mode)
        se_dt = round(time.perf_counter() - t0, 2)
        print(
            f"  [{mode}] Scene editing + review + export PASSED in {se_dt}s | "
            f"fallback={se_out['fallback_tag']} | review={se_out['independent_review_status']} | "
            f"removed={se_out['exported_removed_tracks']} | delayed={se_out['exported_delayed_tracks']}",
            flush=True,
        )

        print(f"=== [{mode}] Stage 2: Tool 06 WorldEngine + VADv2 Closed-Loop 3DGS Simulation ===", flush=True)
        sim_in = se_out["simulation_input"]
        t1 = time.perf_counter()
        t6_res = run_policy({
            "execution_mode": "native",
            "scenario_data_folder_path": sim_in["scenario_data_folder_path"],
            "scenario_pkl_file_name": sim_in["scenario_pkl_file_name"],
            "asset_folder_path": sim_in["asset_folder_path"],
            "num_scenarios": 1,
            "num_history": 4,
            "max_frame_per_scene": 16,
            "with_dense_reward_manager": True,
            "visualize_video": True,
            "collision_target_track": se_out["target_track"],
        })
        t6_dt = round(time.perf_counter() - t1, 2)
        res_dir = Path(t6_res["result_dir"])
        sim_log_path = res_dir.parents[1] / "logs/simulation.log"
        mtgs_hidden_lines = []
        if sim_log_path.is_file():
            for line in sim_log_path.read_text(errors="replace").splitlines():
                if "hidden" in line.lower() or "removed" in line.lower() or "Deferred 8192" in line:
                    mtgs_hidden_lines.append(line)
        kfs = _extract_keyframes(res_dir, OUT_ROOT / "keyframes", mode)
        pdm = (t6_res.get("pdm_subscores") or {}).get("overall_average")
        creport = t6_res.get("collision_report") or {}
        print(
            f"  [{mode}] Tool 06 PASSED in {t6_dt}s | PDM={pdm.get('score') if isinstance(pdm, dict) else None} "
            f"| hit={creport.get('target_collision_detected')} | clearance={creport.get('min_target_clearance_m')} "
            f"| rlft={(t6_res.get('rlft_data_report') or {}).get('status')} | keyframes={len(kfs)}",
            flush=True,
        )
        report["paths"][mode] = {
            "scene_editing_s": se_dt,
            "scene_editing": se_out,
            "tool06_s": t6_dt,
            "pdm_overall": pdm,
            "collision_report": creport,
            "rlft_status": (t6_res.get("rlft_data_report") or {}).get("status"),
            "result_dir": str(res_dir),
            "mtgs_log_notes": mtgs_hidden_lines,
            "keyframes": kfs,
        }

    (OUT_ROOT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report -> {OUT_ROOT / 'report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
