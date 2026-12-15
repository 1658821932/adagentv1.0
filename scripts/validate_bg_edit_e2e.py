#!/usr/bin/env python3
"""End-to-end validation of 3DGS-safe background vehicle edits (delay + remove) on 429bbb65.

Tests both:
  1. Automatic Tool 05 deterministic fallback (no explicit background_edits -> delay first, then remove).
  2. Explicit 3DGS removal (`background_edits=[{track_id: bus, action: remove}]`).
Then runs Tool 06 native WorldEngine closed-loop simulation (`visualize_video=True`) and extracts
keyframe PNGs + startup timing breakdown for visual & latency verification.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mcp_servers.scene_editing.adapter.service import _run_single_attack_rank
from mcp_servers.worldengine.adapter.client import run_policy
from mcp_servers.worldengine.adapter.config import runtime_env as we_runtime_env


BUS_TRACK = "6d05d91d188354e6"


def _load_429_branch0() -> dict:
    bench_dir = PROJECT_ROOT / "outputs/benchmarks/tool04_v2_concise_max_20261209"
    for env_path in sorted(bench_dir.glob("*/tool04_envelope.json")):
        env = json.loads(env_path.read_text(encoding="utf-8"))
        res = env.get("result") or {}
        if "429bbb65" in str(res.get("scene_token", "")) or "429bbb65" in str(res.get("scene_id", "")):
            branches = res.get("branches") or []
            if branches:
                return dict(branches[0]["attack_input"])
    raise RuntimeError(f"Could not find 429bbb65 tool04_envelope.json under {bench_dir}")


def _extract_video_keyframes(result_dir: Path, out_dir: Path, tag: str) -> list[str]:
    import subprocess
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
    picks = sorted(set([0, len(frames)//3, (2*len(frames))//3, len(frames)-1]))
    for idx in picks:
        p = out / f'{tag}_frame_{{idx:02d}}.png'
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


def _render_late_bus_frame_comparison(frozen_scene: Path, orig_scene: Path, out_dir: Path, tag: str) -> dict:
    """Render frame 19 (t=9.5s, when bus 6d05d91d originally filled the narrow road) via MTGS directly."""
    import subprocess
    sim_py = PROJECT_ROOT / "environments/simengine/bin/python"
    script = f"""
import json, sys, pickle
from pathlib import Path
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, {str(PROJECT_ROOT / 'mcp_servers/worldengine/core/projects/SimEngine')!r})
sys.path.insert(0, {str(PROJECT_ROOT)!r})
from mcp_servers.scene_editing.core.adversarial.render_ego_mtgs import (
    load_checkpoint, instantiate_models, camera_intrinsics, render_frame, matrix_from_rotation_translation
)
from mcp_servers.scene_editing.core.adversarial.reconstruction_calibration import load_reconstruction_calibration, recorded_pose_at
from mcp_servers.scene_editing.core.adversarial.road_height import RoadHeightMap

orig_dir = Path({str(orig_scene)!r})
frozen_dir = Path({str(frozen_scene)!r})
out_dir = Path({str(out_dir)!r})
out_dir.mkdir(parents=True, exist_ok=True)
ckpt = next((orig_dir / 'source_asset/background').glob('*.ckpt'))
asset, _ = load_checkpoint(ckpt)
recon = np.asarray(asset['background']['config']['recon2world_translation'], float)
frames = json.loads((orig_dir / 'metadata/frames.json').read_text())
calib = load_reconstruction_calibration(orig_dir, frames, asset_id=ckpt.stem)
road_map = RoadHeightMap.load(orig_dir)

we_dir = Path({str(PROJECT_ROOT / 'mcp_servers/worldengine/core/projects/SimEngine')!r})
# Frame 20 = t=10.0s where bus 6d05d91d is prominently visible right in front of ego
frame_idx = 20
frame = frames[frame_idx]
raw = np.asarray(frame['ego2global'], float)
rec_ego, _ = recorded_pose_at(calib, raw[:2, 3] - recon[:2], np.arctan2(raw[1, 0], raw[0, 0]), road_map)
cam = frame['cams']['CAM_F0']
s2l = matrix_from_rotation_translation(cam['sensor2lidar_rotation'], cam['sensor2lidar_translation'])
cam_to_world = rec_ego @ (np.asarray(frame['lidar2ego'], float) @ s2l)
with Image.open(orig_dir / 'original_images' / cam['data_path']) as im:
    w, h = im.size
K, inv_maps, w, h = camera_intrinsics(cam, w, h)
ts = int(frame['timestamp'])

# 1. With bus (original)
m_orig = instantiate_models(asset, we_dir, hidden_tokens=[])
img_orig, _ = render_frame(m_orig, cam_to_world, K, inv_maps, w, h, ts)
p_orig = out_dir / '{tag}_t10s_with_bus.png'
Image.fromarray(img_orig).save(p_orig)
del m_orig
torch.cuda.empty_cache()

# 2. Without bus (hidden_tokens=[BUS_TRACK])
m_clean = instantiate_models(asset, we_dir, hidden_tokens=[{BUS_TRACK!r}])
img_clean, _ = render_frame(m_clean, cam_to_world, K, inv_maps, w, h, ts)
p_clean = out_dir / '{tag}_t10s_bus_removed.png'
Image.fromarray(img_clean).save(p_clean)
comp = np.concatenate([img_orig, img_clean], axis=1)
p_comp = out_dir / '{tag}_t10s_compare_side_by_side.png'
Image.fromarray(comp).save(p_comp)
diff = float(np.abs(img_orig.astype(float) - img_clean.astype(float)).mean())
print(json.dumps({{'orig': str(p_orig), 'clean': str(p_clean), 'compare': str(p_comp), 'mean_abs_diff': round(diff, 3)}}))
"""
    env = we_runtime_env(dict(os.environ))
    env["PYTHONPATH"] = os.pathsep.join([
        str(PROJECT_ROOT),
        str(PROJECT_ROOT / "mcp_servers/scene_editing/core/adversarial"),
        str(PROJECT_ROOT / "mcp_servers/worldengine/core/projects/SimEngine"),
    ])
    proc = subprocess.run([str(sim_py), "-c", script], capture_output=True, text=True, env=env, timeout=180)
    if proc.returncode != 0:
        return {"error": proc.stderr[-1500:]}
    for line in reversed(proc.stdout.strip().splitlines()):
        if line.strip().startswith("{"):
            return json.loads(line.strip())
    return {"stdout": proc.stdout[-500:]}


def main() -> int:
    out_dir = PROJECT_ROOT / "outputs/benchmarks/bg_edit_429bbb65_e2e_20261209"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_attack = _load_429_branch0()
    orig_scene = Path(base_attack["scene_ref"]["sample_root"])
    report: dict = {"scene": "429bbb65947e59c8", "bus_track": BUS_TRACK, "runs": {}}

    # Step 1: Run Tool 05 WITHOUT manual background_edits (verifying automatic Tool 05 fallback rescues 429bbb65!)
    print("[Step 1/3] Running Tool 05 on 429bbb65 B1 (auto fallback: delay -> remove)...", flush=True)
    t0 = time.perf_counter()
    auto_args = dict(base_attack, timeout=360, stage_timeout_s=240)
    auto_res = _run_single_attack_rank(auto_args, session_suffix="_bg_auto_v2", key_slot=0)
    auto_dt = round(time.perf_counter() - t0, 1)
    print(
        f"  Tool 05 auto result: status={auto_res.get('status')} dt={auto_dt}s "
        f"bg_edits={auto_res.get('background_edits')}",
        flush=True,
    )
    report["runs"]["auto_fallback_tool05"] = {
        "status": auto_res.get("status"),
        "elapsed_s": auto_dt,
        "target_track": auto_res.get("target_track"),
        "background_edits": auto_res.get("background_edits"),
        "frozen_scene_path": auto_res.get("frozen_scene_path"),
        "simulation_input": auto_res.get("simulation_input"),
    }

    # Step 2: Run Tool 05 WITH explicit remove so we test removed_tracks through full Tool 06 closed-loop rendering!
    print("[Step 2/3] Running Tool 05 with explicit remove...", flush=True)
    t1 = time.perf_counter()
    rem_args = dict(
        base_attack,
        background_edits=[{"track_id": BUS_TRACK, "action": "remove", "source": "e2e_test", "reason": "Clear late-entering 12.5m bus on narrow road"}],
        timeout=360,
        stage_timeout_s=240,
    )
    rem_res = _run_single_attack_rank(rem_args, session_suffix="_bg_remove_v2", key_slot=1)
    rem_dt = round(time.perf_counter() - t1, 1)
    print(
        f"  Tool 05 explicit-remove result: status={rem_res.get('status')} dt={rem_dt}s "
        f"bg_edits={rem_res.get('background_edits')}",
        flush=True,
    )
    report["runs"]["explicit_remove_tool05"] = {
        "status": rem_res.get("status"),
        "elapsed_s": rem_dt,
        "target_track": rem_res.get("target_track"),
        "background_edits": rem_res.get("background_edits"),
        "frozen_scene_path": rem_res.get("frozen_scene_path"),
        "simulation_input": rem_res.get("simulation_input"),
    }

    # Run Tool 06 native WorldEngine closed-loop simulation on BOTH completed edits (if completed)
    for label, res in (("auto_fallback", auto_res), ("explicit_remove", rem_res)):
        if res.get("status") != "completed" or not isinstance(res.get("simulation_input"), dict):
            continue
        sim_in = res["simulation_input"]
        print(f"  Running Tool 06 closed-loop WorldEngine on {label}...", flush=True)
        t6_0 = time.perf_counter()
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
            "collision_target_track": res.get("target_track"),
        })
        t6_dt = round(time.perf_counter() - t6_0, 1)
        st_path = t6_res.get("startup_timing_report")
        st_data = json.loads(Path(st_path).read_text()) if st_path and Path(st_path).is_file() else None
        kfs = _extract_video_keyframes(Path(t6_res["result_dir"]), out_dir / "t6_frames", label)
        report["runs"][f"{label}_tool06"] = {
            "elapsed_s": t6_dt,
            "result_dir": t6_res.get("result_dir"),
            "pdm_subscores": t6_res.get("pdm_subscores"),
            "collision_report": t6_res.get("collision_report"),
            "rlft_data_report": t6_res.get("rlft_data_report"),
            "startup_timing": st_data,
            "keyframes": kfs,
        }
        print(
            f"  Tool 06 {label} done in {t6_dt}s | PDM={t6_res.get('pdm_subscores', {}).get('overall_average', {}).get('score')} "
            f"| keyframes={len(kfs)}",
            flush=True,
        )

    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report -> {out_dir / 'report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
