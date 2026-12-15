#!/usr/bin/env python3
"""Visual 3DGS vehicle removal verification + Tool 06 before/after speedup benchmark."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent import prewarm
from mcp_servers.worldengine.adapter.client import run_policy
from mcp_servers.worldengine.adapter.config import runtime_env as we_runtime_env


def render_3dgs_hide_demo(out_dir: Path) -> dict:
    """Render side-by-side before/after 3DGS removal for 429bbb65 bus (CAM_B0) and d023b77a V3 (CAM_F0)."""
    sim_py = PROJECT_ROOT / "environments/simengine/bin/python"
    cases = [
        {
            "tag": "429_bus_CAM_B0",
            "scene_dir": str(next((PROJECT_ROOT / "data/navtrain_ep_per1").glob("*/*429bbb65947e59c8"))),
            "track": "6d05d91d188354e6",
            "cam": "CAM_B0",
            "frame_idx": 18,  # t=9.0s, bus right behind ego
        },
        {
            "tag": "d023_V3_CAM_F0",
            "scene_dir": str(next((PROJECT_ROOT / "data/navtrain_ep_per1").glob("*/*d023b77af22c51a3"))),
            "track": "1c5b30708c5a5d6d",
            "cam": "CAM_F0",
            "frame_idx": 5,  # t=2.5s, oncoming car right ahead of ego
        },
    ]
    script = f"""
import json, sys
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

we_dir = Path({str(PROJECT_ROOT / 'mcp_servers/worldengine/core/projects/SimEngine')!r})
out_dir = Path({str(out_dir)!r})
out_dir.mkdir(parents=True, exist_ok=True)
cases = {json.dumps(cases)}
results = {{}}

for c in cases:
    orig_dir = Path(c['scene_dir'])
    ckpt = next((orig_dir / 'source_asset/background').glob('*.ckpt'))
    asset, _ = load_checkpoint(ckpt)
    recon = np.asarray(asset['background']['config']['recon2world_translation'], float)
    frames = json.loads((orig_dir / 'metadata/frames.json').read_text())
    calib = load_reconstruction_calibration(orig_dir, frames, asset_id=ckpt.stem)
    road_map = RoadHeightMap.load(orig_dir)

    frame = frames[c['frame_idx']]
    raw = np.asarray(frame['ego2global'], float)
    rec_ego, _ = recorded_pose_at(calib, raw[:2, 3] - recon[:2], np.arctan2(raw[1, 0], raw[0, 0]), road_map)
    cam = frame['cams'][c['cam']]
    s2l = matrix_from_rotation_translation(cam['sensor2lidar_rotation'], cam['sensor2lidar_translation'])
    cam_to_world = rec_ego @ (np.asarray(frame['lidar2ego'], float) @ s2l)
    with Image.open(orig_dir / 'original_images' / cam['data_path']) as im:
        w, h = im.size
    K, inv_maps, w, h = camera_intrinsics(cam, w, h)
    ts = int(frame['timestamp'])

    m_orig = instantiate_models(asset, we_dir, hidden_tokens=[])
    img_orig, _ = render_frame(m_orig, cam_to_world, K, inv_maps, w, h, ts)
    del m_orig
    torch.cuda.empty_cache()

    m_clean = instantiate_models(asset, we_dir, hidden_tokens=[c['track']])
    img_clean, _ = render_frame(m_clean, cam_to_world, K, inv_maps, w, h, ts)
    del m_clean
    torch.cuda.empty_cache()

    # Resize to 960px wide each for compact crisp side-by-side inspection
    im_a = Image.fromarray(img_orig).resize((960, int(960 * h / w)))
    im_b = Image.fromarray(img_clean).resize((960, int(960 * h / w)))
    comp = Image.new('RGB', (im_a.width * 2, im_a.height))
    comp.paste(im_a, (0, 0))
    comp.paste(im_b, (im_a.width, 0))
    p_comp = out_dir / f"{{c['tag']}}_compare.png"
    comp.save(p_comp)
    diff_px = np.abs(img_orig.astype(float) - img_clean.astype(float))
    changed_pct = float((diff_px.mean(axis=-1) > 10.0).mean() * 100.0)
    results[c['tag']] = {{
        'compare_path': str(p_comp),
        'mean_abs_diff': round(float(diff_px.mean()), 3),
        'changed_pixels_pct': round(changed_pct, 2),
        'frame_idx': c['frame_idx'],
        'cam': c['cam'],
        'track': c['track'],
    }}

print(json.dumps(results))
"""
    env = we_runtime_env(dict(os.environ))
    env["PYTHONPATH"] = os.pathsep.join([
        str(PROJECT_ROOT),
        str(PROJECT_ROOT / "mcp_servers/scene_editing/core/adversarial"),
        str(PROJECT_ROOT / "mcp_servers/worldengine/core/projects/SimEngine"),
    ])
    proc = subprocess.run([str(sim_py), "-c", script], capture_output=True, text=True, env=env, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-1500:])
    for line in reversed(proc.stdout.strip().splitlines()):
        if line.strip().startswith("{"):
            return json.loads(line.strip())
    raise RuntimeError(proc.stdout[-500:])


def bench_tool06(phase: str, out_dir: Path, repeats: int = 2) -> dict:
    """Benchmark Tool 06 back-to-back runs on d023b77a B1 (edit_existing) and B2 (add_vehicle)."""
    b1_dir = PROJECT_ROOT / "mcp_servers/scene_editing/runtime/run_20261209_144252_4b61133b054f/output/native_attack"
    b2_dir = PROJECT_ROOT / "mcp_servers/scene_editing/runtime/run_20261209_144252_6ebcb279f292/output/native_attack"
    jobs = [
        ("B1_edit_existing", b1_dir, "1c5b30708c5a5d6d"),
        ("B2_add_vehicle", b2_dir, "synthetic_vehicle_001"),
        ("B1_edit_existing_warm", b1_dir, "1c5b30708c5a5d6d"),
    ][:repeats]

    prewarm.start(tool06_workers=1)
    # Give prewarm a short moment to initialize if cold
    time.sleep(2.0)

    runs = []
    for name, nat_dir, track in jobs:
        t0 = time.perf_counter()
        res = run_policy({
            "execution_mode": "native",
            "scenario_data_folder_path": str(nat_dir),
            "scenario_pkl_file_name": "all_scenarios.pkl",
            "asset_folder_path": str(nat_dir / "assets"),
            "num_scenarios": 1,
            "num_history": 4,
            "max_frame_per_scene": 16,
            "with_dense_reward_manager": True,
            "visualize_video": True,
            "collision_target_track": track,
        })
        dt = round(time.perf_counter() - t0, 2)
        st_path = res.get("startup_timing_report")
        st_data = json.loads(Path(st_path).read_text()) if st_path and Path(st_path).is_file() else None
        pdm = (res.get("pdm_subscores") or {}).get("overall_average")
        creport = res.get("collision_report") or {}
        runs.append({
            "job": name,
            "elapsed_s": dt,
            "pdm_overall": pdm,
            "target_collision_detected": creport.get("target_collision_detected"),
            "min_target_clearance_m": creport.get("min_target_clearance_m"),
            "rlft_status": (res.get("rlft_data_report") or {}).get("status"),
            "result_dir": res.get("result_dir"),
            "startup_timing": st_data,
        })
        print(
            f"[{phase}] {name}: {dt}s | PDM={pdm.get('score') if isinstance(pdm, dict) else None} "
            f"| hit={creport.get('target_collision_detected')} | rlft={(res.get('rlft_data_report') or {}).get('status')}",
            flush=True,
        )
    out = {"phase": phase, "runs": runs}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"tool06_{phase}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hide-demo", action="store_true")
    parser.add_argument("--bench-phase", choices=("before", "after"), default=None)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()

    out_dir = PROJECT_ROOT / "outputs/benchmarks/bg_edit_and_tool06_opt_20261212"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.hide_demo:
        res = render_3dgs_hide_demo(out_dir / "hide_demo")
        (out_dir / "hide_demo.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("HIDE_DEMO:", json.dumps(res, ensure_ascii=False), flush=True)
    if args.bench_phase:
        bench_tool06(args.bench_phase, out_dir, repeats=args.repeats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
