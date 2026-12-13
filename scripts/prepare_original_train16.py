"""Prepare 16-frame open-loop log-replay normal scenes (0.00m drift, WE-aligned) with 8192 dense rewards.

Run from adagent root with environments/simengine/bin/python. Preview unless --generate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcp_servers.worldengine.adapter.config import runtime_env
from mcp_servers.worldengine.adapter.evaluation_horizon import (
    DEFAULT_NATIVE_FRAMES,
    DEFAULT_NATIVE_HISTORY,
    full_horizon,
)

POOL = Path("outputs/experiments/restore632_20261212/train632.jsonl")
CACHE = POOL.parent / "original_train_h4_f12_logreplay"
FUTURE = DEFAULT_NATIVE_FRAMES - DEFAULT_NATIVE_HISTORY
WINDOW = dict(
    NUM_HISTORY=str(DEFAULT_NATIVE_HISTORY),
    NUM_FUTURE=str(FUTURE),
    MAX_FRAME_PER_SCENE=str(DEFAULT_NATIVE_FRAMES),
    SAMPLING_POSES=str(FUTURE),
)
REWARD_FIELDS = (
    "score",
    "ego_progress",
    "comfort",
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "time_to_collision_within_bound",
)


class _NumpyCompatUnpickler(pickle.Unpickler):
    """Allow NumPy 1.x SimEngine/AlgEngine Python to load NumPy 2.x-pickled scenarios cleanly."""

    def find_class(self, module: str, name: str):
        if module.startswith("numpy._core"):
            module = "numpy.core" + module[len("numpy._core") :]
        return super().find_class(module, name)


def _stage_compat_scenario(src_pkl: Path, dst_pkl: Path) -> dict:
    with src_pkl.open("rb") as f:
        scenes = _NumpyCompatUnpickler(f).load()
    with dst_pkl.open("wb") as f:
        pickle.dump(scenes, f, protocol=4)
    return scenes


def validate(stage: Path, name: str, scenario_scenes: dict | None = None) -> str:
    import numpy as np

    out = stage / "WE_output/openscene_format"
    frames = pickle.loads((out / "meta_datas" / f"{name}.pkl").read_bytes())
    if [int(x["frame_idx"]) for x in frames] != list(range(DEFAULT_NATIVE_FRAMES)):
        raise ValueError(f"Expected exactly frames 0..{DEFAULT_NATIVE_FRAMES - 1}")
    for row in frames:
        if row["log_name"] != name or len(row["cams"]) != 8 or row.get("invalid"):
            raise ValueError("Invalid scene or sensor data")
        if "gt_pre_bbox_sdc_lidar" not in row or "gt_pre_bbox_sdc_mask" not in row:
            raise ValueError("Missing AlgEngine temporal ego history fields in meta_datas")
        for cam in row["cams"].values():
            if not (out / "sensor_blobs" / cam["data_path"]).stat().st_size:
                raise ValueError("Empty camera frame")

    # Verify 0-drift open-loop alignment against human ego2global if scenario_scenes is provided
    if scenario_scenes is not None:
        sc = scenario_scenes.get(name) or next(iter(scenario_scenes.values()))
        odi_ts = sorted(
            sc["metadata"]["openscene_data_infos_dict"].values(),
            key=lambda x: int(x["timestamp"]),
        )
        max_drift = 0.0
        for row in frames:
            fi = int(row["frame_idx"])
            p_sim = np.asarray(row["ego2global"], dtype=np.float64)[:2, 3]
            p_hum = np.asarray(odi_ts[fi]["ego2global"], dtype=np.float64)[:2, 3]
            max_drift = max(max_drift, float(np.linalg.norm(p_sim - p_hum)))
        if max_drift > 0.05:
            raise ValueError(f"Log-replay ego drift too large ({max_drift:.4f}m > 0.05m): {name}")

    for step in range(DEFAULT_NATIVE_HISTORY - 1, DEFAULT_NATIVE_FRAMES):
        r = pickle.loads((out / "pdms_pkl" / f"{name}_step_{step}_scores.pkl").read_bytes())
        for field in REWARD_FIELDS:
            if np.shape(r[field]) != (8192,) or not np.isfinite(r[field]).all():
                raise ValueError((name, step, field))
        tt_rear = np.asarray(r.get("target_traj_rear"), dtype=np.float64)
        if tt_rear.shape != (8, 2) or not np.isfinite(tt_rear).all():
            raise ValueError(f"Missing/invalid rear-axle target_traj_rear at {name} step {step}: shape={tt_rear.shape}")

    plan_csv = out / "pdms_pkl/plan_idx.csv"
    if not plan_csv.is_file():
        plan_csv.write_text("prefix,step,plan_idx\n", encoding="utf-8")
    csvs = list(out.glob("all_scenes_pdm_averages_*.csv"))
    if not csvs:
        raise ValueError(f"Missing official all_scenes_pdm_averages_*.csv in {out}")
    return str(out.resolve())


def generate(token: str, name: str, cache_dir: Path = CACHE) -> str:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / token
    src = Path("data/navtrain_ep_per1/samples") / token
    scenario = src / "scenario/all_scenarios.pkl"
    asset = (src / "runtime_asset").resolve(strict=True)
    spec = dict(
        mode="log_replay",
        scene=name,
        window=WINDOW,
        asset=str(asset),
        scenario=hashlib.sha256(scenario.read_bytes()).hexdigest(),
    )
    if dest.exists():
        if json.loads((dest / "source.json").read_text()) != spec:
            raise ValueError("Cache source mismatch: " + token)
        return validate(dest, name)

    stage = Path(tempfile.mkdtemp(prefix=token + "_", dir=cache_dir)).resolve()
    scenes = _stage_compat_scenario(scenario, stage / "all_scenarios.pkl")
    (stage / "assets").mkdir()
    (stage / "assets" / asset.name).symlink_to(asset)

    root = Path("mcp_servers/worldengine/core").resolve()
    simroot = root / "projects/SimEngine"
    sim_python = Path("environments/simengine/bin/python").resolve()
    horizon = full_horizon(DEFAULT_NATIVE_HISTORY, DEFAULT_NATIVE_FRAMES, FUTURE)

    env = runtime_env(os.environ.copy())
    env.update(
        **WINDOW,
        WORLDENGINE_ROOT=str(root),
        WORLDENGINE_TEST_PATH=str(stage),
        ADAGENT_DENSE_REWARD_ONLY_ON_FAILURE="false",
        PYTHONPATH=os.pathsep.join([str(simroot), str(Path.cwd())]),
        PYTHONUNBUFFERED="1",
    )
    output_dir = stage / "WE_output"
    cmd = [
        str(sim_python),
        str(simroot / "worldengine/runner/run_simulation.py"),
        "debug_mode=True",
        "debug_scene_name=null",
        f"data_file_folder_path={stage}",
        f"data_file_path={stage}/all_scenarios.pkl",
        "data_pkl_file_name=all_scenarios.pkl",
        f"asset_folder_path={stage}/assets",
        f"output_dir={output_dir}",
        f"data_output_dir={output_dir}/openscene_format",
        f"hydra.run.dir={stage}/hydra",
        "job_name=navtrain_ep_per1_logreplay",
        "use_planner_actions=false",
        "save_data=true",
        "ego_controller=log_play_controller",
        "ego_policy=trajectory_policy",
        "ego_client=navformer_client",
        "ego_navigation=trajectory_navigation",
        "agent_policy=idm_policy",
        "agent_navigation=idm_navigation",
        f"planner_data_path={stage}/plan_traj",
        f"planner_client_folder={stage}/frames",
        "with_render_manager=true",
        "with_metric_manager=true",
        "with_dense_reward_manager=true",
        "visualize_video=false",
        "visualize_BEV=false",
        "distributed_mode=SINGLE_NODE",
        "enable_resume=false",
        f"num_history={DEFAULT_NATIVE_HISTORY}",
        f"num_future={FUTURE}",
        f"sampling_poses={horizon['sampling_poses']}",
        f"buffer_size={horizon['buffer_size']}",
        "hydra.job.chdir=false",
    ]
    with (stage / "rollout.log").open("w") as log:
        subprocess.run(cmd, cwd=str(simroot), env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    validate(stage, name, scenario_scenes=scenes)
    (stage / "source.json").write_text(json.dumps(spec, indent=2))
    stage.rename(dest)
    return str((dest / "WE_output/openscene_format").resolve())


def _load_tokens_file(path: Path, pool: dict[str, str]) -> list[str]:
    selected: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        item = raw.strip()
        if not item or item.startswith("#"):
            continue
        tok = item.split("-")[-1]
        if tok not in pool:
            raise ValueError(f"Token {item} (anchor={tok}) not found in {POOL}")
        selected.append(tok)
    if not selected:
        raise ValueError(f"No tokens loaded from {path}")
    return selected


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("count", type=int, nargs="?", default=None)
    ap.add_argument("--tokens-file", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, default=CACHE)
    ap.add_argument("--generate", action="store_true")
    args = ap.parse_args()

    pool = {r["anchor_token"]: r["scene_id"] for r in map(json.loads, POOL.open())}
    if len(pool) != 632:
        ap.error("Expected 632 scenes in pool")

    if args.tokens_file is not None:
        selected = _load_tokens_file(args.tokens_file, pool)
    else:
        if args.count is None or not 0 < args.count <= 632:
            ap.error("Provide --tokens-file or count in 1..632")
        keys = sorted(pool)
        random.Random(0).shuffle(keys)
        selected = keys[: args.count]

    plan = dict(
        mode="log_replay",
        seed=0,
        count=len(selected),
        selected=selected,
        window=WINDOW,
        cache_dir=str(args.cache_dir),
        pool_sha256=hashlib.sha256(POOL.read_bytes()).hexdigest(),
    )
    print(json.dumps(plan), flush=True)
    if args.generate:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        run = Path(tempfile.mkdtemp(prefix="selection_", dir=args.cache_dir))
        (run / "plan.json").write_text(json.dumps(plan, indent=2))
        outputs = {}
        for idx, k in enumerate(selected, 1):
            print(f"[{idx}/{len(selected)}] log-replay generating {k} ({pool[k]})...", flush=True)
            outputs[k] = generate(k, pool[k], cache_dir=args.cache_dir)
        (run / "ready.json").write_text(json.dumps(outputs, indent=2))
        print(run / "ready.json", flush=True)


if __name__ == "__main__":
    main()
