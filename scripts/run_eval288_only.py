#!/usr/bin/env python3
"""Run 288-scene navtest_failures Reactive (R) eval (Ceph + Scale 0.5) for any given experiment checkpoint."""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean

REPO = Path(__file__).resolve().parents[1]
WE_ROOT = REPO.parent / "WorldEngine"
PAPER_CONFIGS = REPO / "mcp_servers/worldengine/core/projects/AlgEngine/configs/worldengine"
BASE_INFER_CFG = PAPER_CONFIGS / "e2e_vadv2_50pct.py"
RLFT_INFER_CFG = PAPER_CONFIGS / "e2e_vadv2_50pct_rlft_rare_rollout.py"
SIM_PY = REPO / "environments/simengine/bin/python"
ALG_PY = REPO / "environments/algengine/bin/python"
BASELINE_CSV = WE_ROOT / "experiments/closed_loop_exps/e2e_vadv2_50pct_fullR_bev/navtest_failures_R_complete/WE_output/openscene_format/all_scenes_pdm_averages_R.csv"
ITER1_CSV = REPO / "outputs/experiments/iter_01_syn79_kl1735/eval_288/WE_output/openscene_format/all_scenes_pdm_averages_R.csv"

sys.path.insert(0, str(REPO))
from mcp_servers.worldengine.adapter.config import runtime_env


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def summarize(csv_path: Path) -> dict:
    with csv_path.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["token"].strip().lower() not in
                ("", "average", "overall_average", "mean", "avg", "all")]
    if len(rows) != 288 or len({r["token"].strip() for r in rows}) != 288:
        raise ValueError(f"Expected 288 unique test scenes in {csv_path}")
    if not all(0 <= float(r["score"]) <= 1 for r in rows):
        raise ValueError(f"Invalid PDM score in {csv_path}")
    n = len(rows)
    avg = lambda k: mean(float(r[k]) for r in rows)
    z = sum(1 for r in rows if float(r["score"]) == 0.0)
    return {
        "n": n,
        "pdms": round(avg("score"), 5),
        "sr_pct": round((n - z) / n * 100, 2),
        "ep": round(avg("ego_progress"), 5),
        "nc": round(avg("no_at_fault_collisions"), 5),
        "dac": round(avg("drivable_area_compliance"), 5),
        "ttc": round(avg("time_to_collision_within_bound"), 5),
        "pdm_zero": z,
    }


def main(*, base=False) -> None:
    exp_name = sys.argv[1]
    exp_root = REPO / "outputs/experiments" / exp_name
    ckpt_path = exp_root / "checkpoint.pth"
    eval_dir = exp_root / "eval_288"
    we_out = eval_dir / "WE_output"
    csv_path = we_out / "openscene_format/all_scenes_pdm_averages_R.csv"
    flag_path = we_out / "simulation_completed.flag"

    if flag_path.is_file() and csv_path.is_file():
        log(f"Already complete: {csv_path}: {summarize(csv_path)}")
        return

    for sub in ("plan_traj", "frames", "merged_ann_files", "WE_output", "completed_scenarios"):
        (eval_dir / sub).mkdir(parents=True, exist_ok=True)
    for pat_dir, pat in (("merged_ann_files", "*.pkl"), ("frames", "*.pkl"), ("plan_traj", "*.npy")):
        for f in (eval_dir / pat_dir).glob(pat):
            f.unlink(missing_ok=True)
    flag_path.unlink(missing_ok=True)

    sim_root = WE_ROOT / "projects/SimEngine"
    alg_root = WE_ROOT / "projects/AlgEngine"
    env = runtime_env(os.environ.copy())
    env["PYTHONHASHSEED"] = "0"
    env["WORLDENGINE_ROOT"] = str(WE_ROOT)
    env["PYTHONPATH"] = os.pathsep.join([str(sim_root), str(alg_root), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)

    sim_cmd = [
        str(SIM_PY),
        "worldengine/runner/run_simulation.py",
        "debug_mode=True",
        "debug_scene_name=null",
        "data_file_folder_path=data/sim_engine/scenarios/original/navtest_failures",
        f"asset_folder_path={WE_ROOT}/data/sim_engine/assets/navtest_failures/assets",
        "data_pkl_file_name=all_scenarios.pkl",
        f"output_dir={we_out}",
        f"job_name=navtest_failures_R_{exp_name}",
        "use_planner_actions=true",
        "ego_controller=log_play_controller",
        "ego_policy=env_input_policy",
        "ego_client=navformer_client",
        "ego_navigation=trajectory_navigation",
        "agent_policy=idm_policy",
        "agent_navigation=idm_navigation",
        f"planner_data_path={eval_dir}/plan_traj",
        f"planner_client_folder={eval_dir}/frames",
        "seed=0", "num_history=4", "num_future=8", "sampling_poses=8",
        "with_metric_manager=true",
        "visualize_video=false",
        "visualize_BEV=false",
        "with_dense_reward_manager=false",
        "distributed_mode=SINGLE_NODE",
        "enable_resume=true",
        f"completed_scenarios_dir={eval_dir}/completed_scenarios",
    ]
    alg_cmd = [
        str(ALG_PY),
        "closed_loop/sim_test.py",
        str(BASE_INFER_CFG if base or "--base" in sys.argv[2:] else RLFT_INFER_CFG),
        str(ckpt_path),
        "--seed", "0",
        "--log-dir", str(we_out),
        "--cfg-options",
        f"sim.monitored_folder={eval_dir}/frames",
        f"sim.plan_save_path={eval_dir}/plan_traj",
        f"sim.merged_ann_save_dir={eval_dir}/merged_ann_files",
        "sim.clean_temp_files=True",
        "sim.clean_record_data=False",
        f"data_root={we_out}/openscene_format/",
    ]

    log(f"START 288-scene eval_R (Ceph + Scale 0.5) for {exp_name}")
    t0 = time.time()
    with (eval_dir / "sim.log").open("w") as sim_log, (eval_dir / "planner.log").open("w") as alg_log:
        p_sim = subprocess.Popen(sim_cmd, cwd=sim_root, env=env, stdout=sim_log, stderr=subprocess.STDOUT)
        p_alg = subprocess.Popen(alg_cmd, cwd=alg_root, env=env, stdout=alg_log, stderr=subprocess.STDOUT)
        log(f"Launched SimEngine PID={p_sim.pid}, AlgEngine PID={p_alg.pid}")
        try:
            while True:
                rc_sim = p_sim.poll()
                rc_alg = p_alg.poll()
                if rc_sim is not None and rc_alg is not None:
                    break
                if rc_sim is not None and rc_sim != 0:
                    p_alg.terminate()
                    p_alg.wait(timeout=30)
                    raise RuntimeError(f"SimEngine failed rc={rc_sim}")
                if rc_alg is not None and rc_alg != 0:
                    p_sim.terminate()
                    p_sim.wait(timeout=30)
                    raise RuntimeError(f"AlgEngine failed rc={rc_alg}")
                time.sleep(10)
        finally:
            for proc in (p_sim, p_alg):
                if proc.poll() is None:
                    proc.terminate()

    elapsed = (time.time() - t0) / 60.0
    # Export scene_index.csv so Tool 01 (failure_analyzer) can consume this eval archive directly.
    idx_cols = [
        "token", "step", "no_at_fault_collisions", "drivable_area_compliance",
        "ego_progress", "time_to_collision_within_bound", "comfort",
        "driving_direction_compliance", "score", "first_violation_step",
        "bev_video", "camera_video", "metadata", "bev_previews", "camera_video_original",
    ]
    with csv_path.open(newline="", encoding="utf-8") as _fin, (eval_dir / "scene_index.csv").open("w", newline="", encoding="utf-8") as _fout:
        _r = csv.DictReader(_fin)
        _w = csv.DictWriter(_fout, fieldnames=idx_cols)
        _w.writeheader()
        for _row in _r:
            _tok = (_row.get("token") or "").strip()
            if not _tok or _tok.lower() in ("overall_average", "average", "mean"):
                continue
            _meta_rel = f"WE_output/openscene_format/meta_datas/{_tok}.pkl"
            if not (eval_dir / _meta_rel).is_file():
                raise FileNotFoundError(f"Missing required eval288 metadata pkl for token {_tok}: {eval_dir / _meta_rel}")
            _out = {k: _row.get(k, "") for k in idx_cols}
            _out["metadata"] = _meta_rel
            _w.writerow(_out)
    s_cur = summarize(csv_path)
    s_base = summarize(BASELINE_CSV)
    s_it1 = summarize(ITER1_CSV)
    (exp_root / "comparison_288.json").write_text(json.dumps({"base": s_base, "iter1": s_it1, exp_name: s_cur}, indent=2))
    log("DONE in %.1f min | Base=%.5f | Iter1=%.5f | %s=%.5f (SR=%.2f%%, DAC=%.5f, PDM==0: %d)" % (elapsed, s_base["pdms"], s_it1["pdms"], exp_name, s_cur["pdms"], s_cur["sr_pct"], s_cur["dac"], s_cur["pdm_zero"]))


if __name__ == "__main__":
    main()
