"""Prepare locally generated WE rollouts in an isolated AlgEngine data root."""
from pathlib import Path
import os
import sys
import json
import pickle
import hashlib
import numpy as np
import yaml
from mmcv import Config

from pdm_filter import load_scene_scores, failed_scene_anchors

REWARDS = ("score", "no_at_fault_collisions", "drivable_area_compliance",
           "ego_progress", "time_to_collision_within_bound", "comfort")


def load_normal_scene_keys(path: Path) -> set[str]:
    text = path.read_text(encoding="utf-8")
    keys: set[str] = set()
    try:
        parsed = yaml.safe_load(text)
    except yaml.YAMLError:
        parsed = None
    if isinstance(parsed, dict) and isinstance(parsed.get("tokens"), list):
        keys = {str(x).strip() for x in parsed["tokens"] if str(x).strip()}
    elif isinstance(parsed, list):
        keys = {str(x).strip() for x in parsed if str(x).strip()}
    else:
        for line in text.splitlines():
            item = line.strip()
            if item and not item.startswith("#"):
                keys.add(item)
    if not keys:
        raise ValueError(f"normal_token_file contains no scene tokens/log_names: {path}")
    return keys


def populate_expert_future_from_target_traj(info: dict, rewards: dict) -> bool:
    """Populate WE-format 8-step gt_fut_bbox_sdc_{lidar,global,mask} from SimEngine target_traj.

    SimEngine dense_reward_manager stores `target_traj` as shape (8, 2) world-frame
    deltas `human_pos[step+1 : step+9, :2] - ego_position`. Rotating by
    `inv(lidar2global)[:2, :2]` yields the frame-local LiDAR future trajectory
    consumed by `TrajScoringHeadRL.loss()` (`dist` vs `test_8192_kmeans[:, 4::5, :2]`).
    """
    existing_mask = info.get("gt_fut_bbox_sdc_mask")
    if existing_mask is not None and int(np.asarray(existing_mask, dtype=bool).sum()) == 8:
        return True
    raw_tt = rewards.get("target_traj_rear")
    if raw_tt is None:
        raw_tt = rewards.get("target_traj")
    if raw_tt is None:
        return False
    tt = np.asarray(raw_tt, dtype=np.float64)
    if tt.shape != (8, 2) or not np.isfinite(tt).all():
        return False
    l2g = np.asarray(info["lidar2global"], dtype=np.float64)
    g2l = np.linalg.inv(l2g)
    tt_lidar = (g2l[:2, :2] @ tt.T).T

    gt_fut_lidar = np.zeros((1, 8, 9), dtype=np.float32)
    gt_fut_lidar[0, :, :2] = tt_lidar.astype(np.float32)
    gt_fut_global = np.zeros((1, 8, 9), dtype=np.float64)
    ego_xy_global = np.asarray(info["ego2global"], dtype=np.float64)[:2, 3]
    gt_fut_global[0, :, :2] = ego_xy_global[None, :] + tt
    gt_fut_mask = np.ones((1, 8, 1), dtype=bool)

    info["gt_fut_bbox_sdc_lidar"] = gt_fut_lidar
    info["gt_fut_bbox_sdc_global"] = gt_fut_global
    info["gt_fut_bbox_sdc_mask"] = gt_fut_mask
    return True


def require_file(p):
    p = Path(p).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(str(p))
    return p

def link(source, dest):
    source = Path(source).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.symlink_to(source, target_is_directory=source.is_dir())

def prepare(args):
    source_root = Path(args["worldengine_root"])
    work = Path(args["work_dir"])
    data = args["training_data"]
    mode = args["training_mode"]
    runtime = work / "worldengine" if mode == "rlft" else source_root
    os.environ["WORLDENGINE_ROOT"] = str(runtime)
    cfg = Config.fromfile(args["config_path"])
    report = dict(training_mode=mode, runtime_root=str(runtime))
    tokens_path = require_file(data["token_file"])
    tokens = yaml.safe_load(tokens_path.read_text())
    if not isinstance(tokens, dict) or not tokens.get("tokens"):
        raise ValueError("token_file must contain a non-empty tokens list")
    if mode == "rlft":
        if cfg.model.planning_head.type != "TrajScoringHeadRL":
            raise ValueError("rlft requires a TrajScoringHeadRL config")
        if cfg.data.train.type != "NavSimOpenSceneE2EFineTuneSynthetic":
            raise ValueError("rlft requires the synthetic rollout dataset config")
        rollout = Path(data["rollout_dir"]).expanduser().resolve()
        vocab = np.load(require_file(data["vocab_path"]), allow_pickle=False)
        if vocab.shape != (8192, 40, 3) or not np.isfinite(vocab).all():
            raise ValueError("Expected a finite (8192, 40, 3) trajectory vocabulary")
        package_manifest = None
        if data.get("manifest_path"):
            from rl_annotations import verify_manifest
            package_manifest = verify_manifest(data)
            report["rl_annotation_manifest"] = str(require_file(data["manifest_path"]))
            report["frame_to_plan_alignment"] = package_manifest["frame_to_plan_alignment"]
        metadata_root = rollout / "meta_datas"
        combined = metadata_root / "combined.pkl"
        metadata_files = ([Path(package_manifest["annotation_file"])] if package_manifest else
                          [combined] if combined.is_file() else sorted(metadata_root.glob("*.pkl")))
        if not metadata_files:
            raise ValueError("No rollout metadata files")
        infos = []
        for p in metadata_files:
            # These inputs are locally generated WE artifacts, not arbitrary downloaded pickles.
            with p.open("rb") as f:
                rows = pickle.load(f)
            if not isinstance(rows, list):
                raise ValueError("WE rollout metadata must be a list of frames")
            infos.extend(rows)
        require_file(rollout / "pdms_pkl/plan_idx.csv")
        # Failure selection: keep scenes whose closed-loop PDM total score is 0.
        allowed = set(tokens["tokens"])
        scene_scores, scores_file = load_scene_scores(rollout)
        max_pdm_score = args.get("max_pdm_score")
        failed = failed_scene_anchors(scene_scores, allowed, max_score=max_pdm_score)
        if not failed:
            raise ValueError(f"No scene matching closed-loop PDM filter (max_score={max_pdm_score}) among the requested tokens")
        normal_keys = (
            load_normal_scene_keys(require_file(data["normal_token_file"]))
            if data.get("normal_token_file")
            else set()
        )
        name = "agent_rollout"
        history = 3
        cache = {}
        reward_frames = selected = 0
        normal_frames = normal_frames_with_expert_traj = synthetic_frames = 0
        normal_logs: set[str] = set()
        synthetic_logs: set[str] = set()
        valid_by_log = {}
        for info in infos:
            info["syn_name"] = name
            for cam in info["cams"].values():
                image = (rollout / "sensor_blobs" / cam["data_path"]).resolve()
                if not image.is_relative_to((rollout / "sensor_blobs").resolve()):
                    raise ValueError("Camera path escapes rollout sensor_blobs")
                require_file(image)
            log_name = info["log_name"]
            step = int(info["frame_idx"])
            anchor = log_name.split("-", 2)[-1]
            is_normal = bool(normal_keys) and (log_name in normal_keys or anchor in normal_keys)
            info["fail_mask"] = 0 if is_normal else -1
            if step < history or anchor not in failed or info.get("invalid", False):
                continue
            reward_file = rollout / "pdms_pkl" / (log_name + "_step_" + str(step) + "_scores.pkl")
            with require_file(reward_file).open("rb") as f:
                rewards = pickle.load(f)
            clean = {}
            for key in REWARDS:
                a = np.asarray(rewards[key], dtype=np.float32)
                if a.shape != (8192,) or not np.isfinite(a).all():
                    raise ValueError("Invalid reward vector: " + key)
                clean[key] = a
            if is_normal:
                normal_frames += 1
                normal_logs.add(log_name)
                if populate_expert_future_from_target_traj(info, rewards):
                    normal_frames_with_expert_traj += 1
            else:
                synthetic_frames += 1
                synthetic_logs.add(log_name)
            # Edited rollouts can share source frame tokens. The loader uses
            # this packed token as sample_idx, so namespace it before both writes.
            key = f"rollout:{log_name}:{step}"
            if key in cache:
                raise ValueError(f"Duplicate rollout reward key: {key}")
            info.setdefault("source_frame_token", info["token"])
            info["token"] = key
            cache[key] = clean
            reward_frames += 1
            valid_by_log.setdefault(log_name, []).append(step)
            selected += 1
        if not valid_by_log or not cache:
            raise ValueError("No matching rollout rewards for the failed scenes")
        if normal_keys and normal_frames == 0:
            raise ValueError("normal_token_file matched 0 selected training frames")
        if normal_frames > 0 and normal_frames_with_expert_traj == 0:
            raise ValueError("Normal frames matched normal_token_file, but 0 frames had valid 8-step expert target_traj")
        for log_name in valid_by_log:
            all_steps = sorted(int(i["frame_idx"]) for i in infos if i["log_name"] == log_name)
            if all_steps != list(range(16)) or sorted(valid_by_log[log_name]) != list(range(3, 16)):
                raise ValueError(f"Training requires frames 0..15 and rewards 3..15: {log_name}")
        if not selected:
            raise ValueError("No training samples remain in the PDM-zero failure scenes")
        for rel in ["projects", "data/raw/nuplan", "data/alg_engine/ckpts"]:
            p = source_root / rel
            if p.exists():
                link(p, runtime / rel)
        for rel in ["pdms_pkl", "sensor_blobs"]:
            link(rollout / rel, runtime / "data/alg_engine/openscene-synthetic" / rel / name)
        plan = rollout / "pdms_pkl/plan_idx.csv"
        if not plan.is_file():
            raise ValueError("rollout pdms_pkl/plan_idx.csv is required")
        meta = runtime / "data/alg_engine/openscene-synthetic/meta_datas" / name
        meta.mkdir(parents=True)
        with (meta / "combined.pkl").open("wb") as f:
            pickle.dump(infos, f, protocol=4)
        cache_path = runtime / "data/alg_engine/pdms_cache/pdm_8192_gt_cache_navtrain.pkl"
        cache_path.parent.mkdir(parents=True)
        with cache_path.open("wb") as f:
            pickle.dump(cache, f, protocol=4)
        link(Path(data["vocab_path"]).expanduser(), runtime / "data/alg_engine/test_8192_kmeans.npy")
        ann = work / "empty_original_annotations.pkl"
        with ann.open("wb") as f:
            pickle.dump([], f, protocol=4)
        target_tokens = work / "navtrain_tokens.yaml"
        target_tokens.write_text(yaml.safe_dump({"tokens": sorted(failed)}))
        cfg.data.train.update(ann_file=str(ann), nav_filter_path=str(target_tokens),
            finetune_yaml=[str(target_tokens)], folder_name=[name],
            customized_filter=None, include_real_failures=False, normal_ratio=0)
        lwf_da_w = float(os.environ.get("WE_LWF_DA_WEIGHT", "2.0"))
        lwf_imi_w = float(os.environ.get("WE_LWF_IMI_WEIGHT", "1.0"))
        cfg.model.planning_head.update(rl_finetuning=False, reward_shaping=True, lwf_da_weight=lwf_da_w, lwf_imi_weight=lwf_imi_w,
            vocab_path=str(runtime / "data/alg_engine/test_8192_kmeans.npy"))
        if args.get("kl_weight") is not None:
            rl_w = dict(cfg.model.planning_head.get("rl_loss_weight", {}))
            rl_w["kl"] = float(args["kl_weight"])
            if os.environ.get("WE_RL_ENTROPY_WEIGHT") is not None:
                rl_w["entropy"] = float(os.environ["WE_RL_ENTROPY_WEIGHT"])
            cfg.model.planning_head["rl_loss_weight"] = rl_w
            report["kl_weight"] = float(args["kl_weight"])
        filter_desc = (f"closed-loop PDM total score < {max_pdm_score}"
                       if max_pdm_score is not None else "closed-loop PDM total score == 0")
        report.update(metadata_frames=len(infos), reward_frames=reward_frames,
            reward_key_scheme="rollout:log_name:frame_idx", reward_keys=len(cache),
            selected_scenes=len(failed), selected_samples=selected,
            normal_scenes=len(normal_logs), normal_frames=normal_frames,
            normal_frames_with_expert_traj=normal_frames_with_expert_traj,
            synthetic_scenes=len(synthetic_logs), synthetic_frames=synthetic_frames,
            failure_filter=filter_desc,
            pdm_scores_file=str(scores_file),
            rollout_dir=str(rollout), reward_source="actual WE candidate scores",
            vocabulary_sha256=hashlib.sha256(Path(data["vocab_path"]).expanduser().read_bytes()).hexdigest())
    else:
        cfg.data.train.update(ann_file=str(require_file(data["ann_file"])),
            nav_filter_path=str(tokens_path), finetune_yaml=[str(tokens_path)])
        cfg.model.planning_head.update(rl_finetuning=False, reward_shaping=False)
        with Path(data["ann_file"]).expanduser().open("rb") as f:
            annotations = pickle.load(f)
        frames = annotations["infos"] if isinstance(annotations, dict) else annotations
        history = int(cfg.data.train.get("queue_length", cfg.get("queue_length", 4))) - 1
        allowed = set(tokens["tokens"])
        eligible = sum(1 for i, row in enumerate(frames)
            if row["token"] in allowed and i >= history
            and frames[i-history].get("log_token", frames[i-history].get("scene_token"))
                == row.get("log_token", row.get("scene_token")))
        if not eligible:
            raise ValueError("IL token selection has no sample with the required history; select a later frame")
        report["eligible_history_samples"] = eligible
    bs = int(args["samples_per_gpu"]) if args.get("samples_per_gpu") is not None else 1
    nw = int(args["workers_per_gpu"]) if args.get("workers_per_gpu") is not None else 0
    cfg.data.update(samples_per_gpu=bs, workers_per_gpu=nw)
    if cfg.get("lr_config"):
        if args.get("warmup_iters") is not None:
            cfg.lr_config["warmup_iters"] = int(args["warmup_iters"])
        # Fix MMCV CosineAnnealing 0-decay bug when epochs == 1 (default by_epoch=True never decays in 1 epoch)
        lr_by_epoch_env = os.environ.get("WE_LR_BY_EPOCH")
        if lr_by_epoch_env is not None:
            cfg.lr_config["by_epoch"] = lr_by_epoch_env.strip().lower() not in ("0", "false", "no")
        elif int(args["epochs"]) == 1:
            cfg.lr_config["by_epoch"] = False
    cfg.load_from = args["base_checkpoint"]
    cfg.resume_from = None
    cfg.total_epochs = args["epochs"]
    cfg.runner = dict(type="EpochBasedRunner", max_epochs=args["epochs"])
    cfg.work_dir = str(work)
    cfg.checkpoint_config = dict(interval=1, save_optimizer=False)
    cfg.log_config = dict(interval=1, hooks=[dict(type="TextLoggerHook")])
    cfg.evaluation = dict(interval=args["epochs"] + 1)
    imports = dict(cfg.get("custom_imports", {}))
    imports["imports"] = list(imports.get("imports", [])) + ["training_audit"]
    imports["allow_failed_imports"] = False
    cfg.custom_imports = imports
    cfg.custom_hooks = list(cfg.get("custom_hooks", [])) + [dict(type="AgentTrainingAuditHook", mode=mode, priority="VERY_LOW")]
    cfg.dump(str(work / "training_config.py"))
    (work / "data_preparation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)

if __name__ == "__main__":
    prepare(json.loads(Path(sys.argv[1]).read_text()))
