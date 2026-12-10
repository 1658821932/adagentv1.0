"""Agent tool contract for policy_runner; supports unedited base_scene_ref rollout and exports rollout_bev_image for Main Agent self-correction."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil

from mcp_servers.scene_editing.adapter.service import run_attack_editing
from mcp_servers.worldengine.adapter.service import run_policy, run_pdm
from tools.tool06_policy_runner.schemas import Input

PROJECT_ROOT = Path(__file__).resolve().parents[2]
POLICY_EGO_CACHE_ROOT = PROJECT_ROOT / "outputs" / "policy_ego_cache"


def _ckpt_tag(ckpt_override: str | None = None) -> str:
    ckpt = (ckpt_override or os.environ.get("WORLDENGINE_POLICY_CHECKPOINT") or "").strip()
    if not ckpt:
        return "default_ckpt"
    p = Path(ckpt).expanduser()
    ident = f"{p.resolve()}:{p.stat().st_mtime_ns if p.is_file() else 0}"
    return f"{p.stem}_{hashlib.sha1(ident.encode('utf-8')).hexdigest()[:10]}"


def _maybe_export_rollout_bev(res: dict, scenario_pkl: str | None) -> str | None:
    try:
        rdir = Path(str(res.get("result_dir") or "")).expanduser()
        if not rdir.is_dir() or not scenario_pkl:
            return None
        from tools.tool07_failure_case_filter.real import _export_rollout_bev
        return _export_rollout_bev(rdir, scenario_pkl)
    except Exception:
        return None


def run(input_data: dict) -> dict:
    clean = {k: v for k, v in input_data.items() if k != "_llm_client"}
    base_ref = clean.pop("base_scene_ref", None)
    if base_ref and not clean.get("attack_result") and not clean.get("scenario_data_folder_path"):
        bp = Path(str(base_ref)).expanduser()
        if not bp.is_file():
            return {"status": "error", "tool": "policy_runner", "error": {"type": "invalid_input", "message": f"base_scene_ref not found: {bp}"}}
        raw = json.loads(bp.read_text(encoding="utf-8"))
        b_res = raw.get("result") if isinstance(raw.get("result"), dict) else raw
        scene_ref = (b_res.get("attack_input") or {}).get("scene_ref") or b_res.get("scene_ref")
        if not scene_ref:
            return {"status": "error", "tool": "policy_runner", "error": {"type": "invalid_input", "message": "base_scene_ref missing scene_ref"}}
        scene_tok = str(scene_ref.get("scene_token") or "")
        tag = _ckpt_tag(clean.get("checkpoint_path"))
        cache_dir = POLICY_EGO_CACHE_ROOT / tag / scene_tok
        cached_frames = cache_dir / "ego_sim_frames.json"
        cached_bev = cache_dir / "rollout_bev.png"
        if scene_tok and cached_frames.is_file() and cached_bev.is_file():
            return {
                "status": "success",
                "tool": "policy_runner",
                "result": {
                    "result_dir": str(cache_dir),
                    "reports": [],
                    "policy_result": f"cached_baseline:{tag}/{scene_tok}",
                    "ego_sim_frames_path": str(cached_frames.resolve()),
                    "rollout_bev_image": str(cached_bev.resolve()),
                },
            }
        # Export unedited native scene package (~1s) and run lightweight current-policy rollout
        exported = run_attack_editing({
            "scene_ref": scene_ref,
            "operation": "ego_only",
            "prepare_ego_history": False,
            "instruction": "export unedited base scene for current-policy baseline rollout",
            "timeout": 300,
        })
        sim_in = exported.get("simulation_input") if isinstance(exported, dict) else None
        if not sim_in:
            return {"status": "error", "tool": "policy_runner", "error": {"type": "export_failed", "message": f"Failed to export unedited base scene: {exported}"}}
        clean.setdefault("execution_mode", "native")
        clean["with_dense_reward_manager"] = True  # lazy dense reward: 0s overhead when PDM>=threshold, instant RL-ready if unedited base fails!
        clean.setdefault("visualize_video", False)
        clean.setdefault("visualize_BEV", False)
        clean.update({k: sim_in[k] for k in ("scenario_data_folder_path", "asset_folder_path", "scenario_pkl_file_name")})
        payload = Input.model_validate(clean).model_dump(exclude_none=True, exclude={"attack_result", "base_scene_ref"})
        res = run_policy(payload)
        pkl = str(Path(sim_in["scenario_data_folder_path"]) / sim_in["scenario_pkl_file_name"])
        bev = _maybe_export_rollout_bev(res, pkl)
        if bev:
            res["rollout_bev_image"] = bev
        if scene_tok and res.get("ego_sim_frames_path") and Path(res["ego_sim_frames_path"]).is_file():
            cache_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(res["ego_sim_frames_path"], cached_frames)
            if bev and Path(bev).is_file():
                shutil.copyfile(bev, cached_bev)
        return {"status": "success", "tool": "policy_runner", "result": res}

    # Always enable lazy dense reward on edited-scene evaluations (skips 8192-vocab in 0s when PDM>=threshold, avoids duplicate Tool 06 re-runs!)
    clean["with_dense_reward_manager"] = True
    payload = Input.model_validate(clean).model_dump(exclude_none=True, exclude={"attack_result", "base_scene_ref"})
    if payload.get("execution_mode") == "pdm_closed_loop":
        try:
            result = run_pdm(payload)
        except Exception as error:
            return {"status": "error", "tool": "policy_runner", "error": {"type": "pdm_challenge_failed", "message": str(error)[:300]}}
        return {"status": "success", "tool": "policy_runner", "result": result}
    res = run_policy(payload)
    if payload.get("scenario_data_folder_path") and payload.get("scenario_pkl_file_name") and not payload.get("batch_scenario_pkls"):
        pkl = str(Path(payload["scenario_data_folder_path"]) / payload["scenario_pkl_file_name"])
        bev = _maybe_export_rollout_bev(res, pkl)
        if bev:
            res["rollout_bev_image"] = bev
    return {"status": "success", "tool": "policy_runner", "result": res}
