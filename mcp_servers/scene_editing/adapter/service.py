"""Stage-level JSON bridge; no real editor is bundled or simulated here."""
from __future__ import annotations
import csv
import json
import math
import os
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait as futures_wait
from pathlib import Path

from pydantic import ValidationError
from api_config import get_profile
from common.artifacts import load_tool_result
from common.llm_audit import trace
from mcp_servers.process import ProcessCancelled, run_logged
from mcp_servers.runtime import current_run, runtime_task, trace_context, write_json
from mcp_servers.scene_editing.shared_history import shared_history_end_index
from .config import PROJECT_ROOT, llm_profile_name, stage_command, public_pipeline_root
from .schemas import (
    AttackInput,
    AttackOutput,
    EgoInput,
    EgoOutput,
    AttackRefusal,
    DefenseNotFound,
    resolve_edit_plan_attack_input,
)

class EditingError(RuntimeError):
    def __init__(self, code, message, **details):
        super().__init__(message)
        self.code = code
        self.details = details


def _file(value):
    p = Path(value).expanduser()
    if not p.is_absolute() or not p.is_file():
        raise EditingError("editing_artifact_missing", f"Expected an existing absolute file: {p}")
    return p.resolve()


def _inside(value, root):
    p = Path(value).expanduser()
    if not p.is_absolute() or not p.resolve().is_relative_to(root.resolve()):
        raise EditingError("editing_output_invalid", f"New artifacts must be inside {root}: {value}")
    return _file(value)


def _timeline(path):
    frames = json.loads(_file(path).read_text())
    if not isinstance(frames, list) or not frames:
        raise EditingError("editing_input_invalid", "frames.json must contain a non-empty frame list")
    times = [int(f["timestamp"]) for f in frames]
    if any(b <= a for a,b in zip(times,times[1:])):
        raise EditingError("editing_input_invalid", "Frame timestamps must increase strictly")
    return frames


def _handoffs(output, task):
    public_root = public_pipeline_root()
    for value in output.rendered_videos.values():
        try:
            _inside(value, task.output)
        except EditingError:
            if public_root is None:
                raise
            _inside(value, public_root)
    if output.simulation_input is not None:
        s = output.simulation_input
        if Path(s.scenario_pkl_file_name).name != s.scenario_pkl_file_name:
            raise EditingError("editing_output_invalid", "scenario_pkl_file_name must be a basename")
        _inside(str(Path(s.scenario_data_folder_path)/s.scenario_pkl_file_name),task.output)
        if not Path(s.asset_folder_path).is_absolute() or not Path(s.asset_folder_path).is_dir():
            raise EditingError("editing_artifact_missing", "Native simulation asset directory is missing")
    labels = getattr(output, "ilft_training_data", None)
    if labels is not None:
        _inside(labels.ann_file,task.output)
        _inside(labels.token_file,task.output)


def _validate_attack(data, result, task):
    result = AttackOutput.model_validate(result)
    source = data.scene_ref
    if result.mode != "real" or result.scene_id != source.scene_id or result.scene_token != source.scene_token:
        raise EditingError("editing_identity_mismatch", "Attack result must retain source scene identity")
    if result.source_scene_ref.model_dump() != source.model_dump():
        raise EditingError("editing_identity_mismatch", "Attack result changed source_scene_ref")
    if data.operation == "edit_existing" and data.target_track is not None and result.target_track != data.target_track:
        raise EditingError("editing_identity_mismatch", "Submitted attack track differs from requested track")
    frozen = Path(result.frozen_scene_path)
    if data.operation=='auto' and result.operation not in ('edit_existing','add_vehicle'):
        raise EditingError('editing_identity_mismatch','Auto selection must report its actual operation')
    if data.operation!='auto' and result.operation is not None and result.operation!=data.operation:
        raise EditingError('editing_identity_mismatch','Attack operation differs from explicit caller requirement')
    if not frozen.is_absolute() or not frozen.resolve().is_relative_to(task.output.resolve()):
        raise EditingError("editing_output_invalid", "Frozen scene must be a new task output directory")
    frames_path = _inside(result.frames_path, frozen)
    original, edited = _timeline(source.frames_path), _timeline(frames_path)
    if len(original) != len(edited) or [f["timestamp"] for f in original] != [f["timestamp"] for f in edited]:
        raise EditingError("editing_identity_mismatch", "Attack editing must retain the complete source timeline")
    history=frozen/'ego-history.json'
    expected=original
    if history.is_file():
        import hashlib
        proof=json.loads(history.read_text())
        if (Path(proof['source_scene']).resolve()!=Path(source.sample_root).resolve()
                or proof['source_frames_sha256']!=hashlib.sha256(Path(source.frames_path).read_bytes()).hexdigest()):
            raise EditingError('editing_identity_mismatch','Ego history belongs to another source scene')
        prepared=_inside(str(Path(proof['prepared_scene'])/'metadata/frames.json'),task.output)
        if hashlib.sha256(prepared.read_bytes()).hexdigest()!=proof['edited_frames_sha256']:
            raise EditingError('editing_identity_mismatch','Prepared ego history has changed')
        expected=_timeline(prepared)
    for before, after in zip(expected, edited):
        for key in ("token", "ego2global", "ego2global_translation", "ego2global_rotation"):
            if key in before and before.get(key) != after.get(key):
                raise EditingError("editing_identity_mismatch", f"Attack editing changed source {key}")
    for name in ("trajectory_path", "provenance_path", "submission_path"):
        val = getattr(result, name)
        if val is None and name == "trajectory_path" and result.operation == "ego_only":
            continue
        _inside(val, task.output)
    _inside(result.checks.report_path,task.output)
    if result.pdm_probe_result_path is not None:
        _inside(result.pdm_probe_result_path,task.output)
    _handoffs(result,task)
    return result.model_dump()


def _validate_ego(data, result, task):
    result = EgoOutput.model_validate(result)
    attack = data.attack_result
    if result.mode != "real" or (result.scene_id,result.scene_token,result.target_track) != (attack.scene_id,attack.scene_token,attack.target_track):
        raise EditingError("editing_identity_mismatch", "Ego result must retain attack scene and target identity")
    if Path(result.frozen_scene_path).resolve() != Path(attack.frozen_scene_path).resolve() or Path(result.attack_run_dir).resolve() != Path(attack.run_dir).resolve():
        raise EditingError("editing_identity_mismatch", "Ego trajectory belongs to a different attack revision")
    trajectory = _inside(result.expert_trajectory_path,task.output)
    for name in ("trajectory_metadata_path", "conflict_brief_path", "submission_path"):
        _inside(getattr(result,name),task.output)
    _inside(result.checks.report_path,task.output)
    with trajectory.open() as f:
        rows = list(csv.DictReader(f))
    columns = ("time_s", "ego_x_m", "ego_y_m", "ego_yaw_rad")
    if not rows or any(key not in rows[0] for key in columns):
        raise EditingError("editing_output_invalid", "Expert CSV requires time_s, ego_x_m, ego_y_m, ego_yaw_rad")
    try:
        values = [[float(row[key]) for key in columns] for row in rows]
    except (ValueError,TypeError) as e:
        raise EditingError("editing_output_invalid", "Expert CSV contains invalid numbers") from e
    if not all(math.isfinite(v) for row in values for v in row):
        raise EditingError("editing_output_invalid", "Expert CSV contains non-finite values")
    frames = _timeline(attack.frames_path)
    times = [(f["timestamp"]-frames[0]["timestamp"])/1_000_000 for f in frames]
    if len(values) != len(times) or any(abs(row[0]-t)>0.001 for row,t in zip(values,times)):
        raise EditingError("editing_identity_mismatch", "Expert trajectory must align with frozen frame timestamps")
    first=frames[0]['ego2global'];angle0=math.atan2(first[1][0],first[0][0])
    c,s=math.cos(angle0),math.sin(angle0)
    history_count = shared_history_end_index(times) + 1
    for row, frame in zip(values[:history_count], frames[:history_count]):
        pose=frame['ego2global'];dx,dy=pose[0][3]-first[0][3],pose[1][3]-first[1][3]
        yaw=math.atan2(pose[1][0],pose[0][0])-angle0
        if (abs(row[1]-(c*dx+s*dy))>1e-6 or abs(row[2]-(-s*dx+c*dy))>1e-6
                or abs(math.atan2(math.sin(row[3]-yaw),math.cos(row[3]-yaw)))>1e-6):
            raise EditingError('editing_identity_mismatch','Expert changed the shared 0–1.5s attack history')
    meta = json.loads(Path(result.trajectory_metadata_path).read_text())
    expected = {"coordinate_frame":"initial_ego_rear_axle", "position_reference":"ego_rear_axle", "length_unit":"m", "angle_unit":"rad", "time_unit":"s"}
    if any(meta.get(k)!=v for k,v in expected.items()):
        raise EditingError("editing_output_invalid", "Expert trajectory coordinate/unit metadata is missing or incompatible")
    if result.expert_feedback is not None:
        import hashlib
        path=(result.expert_feedback.get('measurements') or {}).get('feedback_path')
        report=json.loads(_inside(path,task.output).read_text())
        if (report.get('schema_version')!='expert_attack_feedback.v1'
                or report.get('candidate_id')!=result.selected_candidate_id
                or Path(report['frozen_scene_path']).resolve()!=Path(attack.frozen_scene_path).resolve()
                or report['frames_sha256']!=hashlib.sha256(Path(attack.frames_path).read_bytes()).hexdigest()
                or Path(report['expert_trajectory_path']).resolve()!=trajectory.resolve()
                or report['expert_trajectory_sha256']!=hashlib.sha256(trajectory.read_bytes()).hexdigest()):
            raise EditingError('editing_identity_mismatch','Expert feedback differs from the exact attack/expert version')
        _inside(report['expert_review_path'],task.output)
    _handoffs(result,task)
    return result.model_dump()


def backend_api_env(command, environment, component="attack_editor", session_suffix="", key_slot=None, mcts_state_path=None):
    """Inject project credentials only into the bundled backend, never persist them."""
    result = dict(environment)
    backend = Path(__file__).resolve().parents[1] / 'core/adversarial/editing_backend.py'
    if any(Path(part).resolve() == backend for part in command):
        result['ADVERSARIAL_HOST_HOOKS'] = 'mcp_servers.scene_editing.adapter.core_hooks'
        if mcts_state_path:
            result['ADAGENT_MCTS_SHARED_STATE_PATH'] = str(mcts_state_path)
        else:
            result.pop('ADAGENT_MCTS_SHARED_STATE_PATH', None)
        result.pop('ADVERSARIAL_ATTACK_SESSION', None)
        job_dir = os.getenv('ADAGENT_JOB_DIR')
        if component == 'attack_editor' and job_dir:
            manifest = json.loads((Path(job_dir)/'manifest.json').read_text())
            scope = manifest.get('scope')
            if not isinstance(scope,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',scope):
                raise ValueError('Attack budget requires a valid execution scope')
            result['ADVERSARIAL_ATTACK_SESSION'] = str(Path(job_dir).parent/'attack-budgets'/f"{scope}{session_suffix}")
        public_root = public_pipeline_root()
        # Clear inherited values: this path is owned exclusively by the adapter.
        result.pop('ADVERSARIAL_FULL_PIPELINE_ROOT', None)
        if public_root is not None:
            result['ADVERSARIAL_FULL_PIPELINE_ROOT'] = str(public_root)
        from common.api_profiles import effort_for, profile_argument, reasoning_effort_level
        profile = get_profile(profile_argument(component), require_key=True)
        # A tool-level thinking level pins this editor; otherwise the global value applies.
        tool_effort = effort_for(component) or reasoning_effort_level()
        if tool_effort:
            result['LLM_REASONING_EFFORT'] = tool_effort
        if tool_effort and profile.get('request_dialect'):
            from mcp_servers.scene_editing.core.adversarial.llm_request_policy import LEVEL_TO_EFFORT
            mapped = LEVEL_TO_EFFORT.get(profile['request_dialect'], {}).get(tool_effort)
            if mapped:
                profile = dict(profile, reasoning_effort=mapped)
        result.pop('ADVERSARIAL_REQUIRED_TOOL_THINKING', None)
        if profile.get('required_tool_thinking'):
            result['ADVERSARIAL_REQUIRED_TOOL_THINKING'] = profile['required_tool_thinking']
        result.pop('ADVERSARIAL_IMAGE_TOOL_CHOICE', None)
        if profile.get('image_tool_choice'):
            result['ADVERSARIAL_IMAGE_TOOL_CHOICE'] = profile['image_tool_choice']
        api_key = profile['api_key']
        if key_slot is not None and isinstance(profile.get('api_keys'), list) and profile['api_keys']:
            api_key = profile['api_keys'][int(key_slot) % len(profile['api_keys'])]
        result.update(ADVERSARIAL_API_KEY=api_key,
                      ADVERSARIAL_API_BASE_URL=profile['base_url'], ADVERSARIAL_API_MODEL=profile['model'],
                      ADVERSARIAL_API_TIMEOUT=str(profile['timeout']),
                      ADVERSARIAL_API_MAX_TOKENS=str(profile['max_tokens']))
        for field, name in [('reasoning_effort','ADVERSARIAL_REASONING_EFFORT'), ('request_dialect','ADVERSARIAL_REQUEST_DIALECT'), ('thinking_mode','ADVERSARIAL_THINKING_MODE'), ('tool_choice_policy','ADVERSARIAL_TOOL_CHOICE_POLICY')]:
            result.pop(name, None)
            if profile.get(field):
                result[name] = str(profile[field])
        lease_dir = (os.getenv('ADAGENT_API_KEY_LEASE_DIR') or '').strip()
        if lease_dir:
            result['ADAGENT_API_KEY_LEASE_DIR'] = lease_dir
            for env_name in ('ADAGENT_API_KEY_LEASE_SLOTS', 'ADAGENT_API_KEY_LEASE_PER_KEY'):
                env_val = (os.getenv(env_name) or '').strip()
                if env_val:
                    result[env_name] = env_val
            if key_slot is not None:
                result['ADVERSARIAL_API_KEY_SLOT_PREFERRED'] = str(int(key_slot))
            slot_keys = profile.get('api_keys') if isinstance(profile.get('api_keys'), list) else []
            for idx, skey in enumerate(slot_keys):
                if skey:
                    result[f'ADVERSARIAL_API_KEY_SLOT_{idx}'] = str(skey)
    return result


def _execute(stage, arguments, *, session_suffix="", key_slot=None, cancel_event=None, mcts_state_path=None):
    task = current_run("scene_editing")
    command = stage_command(stage)
    if command is None:
        raise EditingError("editing_backend_not_configured", f"Configure scene_editing/adapter/settings.json commands.{stage}; the new editing backend is not connected")
    data = (AttackInput if stage=="attack_editing" else EgoInput).model_validate(arguments)
    if stage=="attack_editing":
        _timeline(data.scene_ref.frames_path)
        _file(data.scene_ref.cameras_path)
        if data.vehicle is not None:
            _file(data.vehicle.asset_path)
    else:
        if data.attack_result.mode != "real":
            raise EditingError("editing_input_invalid", "Real ego editing cannot consume mock attack artifacts")
        _timeline(data.attack_result.frames_path)
    input_frames = Path(data.scene_ref.frames_path if stage=="attack_editing" else data.attack_result.frames_path)
    source_frames = _timeline(input_frames)
    effective_timeout = data.timeout
    cap_raw = (os.getenv("ADAGENT_TOOL05_TIMEOUT_S") or "").strip()
    if cap_raw:
        try:
            cap_val = int(cap_raw)
            if cap_val > 0:
                effective_timeout = min(effective_timeout, cap_val)
        except ValueError:
            pass
    dumped_args = data.model_dump(exclude={"edit_plan_ref", "plan_rank", "plan_ranks"})
    if effective_timeout < data.timeout:
        dumped_args["timeout"] = effective_timeout
        if "stage_timeout_s" in dumped_args and isinstance(dumped_args["stage_timeout_s"], int):
            dumped_args["stage_timeout_s"] = min(dumped_args["stage_timeout_s"], effective_timeout)
    payload = {"schema_version":"editing_stage.v1", "stage":stage,
               "arguments":dumped_args, "output_dir":str(task.output)}
    write_json(task.input / "stage_request.json",payload)
    completed = run_logged(command,cwd=PROJECT_ROOT,env=backend_api_env(command, task.child_env(), "attack_editor" if stage=="attack_editing" else "ego_editor", session_suffix=session_suffix, key_slot=key_slot, mcts_state_path=mcts_state_path),input=json.dumps(payload,ensure_ascii=False),json_stdout=True,log_path=task.logs/"backend.log",timeout=effective_timeout,cancel_event=cancel_event)
    try:
        current_frames = _timeline(input_frames)
    except EditingError as error:
        raise EditingError("editing_input_modified", "Source frames became unreadable during backend execution") from error
    if len(source_frames) != len(current_frames) or any(
            before.get("timestamp") != after.get("timestamp") or before.get("token") != after.get("token")
            or before.get("ego2global") != after.get("ego2global")
            or before.get("ego2global_translation") != after.get("ego2global_translation")
            or before.get("ego2global_rotation") != after.get("ego2global_rotation")
            for before, after in zip(source_frames, current_frames)):
        raise EditingError("editing_input_modified", "Backend changed source frame identity or ego poses")
    if completed.returncode:
        raise EditingError("editing_backend_failed", "Editing backend exited unsuccessfully; see backend.log")
    try:
        result = json.loads(completed.stdout)
        if not isinstance(result,dict):
            raise ValueError("Backend response must be an object")
        write_json(task.logs/"stage_response.json",result)
        business_type = AttackRefusal if stage == "attack_editing" else DefenseNotFound
        if result.get("status") == ("unable_to_complete" if stage == "attack_editing" else "defense_not_found"):
            result["mode"], result["run_dir"] = "real", str(task.root)
            business = business_type.model_validate(result)
            for path in business.evidence_paths:
                _inside(path, task.output)
            return business.model_dump()
        if result.get("status") == "backend_error":
            error_code = ('editing_configuration_error' if result.get('error_code') == 'editing_configuration_error'
                          else 'editing_execution_failed')
            details = dict(backend_error_type=result.get('error_type', 'unknown'),
                failure_stage=result.get('failure_stage', 'execution'),
                run_dir=str(task.root), log_path=str(task.logs/'stage_response.json'))
            for key in ('retryable', 'error_details', 'recovery_hint'):
                if key in result:
                    details[key] = result[key]
            reason = str(result.get('error') or 'No backend error detail')[:600]
            raise EditingError(error_code,
                f"Backend execution failed ({details['backend_error_type']}): {reason}; see {task.logs/'stage_response.json'}", **details)
        if result.get("status") != "completed":
            raise EditingError("editing_not_completed", f"Backend did not submit a candidate: {result.get('status')}; see stage_response.json")
        result["mode"], result["run_dir"] = "real", str(task.root)
        return (_validate_attack if stage=="attack_editing" else _validate_ego)(data,result,task)
    except EditingError:
        raise
    except (ValidationError,ValueError,KeyError,TypeError) as e:
        raise EditingError("editing_output_invalid", str(e)) from e

@runtime_task("scene_editing","attack_editing")
def _run_single_attack_rank(arguments, *, session_suffix="", key_slot=None, cancel_event=None, mcts_state_path=None):
    return _execute("attack_editing", arguments, session_suffix=session_suffix, key_slot=key_slot, cancel_event=cancel_event, mcts_state_path=mcts_state_path)


def run_attack_branches(
    branches: list[dict],
    *,
    grace_after_first_s: float | None = None,
    hard_cap_extra_s: float = 95.0,
    start_slot: int = 0,
    overrides: dict | None = None,
    shared_state_dir: Path | None = None,
) -> dict:
    """MCTS-style parallel execution of 1..3 heterogeneous Tool 04 v2 branches.

    Accepts ALL completed branches while cooperatively shrinking remaining siblings'
    deadlines via ADAGENT_MCTS_SHARED_STATE_PATH as soon as the first branch succeeds
    (triggering Tool 05's native closing/finalization_only mode rather than hard-killing).
    """
    import tempfile
    if not branches:
        raise ValueError("run_attack_branches requires at least one branch")
    grace_s = float(
        grace_after_first_s if grace_after_first_s is not None
        else os.getenv("ADAGENT_MCTS_GRACE_AFTER_FIRST_S", "120")
    )
    drain_s = float(os.getenv("ADAGENT_TOOL05_CANCEL_DRAIN_SECONDS", "8"))

    tmp_ctx = None
    if shared_state_dir is not None:
        shared_state_dir = Path(shared_state_dir)
        shared_state_dir.mkdir(parents=True, exist_ok=True)
        state_path = shared_state_dir / f"mcts_state_{os.getpid()}_{int(time.time() * 1000)}.json"
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="adagent-mcts-")
        state_path = Path(tmp_ctx.name) / "mcts_state.json"

    def _write_shared_state(payload: dict) -> None:
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, state_path)

    _write_shared_state({"first_completed_wall_s": None, "first_branch_id": None, "grace_after_first_s": grace_s})

    parent_trace = trace()
    cancel_events = {str(b.get("branch_id") or f"B{i+1}"): threading.Event() for i, b in enumerate(branches)}

    def _run_branch_worker(idx: int, branch: dict) -> dict:
        bid = str(branch.get("branch_id") or f"B{idx + 1}")
        slot = (int(start_slot) + idx) % 5
        ai = dict(branch["attack_input"])
        if overrides:
            for k, v in overrides.items():
                if k in _BATCH_OVERRIDE_FIELDS and v is not None:
                    ai[k] = v
        t0 = time.perf_counter()
        with trace_context(**parent_trace):
            try:
                res = _run_single_attack_rank(
                    ai,
                    session_suffix=f"_{bid}",
                    key_slot=slot,
                    cancel_event=cancel_events[bid],
                    mcts_state_path=str(state_path),
                )
                return {
                    "branch_id": bid,
                    "operation": branch.get("operation"),
                    "conflict_role": branch.get("conflict_role"),
                    "target_vehicle_id": branch.get("target_vehicle_id"),
                    "anchor_ids": branch.get("anchor_ids"),
                    "key_slot": slot,
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "status": res.get("status"),
                    "stop_reason": res.get("stop_reason"),
                    "reason": res.get("reason"),
                    "run_dir": res.get("run_dir"),
                    "result": res,
                    "error": None,
                }
            except ProcessCancelled:
                return {
                    "branch_id": bid,
                    "operation": branch.get("operation"),
                    "conflict_role": branch.get("conflict_role"),
                    "target_vehicle_id": branch.get("target_vehicle_id"),
                    "anchor_ids": branch.get("anchor_ids"),
                    "key_slot": slot,
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "status": "early_harvested",
                    "stop_reason": "mcts_hard_cap_cancelled",
                    "reason": "Cancelled after MCTS graceful shrinking + finalization hard cap expired.",
                    "run_dir": None,
                    "result": None,
                    "error": None,
                }
            except Exception as exc:
                details = getattr(exc, "details", None)
                return {
                    "branch_id": bid,
                    "operation": branch.get("operation"),
                    "conflict_role": branch.get("conflict_role"),
                    "target_vehicle_id": branch.get("target_vehicle_id"),
                    "anchor_ids": branch.get("anchor_ids"),
                    "key_slot": slot,
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "status": "error",
                    "stop_reason": details.get("stop_reason") if isinstance(details, dict) else None,
                    "reason": None,
                    "run_dir": details.get("run_dir") if isinstance(details, dict) else None,
                    "result": None,
                    "error": f"{type(exc).__name__}: {str(exc)[:260]}",
                }

    outcomes_by_id: dict[str, dict] = {}
    first_completed_mono: float | None = None
    first_completed_bid: str | None = None
    mcts_grace_triggered = False
    pool = ThreadPoolExecutor(max_workers=min(3, len(branches)))
    try:
        future_to_bid = {
            pool.submit(_run_branch_worker, idx, br): str(br.get("branch_id") or f"B{idx + 1}")
            for idx, br in enumerate(branches)
        }
        pending = set(future_to_bid.keys())
        while pending:
            done, pending = futures_wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
            for fut in done:
                row = fut.result()
                bid = row["branch_id"]
                outcomes_by_id[bid] = row
                if row.get("status") == "completed" and first_completed_mono is None:
                    first_completed_mono = time.monotonic()
                    first_completed_bid = bid
                    if pending and grace_s > 0:
                        mcts_grace_triggered = True
                        _write_shared_state({
                            "first_completed_wall_s": time.time(),
                            "first_branch_id": bid,
                            "grace_after_first_s": grace_s,
                        })
            # Safety fuse: only hard-cancel if a sibling somehow ignores cooperative shrinking well past grace + finalization
            if pending and first_completed_mono is not None and grace_s > 0:
                if (time.monotonic() - first_completed_mono) >= (grace_s + hard_cap_extra_s):
                    for fut in pending:
                        cancel_events[future_to_bid[fut]].set()
                    drained, still_pending = futures_wait(pending, timeout=max(0.5, drain_s))
                    for fut in drained:
                        row = fut.result()
                        outcomes_by_id[row["branch_id"]] = row
                    for fut in still_pending:
                        bid_p = future_to_bid[fut]
                        fut.cancel()
                        outcomes_by_id[bid_p] = {
                            "branch_id": bid_p,
                            "status": "early_harvested",
                            "stop_reason": "mcts_hard_cap_cancelled",
                            "reason": "Cancelled after MCTS hard cap expired.",
                            "result": None,
                            "error": None,
                        }
                    break
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    ordered = [outcomes_by_id[str(br.get("branch_id") or f"B{i+1}")] for i, br in enumerate(branches)]
    completed_branches = [row for row in ordered if row.get("status") == "completed" and isinstance(row.get("result"), dict)]
    pkls: list[str] = []
    asset_dirs: list[str] = []
    for row in completed_branches:
        sim = row["result"].get("simulation_input")
        if isinstance(sim, dict):
            pkls.append(str(Path(sim["scenario_data_folder_path"]) / sim["scenario_pkl_file_name"]))
            asset_dirs.append(str(sim["asset_folder_path"]))

    return {
        "status": "completed" if completed_branches else (ordered[0].get("status") or "unable_to_complete"),
        "completed_count": len(completed_branches),
        "total_branches": len(ordered),
        "first_completed_branch_id": first_completed_bid,
        "mcts_grace_triggered": mcts_grace_triggered,
        "grace_after_first_s": grace_s,
        "completed_branches": completed_branches,
        "branch_results": ordered,
        "batch_scenario_pkls": pkls,
        "batch_asset_folders": asset_dirs,
    }


_BATCH_OVERRIDE_FIELDS = frozenset({
    "prepare_ego_history",
    "ego_history_target_speed_mps",
    "ego_reference_frames_path",
    "ego_history_route",
    "timeout",
    "stage_timeout_s",
    "task_contract",
    "acceptance_policy",
    "revision_feedback",
    "reuse_completed_from",
})


def _merge_rank_attack_args(edit_plan: dict, rank: int, overrides: dict) -> dict:
    """Hydrate rank-specific AttackInput merged beneath explicit batch-level overrides."""
    hydrated = resolve_edit_plan_attack_input(edit_plan, rank)
    merged = dict(hydrated)
    for key, value in overrides.items():
        if key not in _BATCH_OVERRIDE_FIELDS or value is None:
            continue
        merged[key] = value
    return merged


def run_attack_editing(arguments):
    if not (isinstance(arguments, dict) and arguments.get("edit_plan_ref") and arguments.get("plan_ranks")):
        return _run_single_attack_rank(arguments)

    raw_ranks = arguments.get("plan_ranks")
    if not isinstance(raw_ranks, list) or not raw_ranks:
        return _run_single_attack_rank(arguments)
    ranks: list[int] = []
    for item in raw_ranks:
        if not isinstance(item, int) or isinstance(item, bool) or item <= 0:
            raise ValueError("plan_ranks must contain positive integer ranks")
        if item not in ranks:
            ranks.append(item)
    if len(ranks) > 3:
        raise ValueError("plan_ranks supports at most 3 parallel ranks")
    if len(ranks) == 1:
        single_args = {k: v for k, v in arguments.items() if k != "plan_ranks"}
        single_args["plan_rank"] = ranks[0]
        return _run_single_attack_rank(single_args)

    edit_plan = load_tool_result(arguments["edit_plan_ref"], "edit_planner")
    work_items: list[tuple[int, dict | None, str | None]] = []
    for rank in ranks:
        try:
            work_items.append((rank, _merge_rank_attack_args(edit_plan, rank, arguments), None))
        except Exception as exc:
            work_items.append((rank, None, f"{type(exc).__name__}: {exc}"))
    if all(child_args is None for _, child_args, _ in work_items):
        raise EditingError("editing_input_invalid", work_items[0][2] or "No valid plan_ranks in edit_plan_ref")

    parent_trace = trace()
    cancel_events = {rank: threading.Event() for rank, _, _ in work_items}
    grace_s = float(os.getenv("ADAGENT_TOOL05_GRACE_SECONDS", "150"))
    drain_s = float(os.getenv("ADAGENT_TOOL05_CANCEL_DRAIN_SECONDS", "8"))

    def _run_one(slot: int, rank: int, child_args: dict | None, init_err: str | None, cancel_ev: threading.Event) -> tuple[int, dict | None, dict | None, str | None]:
        if child_args is None:
            return rank, child_args, None, init_err
        with trace_context(**parent_trace):
            try:
                import inspect
                kwargs = {"session_suffix": f"_r{rank}"}
                sig_params = inspect.signature(_run_single_attack_rank).parameters
                if "key_slot" in sig_params:
                    kwargs["key_slot"] = slot
                if "cancel_event" in sig_params:
                    kwargs["cancel_event"] = cancel_ev
                res = _run_single_attack_rank(child_args, **kwargs)
                return rank, child_args, res, None
            except ProcessCancelled:
                return rank, child_args, {
                    "status": "early_harvested",
                    "reason": "Early-harvested after sibling rank completed within grace window.",
                }, None
            except Exception as exc:
                return rank, child_args, None, f"{type(exc).__name__}: {exc}"

    outcomes_by_rank: dict[int, tuple[int, dict | None, dict | None, str | None]] = {}
    pool = ThreadPoolExecutor(max_workers=min(3, len(work_items)))
    try:
        future_to_meta = {
            pool.submit(_run_one, slot, rank, cargs, ierr, cancel_events[rank]): (rank, cargs)
            for slot, (rank, cargs, ierr) in enumerate(work_items)
        }
        pending = set(future_to_meta.keys())
        first_completed_at: float | None = None

        while pending:
            done, pending = futures_wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
            for fut in done:
                outcome = fut.result()
                rank_val, _, res_val, _ = outcome
                outcomes_by_rank[rank_val] = outcome
                if (
                    res_val is not None
                    and res_val.get("status") == "completed"
                    and isinstance(res_val.get("simulation_input"), dict)
                    and first_completed_at is None
                ):
                    first_completed_at = time.monotonic()

            if pending and first_completed_at is not None and grace_s > 0:
                if (time.monotonic() - first_completed_at) >= grace_s:
                    for fut in pending:
                        r_pend, _ = future_to_meta[fut]
                        cancel_events[r_pend].set()
                    drained, still_pending = futures_wait(pending, timeout=max(0.1, drain_s))
                    for fut in drained:
                        outcome = fut.result()
                        outcomes_by_rank[outcome[0]] = outcome
                    for fut in still_pending:
                        r_pend, cargs_pend = future_to_meta[fut]
                        fut.cancel()
                        outcomes_by_rank[r_pend] = (
                            r_pend,
                            cargs_pend,
                            {
                                "status": "early_harvested",
                                "reason": "Early-harvested after sibling rank completed within grace window.",
                            },
                            None,
                        )
                    break
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    rank_outcomes = [outcomes_by_rank[rank] for rank, _, _ in work_items]

    batch_results: list[dict] = []
    batch_scenario_pkls: list[str] = []
    batch_asset_folders: list[str] = []
    completed_outputs: list[dict] = []
    refusal_outputs: list[dict] = []

    for rank, child_args, res, err in rank_outcomes:
        child_ref = (child_args or {}).get("scene_ref") if isinstance(child_args, dict) else None
        ref_scene_id = child_ref.get("scene_id") if isinstance(child_ref, dict) else None
        ref_scene_token = child_ref.get("scene_token") if isinstance(child_ref, dict) else None
        if res is None:
            batch_results.append({
                "rank": rank,
                "scene_id": ref_scene_id,
                "scene_token": ref_scene_token,
                "status": "error",
                "error": err,
            })
            continue
        status = res.get("status")
        sim = res.get("simulation_input") if isinstance(res.get("simulation_input"), dict) else None
        if status == "completed" and sim:
            pkl = str(Path(sim["scenario_data_folder_path"]) / sim["scenario_pkl_file_name"])
            assets = str(sim["asset_folder_path"])
            batch_scenario_pkls.append(pkl)
            batch_asset_folders.append(assets)
            completed_outputs.append(res)
            batch_results.append({
                "rank": rank,
                "scene_id": res.get("scene_id") or ref_scene_id,
                "scene_token": res.get("scene_token") or ref_scene_token,
                "status": "completed",
                "operation": res.get("operation"),
                "target_track": res.get("target_track"),
                "run_dir": res.get("run_dir"),
                "frozen_scene_path": res.get("frozen_scene_path"),
                "simulation_input": sim,
                "scenario_pkl": pkl,
            })
        elif status == "early_harvested":
            batch_results.append({
                "rank": rank,
                "scene_id": ref_scene_id,
                "scene_token": ref_scene_token,
                "status": "early_harvested",
                "reason": res.get("reason"),
            })
        else:
            refusal_outputs.append(res)
            batch_results.append({
                "rank": rank,
                "scene_id": res.get("scene_id") or ref_scene_id,
                "scene_token": res.get("scene_token") or ref_scene_token,
                "status": status or "unable_to_complete",
                "stop_reason": res.get("stop_reason"),
                "reason": res.get("reason"),
                "run_dir": res.get("run_dir"),
            })

    if completed_outputs:
        primary = dict(completed_outputs[0])
        primary["batch_results"] = batch_results
        primary["batch_scenario_pkls"] = batch_scenario_pkls
        primary["batch_asset_folders"] = batch_asset_folders
        early_ranks = [item["rank"] for item in batch_results if item.get("status") == "early_harvested"]
        if early_ranks:
            primary["early_harvested_ranks"] = early_ranks
        return primary
    if refusal_outputs:
        first_refusal = dict(refusal_outputs[0])
        detail = dict(first_refusal.get("detail") or {})
        detail["batch_results"] = batch_results
        first_refusal["detail"] = detail
        return first_refusal
    first_err = next((err for _, _, _, err in rank_outcomes if err), "All parallel editing ranks failed")
    raise EditingError("editing_execution_failed", first_err)

@runtime_task("scene_editing","ego_editing")
def run_ego_editing(arguments):
    result = _execute("ego_editing", arguments)
    try:
        from common.trajectory_memory import record_defense_episode
        btok = (
            result.get("scene_token")
            or ((arguments or {}).get("attack_result") or {}).get("scene_token")
            or ""
        )
        if btok:
            checks = result.get("checks") if isinstance(result.get("checks"), dict) else {}
            inner = checks.get("checks") if isinstance(checks.get("checks"), dict) else checks
            failed = [k for k, v in inner.items() if v == "failed"] if isinstance(inner, dict) else []
            record_defense_episode(
                base_scene_token=str(btok),
                run_id=Path(str(result.get("run_dir") or "")).name,
                accepted=(result.get("status") == "completed"),
                failed_checks=failed,
                stop_reason=result.get("stop_reason"),
                reason=result.get("reason"),
            )
    except Exception:
        pass
    return result
