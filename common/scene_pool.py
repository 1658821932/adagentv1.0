"""Audit edited policy rollouts and exclude verified base scenes from batch retrieval."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

EXCLUDE_ENV_VAR = "ADAGENT_EXCLUDE_SCENE_TOKENS_FILE"
PDM_THRESHOLD_ENV_VAR = "ADAGENT_PDM_FAILURE_THRESHOLD"
DEFAULT_PDM_FAILURE_THRESHOLD = 0.5


def get_pdm_failure_threshold(override: float | None = None) -> float:
    """Return configurable PDM failure threshold (default 0.5, overridable via ADAGENT_PDM_FAILURE_THRESHOLD)."""
    if override is not None:
        val = float(override)
        if not (0.0 < val <= 1.0):
            raise ValueError(f"pdm_threshold must be in (0, 1], got {val}")
        return val
    raw = (os.getenv(PDM_THRESHOLD_ENV_VAR) or "").strip()
    if raw:
        try:
            val = float(raw)
            if 0.0 < val <= 1.0:
                return val
        except ValueError:
            pass
    return DEFAULT_PDM_FAILURE_THRESHOLD


def normalize_scene_token(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    return text.split("-")[-1]


def load_excluded_scene_tokens(path: str | Path | None) -> list[str]:
    if not path:
        return []
    file_path = Path(path).resolve()
    if not file_path.is_file():
        return []
    raw = file_path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    tokens: list[Any] = []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            tokens = parsed
        elif isinstance(parsed, dict):
            for key in ("used_scene_tokens", "exclude_scene_tokens", "excluded_scene_tokens", "tokens"):
                val = parsed.get(key)
                if isinstance(val, list):
                    tokens = val
                    break
    except json.JSONDecodeError:
        tokens = [line.strip() for line in raw.splitlines() if line.strip() and not line.strip().startswith("#")]
    normalized = {tok for item in tokens if (tok := normalize_scene_token(item))}
    return sorted(normalized)


def record_used_scene_token(
    path: str | Path,
    scene_token: str,
    *,
    source_token: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> list[str]:
    """Atomically record a successfully used base scene token into the batch exclusion file."""
    token = normalize_scene_token(scene_token)
    if not token:
        raise ValueError("scene_token must be a non-empty string")
    file_path = Path(path).resolve()
    file_path.parent.mkdir(parents=True, exist_ok=True)

    lock_path = file_path.with_name(file_path.name + ".lock")
    lock_fd = None
    try:
        try:
            import fcntl
            lock_fd = open(lock_path, "a+", encoding="utf-8")
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
        except OSError:
            lock_fd = None

        existing_tokens = set(load_excluded_scene_tokens(file_path))
        records: list[dict[str, Any]] = []
        if file_path.is_file():
            try:
                parsed = json.loads(file_path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict) and isinstance(parsed.get("records"), list):
                    records = list(parsed["records"])
            except json.JSONDecodeError:
                pass

        existing_tokens.add(token)
        entry: dict[str, Any] = {"scene_token": token}
        if source_token:
            entry["source_token"] = str(source_token)
        if metadata:
            entry.update(metadata)
        records.append(entry)

        payload = {
            "used_scene_tokens": sorted(existing_tokens),
            "records": records,
        }
        tmp = file_path.with_name(f"{file_path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, file_path)
        return payload["used_scene_tokens"]
    finally:
        if lock_fd is not None:
            try:
                import fcntl
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            lock_fd.close()


def _extract_pdm_metrics(res: dict) -> dict:
    sub = res.get("pdm_subscores") or res.get("metrics") or {}
    if not isinstance(sub, dict):
        return {}
    if isinstance(sub.get("score"), (int, float)):
        return sub
    avg = sub.get("overall_average")
    if isinstance(avg, dict) and isinstance(avg.get("score"), (int, float)):
        return avg
    scenes = sub.get("scenes")
    if isinstance(scenes, dict):
        for v in scenes.values():
            if isinstance(v, dict) and isinstance(v.get("score"), (int, float)):
                return v
    return sub



def _read_source_failure_info(outputs: list[Path], *, before: Path) -> tuple[str, float | None]:
    """Read the latest successful source analysis preceding this evaluation."""
    for path in outputs:
        if _step_number(path.parent) >= _step_number(before):
            continue
        envelope = _read_step_object(path)
        if envelope.get("status") != "success":
            continue
        result = envelope["result"]
        failure = result.get("failure") or {}
        outcome = str(failure.get("outcome") or failure.get("violation_type") or "").strip().lower()
        v0 = ((result.get("kinematics") or {}).get("ego") or {}).get("speed_start_mps")
        return outcome, float(v0) if _finite_number(v0) else None
    return "", None


def _read_sim_ego_v0(res: dict) -> float | None:
    """Compute simulated ego t=0 speed (m/s) from ego_sim_frames_path if available."""
    sim_p = res.get("ego_sim_frames_path")
    if not sim_p:
        return None
    p = Path(str(sim_p))
    if not p.is_file():
        return None
    try:
        frs = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(frs, list) and len(frs) >= 2:
            m0, m1 = frs[0].get("ego2global"), frs[1].get("ego2global")
            t0, t1 = frs[0].get("timestamp"), frs[1].get("timestamp")
            if m0 and m1 and t0 is not None and t1 is not None:
                dt = (float(t1) - float(t0)) / 1e6
                if dt > 0:
                    return round(math.hypot(float(m1[0][3]) - float(m0[0][3]), float(m1[1][3]) - float(m0[1][3])) / dt, 2)
    except Exception:
        return None
    return None


def _finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def audit_tool06_result(
    res: dict,
    *,
    src_outcome: str,
    src_v0: float | None,
    threshold: float,
    min_violation_step: int = 6,
) -> tuple[bool, list[str], dict]:
    """Strict hard-gate audit for a single Tool 06 policy_runner result."""
    sub = _extract_pdm_metrics(res)
    score = sub.get("score")
    nc = sub.get("no_at_fault_collisions")
    dac = sub.get("drivable_area_compliance")
    fvs = sub.get("first_violation_step")
    rep = res.get("rlft_data_report") or {}
    sim_v0 = _read_sim_ego_v0(res)

    failures: list[str] = []
    if not _finite_number(score) or not 0 <= score <= 1:
        failures.append("PDM score must be a finite number between 0 and 1")
    elif float(score) >= threshold:
        failures.append(f"PDM score {float(score):.4f} >= threshold {threshold}")

    if not _finite_number(fvs) or int(fvs) != fvs:
        failures.append(f"first_violation_step must be a finite integer (no real safety violation; NC={nc}, DAC={dac})")
    elif float(fvs) < min_violation_step:
        failures.append(f"early violation at step {float(fvs):.1f} < {min_violation_step} (must be >= {min_violation_step})")

    # Hard failure-mode fidelity check
    if "collision" in src_outcome:
        if not (_finite_number(nc) and 0 <= nc < 1):
            failures.append(
                f"failure-mode mismatch: source is collision (requires NC < 1.0), but rollout has NC={nc}, DAC={dac}"
            )
    elif any(w in src_outcome for w in ("road_departure", "offroad", "drivable", "departure")):
        if not (_finite_number(dac) and 0 <= dac < 1):
            failures.append(
                f"failure-mode mismatch: source is road_departure (requires DAC < 1.0), but rollout has NC={nc}, DAC={dac}"
            )

    else:
        failures.append(f"missing or unsupported source failure type: {src_outcome!r}")

    eligible = rep.get("eligible_scene_count") if isinstance(rep, dict) else None
    if not isinstance(rep, dict) or rep.get("status") != "ready" or type(eligible) is not int or eligible < 1:
        failures.append("RLFT data report must be ready with at least one eligible scene")

    if src_v0 is not None and src_v0 >= 3.0:
        if not _finite_number(sim_v0):
            failures.append("missing valid simulated ego speed for source speed comparison")
        elif sim_v0 < 0.4 * src_v0 or sim_v0 > 2.2 * src_v0:
            failures.append(
                f"speed distortion too large: source ego v0={src_v0:.2f} m/s vs rollout sim_v0={sim_v0:.2f} m/s (keep within 0.4x..2.2x)"
            )

    info = {
        "pdm_score": float(score) if _finite_number(score) else None,
        "nc": nc,
        "dac": dac,
        "first_violation_step": float(fvs) if _finite_number(fvs) else None,
        "src_outcome": src_outcome,
        "src_v0": src_v0,
        "sim_v0": sim_v0,
        "rlft_status": rep.get("status") if isinstance(rep, dict) else None,
    }
    return (len(failures) == 0), failures, info


def _read_step_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _completed_edit_token(result: dict) -> str | None:
    if result.get("status") != "completed":
        return None
    return normalize_scene_token(result.get("scene_token"))


def _evaluated_edit(
    edit_outputs: list[Path], inputs: dict, *, before: Path
) -> tuple[str | None, Path | None]:
    if inputs.get("batch_scenario_pkls"):
        return None, None

    ref = inputs.get("attack_result")
    direct_ref = None
    edit = None
    if isinstance(ref, str):
        from common.artifacts import load_tool_result

        edit = load_tool_result(ref, "attack_vehicle_editor")
        direct_ref = Path(ref).expanduser().resolve()
    elif isinstance(ref, dict) and "result" in ref:
        if ref.get("tool") != "attack_vehicle_editor" or ref.get("status") != "success":
            raise ValueError("Expected a successful Tool 05 result envelope")
        edit = ref["result"]
    elif ref is not None:
        edit = ref

    if ref is not None:
        if not isinstance(edit, dict):
            raise ValueError("Expected a Tool 05 result object")
        simulation = edit.get("simulation_input") or {}
        for field in ("scenario_data_folder_path", "scenario_pkl_file_name"):
            if inputs.get(field) and inputs[field] != simulation.get(field):
                return None, None
        if direct_ref is not None:
            return _completed_edit_token(edit), direct_ref
        folder, name = (simulation.get(k) for k in ("scenario_data_folder_path", "scenario_pkl_file_name"))
    else:
        folder, name = (inputs.get(k) for k in ("scenario_data_folder_path", "scenario_pkl_file_name"))
    if not folder or not name:
        return _completed_edit_token(edit) if edit is not None else None, None

    scenario = (Path(folder) / name).resolve()
    matches = []
    for output in edit_outputs:
        if _step_number(output.parent) >= _step_number(before):
            continue
        envelope = _read_step_object(output)
        result = envelope.get("result")
        if envelope.get("status") != "success" or not isinstance(result, dict):
            continue
        simulation = result.get("simulation_input") or {}
        edit_folder = simulation.get("scenario_data_folder_path")
        edit_name = simulation.get("scenario_pkl_file_name")
        if edit_folder and edit_name and (Path(edit_folder) / edit_name).resolve() == scenario:
            token = _completed_edit_token(result)
            if token and (edit is None or result == edit):
                matches.append((token, output))
    tokens = {token for token, _ in matches}
    token = next(iter(tokens)) if len(tokens) == 1 else None
    if edit is not None:
        token = _completed_edit_token(edit)
    return token, matches[0][1] if len(matches) == 1 else None


def _step_number(path: Path) -> int:
    return int(path.name.split("_", 2)[1])


def _tool_outputs(run_dir: Path, tool: str, inherited: list[dict]) -> list[Path]:
    outputs = set((run_dir / "tools").glob(f"step_*_{tool}/output.json"))
    outputs.update(Path(entry["result_ref"]) for entry in inherited
                   if entry.get("tool") == tool and entry.get("result_ref"))
    return sorted(outputs, key=lambda path: _step_number(path.parent), reverse=True)


def audit_run_for_finish(
    run_dir: str | Path,
    *,
    pdm_threshold: float | None = None,
    min_violation_step: int = 6,
    policy_result_ref: str | Path | None = None,
) -> dict[str, Any]:
    """Audit the specified rollout, or find a passing edited rollout in the run."""
    threshold = get_pdm_failure_threshold(pdm_threshold)
    run_dir = Path(run_dir)
    initial = run_dir / "initial_state.json"
    inherited = _read_step_object(initial).get("history", []) if initial.is_file() else []
    source_outputs = _tool_outputs(run_dir, "failure_analyzer", inherited)
    edit_outputs = _tool_outputs(run_dir, "attack_vehicle_editor", inherited)
    outputs = ([Path(policy_result_ref)] if policy_result_ref is not None else
               _tool_outputs(run_dir, "policy_runner", inherited))
    latest_reasons: list[str] = []
    latest_info: dict = {}
    for output in outputs:
        envelope = _read_step_object(output)
        if envelope.get("status") != "success":
            continue
        inputs = _read_step_object(output.with_name("input.json"))
        if inputs.get("base_scene_ref") and not (inputs.get("attack_result") or inputs.get("scenario_data_folder_path")):
            continue
        res = envelope.get("result")
        if not isinstance(res, dict):
            raise ValueError(f"Expected Tool 06 result object: {output}")
        src_outcome, src_v0 = _read_source_failure_info(source_outputs, before=output.parent)
        ok, reasons, info = audit_tool06_result(
            res, src_outcome=src_outcome, src_v0=src_v0,
            threshold=threshold, min_violation_step=min_violation_step,
        )
        info["policy_result_ref"] = str(output)
        base_token, edit_ref = _evaluated_edit(edit_outputs, inputs, before=output.parent)
        if base_token:
            info["base_token"] = base_token
        if edit_ref is not None:
            info["edit_result_ref"] = str(edit_ref)
        if ok:
            if base_token:
                return {"passed": True, "reasons": [], "info": info}
            reasons = ["Tool 06 result cannot be linked to the evaluated Tool 05 scene"]
        if not latest_reasons:
            latest_reasons, latest_info = reasons, info
    return {
        "passed": False,
        "reasons": latest_reasons or ["no successful edited policy_runner rollout"],
        "info": latest_info,
    }


def extract_succeeded_base_scene_token(
    run_dir: str | Path, *, max_pdm_score: float | None = None, min_violation_step: int = 6
) -> str | None:
    """Return the base scene identified by a passing Tool 06 rollout."""
    audit = audit_run_for_finish(run_dir, pdm_threshold=max_pdm_score, min_violation_step=min_violation_step)
    return audit["info"]["base_token"] if audit["passed"] else None


def record_run_if_configured(run_dir: str | Path, *, run_id: str | None = None) -> str | None:
    """If ADAGENT_EXCLUDE_SCENE_TOKENS_FILE is set and run produced a verified failure scene, record its base token."""
    pool_path = (os.getenv(EXCLUDE_ENV_VAR) or "").strip()
    if not pool_path:
        return None
    base_token = extract_succeeded_base_scene_token(run_dir)
    if not base_token:
        return None
    meta = {"run_dir": str(Path(run_dir).resolve())}
    if run_id:
        meta["run_id"] = str(run_id)
    record_used_scene_token(pool_path, base_token, metadata=meta)
    return base_token


def classify_run_result(
    run_dir: str | Path,
    *,
    pdm_threshold: float | None = None,
    min_violation_step: int = 6,
) -> dict[str, Any]:
    """Classify a completed/terminated agent run into the 3-bucket batch strategy.

    - class_1_success: Tool 06 produced PDM < pdm_threshold AND first_violation_step >= min_violation_step.
    - class_2_retry_speed: Tool 06 produced a valid numeric PDM score, but PDM >= pdm_threshold (or violated too early < min_violation_step).
    - class_3_no_result: No valid Tool 06 score (e.g. Tool 05 timed out >15m, unable_to_complete, or upstream error).
    """
    threshold = get_pdm_failure_threshold(pdm_threshold)
    rdir = Path(run_dir)
    tools_dir = rdir / "tools"
    if not tools_dir.is_dir():
        return {
            "bucket": "class_3_no_result",
            "pdm_score": None,
            "first_violation_step": None,
            "base_scene_token": None,
            "tool05_status": None,
            "threshold": threshold,
            "reason": "no_tools_output",
        }

    # Inspect latest Tool 05 status and base scene token
    tool05_status = None
    last_base_token = None
    for step_dir in reversed(sorted(tools_dir.glob("step_*_attack_vehicle_editor"))):
        out_p = step_dir / "output.json"
        if out_p.is_file():
            try:
                out = json.loads(out_p.read_text(encoding="utf-8"))
                if out.get("status") == "success":
                    tool05_status = str((out.get("result") or {}).get("status") or "unknown")
                else:
                    err = out.get("error") or {}
                    err_msg = str(err.get("message") or err.get("type") or out.get("status") or "error")
                    tool05_status = "timeout" if "timeout" in err_msg.lower() else "error"
            except (OSError, json.JSONDecodeError):
                tool05_status = "error"
        in_p = step_dir / "input.json"
        if in_p.is_file():
            try:
                inp = json.loads(in_p.read_text(encoding="utf-8"))
                ref = inp.get("scene_ref")
                if isinstance(ref, dict):
                    last_base_token = normalize_scene_token(ref.get("scene_token") or ref.get("scene_id"))
            except (OSError, json.JSONDecodeError):
                pass
        break

    audit = audit_run_for_finish(rdir, pdm_threshold=threshold, min_violation_step=min_violation_step)
    info = audit["info"]
    score = info.get("pdm_score")
    if audit["passed"]:
        return {
            "bucket": "class_1_success",
            "pdm_score": score,
            "first_violation_step": info["first_violation_step"],
            "base_scene_token": info["base_token"],
            "tool05_status": "completed",
            "threshold": threshold,
            "reason": f"pdm={score:.4f} < {threshold} (mode={info['src_outcome']}, RL-ready)",
        }
    if score is not None:
        return {
            "bucket": "class_2_retry_speed",
            "pdm_score": score,
            "first_violation_step": info["first_violation_step"],
            "base_scene_token": None,
            "tool05_status": tool05_status,
            "threshold": threshold,
            "reason": "; ".join(audit["reasons"]),
        }

    return {
        "bucket": "class_3_no_result",
        "pdm_score": None,
        "first_violation_step": None,
        "base_scene_token": last_base_token,
        "tool05_status": tool05_status,
        "threshold": threshold,
        "reason": f"no_tool06_score (tool05_status={tool05_status})",
    }
