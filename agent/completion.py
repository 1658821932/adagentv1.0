"""Explicit completion targets and their authoritative artifacts."""

from pathlib import Path

from common.artifacts import load_tool_result
from common.scene_pool import audit_run_for_finish


TARGETS = {
    "analysis": ("failure_analyzer", "a validated source failure analysis"),
    "retrieval": ("video_retriever", "a retrieved video and its bound scene"),
    "closed_loop": ("policy_runner", "an edited scene that passes the closed-loop audit"),
    "training": ("policy_trainer", "a trained checkpoint with finite losses and updated parameters"),
}


def require_target(target: str | None) -> str:
    if not isinstance(target, str) or target not in TARGETS:
        raise ValueError(f"completion_target must be explicitly set to one of: {', '.join(TARGETS)}")
    return target


def _artifact_file(value: str | None) -> bool:
    if not value:
        return False
    path = Path(value)
    return path.is_file() and path.stat().st_size > 0


def completion_reasons(target: str, state, run_dir: Path) -> list[str]:
    if target == "closed_loop":
        return audit_run_for_finish(run_dir)["reasons"]

    tool, artifact = TARGETS[target]
    latest = next((entry for entry in reversed(state.history) if entry.get("tool") == tool), None)
    if latest is None or latest["result"].get("status") != "success":
        return [f"{tool} must produce {artifact}"]
    ref = latest.get("result_ref")
    if not ref:
        return [f"{tool} result is missing its artifact reference"]
    result = load_tool_result(ref, tool)

    if target == "analysis":
        from tools.tool01_failure_analyzer.schemas import Output

        analysis = Output.model_validate(result)
        if (not analysis.token.strip() or analysis.violation_step < 0
                or analysis.failure.get("outcome") not in {"collision", "road_departure"}
                or not analysis.kinematics.get("ego")):
            return ["failure analysis requires a scene token, a violation and ego kinematics"]
    elif target == "retrieval":
        from tools.tool03_video_retriever.schemas import Output

        retrieval = Output.model_validate(result)
        scene = retrieval.scene_ref
        if scene is None or not _artifact_file(retrieval.video_path):
            return ["retrieval requires a bound scene and a nonempty video"]
        if not all(_artifact_file(path) for path in (scene.manifest_path, scene.frames_path, scene.cameras_path)):
            return ["retrieved scene is missing its manifest, frames or camera metadata"]
    else:
        from tools.tool08_policy_trainer.schemas import Output

        training = Output.model_validate(result)
        audit = training.training_audit
        if not _artifact_file(training.checkpoint):
            return ["training checkpoint is missing or empty"]
        updated = audit.get("changed_parameter_count") if audit else None
        if not audit or audit.get("finite_losses") is not True or type(updated) is not int or updated <= 0:
            return ["training audit must confirm finite losses and updated parameters"]
    return []
