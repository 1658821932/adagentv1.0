"""Unified memory write & backfill hooks for M1 (SceneMemory) and M2 (StrategyMemory)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from common.scene_pool import audit_run_for_finish
from memory.scene_memory import SceneMemory, is_scene_memory_enabled
from memory.strategy_memory import StrategyMemory, is_strategy_memory_enabled


def build_tool02_query_text(t02_result: dict[str, Any]) -> str:
    """Build fine-grained scenario query text from Tool 02 output (minimal_script + failure_process + interaction_intent)."""
    fc = t02_result.get("failure_context") or {}
    parts: list[str] = []
    ms = str(t02_result.get("minimal_script") or "").strip()
    fp = str(fc.get("failure_process") or "").strip()
    cands = t02_result.get("candidates") or []
    intent0 = str((cands[0] or {}).get("interaction_intent") or "").strip() if cands and isinstance(cands[0], dict) else ""
    if ms:
        parts.append(ms)
    if intent0 and intent0 not in ms:
        parts.append(intent0)
    if fp:
        parts.append(fp)
    return " | ".join(parts)[:600]


def _extract_strategy_from_t05(t05_dir: Path) -> tuple[str, str]:
    """Extract canonical strategy string and rich trace summary (for fine-grained card distillation) from Tool 05 step dir."""
    out_f = t05_dir / "output.json"
    inp_f = t05_dir / "input.json"
    used: list[str] = []
    notes: list[str] = []

    if inp_f.is_file():
        inp = json.loads(inp_f.read_text(encoding="utf-8"))
        goal = str(inp.get("autonomous_goal") or inp.get("edit_goal") or "").strip()
        if goal:
            notes.append(f"goal: {goal[:220]}")
        for k in ("ego_edit_intent", "attack_intent"):
            v = str(inp.get(k) or "").strip()
            if v:
                notes.append(f"{k}: {v[:140]}")

    if out_f.is_file():
        d = json.loads(out_f.read_text(encoding="utf-8"))
        trace = (d.get("meta") or {}).get("trace") or []
        for tr in trace:
            tl = tr.get("tool")
            args = tr.get("args") or {}
            res = tr.get("result") or {}
            if tl == "delete_vehicles" and res.get("status") == "ok":
                if "delete" not in used:
                    used.append("delete")
                cnt = len(args.get("track_tokens") or [])
                notes.append(f"delete_vehicles(n={cnt}, reason={str(args.get('reason') or '')[:80]})")
            elif tl == "edit_ego" and res.get("status") == "ok":
                if "edit_ego" not in used:
                    used.append("edit_ego")
                notes.append(f"edit_ego(goal={str(args.get('edit_goal') or args.get('intent') or '')[:100]})")
            elif tl == "add_attack_vehicle" and res.get("status") == "ok":
                man = args.get("attack_maneuver") or ""
                tag = f"add_attack({man})" if man else "add_attack"
                if tag not in used:
                    used.append(tag)
                notes.append(f"add_attack(maneuver={man}, goal={str(args.get('attack_goal') or args.get('intent') or '')[:100]})")
            if res.get("status") in ("error", "unable_to_complete"):
                notes.append(f"{tl} failed: {str(res.get('reason') or res.get('error') or '')[:140]}")
            elif tl == "verify_attack":
                notes.append(
                    f"verify: pdm={res.get('pdm_score')}, nc={res.get('no_at_fault_collisions')}, "
                    f"dac={res.get('drivable_area_compliance')}, fvs={res.get('first_violation_step')}"
                )
    if not used and inp_f.is_file():
        if inp.get("delete_vehicle_tracks"):
            used.append("delete")
        if inp.get("edit_ego"):
            used.append("edit_ego")
        if inp.get("add_attack_vehicle"):
            man = inp.get("attack_maneuver") or ""
            used.append(f"add_attack({man})" if man else "add_attack")
    return ("+".join(used) if used else "none"), "; ".join(notes[-6:])


def record_run_to_memory(
    run_dir: Path | str,
    *,
    llm_client: Any = None,
    round_id: str = "live",
    store_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Automatically extract M1 (scene) and M2 (fine-grained strategy card) records from a finished agent run_dir."""
    scene_enabled = is_scene_memory_enabled()
    strategy_enabled = is_strategy_memory_enabled()
    if not (scene_enabled or strategy_enabled):
        return {"recorded": False, "reason": "memory_disabled"}

    audit = audit_run_for_finish(run_dir)
    info = audit["info"]
    edit_ref = info.get("edit_result_ref")
    base_token = info.get("base_token")
    if not edit_ref or not base_token:
        return {"recorded": False, "reason": "no_linked_evaluated_edit"}

    edit_dir = Path(edit_ref).parent
    edit_run = edit_dir.parents[1]
    src_token = ""
    failure_driver = ""
    scenario_query = ""
    initial = edit_run / "initial_state.json"
    inherited = json.loads(initial.read_text(encoding="utf-8")).get("history", []) if initial.is_file() else []
    tool_paths = {Path(x["result_ref"]) for x in inherited if x.get("result_ref")}
    tool_paths.update((edit_run / "tools").glob("step_*/output.json"))
    for path in sorted(tool_paths, key=lambda p: int(p.parent.name.split("_", 2)[1])):
        name = path.parent.name
        if int(name.split("_", 2)[1]) >= int(edit_dir.name.split("_", 2)[1]):
            break
        if not name.endswith(("_failure_analyzer", "_scene_instance_generator")):
            continue
        envelope = json.loads(path.read_text(encoding="utf-8"))
        if envelope.get("status") != "success":
            continue
        result = envelope["result"]
        if name.endswith("_failure_analyzer"):
            src_token = str(result.get("token") or (result.get("source") or {}).get("token") or "")
        else:
            failure_driver = str((result.get("failure_context") or {}).get("failure_driver") or "")
            scenario_query = build_tool02_query_text(result)

    exec_success = audit["passed"]
    audit_reason = "; ".join(audit["reasons"])
    out: dict[str, Any] = {
        "recorded": True,
        "src_token": src_token,
        "base_token": base_token,
        "failure_driver": failure_driver,
        "exec_success": exec_success,
        "edit_result_ref": str(edit_ref),
    }

    pattern = ""
    if strategy_enabled:
        if not src_token or not failure_driver or not scenario_query:
            raise ValueError(f"Incomplete Tool 01/02 evidence for evaluated edit: {edit_ref}")
        if llm_client is None:
            raise ValueError("Strategy memory requires a distillation client")
        strategy, trace_summary = _extract_strategy_from_t05(edit_dir)
        stm = StrategyMemory(store_dir=store_dir)
        distilled = stm.distill_card_with_llm(
            failure_driver=failure_driver,
            scenario_query=scenario_query,
            strategy=strategy,
            exec_success=exec_success,
            trace_summary=f"{trace_summary}; audit_ok={exec_success}; audit_reason={audit_reason[:220]}",
            llm_client=llm_client,
        )
        if distilled is None:
            raise ValueError(f"Invalid strategy distillation response for evaluated edit: {edit_ref}")
        pattern = distilled["scenario_pattern"]
        stm.record_strategy_attempt(
            failure_driver=failure_driver,
            strategy=strategy,
            exec_success=exec_success,
            event=distilled["event"],
            scenario_pattern=pattern,
            action_recipe=distilled["action_recipe"],
            scenario_query=scenario_query,
            src_token=src_token,
            base_token=base_token,
            insight=distilled["insight"],
            round_id=round_id,
        )
        out.update(strategy_memory_updated=True, strategy=strategy, scenario_pattern=pattern)

    if scene_enabled:
        SceneMemory(store_dir=store_dir).record_exec(
            base_token=base_token,
            exec_success=exec_success,
            failure_driver=failure_driver,
            scenario_pattern=pattern,
            src_token=src_token,
            note=None if exec_success else audit_reason[:140],
            round_id=round_id,
        )
        out["scene_memory_updated"] = True

    return out
