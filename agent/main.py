"""
Agent execution entry.

This module connects runtime configuration, the LLM orchestrator, Tool
executor, Agent state and structured run logger. It implements the minimal
Agent loop:

Task -> LLM decision -> Tool execution -> State update -> Next decision
"""

from typing import Any, Dict, Optional

from mcp_servers.runtime import trace_context
from agent import prewarm
from agent.completion import TARGETS, completion_reasons, require_target
from agent.config import AgentConfig
from agent.executor import ToolExecutor
from agent.logger import RunLogger
import json
import os
from pathlib import Path
from agent.context import extract_step_images, format_tool_result
from agent.orchestrator import Orchestrator
from agent.session import SessionManager
from agent.state import AgentState
from agent.continuation import recover
from mcp_servers.scene_editing.core.adversarial.llm_request_policy import effective_reasoning_effort



def _extract_target_base_token(tool_name: str, arguments: dict) -> str | None:
    """Extract the target base scene token before invoking edit_planner or attack_vehicle_editor."""
    from common.scene_pool import normalize_scene_token

    if not isinstance(arguments, dict):
        return None
    if tool_name == "edit_planner":
        explicit_tok = normalize_scene_token(arguments.get("scene_token"))
        if explicit_tok:
            return explicit_tok
        ret = arguments.get("retrieval_result")
        if isinstance(ret, str):
            p = Path(ret).expanduser()
            if p.is_file():
                try:
                    raw = json.loads(p.read_text(encoding="utf-8"))
                    ret = raw.get("result") if isinstance(raw.get("result"), dict) else raw
                except (OSError, json.JSONDecodeError):
                    ret = None
        if isinstance(ret, dict):
            if isinstance(ret.get("result_ref"), str) and "scene_ref" not in ret:
                p = Path(ret["result_ref"]).expanduser()
                if p.is_file():
                    try:
                        raw = json.loads(p.read_text(encoding="utf-8"))
                        ret = raw.get("result") if isinstance(raw.get("result"), dict) else raw
                    except (OSError, json.JSONDecodeError):
                        ret = {}
            elif isinstance(ret.get("result"), dict):
                ret = ret["result"]
            sref = ret.get("scene_ref") if isinstance(ret, dict) else None
            if isinstance(sref, dict):
                return normalize_scene_token(sref.get("scene_token") or sref.get("scene_id"))
        return None

    if tool_name == "attack_vehicle_editor":
        sref = arguments.get("scene_ref")
        if isinstance(sref, dict):
            tok = normalize_scene_token(sref.get("scene_token") or sref.get("scene_id"))
            if tok:
                return tok
        ref = arguments.get("attack_input_ref")
        if isinstance(ref, str):
            p = Path(ref).expanduser()
            if p.is_file():
                try:
                    raw = json.loads(p.read_text(encoding="utf-8"))
                    res = raw.get("result") if isinstance(raw.get("result"), dict) else raw
                    if isinstance(res, dict):
                        tok = normalize_scene_token(res.get("scene_token") or res.get("scene_id"))
                        if tok:
                            return tok
                        ai = res.get("attack_input") or {}
                        if isinstance(ai, dict) and isinstance(ai.get("scene_ref"), dict):
                            return normalize_scene_token(ai["scene_ref"].get("scene_token") or ai["scene_ref"].get("scene_id"))
                except (OSError, json.JSONDecodeError):
                    pass
    return None


class Agent:
    """Minimal autonomous driving data generation agent runtime."""

    def __init__(self, config: Optional[AgentConfig] = None):
        self.config = config or AgentConfig.load()
        self.orchestrator = Orchestrator(
            decision_correction_attempts=(
                self.config.decision_correction_attempts
            )
        )
        self.executor = ToolExecutor(
            tool_modes=self.config.tool_modes
        )
        self.state = None
        self.logger = None
        self.session = None

    def run(
        self,
        task: str,
        max_steps: Optional[int] = None,
        *, resume_from: Optional[str] = None, completion_target: str | None = None,
    ) -> Dict[str, Any]:
        """Execute until completion, explicit stop, or the global step limit."""

        run_max_steps = (
            self.config.max_steps
            if max_steps is None
            else max_steps
        )
        if (
            not isinstance(run_max_steps, int)
            or isinstance(run_max_steps, bool)
            or run_max_steps <= 0
        ):
            raise ValueError("max_steps must be a positive integer")

        pending = None
        lineage = None
        if resume_from is not None:
            self.state, lineage, pending = recover(
                self.config.logs_root, resume_from, task, completion_target=completion_target
            )
        else:
            self.state = AgentState(task, completion_target=require_target(completion_target))
        target = self.state.completion_target
        # Validate the parent before starting any background preparation.
        prewarm.start()
        first_step = self.state.current_step + 1 if resume_from else 0
        self.logger = RunLogger(
            task=task,
            max_steps=run_max_steps,
            llm_model=self.orchestrator.llm_client.model,
            llm_base_url=self.orchestrator.llm_client.base_url,
            tool_modes=self.config.tool_modes,
            llm_reasoning_effort=effective_reasoning_effort(getattr(self.orchestrator.llm_client, 'request_profile', {})),
            logs_root=self.config.logs_root,
            lineage=lineage,
            completion_target=target,
        )

        self.state.execution_scope = self.state.execution_scope or self.logger.run_id
        self.executor.scope = self.state.execution_scope
        self.logger._write_json(self.logger.run_dir/'initial_state.json', self.state.to_dict())
        self.logger.save_state(self.state.to_dict())

        self.session = SessionManager(self.logger.run_dir / "session.jsonl")
        if resume_from is not None:
            self.session.append_user(
                "Prior conversation checkpoint:\n"
                + json.dumps(self.state.to_orchestrator_dict(), ensure_ascii=False)
            )
        self.session.append_user(task)
        # 将模型流式输出接到当前运行的日志，供控制台实时展示思考过程
        try:
            self.orchestrator.llm_client.on_delta = self.logger.thinking_delta
        except Exception:
            pass

        print("=" * 60)
        print("Agent Start")
        print("Task:")
        print(task)
        print("Logs:")
        print(self.logger.run_dir)
        print("=" * 60)

        try:
            for step in range(first_step, first_step + run_max_steps):
                self.state.set_step(step)

                print(f"\n===== Agent Step {step} =====")

                recovering = pending is not None
                call_id = f"call_step_{step:02d}"
                assistant_msg = None
                if recovering:
                    arguments = dict(pending['arguments'])
                    control = arguments.pop('_execution', {})
                    job_id = control.get('job_id') or (self.state.pending_job or {}).get('job_id')
                    if job_id is None:
                        job_id = self.executor.jobs.lookup(pending['tool_name'],
                            self.executor.tool_modes[pending['tool_name']], arguments, self.executor.scope)
                    if job_id is None:
                        raise RuntimeError('Unfinished parent call has no persistent job; refusing to repeat it automatically. '
                                           'Inspect the parent logs before explicitly retrying this tool.')
                    arguments['_execution'] = dict(job_id=job_id)
                    decision = dict(action='call_tool', tool_name=pending['tool_name'], arguments=arguments,
                                    reason='Reconnect to the previously submitted tool job and recover its real result.')
                    assistant_msg = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": pending['tool_name'],
                                "arguments": json.dumps({"arguments": arguments, "reason": decision["reason"]}, ensure_ascii=False),
                            },
                        }],
                    }
                    pending = None
                else:
                    self.logger.open_thinking(step)
                    try:
                        with trace_context(agent_run_id=self.logger.run_id,
                                           agent_log_dir=str(self.logger.run_dir.resolve()),
                                           stage='main_agent', step=step):
                            decision, assistant_msg, call_id = self.orchestrator.decide_turn(
                                self.session,
                                step=step,
                                completion_target=target,
                            )
                    finally:
                        self.logger.close_thinking()
                if assistant_msg is not None:
                    self.session.append_assistant(
                        assistant_msg,
                        usage=None if recovering else getattr(self.orchestrator.llm_client, "last_usage", None),
                        step=step,
                    )

                print("LLM Decision:")
                print(decision)

                self.state.add_decision(
                    step,
                    decision,
                )
                self.logger.log_decision(
                    step,
                    decision,
                    request_meta={"recovered_pending_job": True} if recovering else {
                        "metrics":getattr(self.orchestrator.llm_client,"last_request_metrics",{}),
                        "usage":getattr(self.orchestrator.llm_client,"last_usage",None),
                    },
                )

                if decision.get("action") == "finish":
                    if self.state.background_jobs:
                        err_msg = 'Collect the existing background jobs before finishing; use their job_id without retry.'
                        self.state.error = err_msg
                        self.session.append_tool_result(
                            tool_call_id=call_id or f"call_step_{step:02d}",
                            tool_name="finish",
                            content=json.dumps({"status": "error", "message": err_msg, "background_jobs": self.state.background_jobs}, ensure_ascii=False),
                            is_error=True,
                            step=step,
                        )
                        self.logger.save_state(self.state.to_dict())
                        continue
                    reasons = completion_reasons(target, self.state, self.logger.run_dir)
                    if reasons:
                        err_msg = f"FINISH_REJECTED ({target}): {'; '.join(reasons)}"
                        print(err_msg)
                        self.state.error = err_msg
                        self.session.append_tool_result(
                            tool_call_id=call_id or f"call_step_{step:02d}",
                            tool_name="finish",
                            content=json.dumps({"status": "error", "message": err_msg, "reasons": reasons}, ensure_ascii=False),
                            is_error=True,
                            step=step,
                        )
                        self.logger.save_state(self.state.to_dict())
                        continue
                    if target == "closed_loop":
                        from common.scene_pool import record_run_if_configured

                        recorded = record_run_if_configured(self.logger.run_dir, run_id=self.logger.run_id)
                        if recorded:
                            print(f"Recorded used base scene token to exclusion pool: {recorded}")
                        from memory.hooks import record_run_to_memory

                        record_run_to_memory(self.logger.run_dir, llm_client=self.orchestrator.llm_client)
                    self.state.mark_finished()
                    final_state = self.state.to_dict()
                    self.logger.finalize(final_state)
                    print("Agent finished.")
                    return final_state

                if decision.get("action") == "stop":
                    if target == "closed_loop":
                        from memory.hooks import record_run_to_memory

                        record_run_to_memory(self.logger.run_dir, llm_client=self.orchestrator.llm_client)
                    self.state.mark_error(decision["reason"])
                    final_state = self.state.to_dict()
                    self.logger.finalize(final_state)
                    print("Agent stopped without completing the task.")
                    return final_state

                if decision.get("action") != "call_tool":
                    self.state.mark_error(decision)
                    final_state = self.state.to_dict()
                    self.logger.finalize(final_state)
                    print("Invalid action returned by LLM.")
                    return final_state

                tool_name = decision.get("tool_name")
                arguments = decision.get("arguments", {})

                self.state.set_stage_from_tool(tool_name)

                print("Executing Tool:")
                print(tool_name)
                print("Arguments:")
                print(arguments)

                self.logger.start_tool_call(
                    step,
                    tool_name,
                    arguments,
                )
                self.logger.save_state(self.state.to_dict())

                claim_conflict = None
                if tool_name in ("edit_planner", "attack_vehicle_editor"):
                    from common.scene_pool import EXCLUDE_ENV_VAR, claim_scene_token
                    _pool_path = (os.getenv(EXCLUDE_ENV_VAR) or "").strip()
                    _target_tok = _extract_target_base_token(tool_name, arguments) if _pool_path else None
                    if _pool_path and _target_tok:
                        _ok_claim, _claim_reason = claim_scene_token(
                            _pool_path, _target_tok, owner_pid=os.getpid(), run_id=self.logger.run_id
                        )
                        if not _ok_claim:
                            claim_conflict = (_target_tok, _claim_reason)

                try:
                    if claim_conflict is not None:
                        _tok_c, _reason_c = claim_conflict
                        result = {
                            "status": "error",
                            "tool": tool_name,
                            "error": {
                                "type": "base_scene_already_claimed",
                                "scene_token": _tok_c,
                                "reason": _reason_c,
                                "message": (
                                    f"Base scene {_tok_c} is unavailable ({_reason_c}) in the shared batch pool. "
                                    f"Call video_retriever (tool03) again to retrieve a different unused base scene."
                                ),
                            },
                        }
                    else:
                        with trace_context(agent_run_id=self.logger.run_id,
                                           agent_log_dir=str(self.logger.run_dir.resolve()),
                                           step=step, stage=tool_name,
                                           parent_run_id=self.logger.run_id,
                                           tool_call_id=f"{self.logger.run_id}:step_{step:02d}:{tool_name}"):
                            result = self.executor.execute(tool_name, arguments)
                except Exception as exc:
                    self.logger.log_tool_error(
                        step,
                        tool_name,
                        exc,
                    )
                    raise

                background=arguments.get('_execution',{}).get('background',False)
                while (result.get("status") == "running" and not background
                       and (result.get('job') or {}).get('state') != 'orphaned'):
                    self.state.pending_job = result["job"]
                    self.logger.save_state(self.state.to_dict())
                    print("Tool still running; waiting for existing job:", result["job"]["job_id"])
                    result = self.executor.query(
                        result["job"]["job_id"],
                        wait_timeout=self.executor.execution_timeout,
                    )
                orphaned = (result.get('job') or {}).get('state') == 'orphaned'
                if orphaned:
                    job = result['job']
                    message = f"Tool job {job['job_id']} lost its worker; a registered child remains. "
                    message += "Inspect the saved job before retrying."
                    result = dict(result, status='error', error=dict(type='job_orphaned', message=message))
                self.state.pending_job = None
                job_id = (result.get('job') or {}).get('job_id')
                if job_id:
                    requested_job_id = arguments.get('_execution', {}).get('job_id')
                    if requested_job_id and requested_job_id != job_id:
                        self.state.background_jobs.pop(requested_job_id, None)
                    if result.get('status') == 'running':
                        self.state.background_jobs[job_id] = dict(tool_name=tool_name, job_id=job_id,
                            arguments={k: v for k, v in arguments.items() if k != '_execution'})
                    else:
                        self.state.background_jobs.pop(job_id, None)

                if tool_name == "edit_planner" and isinstance(result, dict) and result.get("status") == "success":
                    _pool_p2 = (os.getenv("ADAGENT_EXCLUDE_SCENE_TOKENS_FILE") or "").strip()
                    if _pool_p2:
                        from common.scene_pool import claim_scene_token as _claim_post, normalize_scene_token as _norm_tok
                        _r_inner = result.get("result") if isinstance(result.get("result"), dict) else {}
                        _r_sref = _r_inner.get("scene_ref") if isinstance(_r_inner.get("scene_ref"), dict) else {}
                        _actual_tok = _norm_tok(_r_sref.get("scene_token") or _r_inner.get("scene_token"))
                        if _actual_tok:
                            _ok_post, _reason_post = _claim_post(
                                _pool_p2, _actual_tok, owner_pid=os.getpid(), run_id=self.logger.run_id
                            )
                            if not _ok_post:
                                result = {
                                    "status": "error",
                                    "tool": tool_name,
                                    "error": {
                                        "type": "base_scene_already_claimed",
                                        "scene_token": _actual_tok,
                                        "reason": _reason_post,
                                        "message": f"Resolved base scene {_actual_tok} is unavailable ({_reason_post}); call video_retriever again.",
                                    },
                                }
                result_ref = self.logger.finish_tool_call(
                    step,
                    tool_name,
                    result,
                )

                print("Tool Result:")
                print(result)

                step_images = extract_step_images(tool_name, result)
                formatted_result = format_tool_result(tool_name, result, result_ref=result_ref)
                if target == "closed_loop" and tool_name == "policy_runner" and result.get("status") == "success" and not arguments.get("base_scene_ref"):
                    from common.scene_pool import audit_run_for_finish
                    audit = audit_run_for_finish(self.logger.run_dir, policy_result_ref=result_ref)
                    if audit["passed"]:
                        formatted_result += "\n[FIDELITY_GATE_AUDIT] PASSED (mode_match=True, vs>=6, solvable=True, speed_ok=True). You may call finish now."
                    else:
                        reasons = "; ".join(audit["reasons"])
                        formatted_result += f"\n[FIDELITY_GATE_AUDIT] NOT_PASSED: {reasons}. Do NOT call finish yet; self-correct to satisfy all gates."
                self.session.append_tool_result(
                    tool_call_id=call_id or f"call_step_{step:02d}",
                    tool_name=tool_name,
                    content=formatted_result,
                    is_error=(not isinstance(result, dict) or result.get("status") != "success"),
                    result_ref=result_ref,
                    images=step_images,
                    step=step,
                )
                if tool_name == "scene_instance_generator" and isinstance(result, dict) and result.get("status") == "success":
                    _t02_res = result.get("result") or {}
                    _fd = (_t02_res.get("failure_context") or {}).get("failure_driver")
                    if _fd:
                        from memory.hooks import build_tool02_query_text
                        from memory.strategy_memory import StrategyMemory, is_strategy_memory_enabled
                        if is_strategy_memory_enabled():
                            _qtext = build_tool02_query_text(_t02_res)
                            _hint = StrategyMemory().retrieve_hint(str(_fd), query_text=_qtext)
                            if _hint:
                                self.session.append_user(_hint)
                self.state.add_tool_result(tool_name, result, result_ref=result_ref)
                self.logger.save_state(self.state.to_dict())
                if orphaned:
                    self.state.mark_error(message)
                    final_state = self.state.to_dict()
                    self.logger.finalize(final_state)
                    return final_state

            self.state.mark_error("Maximum agent steps reached")
            final_state = self.state.to_dict()
            self.logger.finalize(final_state)
            return final_state

        except KeyboardInterrupt:
            self.state.mark_error("Interrupted by user")
            self.logger.finalize(self.state.to_dict())
            raise
        except Exception as exc:
            self.state.mark_error(
                f"{type(exc).__name__}: {exc}"
            )
            self.logger.finalize(self.state.to_dict())
            raise
        finally:
            from common.scene_pool import EXCLUDE_ENV_VAR, release_scene_claims
            _pool_path = (os.getenv(EXCLUDE_ENV_VAR) or "").strip()
            if _pool_path:
                release_scene_claims(_pool_path, owner_pid=os.getpid(), run_id=self.logger.run_id)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Run a task, optionally continuing an existing conversation.')
    parser.add_argument('--resume-from', help='Parent run ID under the configured logs directory')
    parser.add_argument("--completion-target", choices=TARGETS)
    parser.add_argument("task", nargs="+")
    args = parser.parse_args()
    if args.resume_from is None and args.completion_target is None:
        parser.error("a new run requires --completion-target")
    task = " ".join(args.task)
    result = Agent().run(task, resume_from=args.resume_from, completion_target=args.completion_target)

    print("\nFinal State:")
    print(result)
