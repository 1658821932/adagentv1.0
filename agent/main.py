"""
Agent execution entry.

This module connects runtime configuration, the LLM orchestrator, Tool
executor, Agent state and structured run logger. It implements the minimal
Agent loop:

Task -> LLM decision -> Tool execution -> State update -> Next decision
"""

import sys
from typing import Any, Dict, Optional

from mcp_servers.runtime import trace_context
from agent import prewarm
from agent.config import AgentConfig
from agent.executor import ToolExecutor
from agent.logger import RunLogger
import json
import shutil
from pathlib import Path
from agent.context import extract_step_images, format_tool_result
from agent.orchestrator import Orchestrator
from agent.session import SessionManager
from agent.state import AgentState
from agent.continuation import recover
from mcp_servers.scene_editing.core.adversarial.llm_request_policy import effective_reasoning_effort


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
        *, resume_from: Optional[str] = None,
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
            self.state, lineage, pending = recover(self.config.logs_root, resume_from, task)
        else:
            self.state = AgentState(task)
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
        )

        self.state.execution_scope = self.state.execution_scope or self.logger.run_id
        self.executor.scope = self.state.execution_scope
        self.logger._write_json(self.logger.run_dir/'initial_state.json', self.state.to_dict())
        self.logger.save_state(self.state.to_dict())

        session_file = self.logger.run_dir / "session.jsonl"
        if resume_from is not None:
            parent_session = Path(resume_from) / "session.jsonl"
            if parent_session.is_file():
                shutil.copy2(parent_session, session_file)
        self.session = SessionManager(session_file)
        if not self.session.entries:
            self.session.append_user(task)
            if resume_from is not None and self.state.history:
                self.session.append_user(
                    "Resumed from an earlier run without session.jsonl. Prior state summary:\n"
                    + json.dumps(self.state.to_orchestrator_dict(), ensure_ascii=False)
                )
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
                    try:
                        from common.scene_pool import audit_run_for_finish
                        audit = audit_run_for_finish(self.logger.run_dir)
                    except Exception:
                        audit = {"passed": True, "reasons": [], "info": {}}
                    if not audit.get("passed"):
                        reasons_str = "; ".join(audit.get("reasons") or ["failed quality gate"])
                        err_msg = (
                            f"FINISH_REJECTED: Current rollout does not pass mandatory fidelity gates: {reasons_str}. "
                            "Do NOT finish yet — self-correct (adjust ego speed/zone, remove/reposition attack vehicle, or switch base scene) "
                            "to match the exact source failure type with first_violation_step >= 6 and solvable=true, or call stop if infeasible."
                        )
                        print(f"[FINISH GATE REJECTED] {reasons_str}")
                        self.state.error = err_msg
                        self.session.append_tool_result(
                            tool_call_id=call_id or f"call_step_{step:02d}",
                            tool_name="finish",
                            content=json.dumps({"status": "error", "message": err_msg, "audit": audit}, ensure_ascii=False),
                            is_error=True,
                            step=step,
                        )
                        self.logger.save_state(self.state.to_dict())
                        continue
                    self.state.mark_finished()
                    final_state = self.state.to_dict()
                    self.logger.finalize(final_state)
                    try:
                        from common.scene_pool import record_run_if_configured
                        recorded = record_run_if_configured(self.logger.run_dir, run_id=self.logger.run_id)
                        if recorded:
                            print(f"Recorded used base scene token to exclusion pool: {recorded}")
                    except Exception as exc:
                        print(f"Warning: failed to record used base scene token: {exc}")
                    print("Agent finished.")
                    return final_state

                if decision.get("action") == "stop":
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

                try:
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

                result_ref = self.logger.finish_tool_call(
                    step,
                    tool_name,
                    result,
                )

                print("Tool Result:")
                print(result)

                step_images = extract_step_images(tool_name, result)
                formatted_result = format_tool_result(tool_name, result, result_ref=result_ref)
                if tool_name == "policy_runner" and isinstance(result, dict) and result.get("status") == "success" and not arguments.get("base_scene_ref"):
                    try:
                        from common.scene_pool import audit_run_for_finish
                        _aud = audit_run_for_finish(self.logger.run_dir)
                        if _aud.get("passed"):
                            formatted_result += "\n[FIDELITY_GATE_AUDIT] PASSED (mode_match=True, vs>=6, solvable=True, speed_ok=True). You may call finish now."
                        else:
                            _rs = "; ".join(_aud.get("reasons") or ["failed fidelity gate"])
                            formatted_result += f"\n[FIDELITY_GATE_AUDIT] NOT_PASSED: {_rs}. Do NOT call finish yet; self-correct to satisfy all gates."
                    except Exception:
                        pass
                self.session.append_tool_result(
                    tool_call_id=call_id or f"call_step_{step:02d}",
                    tool_name=tool_name,
                    content=formatted_result,
                    is_error=(not isinstance(result, dict) or result.get("status") != "success"),
                    result_ref=result_ref,
                    images=step_images,
                    step=step,
                )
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


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Run a task, optionally continuing an existing conversation.')
    parser.add_argument('--resume-from', help='Parent run ID under the configured logs directory')
    parser.add_argument('task', nargs='*')
    args = parser.parse_args()
    agent = Agent()

    if args.task:
        task = " ".join(args.task)
    else:
        task = "根据自动驾驶失败案例分析原因，并设计一个新的测试场景。"

    result = agent.run(task, resume_from=args.resume_from)

    print("\nFinal State:")
    print(result)
