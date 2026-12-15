"""
LLM client for AdAgent.

This module only handles communication with an OpenAI-compatible LLM API.
Agent orchestration is handled by agent/orchestrator.py.
"""

import os
import threading
from typing import Dict, List

from api_config import get_profile, resolve_profile_api_keys
from common.api_key_lease import (
    AllApiKeysExhaustedError,
    acquire_api_key_lease,
    get_quarantined_slots,
    is_quota_or_balance_error,
    quarantine_api_key_slot,
)
from common.llm_audit import RequestAudit
from agent.connection_retry import call_with_connection_retries



class LLMClient:
    """Simple wrapper around an OpenAI-compatible chat API."""

    @staticmethod
    def _load_llm_config(profile_name: str = "kimi") -> Dict[str, object]:
        """Read the project-wide LLM profile selected for this caller."""
        return get_profile(profile_name)

    def __init__(self, component: str | None = None, *, key_slot: int | None = None):
        # A tool may pin its own profile and thinking level; anything unpinned
        # follows active_profile / the global reasoning_effort.
        profile_name, effort = "kimi", None
        from common.api_profiles import ENV, effort_for, profile_argument, reasoning_effort_level
        if component:
            if component in ENV:
                profile_name, effort = profile_argument(component), effort_for(component)
        file_config = self._load_llm_config(profile_name)
        self.request_profile = dict(file_config)
        effort = effort or reasoning_effort_level()
        if effort:
            self.request_profile["reasoning_level_override"] = effort
        self.component = component
        self.last_usage = None
        # Optional live sink for streamed deltas: fn(kind, text) with kind in {"reasoning","content"}.
        self.on_delta = None

        keys = resolve_profile_api_keys(file_config)
        if not keys:
            fallback = os.getenv(file_config.get("api_key_env", "OPENAI_API_KEY"))
            if fallback:
                keys = [fallback]
        self._api_keys = keys
        self._key_slot = int(key_slot) if key_slot is not None else None
        self._slot_clients: Dict[int, object] = {}
        self._slot_clients_lock = threading.Lock()
        self.api_key = keys[int(key_slot) % len(keys)] if (keys and key_slot is not None) else (keys[0] if keys else None)
        self.base_url = file_config.get("base_url")
        self.model = file_config["model"]
        self.timeout = int(file_config["timeout"])
        self.max_tokens = int(file_config["max_tokens"])

        missing = []
        if not self.api_key:
            missing.append(file_config["api_key_env"])
        if not self.base_url:
            missing.append("configs/api.json: base_url")
        if not self.model:
            missing.append("configs/api.json: model")

        if missing:
            raise EnvironmentError(
                "Missing environment variables: " + ", ".join(missing)
            )

        try:
            from openai import OpenAI, Timeout
        except ImportError as exc:
            raise ImportError(
                "openai package is required to use LLMClient"
            ) from exc

        self.no_output_timeout = float(file_config.get("no_output_timeout", min(60.0, float(self.timeout))))
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=Timeout(float(self.timeout), connect=15.0, read=self.no_output_timeout),
            max_retries=0,  # Retry policy belongs to explicit request/task handling.
        )

    def _request_parameters(self, parameters):
        from mcp_servers.scene_editing.core.adversarial.llm_request_policy import apply_request_policy
        return apply_request_policy(getattr(self, 'request_profile', {}), parameters)

    def _notify_connection_retry(self, attempt, delay, error, *, max_attempts=3):
        n_keys = len(getattr(self, "_api_keys", None) or [])
        metrics_snap = getattr(self, "last_request_metrics", None)
        last_slot = metrics_snap.get("key_slot") if isinstance(metrics_snap, dict) else getattr(self, "_key_slot", None)
        if n_keys > 1 and isinstance(last_slot, int):
            quarantined = get_quarantined_slots()
            next_slot = next(
                ((last_slot + offset) % n_keys for offset in range(1, n_keys) if ((last_slot + offset) % n_keys) not in quarantined),
                None,
            )
            if next_slot is not None:
                self._key_slot = next_slot
        callback = getattr(self, 'on_retry', None)
        if callback is not None:
            callback(attempt, delay, error)
        print(f"LLM {type(error).__name__}; retry {attempt}/{max_attempts} in {delay:g}s", flush=True)

    @staticmethod
    def _is_retryable_empty_response(exc: Exception, metrics: dict | None) -> bool:
        if not isinstance(exc, RuntimeError):
            return False
        if str(exc) not in {
            "LLM returned empty response",
            "Function-call stream ended without a completion marker; no tool may execute",
        }:
            return False
        return bool(isinstance(metrics, dict) and metrics.get("has_output") is False)

    def chat(self, messages: List[Dict[str, object]]) -> str:
        raw_retries = (os.getenv("ADAGENT_CHAT_MAX_RETRIES") or "3").strip()
        try:
            chat_retries = max(0, int(raw_retries))
        except ValueError:
            chat_retries = 3
        raw_empty = (os.getenv("ADAGENT_EMPTY_RESPONSE_MAX_RETRIES") or "5").strip()
        try:
            empty_retries = max(0, int(raw_empty))
        except ValueError:
            empty_retries = 5
        empty_backoffs = (2.0, 4.0, 6.0, 10.0, 15.0)
        n_keys = len(getattr(self, "_api_keys", None) or [])
        quota_rotations_left = max(0, n_keys - 1)
        empty_attempt = 0
        while True:
            try:
                return call_with_connection_retries(
                    lambda: self._chat_once(messages),
                    metrics=lambda: getattr(self, "last_request_metrics", {}),
                    notify=self._notify_connection_retry,
                    max_retries=chat_retries,
                )
            except Exception as exc:
                metrics_snap = getattr(self, "last_request_metrics", None)
                last_slot = metrics_snap.get("key_slot") if isinstance(metrics_snap, dict) else None
                if is_quota_or_balance_error(exc) and not isinstance(exc, AllApiKeysExhaustedError):
                    bad_slot = last_slot if isinstance(last_slot, int) else (self._key_slot if isinstance(getattr(self, "_key_slot", None), int) else 0)
                    quarantine_api_key_slot(bad_slot, reason=str(exc)[:180])
                    quarantined = get_quarantined_slots()
                    if n_keys > 1 and quota_rotations_left > 0 and len(quarantined) < n_keys:
                        quota_rotations_left -= 1
                        next_slot = next(
                            ((bad_slot + offset) % n_keys for offset in range(1, n_keys) if ((bad_slot + offset) % n_keys) not in quarantined),
                            None,
                        )
                        if next_slot is not None:
                            self._key_slot = next_slot
                            print(
                                f"[LLMClient] API key slot #{bad_slot + 1} quota/balance exhausted; quarantined and retrying on slot #{next_slot + 1}.",
                                flush=True,
                            )
                            continue
                    raise
                if empty_attempt >= empty_retries or not self._is_retryable_empty_response(exc, metrics_snap):
                    raise
                empty_attempt += 1
                delay = empty_backoffs[min(empty_attempt - 1, len(empty_backoffs) - 1)]
                if n_keys > 1 and isinstance(last_slot, int):
                    self._key_slot = (last_slot + 1) % n_keys
                self._notify_connection_retry(empty_attempt, delay, exc, max_attempts=empty_retries)
                from time import sleep
                sleep(delay)

    def _client_for_slot(self, slot: int | None):
        keys = getattr(self, "_api_keys", None) or []
        if slot is None or len(keys) <= 1:
            return self.client
        if type(self.client).__name__ != "OpenAI":
            return self.client
        idx = int(slot) % len(keys)
        target_key = keys[idx]
        if target_key == getattr(self, "api_key", None):
            return self.client
        cache = getattr(self, "_slot_clients", None)
        lock = getattr(self, "_slot_clients_lock", None)
        if cache is None:
            cache = {}
            self._slot_clients = cache
        if lock is None:
            lock = threading.Lock()
            self._slot_clients_lock = lock
        with lock:
            existing = cache.get(idx)
            if existing is not None:
                return existing
            from openai import OpenAI, Timeout
            no_out = float(getattr(self, "no_output_timeout", min(60.0, float(self.timeout))))
            created = OpenAI(
                api_key=target_key,
                base_url=self.base_url,
                timeout=Timeout(float(self.timeout), connect=15.0, read=no_out),
                max_retries=0,
            )
            cache[idx] = created
            return created

    def _chat_once(self, messages: List[Dict[str, object]]) -> str:
        """Send chat messages using SSE streaming (proxy keep-alive) and return full content text."""
        from time import perf_counter
        use_stream = (os.getenv("ADAGENT_CHAT_STREAM", "true").strip().lower() not in ("0", "false", "off", "no"))
        base_params = dict(
            model=self.model, messages=messages, max_tokens=self.max_tokens,
            extra_body={"thinking": {"type": "disabled"}},
        )
        if use_stream:
            base_params["stream"] = True
            base_params["stream_options"] = {"include_usage": True}
        parameters = self._request_parameters(base_params)
        self.last_usage = None
        self.last_request_metrics = {"stream": use_stream, "chunks": 0, "has_output": False}
        response = None
        stream_obj = None
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        has_output = False
        finish = None
        no_output_limit = float(getattr(self, "no_output_timeout", min(60.0, float(getattr(self, "timeout", 300)))))
        pref_slot = getattr(self, "_key_slot", None)
        fallback_slots = len(getattr(self, "_api_keys", None) or []) or None
        num_slots_arg = None if (os.getenv("ADAGENT_API_KEY_LEASE_SLOTS") or "").strip() else fallback_slots
        # Tool 01 (failure_analyzer) is the single-threaded wave producer; prioritize it above low-priority
        # Tool 04 so cold-start analysis cannot starve behind concurrent Tool 05 workers and hit budget timeout.
        lease_priority = (
            "high"
            if (getattr(self, "component", None) == "failure_analyzer" and not (os.getenv("ADAGENT_API_KEY_LEASE_PRIORITY") or "").strip())
            else None
        )
        with acquire_api_key_lease(
            priority=lease_priority,
            preferred_slot=pref_slot,
            num_slots=num_slots_arg,
        ) as (leased_slot, lease_wait_s):
            active_client = self._client_for_slot(leased_slot)
            if leased_slot is not None:
                self.last_request_metrics["key_slot"] = leased_slot
            if lease_wait_s > 0.0:
                self.last_request_metrics["lease_wait_seconds"] = round(lease_wait_s, 4)
            audit = RequestAudit(parameters, endpoint=getattr(self, 'base_url', None),
                                 secrets=list(getattr(self, '_api_keys', None) or [getattr(self, 'api_key', '')]))
            started = audit.started
            try:
                call_kwargs = dict(parameters)
                if getattr(self, "timeout", None) is not None:
                    call_kwargs["timeout"] = float(self.timeout)
                response = active_client.chat.completions.create(**call_kwargs)

                # Support both real SSE streams and non-stream responses/test stubs with .choices.
                if use_stream and not hasattr(response, "choices"):
                    stream_obj = response
                    for chunk in stream_obj:
                        audit.first_response()
                        self.last_request_metrics["chunks"] += 1
                        self.last_request_metrics.setdefault("first_chunk_seconds", round(perf_counter() - started, 4))
                        chunk_usage = getattr(chunk, "usage", None)
                        if chunk_usage is not None:
                            self.last_usage = chunk_usage.model_dump() if hasattr(chunk_usage, "model_dump") else chunk_usage
                        for choice in getattr(chunk, "choices", None) or []:
                            delta = getattr(choice, "delta", None)
                            if delta is not None:
                                r_piece = getattr(delta, "reasoning_content", None)
                                if r_piece:
                                    has_output = True
                                    reasoning_parts.append(r_piece)
                                    if getattr(self, "on_delta", None):
                                        self.on_delta("reasoning", r_piece)
                                c_piece = getattr(delta, "content", None)
                                if c_piece:
                                    has_output = True
                                    content_parts.append(c_piece)
                                    if getattr(self, "on_delta", None):
                                        self.on_delta("content", c_piece)
                            if getattr(choice, "finish_reason", None):
                                finish = choice.finish_reason
                        self.last_request_metrics["has_output"] = has_output
                        if not has_output and finish is None and (perf_counter() - started) > no_output_limit:
                            raise TimeoutError("Chat stream stalled with zero output")
                    content = "".join(content_parts)
                    if not content:
                        raise RuntimeError("LLM returned empty response")
                    self.last_request_metrics["elapsed_seconds"] = round(perf_counter() - started, 4)
                    audit.finish(
                        response={"content": content, "finish_reason": finish, "reasoning_chars": sum(len(x) for x in reasoning_parts)},
                        usage=self.last_usage,
                        metrics=self.last_request_metrics,
                    )
                    return content

                audit.first_response()
                usage = getattr(response, "usage", None)
                self.last_usage = usage.model_dump() if hasattr(usage, "model_dump") else usage
                msg_obj = response.choices[0].message
                content = msg_obj.content
                if getattr(msg_obj, "reasoning_content", None):
                    self.last_request_metrics["has_output"] = True
                if not content:
                    raise RuntimeError("LLM returned empty response")
                self.last_request_metrics["has_output"] = True
                self.last_request_metrics["elapsed_seconds"] = round(perf_counter() - started, 4)
                audit.finish(response=response, usage=self.last_usage, metrics=self.last_request_metrics)
                return content

            except BaseException as exc:
                self.last_request_metrics["elapsed_seconds"] = round(perf_counter() - started, 4)
                audit.finish(
                    response={"content": "".join(content_parts)} if stream_obj is not None else response,
                    usage=self.last_usage,
                    error=exc,
                    metrics=self.last_request_metrics,
                )
                raise
            finally:
                if stream_obj is not None and hasattr(stream_obj, "close"):
                    try:
                        stream_obj.close()
                    except Exception:
                        pass

    @staticmethod
    def _is_retryable_midstream_disconnect(exc: Exception) -> bool:
        status_code = getattr(exc, "status_code", None)
        if isinstance(status_code, int) and 400 <= status_code < 500 and status_code not in (408, 429):
            return False
        name = type(exc).__name__
        if name in {"BadRequestError", "AuthenticationError", "PermissionDeniedError", "NotFoundError", "UnprocessableEntityError"}:
            return False
        if isinstance(exc, (TimeoutError, ConnectionError)) or name in {
            "APIError", "InternalServerError", "APIConnectionError", "APITimeoutError",
            "RemoteProtocolError", "ChunkedEncodingError", "ReadError", "ProtocolError",
        }:
            return True
        return isinstance(exc, RuntimeError) and "without a completion marker" in str(exc)

    def _call_functions_non_stream_once(self, messages, tools):
        """Non-streaming fallback for native tool calls after an incomplete stream."""
        from time import perf_counter
        self.last_usage = None
        self.last_request_metrics = {"stream": False, "chunks": 1, "has_output": False}
        parameters = self._request_parameters(dict(
            model=self.model, messages=messages, tools=tools,
            tool_choice="required", parallel_tool_calls=False,
            stream=False, max_tokens=self.max_tokens,
            extra_body={"thinking": {"type": "disabled"}}))
        self.last_request_metrics["request_parameters"] = {
            key: parameters.get(key)
            for key in ("model", "max_tokens", "reasoning_effort", "extra_body", "tool_choice", "parallel_tool_calls")
        }
        audit = RequestAudit(parameters, endpoint=getattr(self, "base_url", None),
                             label="native_functions_non_stream",
                             secrets=list(getattr(self, "_api_keys", None) or [getattr(self, "api_key", "")]))
        started = audit.started
        response = None
        try:
            call_kwargs = dict(parameters)
            if getattr(self, "timeout", None) is not None:
                call_kwargs["timeout"] = float(self.timeout)
            response = self.client.chat.completions.create(**call_kwargs)
            audit.first_response()
            usage = getattr(response, "usage", None)
            self.last_usage = usage.model_dump() if hasattr(usage, "model_dump") else (usage if isinstance(usage, dict) else None)
            choices = getattr(response, "choices", None) or []
            if not choices:
                raise RuntimeError("Non-stream response returned no choices")
            choice = choices[0]
            msg = choice.message
            content_text = getattr(msg, "content", None) or None
            reasoning_text = getattr(msg, "reasoning_content", None) or ""
            finish = getattr(choice, "finish_reason", None)
            if finish is None:
                raise RuntimeError("Non-stream response ended without a completion marker; no tool may execute")
            normalized_calls = []
            for tc in getattr(msg, "tool_calls", None) or []:
                fn = getattr(tc, "function", None)
                tc_id = getattr(tc, "id", None) or ""
                if not tc_id:
                    raise RuntimeError("Non-stream response has a missing tool-call ID")
                normalized_calls.append({
                    "id": tc_id,
                    "type": "function",
                    "function": {
                        "name": (getattr(fn, "name", None) or "") if fn is not None else "",
                        "arguments": (getattr(fn, "arguments", None) or "") if fn is not None else "",
                    },
                })
            self.last_request_metrics["has_output"] = bool(content_text or reasoning_text or normalized_calls)
            self.last_request_metrics["tool_call_count"] = len(normalized_calls)
            message = {"role": "assistant", "content": content_text, "tool_calls": normalized_calls}
            if reasoning_text or getattr(self, "request_profile", {}).get("thinking_mode") == "enabled":
                message["reasoning_content"] = reasoning_text
        except BaseException as exc:
            self.last_request_metrics["elapsed_seconds"] = round(perf_counter() - started, 4)
            audit.finish(response=response, usage=self.last_usage, error=exc, metrics=self.last_request_metrics)
            raise
        self.last_request_metrics["elapsed_seconds"] = round(perf_counter() - started, 4)
        audit.finish(response={"message": message, "finish_reason": finish}, usage=self.last_usage, metrics=self.last_request_metrics)
        return {"message": message, "finish_reason": finish}

    def call_functions(self, messages, tools):
        try:
            return call_with_connection_retries(lambda: self._call_functions_once(messages, tools),
                metrics=lambda: getattr(self, 'last_request_metrics', {}),
                notify=self._notify_connection_retry)
        except Exception as exc:
            chunks = getattr(self, "last_request_metrics", {}).get("chunks", 0)
            fallback_retries = max(0, int(os.getenv("ADAGENT_MAIN_MIDSTREAM_FALLBACK_RETRIES", "2")))
            if chunks <= 0 or fallback_retries <= 0 or not self._is_retryable_midstream_disconnect(exc):
                raise
            from time import sleep
            backoffs = (2.0, 5.0)
            last_exc = exc
            for attempt in range(1, fallback_retries + 1):
                delay = backoffs[min(attempt - 1, len(backoffs) - 1)]
                print(f"LLM mid-stream {type(last_exc).__name__}; non-stream fallback retry {attempt}/{fallback_retries} in {delay:g}s", flush=True)
                sleep(delay)
                try:
                    return self._call_functions_non_stream_once(messages, tools)
                except Exception as retry_exc:
                    last_exc = retry_exc
                    if not self._is_retryable_midstream_disconnect(retry_exc) or attempt == fallback_retries:
                        raise

    def _call_functions_once(self, messages, tools):
        """Collect the entire native stream before any caller may execute a tool."""
        from time import perf_counter
        self.last_usage = None
        self.last_request_metrics = {"stream":True,"chunks":0,"has_output":False}
        calls, content, reasoning = {}, [], []
        finish = None
        has_output = False
        no_output_limit = float(getattr(self, "no_output_timeout", min(60.0, float(getattr(self, "timeout", 300)))))
        parameters = self._request_parameters(dict(
            model=self.model, messages=messages, tools=tools,
            tool_choice="required", parallel_tool_calls=False,
            stream=True, stream_options={"include_usage":True},
            max_tokens=self.max_tokens, extra_body={"thinking":{"type":"disabled"}}))
        self.last_request_metrics['request_parameters'] = {key:parameters.get(key)
            for key in ('model','max_tokens','reasoning_effort','extra_body','tool_choice','parallel_tool_calls')}
        audit = RequestAudit(parameters, endpoint=getattr(self, 'base_url', None),
                             label='native_functions',
                             secrets=list(getattr(self, '_api_keys', None) or [getattr(self, 'api_key', '')]))
        started = audit.started
        stream = None
        try:
            stream = self.client.chat.completions.create(**parameters)
            for chunk in stream:
                audit.first_response()
                self.last_request_metrics["chunks"] += 1
                self.last_request_metrics.setdefault("first_chunk_seconds",round(perf_counter()-started,4))
                if getattr(chunk,"usage",None) is not None:
                    self.last_usage = chunk.usage.model_dump()
                for choice in chunk.choices:
                    if choice.index != 0:
                        raise ValueError("Only one completion choice is supported")
                    delta = choice.delta
                    if getattr(delta, 'reasoning_content', None):
                        has_output = True
                        reasoning.append(delta.reasoning_content)
                        if self.on_delta:
                            self.on_delta("reasoning", delta.reasoning_content)
                    if getattr(delta,"content",None):
                        has_output = True
                        content.append(delta.content)
                        if self.on_delta:
                            self.on_delta("content", delta.content)
                    for part in getattr(delta,"tool_calls",None) or []:
                        has_output = True
                        item = calls.setdefault(part.index, {"id":"","type":"function","function":{"name":"","arguments":""}})
                        if part.id:
                            if item["id"] and item["id"] != part.id:
                                raise ValueError("Tool-call ID changed during stream")
                            item["id"] = part.id
                        if part.function:
                            item["function"]["name"] += part.function.name or ""
                            item["function"]["arguments"] += part.function.arguments or ""
                    if choice.finish_reason:
                        finish = choice.finish_reason
                self.last_request_metrics["has_output"] = has_output
                if not has_output and finish is None and (perf_counter() - started) > no_output_limit:
                    raise TimeoutError("Model stream stalled with zero output")
            if finish is None:
                raise RuntimeError("Function-call stream ended without a completion marker; no tool may execute")
            if any(not item["id"] for item in calls.values()):
                raise RuntimeError("Function-call stream has a missing tool-call ID")
            self.last_request_metrics["tool_call_count"] = len(calls)
            message = {"role":"assistant","content":"".join(content) or None,
                       "tool_calls":[calls[i] for i in sorted(calls)]}
            if reasoning or getattr(self, 'request_profile', {}).get('thinking_mode') == 'enabled':
                # Opaque provider continuation data; never added to task/state text.
                message['reasoning_content'] = ''.join(reasoning)
        except BaseException as exc:
            self.last_request_metrics["elapsed_seconds"] = round(perf_counter()-started,4)
            audit.finish(response={"content": ''.join(content), "tool_calls": list(calls.values())},
                         usage=self.last_usage, error=exc, metrics=self.last_request_metrics)
            raise
        else:
            self.last_request_metrics["elapsed_seconds"] = round(perf_counter()-started,4)
            audit.finish(response={"message": message, "finish_reason": finish},
                         usage=self.last_usage, metrics=self.last_request_metrics)
        finally:
            if stream is not None:
                stream.close()
        return {"message":message, "finish_reason":finish}


if __name__ == "__main__":
    client = LLMClient()
    print(
        client.chat([
            {"role": "user", "content": "Hello"}
        ])
    )
