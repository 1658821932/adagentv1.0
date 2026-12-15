"""Archive streamed LLM reasoning and answers, including interrupted responses."""
import json
import os
import sys
import time
import uuid
import queue
import threading
from contextlib import nullcontext
from pathlib import Path

from experiment_runtime import RequestArchive, atomic_json, redact, utc
from kimi_request_parameters import normalize_kimi_parameters
from model_context import input_metrics
from backend_hooks import request_audit as RequestAudit


def _slot_api_keys_from_env():
    indexed = []
    prefix = 'ADVERSARIAL_API_KEY_SLOT_'
    for name, val in os.environ.items():
        if not name.startswith(prefix) or not val:
            continue
        suffix = name[len(prefix):]
        if suffix.isdigit():
            indexed.append((int(suffix), val))
    indexed.sort(key=lambda item: item[0])
    return [val for _, val in indexed]


def _load_key_lease_module():
    try:
        from common import api_key_lease
        return api_key_lease
    except ImportError:
        repo_root = str(Path(__file__).resolve().parents[4])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        try:
            from common import api_key_lease
            return api_key_lease
        except ImportError:
            return None


def _acquire_request_lease(*, priority='high', preferred_slot=None, num_slots=None):
    mod = _load_key_lease_module()
    if mod is None:
        return nullcontext((preferred_slot, 0.0))
    lease_dir = (os.getenv('ADAGENT_API_KEY_LEASE_DIR') or '').strip()
    if not lease_dir and (num_slots is None or int(num_slots) <= 1):
        return nullcontext((preferred_slot, 0.0))
    return mod.acquire_api_key_lease(
        priority=priority,
        preferred_slot=preferred_slot,
        num_slots=None if lease_dir else num_slots,
    )


def _is_quota_error(error):
    mod = _load_key_lease_module()
    if mod is not None:
        return bool(mod.is_quota_or_balance_error(error))
    text = f"{error} {getattr(error, 'body', '')}".lower()
    return any(m in text for m in (
        'token quota is not enough', 'remain quota', 'insufficient_balance',
        'insufficient balance', 'insufficient_quota', 'quota exceeded', 'status code: 402',
    ))


def _quarantine_slot(slot, reason=''):
    mod = _load_key_lease_module()
    if mod is None or slot is None:
        return set()
    mod.quarantine_api_key_slot(slot, reason=reason)
    return mod.get_quarantined_slots()


class RequestDeadlineExceeded(TimeoutError):
    pass


class NoOutputTimeout(TimeoutError):
    pass


class StreamingRequestFailure(RuntimeError):
    """Public failure metadata without discarding the original exception type."""
    def __init__(self, message, *, failure_kind, error_type, phase, archive_ref,
                 output_received=None, chunks_received=None):
        super().__init__(message)
        self.failure_kind=failure_kind
        self.error_type=error_type
        self.phase=phase
        self.archive_ref=str(archive_ref)
        self.output_received=output_received
        self.chunks_received=chunks_received


def request_timeout_details(error):
    """Normalize deadline wrappers without treating arbitrary stream errors as timeouts."""
    chain=[]
    current=error
    while current is not None and all(current is not item for item in chain) and len(chain)<8:
        chain.append(current)
        current=current.__cause__ or current.__context__
    wall_kinds={'request_wall_time_exceeded','stream_wall_time_exceeded'}
    kind=next((getattr(item,'failure_kind',None) for item in chain
               if getattr(item,'failure_kind',None)),None)
    timeout=kind in wall_kinds|{'no_output_timeout','transport_timeout'} or any(
        isinstance(item,TimeoutError) or type(item).__name__ in
        {'APITimeoutError','TimeoutExpired','RequestDeadlineExceeded','NoOutputTimeout'} for item in chain)
    if not timeout:
        return None
    if kind is None:
        if any(isinstance(item,NoOutputTimeout) for item in chain):kind='no_output_timeout'
        elif any(isinstance(item,RequestDeadlineExceeded) for item in chain):kind='request_wall_time_exceeded'
        else:kind='transport_timeout'
    output=next((getattr(item,'output_received') for item in chain
                 if getattr(item,'output_received',None) is not None),None)
    category=('model_decision_timeout' if kind in wall_kinds and output is True else
              'no_output_timeout' if kind=='no_output_timeout' else
              'request_deadline' if kind in wall_kinds else 'transport_timeout')
    result=dict(failure_kind=kind,timeout_category=category,output_received=output)
    for name in ('archive_ref','error_type','phase','chunks_received'):
        value=next((getattr(item,name) for item in chain if getattr(item,name,None) is not None),None)
        if value is not None:result[name]=value
    return result


def request_protocol_details(error):
    chain=[]
    current=error
    while current is not None and all(current is not item for item in chain) and len(chain)<8:
        chain.append(current)
        current=current.__cause__ or current.__context__
    kind=next((getattr(item,'failure_kind',None) for item in chain
               if getattr(item,'failure_kind',None)=='multiple_tool_calls_when_disabled'),None)
    if kind is None:
        return None
    result=dict(failure_kind=kind)
    for name in ('archive_ref','error_type','phase','chunks_received','output_received'):
        value=next((getattr(item,name) for item in chain if getattr(item,name,None) is not None),None)
        if value is not None:result[name]=value
    return result


def _chunk_has_output(chunk):
    for choice in getattr(chunk, 'choices', None) or ():
        delta = getattr(choice, 'delta', None)
        if delta is None:
            continue
        if getattr(delta, 'reasoning_content', None) or getattr(delta, 'content', None) or getattr(delta, 'tool_calls', None):
            return True
    return False


def deadline_events(create_stream, seconds, *, no_output_seconds=None, has_output=None):
    """Bound header waits and idle reads together. Only caller writes archives.

    Network I/O runs in a daemon; on timeout close the response asynchronously
    so a blocked socket close cannot hold up the caller. Transport timeout also
    bounds an outstanding header request whose response is not available yet.
    """
    events = queue.Queue(maxsize=8)
    stopped = threading.Event()
    opened = []
    deadline = time.monotonic()+seconds
    no_output_deadline = None if no_output_seconds is None else time.monotonic()+min(seconds, no_output_seconds)
    output_seen = False

    def emit(kind, value=None):
        while not stopped.is_set():
            try:
                events.put((kind,value),timeout=.05)
                return
            except queue.Full:
                continue

    def read():
        try:
            with create_stream() as stream:
                opened.append(stream)
                if stopped.is_set():
                    return
                emit("headers")
                for chunk in stream:
                    if stopped.is_set():
                        return
                    emit("chunk",chunk)
                emit("end")
        except Exception as error:
            emit("error",error)

    def close():
        if opened:
            try:
                opened[0].close()
            except Exception:
                pass

    threading.Thread(target=read,daemon=True).start()
    try:
        while True:
            now = time.monotonic()
            remaining = deadline-now
            if remaining<=0:
                raise RequestDeadlineExceeded("Request wall-clock deadline exceeded")
            wait = remaining
            if not output_seen and no_output_deadline is not None:
                no_output_remaining = no_output_deadline-now
                if no_output_remaining<=0:
                    raise NoOutputTimeout("No model output received before no-output deadline")
                wait = min(wait, no_output_remaining)
            try:
                kind,value = events.get(timeout=wait)
            except queue.Empty:
                if not output_seen and no_output_deadline is not None and time.monotonic()>=no_output_deadline:
                    raise NoOutputTimeout("No model output received before no-output deadline") from None
                raise RequestDeadlineExceeded("Request wall-clock deadline exceeded") from None
            if time.monotonic()>=deadline:
                raise RequestDeadlineExceeded("Request wall-clock deadline exceeded")
            if kind=="error":
                raise value
            if kind=="end":
                return
            if kind=="chunk" and not output_seen:
                if (has_output(value) if has_output is not None else _chunk_has_output(value)):
                    output_seen = True
                elif no_output_deadline is not None and time.monotonic()>=no_output_deadline:
                    raise NoOutputTimeout("No model output received before no-output deadline")
            yield kind,value
    finally:
        stopped.set()
        if opened:
            threading.Thread(target=close,daemon=True).start()



class StreamingRequestArchive(RequestArchive):
    @staticmethod
    def _is_non_retryable_client_error(error):
        status_code = getattr(error, 'status_code', None)
        if isinstance(status_code, int) and 400 <= status_code < 500 and status_code not in (408, 429):
            return True
        return type(error).__name__ in {
            'BadRequestError', 'AuthenticationError', 'PermissionDeniedError',
            'NotFoundError', 'UnprocessableEntityError',
        }

    @classmethod
    def _is_retryable_zero_output(cls, error):
        if cls._is_non_retryable_client_error(error):
            return False
        if isinstance(error, ValueError) and str(error) in {
            'Stream ended without a finish reason',
            'Stream returned no final answer',
            'Non-stream response contained no choices',
        }:
            return True
        return (isinstance(error, (NoOutputTimeout, TimeoutError, ConnectionError))
                or type(error).__name__ in {
                    'APIConnectionError', 'APITimeoutError', 'APIError', 'InternalServerError',
                    'RequestDeadlineExceeded', 'NoOutputTimeout', 'TimeoutError',
                    'RemoteProtocolError', 'ChunkedEncodingError', 'ReadError', 'ProtocolError',
                })

    @classmethod
    def _is_retryable_midstream(cls, error):
        if cls._is_non_retryable_client_error(error):
            return False
        if isinstance(error, ValueError) and str(error) == 'Stream ended without a finish reason':
            return True
        return (isinstance(error, (TimeoutError, ConnectionError))
                or type(error).__name__ in {
                    'APIConnectionError', 'APITimeoutError', 'APIError', 'InternalServerError',
                    'RequestDeadlineExceeded', 'TimeoutError',
                    'RemoteProtocolError', 'ChunkedEncodingError', 'ReadError', 'ProtocolError',
                })

    @staticmethod
    def _non_stream_create(create_call, seconds):
        box = queue.Queue(maxsize=1)

        def invoke():
            try:
                box.put(('ok', create_call()))
            except BaseException as exc:
                box.put(('err', exc))

        threading.Thread(target=invoke, daemon=True).start()
        try:
            kind, value = box.get(timeout=max(0.1, float(seconds)))
        except queue.Empty:
            raise RequestDeadlineExceeded('Non-stream request wall-clock deadline exceeded') from None
        if kind == 'err':
            raise value
        return value

    def _client_for_slot(self, slot, slot_keys):
        if slot is None or not slot_keys:
            return self.client, self.profile.get('api_key')
        if type(self.client).__name__ != 'OpenAI':
            return self.client, self.profile.get('api_key')
        idx = int(slot) % len(slot_keys)
        target_key = slot_keys[idx]
        if target_key == self.profile.get('api_key'):
            return self.client, target_key
        cache = getattr(self, '_slot_clients', None)
        if cache is None:
            cache = {}
            self._slot_clients = cache
        existing = cache.get(idx)
        if existing is not None:
            return existing, target_key
        from openai import OpenAI
        created = OpenAI(
            api_key=target_key,
            base_url=self.profile['base_url'],
            timeout=getattr(self.client, 'timeout', None),
            max_retries=0,
        )
        cache[idx] = created
        return created, target_key

    def complete(self, label, messages, *, total_seconds=300, no_output_seconds=60,
                 allow_tool_calls=False, retries=0, retry_backoff_s=(1.0, 2.0),
                 midstream_retries=0, fallback_non_stream=False, **parameters):
        if type(total_seconds) not in (int,float) or not 0 < total_seconds < float('inf'):
            raise ValueError('total_seconds must be positive and finite')
        profile_timeout = self.profile.get('timeout')
        if profile_timeout is not None:
            if type(profile_timeout) not in (int,float) or not 0 < profile_timeout < float('inf'):
                raise ValueError('profile timeout must be positive and finite')
            total_seconds = min(float(total_seconds), float(profile_timeout))
        if no_output_seconds is not None:
            no_output_seconds = self.profile.get('no_output_timeout', no_output_seconds)
            if type(no_output_seconds) not in (int,float) or not 0 < no_output_seconds < float('inf'):
                raise ValueError('no_output_seconds must be positive and finite')
            no_output_seconds = min(float(total_seconds), float(no_output_seconds))
        key = self.profile['api_key']
        slot_keys = _slot_api_keys_from_env()
        all_secrets = list(dict.fromkeys([s for s in [key, *slot_keys] if s]))
        pref_raw = (os.getenv('ADVERSARIAL_API_KEY_SLOT_PREFERRED') or '').strip()
        preferred_slot = int(pref_raw) if pref_raw.isdigit() else None
        serialized_messages = json.dumps(messages, ensure_ascii=False)
        if any(secret in serialized_messages for secret in all_secrets):
            raise ValueError('Credential found in outgoing message')
        requested_parameters = parameters
        parameters = normalize_kimi_parameters(self.profile['model'], parameters)
        adjustments = [field for field in sorted(requested_parameters.keys() | parameters.keys())
            if requested_parameters.get(field) != parameters.get(field)]
        request_root = self.folder / (label + '_' + uuid.uuid4().hex)
        payload = dict(model=self.profile['model'], messages=messages, **parameters,
                       stream=True, stream_options={'include_usage': True})
        metrics = input_metrics(messages, parameters.get('tools', ()))
        overall_deadline = time.monotonic() + float(total_seconds)
        max_zero_retries = max(0, int(retries))
        max_mid_retries = max(0, int(midstream_retries))
        zero_output_retries_used = 0
        midstream_retries_used = 0
        quota_rotations_left = max(0, len(slot_keys) - 1)
        use_stream = True
        attempt_number = 0
        self.last_lease_wait_seconds = 0.0
        while True:
            attempt_number += 1
            attempt = request_root / f'attempt_{attempt_number:03d}'
            attempt.mkdir(parents=True, exist_ok=(attempt_number == 1))
            attempt_payload = payload if use_stream else {
                **{k: v for k, v in payload.items() if k not in ('stream', 'stream_options')},
                'stream': False,
            }
            atomic_json(attempt / 'request.json', redact(dict(
                started_at=utc(), endpoint=self.profile['base_url'], payload=attempt_payload,
                parameter_adjustments=adjustments, attempt_number=attempt_number), all_secrets))
            atomic_json(attempt / 'input-metrics.json', metrics)
            lease_cm = _acquire_request_lease(
                priority='high',
                preferred_slot=preferred_slot,
                num_slots=len(slot_keys) or None,
            )
            leased_slot, lease_wait_s = lease_cm.__enter__()
            lease_released = False

            def _release_lease():
                nonlocal lease_released
                if not lease_released:
                    lease_released = True
                    lease_cm.__exit__(None, None, None)

            if lease_wait_s > 0.0:
                overall_deadline += lease_wait_s
                self.last_lease_wait_seconds = float(getattr(self, 'last_lease_wait_seconds', 0.0) or 0.0) + float(lease_wait_s)
            active_client, _ = self._client_for_slot(leased_slot, slot_keys)
            audit = RequestAudit(dict(attempt_payload, timeout=total_seconds), endpoint=self.profile['base_url'], label=label,
                                 secrets=all_secrets, archive_ref=str(attempt), logical_key=str(self.folder.resolve())+'/'+label)
            started = time.monotonic()
            attempt_budget = max(0., overall_deadline - started)
            attempt_no_output = None if no_output_seconds is None else min(attempt_budget, float(no_output_seconds))
            reasoning = content = ''
            usage = None
            finish = None
            returned_model = None
            response_id = None
            timings = {}
            if lease_wait_s > 0.0:
                timings['key_lease_wait_seconds'] = round(lease_wait_s, 3)
            if leased_slot is not None and (os.getenv('ADAGENT_API_KEY_LEASE_DIR') or '').strip():
                timings['key_slot'] = leased_slot
            tool_calls = {}
            phase = 'waiting_response_headers'
            chunks_received = 0
            output_received = False
            failure_kind = None
            tool_delta_count = 0
            tool_delta_sample = []

            def save():
                # Rewrite accumulated text with redaction so split chunks remain safe.
                atomic_json(attempt / 'partial-response.json', redact(dict(
                    reasoning_content=reasoning, content=content, usage=usage,
                    tool_calls=list(tool_calls.values()),
                    tool_stream_diagnostics=dict(delta_count=tool_delta_count, sample=tool_delta_sample, sample_limit=64),
                    finish_reason=finish, timing=timings,
                    elapsed_seconds=round(time.monotonic() - started, 3)), all_secrets))

            try:
                if use_stream:
                    for event, chunk in deadline_events(
                            lambda: active_client.chat.completions.create(**attempt_payload, timeout=max(0.1, attempt_budget)),
                            max(0., overall_deadline - time.monotonic()),
                            no_output_seconds=attempt_no_output):
                        if event == 'headers':
                            timings['response_headers_seconds'] = round(time.monotonic()-started,3)
                            phase = 'reading_response_stream'
                            continue
                        chunks_received += 1
                        audit.first_response()
                        elapsed = round(time.monotonic() - started, 3)
                        timings.setdefault('first_chunk_seconds', elapsed)
                        returned_model = getattr(chunk, 'model', None) or returned_model
                        response_id = getattr(chunk, 'id', None) or response_id
                        chunk_usage = getattr(chunk, 'usage', None)
                        if chunk_usage is not None:
                            usage = chunk_usage.model_dump() if hasattr(chunk_usage, 'model_dump') else chunk_usage
                        for choice in (getattr(chunk, 'choices', None) or ()):
                            delta = getattr(choice, 'delta', None)
                            if delta is not None:
                                thought = getattr(delta, 'reasoning_content', None) or ''
                                answer = getattr(delta, 'content', None) or ''
                                if thought:
                                    output_received = True
                                    timings.setdefault('first_reasoning_seconds', elapsed)
                                    timings['last_reasoning_seconds'] = elapsed
                                if answer:
                                    output_received = True
                                    timings.setdefault('first_answer_seconds', elapsed)
                                    timings['last_answer_seconds'] = elapsed
                                reasoning += thought
                                content += answer
                                delta_tool_calls = getattr(delta, 'tool_calls', None) or []
                                if delta_tool_calls:
                                    output_received = True
                                    timings.setdefault('first_tool_call_seconds', elapsed)
                                    timings['last_tool_call_seconds'] = elapsed
                                for call in delta_tool_calls:
                                    tool_delta_count += 1
                                    fn = getattr(call, 'function', None)
                                    call_idx = getattr(call, 'index', None)
                                    call_idx = 0 if call_idx is None else call_idx
                                    call_id = getattr(call, 'id', None)
                                    if len(tool_delta_sample) < 64:
                                        tool_delta_sample.append(dict(index=call_idx, id_present=bool(call_id),
                                            name_fragment_chars=len(getattr(fn, 'name', None) or '') if fn else 0,
                                            argument_fragment_chars=len(getattr(fn, 'arguments', None) or '') if fn else 0,
                                            elapsed_seconds=elapsed))
                                    item = tool_calls.setdefault(call_idx, dict(
                                        id='', type='function', function=dict(name='', arguments='')))
                                    if call_id:
                                        item['id'] = call_id
                                    if fn:
                                        item['function']['name'] += getattr(fn, 'name', None) or ''
                                        item['function']['arguments'] += getattr(fn, 'arguments', None) or ''
                                    if allow_tool_calls and parameters.get('parallel_tool_calls') is False and len(tool_calls) > 1:
                                        failure_kind = 'multiple_tool_calls_when_disabled'
                                        raise ValueError('Multiple native tool indices in a single-call request')
                            finish = getattr(choice, 'finish_reason', None) or finish
                            if finish == 'length':
                                failure_kind = 'output_length_exceeded'
                                raise ValueError('Output truncated before a valid completed response')
                        save()
                        # The socket read timeout separately bounds stalled streams.
                        if time.monotonic() > overall_deadline:
                            failure_kind = 'stream_wall_time_exceeded'
                            raise TimeoutError('Stream wall time exceeded')
                else:
                    phase = 'reading_non_stream_response'
                    response = self._non_stream_create(
                        lambda: active_client.chat.completions.create(**attempt_payload, timeout=max(0.1, attempt_budget)),
                        max(0.1, overall_deadline - time.monotonic()),
                    )
                    elapsed = round(time.monotonic() - started, 3)
                    timings['response_headers_seconds'] = elapsed
                    timings['first_chunk_seconds'] = elapsed
                    audit.first_response()
                    chunks_received = 1
                    returned_model = getattr(response, 'model', None)
                    response_id = getattr(response, 'id', None)
                    resp_usage = getattr(response, 'usage', None)
                    if resp_usage is not None:
                        usage = resp_usage.model_dump() if hasattr(resp_usage, 'model_dump') else resp_usage
                    choices = getattr(response, 'choices', None) or []
                    if not choices:
                        raise ValueError('Non-stream response contained no choices')
                    choice = choices[0]
                    msg = choice.message
                    reasoning = getattr(msg, 'reasoning_content', None) or ''
                    content = getattr(msg, 'content', None) or ''
                    finish = getattr(choice, 'finish_reason', None)
                    raw_calls = getattr(msg, 'tool_calls', None) or []
                    for idx, call in enumerate(raw_calls):
                        tc_index = getattr(call, 'index', None)
                        key_idx = idx if tc_index is None else tc_index
                        fn = getattr(call, 'function', None)
                        tool_calls[key_idx] = dict(
                            id=getattr(call, 'id', None) or '',
                            type='function',
                            function=dict(
                                name=(getattr(fn, 'name', None) or '') if fn is not None else '',
                                arguments=(getattr(fn, 'arguments', None) or '') if fn is not None else '',
                            ),
                        )
                    output_received = bool(reasoning or content or tool_calls)
                    if allow_tool_calls and parameters.get('parallel_tool_calls') is False and len(tool_calls) > 1:
                        failure_kind = 'multiple_tool_calls_when_disabled'
                        raise ValueError('Multiple native tool indices in a single-call request')
                    if finish == 'length':
                        failure_kind = 'output_length_exceeded'
                        raise ValueError('Output truncated before a valid completed response')
                    save()
                phase = 'validating_response'
                if finish is None:
                    raise ValueError('Stream ended without a finish reason')
                # Some compatible gateways return complete native tool calls with stop.
                valid_tools = bool(allow_tool_calls and tool_calls and finish in {'tool_calls', 'stop'})
                if tool_calls and not valid_tools:
                    raise ValueError('Unexpected or incomplete tool calls')
                message = dict(role='assistant', content=content, reasoning_content=reasoning)
                if valid_tools:
                    calls = [tool_calls[i] for i in sorted(tool_calls)]
                    if any(not c['id'] or not c['function']['name'] for c in calls):
                        raise ValueError('Incomplete tool identity')
                    if 'tool_choice' in adjustments and isinstance(requested_parameters.get('tool_choice'), dict):
                        allowed = {tool['function']['name'] for tool in payload['tools']}
                        if any(call['function']['name'] not in allowed for call in calls):
                            failure_kind = 'unadvertised_tool_call'
                            raise ValueError('Response called a tool outside the declared set')
                    message['tool_calls'] = calls
                safe = redact(dict(id=response_id, model=returned_model, usage=usage,
                    archive_format='normalized_stream_response', choices=[dict(index=0,
                    finish_reason=finish, message=message)]), all_secrets)
                atomic_json(attempt / 'response.json', safe)
                (attempt / 'response.txt').write_text(safe['choices'][0]['message']['content'])
                (attempt / 'reasoning.txt').write_text(safe['choices'][0]['message']['reasoning_content'])
                if usage is not None and usage.get('prompt_tokens') is not None:
                    metrics.update(prompt_tokens=usage['prompt_tokens'], token_count_source='provider_usage')
                    atomic_json(attempt / 'input-metrics.json', metrics)
                atomic_json(attempt / 'result.json', dict(
                    status='received' if content.strip() or valid_tools else 'empty', finished_at=utc(),
                    elapsed_seconds=round(time.monotonic() - started, 3),
                    finish_reason=finish, timing=timings,
                    stream_mode='stream' if use_stream else 'non_stream'))
                if not content.strip() and not valid_tools:
                    raise ValueError('Stream returned no final answer')
                audit.finish(response=safe, usage=usage, metrics=dict(timing=timings, chunks=chunks_received))
                return safe['choices'][0]['message']['content'], attempt
            except BaseException as error:
                audit.finish(response=dict(content=content, tool_calls=list(tool_calls.values())),
                             usage=usage, error=error, metrics=dict(timing=timings, chunks=chunks_received))
                if not isinstance(error, Exception):
                    raise
                if isinstance(error, NoOutputTimeout):
                    failure_kind = 'no_output_timeout'
                elif isinstance(error, RequestDeadlineExceeded):
                    failure_kind = 'request_wall_time_exceeded'
                elif failure_kind is None and (isinstance(error,TimeoutError)
                        or type(error).__name__=='APITimeoutError'):
                    failure_kind = 'transport_timeout'
                elif (failure_kind is None and not output_received and isinstance(error, ValueError)
                        and str(error) in {
                            'Stream ended without a finish reason',
                            'Stream returned no final answer',
                            'Non-stream response contained no choices',
                        }):
                    failure_kind = 'empty_stream_response'
                public_error=StreamingRequestFailure('Streaming request failed; see archived attempt',
                    failure_kind=failure_kind,error_type=type(error).__name__,phase=phase,archive_ref=attempt,
                    output_received=output_received,chunks_received=chunks_received)
                timeout_detail=request_timeout_details(public_error)
                save()
                # Types/errno distinguish connection, header waits and broken streams
                # without persisting exception messages, URLs, headers or bodies.
                causes = []
                cause = error
                seen = set()
                while cause is not None and id(cause) not in seen and len(causes) < 8:
                    seen.add(id(cause))
                    item = dict(type=type(cause).__name__)
                    errno = getattr(cause, 'errno', None)
                    if isinstance(errno, int):
                        item['errno'] = errno
                    causes.append(item)
                    cause = cause.__cause__ or cause.__context__
                # Classify known parameter failures without recording gateway messages.
                body = getattr(error, 'body', None)
                diagnostic = json.dumps(body, ensure_ascii=False).lower() if body else ''
                provider_error = body.get('error', body) if isinstance(body, dict) else {}
                safe_provider = {}
                if isinstance(provider_error, dict):
                    for field in ('code', 'type', 'param'):
                        value = provider_error.get(field)
                        if isinstance(value, (str, int, float)) and len(str(value)) <= 200:
                            safe_provider[field] = value
                markers = [term for term in (
                    'max_completion_tokens', 'max_tokens', 'thinking_budget', 'enable_thinking',
                    'stream_options', 'stream', 'unsupported', 'not supported', 'minimum',
                    'maximum', 'greater', 'less', 'invalid', 'unknown', 'unrecognized',
                    'reasoning_effort', 'budget') if term in diagnostic]
                atomic_json(attempt / 'error.json', redact(dict(
                    error_type=type(error).__name__, http_status=getattr(error, 'status_code', None),
                    failure_phase=phase, failure_kind=failure_kind,
                    timeout_category=None if timeout_detail is None else timeout_detail['timeout_category'],
                    exception_chain=causes, chunks_received=chunks_received,
                    output_received=output_received, stream_mode='stream' if use_stream else 'non_stream',
                    request_total_seconds=total_seconds, no_output_seconds=no_output_seconds,
                    timing=timings, finished_at=utc(),
                    elapsed_seconds=round(time.monotonic() - started, 3),
                    partial_response_saved=True, parameter_error_markers=markers,
                    provider_error=safe_provider), all_secrets))
                remaining = overall_deadline - time.monotonic()
                if not output_received and _is_quota_error(error):
                    bad_slot = leased_slot if isinstance(leased_slot, int) else (preferred_slot if isinstance(preferred_slot, int) else (0 if slot_keys else None))
                    quarantined = _quarantine_slot(bad_slot, reason=str(error)[:180])
                    if len(slot_keys) > 1 and quota_rotations_left > 0 and len(quarantined) < len(slot_keys) and remaining > 1.0:
                        quota_rotations_left -= 1
                        _release_lease()
                        next_slot = next(
                            ((int(bad_slot or 0) + offset) % len(slot_keys)
                             for offset in range(1, len(slot_keys))
                             if ((int(bad_slot or 0) + offset) % len(slot_keys)) not in quarantined),
                            None,
                        )
                        if next_slot is not None:
                            preferred_slot = next_slot
                            print(
                                f'[StreamingRequest] API key slot #{int(bad_slot or 0) + 1} quota/balance exhausted; '
                                f'quarantined and retrying on slot #{next_slot + 1}.',
                                flush=True,
                            )
                            continue
                if (not output_received and zero_output_retries_used < max_zero_retries
                        and self._is_retryable_zero_output(error) and remaining > 1.0):
                    zero_output_retries_used += 1
                    delay = retry_backoff_s[min(zero_output_retries_used - 1, len(retry_backoff_s) - 1)] if retry_backoff_s else 0.0
                    _release_lease()
                    if leased_slot is not None and len(slot_keys) > 1:
                        preferred_slot = (int(leased_slot) + 1) % len(slot_keys)
                    time.sleep(min(delay, max(0.0, remaining - 1.0)))
                    continue
                if ((output_received or not use_stream) and finish is None
                        and midstream_retries_used < max_mid_retries
                        and self._is_retryable_midstream(error) and remaining > 2.0):
                    midstream_retries_used += 1
                    if fallback_non_stream:
                        use_stream = False
                    delay = retry_backoff_s[min(midstream_retries_used - 1, len(retry_backoff_s) - 1)] if retry_backoff_s else 0.0
                    _release_lease()
                    time.sleep(min(delay, max(0.0, remaining - 1.0)))
                    continue
                raise public_error from error
            finally:
                _release_lease()
