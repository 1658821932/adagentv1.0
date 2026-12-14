"""Bounded recovery for transport errors, upstream HTTP 5xx, and transient dropped SSE streams."""


RETRY_DELAYS_SECONDS = (2.0, 4.0, 8.0, 15.0)
UPSTREAM_RETRY_DELAYS_SECONDS = (5.0, 15.0, 30.0, 45.0)


def _is_dropped_stream(error: BaseException) -> bool:
    return isinstance(error, RuntimeError) and "stream ended without a completion marker" in str(error).lower()


def call_with_connection_retries(operation, *, metrics=None, sleep=None, notify=None):
    try:
        from openai import APIConnectionError, APITimeoutError, InternalServerError
        upstream_errors = (InternalServerError,)
        retryable_errors = (APIConnectionError, APITimeoutError, *upstream_errors)
    except ImportError:
        upstream_errors = retryable_errors = ()
    from mcp_servers.runtime import trace_context
    from time import sleep as default_sleep

    pause = sleep or default_sleep
    max_retries = len(RETRY_DELAYS_SECONDS)
    for attempt in range(max_retries + 1):
        try:
            with trace_context(llm_attempt=attempt + 1):
                return operation()
        except BaseException as error:
            dropped = _is_dropped_stream(error)
            if not (dropped or isinstance(error, retryable_errors)):
                raise
            stalled_timeout = isinstance(error, APITimeoutError) if retryable_errors else False
            chunks = metrics().get('chunks', 0) if metrics is not None else 0
            # Bound mid-stream stalled timeout retries to at most 1 attempt to recover single socket hangs without burning full retry budget
            if (chunks and not dropped and (not stalled_timeout or attempt >= 1)) or attempt == max_retries:
                raise
            delays = (UPSTREAM_RETRY_DELAYS_SECONDS if (isinstance(error, upstream_errors) or dropped)
                      else RETRY_DELAYS_SECONDS)
            delay = delays[attempt]
            if notify is not None:
                notify(attempt + 1, delay, error)
            pause(delay)
