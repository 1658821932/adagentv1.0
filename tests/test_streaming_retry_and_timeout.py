"""Tests for streaming zero-output fast fail, 300s timeout cap, and in-stage recovery."""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

ADV_DIR = Path(__file__).resolve().parents[1] / "mcp_servers/scene_editing/core/adversarial"
if str(ADV_DIR) not in sys.path:
    sys.path.insert(0, str(ADV_DIR))

from streaming_requests import (NoOutputTimeout, StreamingRequestArchive, deadline_events,
                               StreamingRequestFailure, RequestDeadlineExceeded, request_timeout_details)
from defense_request_recovery import retryable_request


class StreamingRetryAndTimeoutTests(unittest.TestCase):
    def test_deadline_events_fails_fast_when_zero_output_received(self):
        class HangingStream:
            def __enter__(self):
                time.sleep(0.5)
                return self

            def __exit__(self, *args):
                return False

            def __iter__(self):
                return iter(())

            def close(self):
                return None

        started = time.monotonic()
        with self.assertRaises(NoOutputTimeout):
            list(deadline_events(HangingStream, seconds=5.0, no_output_seconds=0.08))
        self.assertLess(time.monotonic() - started, 0.4)

    def test_streaming_archive_retries_zero_output_then_succeeds(self):
        calls = []

        class HangingThenOkClient:
            def __init__(self):
                self.chat = NS(completions=NS(create=self.create))

            def create(self, **kwargs):
                calls.append(kwargs["timeout"])
                if len(calls) == 1:
                    class Hanging:
                        def __enter__(self):
                            time.sleep(0.5)
                            return self

                        def __exit__(self, *args):
                            return False

                        def __iter__(self):
                            return iter(())

                        def close(self):
                            return None

                    return Hanging()

                chunk = NS(
                    model="test-model",
                    id="resp-1",
                    usage=NS(model_dump=lambda: {"prompt_tokens": 5}),
                    choices=[NS(index=0, delta=NS(reasoning_content=None, content='{"ok":true}', tool_calls=None), finish_reason="stop")],
                )

                class OkStream:
                    def __enter__(self):
                        return self

                    def __exit__(self, *args):
                        return False

                    def __iter__(self):
                        return iter([chunk])

                    def close(self):
                        return None

                return OkStream()

        profile = {
            "api_key": "fixture-secret-key",
            "base_url": "https://example.invalid/v1",
            "model": "kimi-k3",
            "timeout": 300,
        }
        with tempfile.TemporaryDirectory() as tmp:
            archive = StreamingRequestArchive(Path(tmp) / "requests", HangingThenOkClient(), profile)
            text, attempt = archive.complete(
                "turn_01",
                [{"role": "user", "content": "hi"}],
                total_seconds=10,
                no_output_seconds=0.08,
                retries=2,
                retry_backoff_s=(0.01,),
            )
            self.assertEqual(text, '{"ok":true}')
            self.assertEqual(attempt.name, "attempt_002")
            err = json.loads((attempt.parent / "attempt_001/error.json").read_text())
            self.assertEqual(err["error_type"], "NoOutputTimeout")
            self.assertEqual(err["failure_kind"], "no_output_timeout")
            self.assertIs(err["output_received"], False)
            self.assertTrue(all(t <= 10.0 for t in calls))

    def test_streaming_archive_does_not_retry_after_partial_output(self):
        calls = []

        class PartialThenFailClient:
            def __init__(self):
                self.chat = NS(completions=NS(create=self.create))

            def create(self, **kwargs):
                calls.append(1)

                class PartialStream:
                    def __enter__(self):
                        return self

                    def __exit__(self, *args):
                        return False

                    def __iter__(self):
                        yield NS(
                            model="test-model",
                            id="resp-1",
                            usage=None,
                            choices=[NS(index=0, delta=NS(reasoning_content="thinking", content=None, tool_calls=None), finish_reason=None)],
                        )
                        raise TimeoutError("mid-stream disconnect")

                    def close(self):
                        return None

                return PartialStream()

        profile = {"api_key": "", "base_url": "https://example.invalid/v1", "model": "kimi-k3", "timeout": 300}
        with tempfile.TemporaryDirectory() as tmp:
            archive = StreamingRequestArchive(Path(tmp) / "requests", PartialThenFailClient(), profile)
            with self.assertRaisesRegex(StreamingRequestFailure, "Streaming request failed") as caught:
                archive.complete("turn_01", [{"role": "user", "content": "hi"}], retries=2, retry_backoff_s=(0.01,))
            self.assertEqual(len(calls), 1)
            self.assertEqual(caught.exception.error_type,"TimeoutError")
            self.assertEqual(caught.exception.phase,"reading_response_stream")
            self.assertIsInstance(caught.exception.__cause__,TimeoutError)
            self.assertEqual(caught.exception.failure_kind,'transport_timeout')
            self.assertIs(caught.exception.output_received,True)

    def test_streaming_archive_midstream_retry_falls_back_to_non_stream(self):
        calls = []

        class UpstreamError(Exception):
            pass

        UpstreamError.__name__ = "APIError"

        class MidstreamThenNonStreamClient:
            def __init__(self):
                self.chat = NS(completions=NS(create=self.create))

            def create(self, **kwargs):
                calls.append(kwargs.get("stream"))
                if len(calls) == 1:
                    class BrokenStream:
                        def __enter__(self):
                            return self

                        def __exit__(self, *args):
                            return False

                        def __iter__(self):
                            yield NS(
                                model="test-model",
                                id="resp-1",
                                usage=None,
                                choices=[NS(index=0, delta=NS(reasoning_content="thinking", content=None, tool_calls=None), finish_reason=None)],
                            )
                            err = UpstreamError("upstream disconnected")
                            err.body = {"error": {"type": "upstream_error"}}
                            raise err

                        def close(self):
                            return None

                    return BrokenStream()

                return NS(
                    model="test-model",
                    id="resp-2",
                    usage=NS(model_dump=lambda: {"prompt_tokens": 11}),
                    choices=[
                        NS(
                            index=0,
                            finish_reason="tool_calls",
                            message=NS(
                                content="",
                                reasoning_content="",
                                tool_calls=[
                                    NS(
                                        index=0,
                                        id="call_1",
                                        function=NS(name="construct_attack_candidates", arguments='{"reason":"ok"}'),
                                    )
                                ],
                            ),
                        )
                    ],
                )

        profile = {"api_key": "", "base_url": "https://example.invalid/v1", "model": "gpt-6.2-sol", "timeout": 300}
        with tempfile.TemporaryDirectory() as tmp:
            archive = StreamingRequestArchive(Path(tmp) / "requests", MidstreamThenNonStreamClient(), profile)
            text, attempt = archive.complete(
                "edit_05",
                [{"role": "user", "content": "hi"}],
                allow_tool_calls=True,
                retries=2,
                retry_backoff_s=(0.01, 0.01),
                midstream_retries=2,
                fallback_non_stream=True,
            )
            self.assertEqual(calls, [True, False])
            self.assertEqual(attempt.name, "attempt_002")
            res = json.loads((attempt / "result.json").read_text())
            self.assertEqual(res["stream_mode"], "non_stream")
            resp = json.loads((attempt / "response.json").read_text())
            self.assertEqual(resp["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "construct_attack_candidates")

    def test_defense_request_recovery_accepts_no_output_timeout_on_latest_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "defense"
            run_dir.mkdir(parents=True)
            (run_dir / "summary.json").write_text(
                json.dumps({"stop_reason": "request_or_execution_failed", "selected_candidate_id": None, "model_actions": 1})
            )
            attempt2 = run_dir / "requests/turn_02_abc/attempt_002"
            attempt2.mkdir(parents=True)
            (attempt2 / "error.json").write_text(
                json.dumps({"error_type": "NoOutputTimeout", "chunks_received": 0, "output_received": False})
            )
            found = retryable_request(run_dir)
            self.assertIsNotNone(found)
            self.assertEqual(found["turn"], 2)
            self.assertEqual(found["error_type"], "NoOutputTimeout")

    def test_streaming_archive_handles_trailing_chunk_with_none_delta(self):
        chunks = [
            NS(
                model="MiniMax-M4",
                id="resp-mm-1",
                usage=None,
                choices=[
                    NS(
                        index=0,
                        delta=NS(
                            reasoning_content="plan",
                            content=None,
                            tool_calls=[
                                NS(
                                    index=0,
                                    id="call_mm_1",
                                    function=NS(name="add_vehicle", arguments='{"reason":"ok"}'),
                                )
                            ],
                        ),
                        finish_reason="tool_calls",
                    )
                ],
            ),
            NS(
                model="MiniMax-M4",
                id="resp-mm-1",
                usage=NS(model_dump=lambda: {"prompt_tokens": 205, "completion_tokens": 12}),
                choices=[NS(index=0, delta=None, finish_reason="tool_calls")],
            ),
        ]

        class OkStream:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def __iter__(self):
                return iter(chunks)

            def close(self):
                return None

        client = NS(chat=NS(completions=NS(create=lambda **kwargs: OkStream())))
        profile = {"api_key": "", "base_url": "https://example.invalid/v1", "model": "MiniMax-M4", "timeout": 300}
        with tempfile.TemporaryDirectory() as tmp:
            archive = StreamingRequestArchive(Path(tmp) / "requests", client, profile)
            text, attempt = archive.complete(
                "object_01",
                [{"role": "user", "content": "select"}],
                allow_tool_calls=True,
                retries=0,
                midstream_retries=0,
            )
            self.assertEqual(text, "")
            resp = json.loads((attempt / "response.json").read_text())
            self.assertEqual(resp["usage"]["prompt_tokens"], 205)
            self.assertEqual(resp["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "add_vehicle")

    def test_streaming_archive_retries_zero_output_empty_3chunk_stream(self):
        calls = []

        def empty_stream():
            chunks = [
                NS(model="MiniMax-M4", id="e1", usage=None, choices=[NS(index=0, delta=NS(reasoning_content="", content="", tool_calls=None), finish_reason=None)]),
                NS(model="MiniMax-M4", id="e1", usage=None, choices=[]),
                NS(model="MiniMax-M4", id="e1", usage=NS(model_dump=lambda: {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}), choices=[]),
            ]
            class S:
                def __enter__(self): return self
                def __exit__(self, *args): return False
                def __iter__(self): return iter(chunks)
                def close(self): return None
            return S()

        def ok_stream():
            chunk = NS(
                model="MiniMax-M4",
                id="ok-1",
                usage=NS(model_dump=lambda: {"prompt_tokens": 100, "completion_tokens": 20}),
                choices=[NS(index=0, delta=NS(reasoning_content="ok", content="", tool_calls=[NS(index=0, id="c1", function=NS(name="add_vehicle", arguments='{"reason":"ok"}'))]), finish_reason="tool_calls")],
            )
            class S:
                def __enter__(self): return self
                def __exit__(self, *args): return False
                def __iter__(self): return iter([chunk])
                def close(self): return None
            return S()

        def create(**kwargs):
            calls.append(1)
            return empty_stream() if len(calls) <= 2 else ok_stream()

        client = NS(chat=NS(completions=NS(create=create)))
        profile = {"api_key": "", "base_url": "https://example.invalid/v1", "model": "MiniMax-M4", "timeout": 300}
        with tempfile.TemporaryDirectory() as tmp:
            archive = StreamingRequestArchive(Path(tmp) / "requests", client, profile)
            _, attempt = archive.complete(
                "edit_03",
                [{"role": "user", "content": "edit"}],
                allow_tool_calls=True,
                retries=3,
                retry_backoff_s=(0.01, 0.01, 0.01),
                midstream_retries=0,
            )
            self.assertEqual(len(calls), 3)
            self.assertEqual(attempt.name, "attempt_003")
            err1 = json.loads((attempt.parent / "attempt_001/error.json").read_text())
            self.assertEqual(err1["failure_kind"], "empty_stream_response")
            self.assertEqual(err1["chunks_received"], 3)
            self.assertIs(err1["output_received"], False)

        # Verify partial reasoning without finish_reason does NOT use zero-output retry when midstream_retries=0.
        partial_calls = []

        def create_partial(**kwargs):
            partial_calls.append(1)
            class S:
                def __enter__(self): return self
                def __exit__(self, *args): return False
                def __iter__(self):
                    yield NS(model="MiniMax-M4", id="p1", usage=None, choices=[NS(index=0, delta=NS(reasoning_content="thought", content="", tool_calls=None), finish_reason=None)])
                def close(self): return None
            return S()

        with tempfile.TemporaryDirectory() as tmp:
            archive = StreamingRequestArchive(Path(tmp) / "requests", NS(chat=NS(completions=NS(create=create_partial))), profile)
            with self.assertRaises(StreamingRequestFailure):
                archive.complete("edit_04", [{"role": "user", "content": "edit"}], allow_tool_calls=True, retries=3, retry_backoff_s=(0.01,), midstream_retries=0)
            self.assertEqual(len(partial_calls), 1)


if __name__ == "__main__":
    unittest.main()
