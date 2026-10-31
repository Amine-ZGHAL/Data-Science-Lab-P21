"""Synthetic streaming transport checks; no credentials or live API requests."""

import http.client
import io
import json
import os
import socket
import ssl
import unittest
from unittest.mock import Mock, patch

from eth_harness.client import API_HOST, BASE_URL, ClientError, SwissClient


def event(value):
    return b"data: " + json.dumps(value, ensure_ascii=False).encode() + b"\n\n"


def chunk(content=None, *, finish=None, **delta_fields):
    delta = {"content": content, **delta_fields}
    return {"object": "chat.completion.chunk", "choices": [
        {"index": 0, "delta": delta, "finish_reason": finish},
    ]}


class StreamingClientTests(unittest.TestCase):
    def setUp(self):
        self.network = patch("eth_harness.client.http.client.HTTPSConnection")
        self.factory = self.network.start()
        self.addCleanup(self.network.stop)
        self.connection = self.factory.return_value
        self.response = self.connection.getresponse.return_value
        self.response.status = 200
        self.headers = {"Content-Type": "text/event-stream; charset=utf-8"}
        self.response.getheader.side_effect = self.headers.get
        self.client = SwissClient(BASE_URL, "synthetic-test-key", "synthetic-model")
        self.messages = [{"role": "user", "content": "Invented grading request."}]
        self.set_stream(event(chunk('{"score":1}')))

    def set_stream(self, body):
        self.body = io.BytesIO(body)
        self.response.readline.side_effect = self.body.readline

    def complete(self, validate=None, max_tokens=None):
        return self.client.complete_json(self.messages, max_tokens,
                                         validate=validate if validate is not None else lambda value: value["score"])

    def assert_closed_once(self):
        self.response.close.assert_called_once()
        self.connection.close.assert_called_once()
        self.factory.assert_called_once()
        self.connection.request.assert_called_once()
        self.response.read.assert_not_called()

    def test_closes_as_soon_as_valid_object_arrives_without_consuming_following_events(self):
        accepted = event(chunk('{"score":')) + event(chunk('1}'))
        trailing = event({"error": "must never read this"}) + b"data: [DONE]\n\n"
        self.set_stream(accepted + trailing)
        validator = Mock(return_value="accepted")
        result = self.complete(validator)
        validator.assert_called_once_with({"score": 1})
        self.assertEqual(result.content, '{"score":1}')
        self.assertEqual(result.finish_reason, "stop")
        self.assertIsNone(result.input_tokens)
        self.assertIsNone(result.output_tokens)
        self.assertEqual(self.body.tell(), len(accepted))
        self.assert_closed_once()
        request = json.loads(self.connection.request.call_args.kwargs["body"])
        self.assertTrue(request["stream"])
        self.assertEqual(request["n"], 1)
        self.assertNotIn("max_tokens", request)
        self.assertNotIn("max_completion_tokens", request)
        self.assertNotIn("stream_options", request)
        self.assertEqual(self.connection.request.call_args.args, ("POST", "/v1/chat/completions"))
        self.assertEqual(self.connection.request.call_args.kwargs["headers"]["Accept"], "text/event-stream")

    def test_nested_escaped_unicode_and_fenced_json_frame_across_single_character_deltas(self):
        expected = {"score": 1, "detail": [{"text": 'quote " braces } [ backslash \\ and Zürich ☃'}]}
        content = json.dumps(expected, ensure_ascii=False)
        for opening in ("", "```json\n", "```\r\n"):
            with self.subTest(fenced=bool(opening)):
                self.factory.reset_mock()
                accepted = b"".join(event(chunk(char)) for char in opening + content)
                self.set_stream(accepted + event(chunk("\n```")))
                validator = Mock()
                result = self.complete(validator)
                validator.assert_called_once_with(expected)
                self.assertEqual(json.loads(result.content), expected)
                self.assertEqual(self.body.tell(), len(accepted))
                self.assert_closed_once()

    def test_ignores_both_reasoning_fields_and_does_not_retain_their_text(self):
        self.set_stream(event(chunk(reasoning_content='{"score":0,"secret":"private reasoning"}'))
                        + event(chunk(reasoning='{"score":0,"secret":"private other reasoning"}'))
                        + event(chunk('{"score":1}')))
        validator = Mock()
        result = self.complete(validator)
        validator.assert_called_once_with({"score": 1})
        self.assertNotIn("private", result.content)
        self.assertNotIn("private", repr(result))
        self.assert_closed_once()

    def test_usage_received_before_acceptance_is_preserved_including_actual_zero(self):
        self.set_stream(event({"choices": [], "usage": {"prompt_tokens": 0, "completion_tokens": 9,
                                                         "total_tokens": 9,
                                                         "completion_tokens_details": {"reasoning_tokens": 8}}})
                        + event(chunk('{"score":1}')))
        result = self.complete()
        self.assertEqual((result.input_tokens, result.output_tokens), (0, 9))
        self.assert_closed_once()

    def test_usage_in_same_chunk_is_checked_and_preserved_before_acceptance(self):
        value = chunk('{"score":1}', finish="stop")
        value["usage"] = {"prompt_tokens": 3, "completion_tokens": 4}
        self.set_stream(event(value))
        result = self.complete()
        self.assertEqual((result.input_tokens, result.output_tokens), (3, 4))

    def test_incomplete_or_reasoning_only_done_and_eof_never_succeed(self):
        for ending in (b"", b"data: [DONE]\n\n", event(chunk(finish="stop"))):
            for partial in ('{"score":', ""):
                with self.subTest(ending_bytes=len(ending), partial=bool(partial)):
                    self.factory.reset_mock()
                    self.set_stream(event(chunk(partial, reasoning_content="private reasoning")) + ending)
                    validator = Mock()
                    with self.assertRaisesRegex(ClientError, "without a complete valid grading answer") as caught:
                        self.complete(validator)
                    validator.assert_not_called()
                    self.assertNotIn("private", repr(caught.exception))
                    self.assert_closed_once()

    def test_invalid_or_schema_rejected_objects_fail_without_retry_or_raw_diagnostics(self):
        for content in ('{"score":1,"score":0}', '{"score":NaN}', '{"score":Infinity}',
                        '{"score":1e999}', '{"score":}', '{"score":[1}}', '[]', 'answer: {"score":1}'):
            with self.subTest(synthetic_content=content):
                self.factory.reset_mock()
                self.set_stream(event(chunk(content)))
                with self.assertRaisesRegex(ClientError, "invalid grading JSON"):
                    self.complete()
                self.assert_closed_once()
        self.factory.reset_mock()
        self.set_stream(event(chunk('{"score":1}')))
        with self.assertRaisesRegex(ClientError, "invalid grading fields") as caught:
            self.complete(Mock(side_effect=ValueError("private rubric synthetic-test-key")))
        self.assertTrue(caught.exception.__suppress_context__)
        self.assertNotIn("private", str(caught.exception))
        self.assertNotIn("synthetic-test-key", repr(caught.exception))
        self.assert_closed_once()

    def test_same_chunk_failures_are_checked_before_accepting_valid_json(self):
        cases = [chunk('{"score":1}', finish="length"), chunk('{"score":1}', finish="content_filter"),
                 chunk('{"score":1}', finish="tool_calls"), chunk('{"score":1}', refusal="private refusal"),
                 chunk('{"score":1}', tool_calls=[{"private": "tool"}]),
                 chunk('{"score":1}', function_call={"private": "tool"})]
        for value in cases:
            with self.subTest(case=cases.index(value)):
                self.factory.reset_mock()
                self.set_stream(event(value))
                validator = Mock()
                with self.assertRaises(ClientError) as caught:
                    self.complete(validator)
                self.assertNotIn("private", repr(caught.exception))
                validator.assert_not_called()
                self.assert_closed_once()

    def test_malformed_chunks_and_usage_are_rejected_without_echoing_provider_data(self):
        invalid = [[], {"error": "private error"}, {"choices": []}, {"choices": [None]},
                   {"object": "private", "choices": []}, {"choices": "private"}]
        for field, value in (("index", True), ("index", 1), ("index", None), ("delta", None),
                             ("delta", {"content": []}), ("delta", {"role": "user"}),
                             ("delta", {"reasoning_content": {"private": 1}}),
                             ("finish_reason", "private")):
            malformed = chunk('{"score":1}')
            malformed["choices"][0][field] = value
            invalid.append(malformed)
        for usage in ([], {"prompt_tokens": True}, {"completion_tokens": -1},
                      {"total_tokens": "private"}, {"completion_tokens_details": []},
                      {"completion_tokens_details": {"reasoning_tokens": "private"}}):
            malformed = chunk('{"score":1}')
            malformed["usage"] = usage
            invalid.append(malformed)
        for value in invalid:
            with self.subTest(case=invalid.index(value)):
                self.factory.reset_mock()
                self.set_stream(event(value))
                with self.assertRaises(ClientError) as caught:
                    self.complete()
                self.assertNotIn("private", repr(caught.exception))
                self.assert_closed_once()

    def test_sse_comments_multiline_data_and_crlf_are_supported(self):
        data = json.dumps(chunk('{"score":1}'), indent=2)
        wire = b": synthetic heartbeat\r\n\r\n" + b"event: message\r\n"
        wire += b"".join(b"data: " + line.encode() + b"\r\n" for line in data.splitlines()) + b"\r\n"
        self.set_stream(wire)
        self.assertEqual(json.loads(self.complete().content), {"score": 1})

    def test_sse_errors_utf8_invalid_json_and_incomplete_events_fail_safely(self):
        cases = [b"event: error\ndata: private provider error\n\n", b"data: private invalid json\n\n",
                 b"data: \xff\n\n", b'data: {"choices":NaN}\n\n',
                 b'data: {"choices":[],"choices":[]}\n\n', event(chunk('{"score":1}')).rstrip(b"\n")]
        for wire in cases:
            with self.subTest(bytes=len(wire)):
                self.factory.reset_mock()
                self.set_stream(wire)
                with self.assertRaises(ClientError) as caught:
                    self.complete()
                self.assertNotIn("private", repr(caught.exception))
                self.assert_closed_once()

    def test_requires_sse_content_type(self):
        for mime in (None, "application/json", "text/plain", "text/event-stream-bad"):
            with self.subTest(mime=mime):
                self.factory.reset_mock()
                self.headers["Content-Type"] = mime
                with self.assertRaisesRegex(ClientError, "did not return an event stream"):
                    self.complete()
                self.response.readline.assert_not_called()
                self.assert_closed_once()

    def test_accepts_stream_longer_than_previous_eight_mib_cap_without_retaining_reasoning(self):
        reasoning_event = event(chunk(reasoning_content="synthetic reasoning " * 400))
        metadata = reasoning_event * (8 * 1024 * 1024 // len(reasoning_event) + 1)
        self.assertGreater(len(metadata), 8 * 1024 * 1024)
        accepted = metadata + event(chunk('{"score":1}'))
        self.set_stream(accepted + event({"error": "must not consume trailing events"}))
        result = self.complete()
        self.assertEqual(result.content, '{"score":1}')
        self.assertEqual(self.body.tell(), len(accepted))
        self.assertNotIn("synthetic reasoning", result.content)
        self.assertNotIn("synthetic reasoning", repr(result))
        self.assertTrue(all(item == unittest.mock.call() for item in self.response.readline.call_args_list))
        self.assert_closed_once()

    def test_accepts_single_sse_line_longer_than_previous_response_cap(self):
        reasoning = "synthetic reasoning " * (8 * 1024 * 1024 // 19 + 1)
        self.set_stream(event(chunk(reasoning_content=reasoning)) + event(chunk('{"score":1}')))
        self.assertGreater(len(reasoning), 8 * 1024 * 1024)
        self.assertEqual(self.complete().content, '{"score":1}')
        self.assert_closed_once()

    def test_explicit_budget_and_reasoning_effort_preserve_wire_settings(self):
        self.client = SwissClient(BASE_URL, "synthetic-test-key", "CSCS-Inference/zai-org/GLM-5.3",
                                  reasoning_effort="low")
        self.complete(max_tokens=100_000_000)
        payload = json.loads(self.connection.request.call_args.kwargs["body"])
        self.assertEqual(payload["max_tokens"], 100_000_000)
        self.assertEqual(payload["reasoning_effort"], "low")
        self.assert_closed_once()

    def test_same_direct_tls_security_and_timeouts_apply_to_streaming(self):
        with patch.dict(os.environ, {"HTTPS_PROXY": "https://unapproved.invalid"}):
            self.complete()
        args, kwargs = self.factory.call_args
        self.assertEqual(args, (API_HOST,))
        self.assertEqual(kwargs["port"], 443)
        self.assertTrue(kwargs["context"].check_hostname)
        self.assertEqual(kwargs["context"].verify_mode, ssl.CERT_REQUIRED)
        self.connection.connect.assert_called_once()
        self.connection.sock.settimeout.assert_called_once_with(self.client.timeout)

    def test_read_failures_are_sanitized_and_connection_is_closed_without_retry(self):
        cases = [(TimeoutError("private"), "waiting for the response"),
                 (OSError("private"), "connection failed"),
                 (http.client.HTTPException("private"), "connection failed"),
                 (ssl.SSLError("private"), "secure HTTPS connection"),
                 (socket.gaierror("private"), "hostname")]
        for error, expected in cases:
            with self.subTest(kind=type(error).__name__):
                self.factory.reset_mock()
                self.response.readline.side_effect = error
                with self.assertRaisesRegex(ClientError, expected) as caught:
                    self.complete()
                self.assertNotIn("private", repr(caught.exception))
                self.assertIn("No retry was attempted", str(caught.exception).replace("no retry", "No retry"))
                self.assert_closed_once()

    def test_http_errors_redirects_and_invalid_request_fail_before_stream_read(self):
        for status in (302, 401, 500):
            with self.subTest(status=status):
                self.factory.reset_mock()
                self.response.status = status
                with self.assertRaises(ClientError):
                    self.complete()
                self.response.readline.assert_not_called()
                self.assert_closed_once()
        self.factory.reset_mock()
        for count in (True, 0, -1, 1.5):
            with self.assertRaises(ClientError):
                self.complete(max_tokens=count)
        with self.assertRaises(ClientError):
            self.client.complete_json(self.messages, validate=None)
        self.factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
