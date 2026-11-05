"""Typed transport diagnostics from invented responses; no network or credentials."""

import io
import json
import socket
import ssl
import unittest
from unittest.mock import Mock, patch

from eth_harness.client import BASE_URL, ClientError, EmptyAnswerError, SwissClient


CANARY = "invented-private-response-and-key-canary"


def event(content=None, *, finish=None):
    return b"data: " + json.dumps({
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": finish}],
    }).encode() + b"\n\n"


class ClientDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.network = patch("eth_harness.client.http.client.HTTPSConnection")
        self.factory = self.network.start()
        self.addCleanup(self.network.stop)
        self.tls = patch("eth_harness.client.verified_ssl_context", return_value=Mock())
        self.tls.start()
        self.addCleanup(self.tls.stop)
        self.connection = self.factory.return_value
        self.response = self.connection.getresponse.return_value
        self.response.status = 200
        self.headers = {}
        self.response.getheader.side_effect = self.headers.get
        self.response.read.return_value = json.dumps({
            "choices": [{"message": {"content": "invented answer"}, "finish_reason": "stop"}],
        }).encode()
        self.client = SwissClient(BASE_URL, "synthetic-test-key", "synthetic-model")
        self.messages = [{"role": "user", "content": "Invented diagnostic question."}]

    def complete(self):
        return self.client.complete(self.messages)

    def stream(self, body, validate=None):
        self.headers["Content-Type"] = "text/event-stream"
        self.response.readline.side_effect = io.BytesIO(body).readline
        return self.client.complete_json(self.messages, validate=validate or (lambda value: value["score"]))

    def assert_diagnostic(self, error, code, *, status=None, finish=None):
        self.assertEqual(error.code, code)
        self.assertEqual(error.http_status, status)
        self.assertEqual(error.finish_reason, finish)
        self.assertNotIn(CANARY, str(error))
        self.assertNotIn(CANARY, repr(error))
        self.assertNotIn(CANARY, repr(vars(error)))

    def assert_one_request(self):
        self.factory.assert_called_once()
        self.connection.request.assert_called_once()
        self.connection.close.assert_called_once()
        self.response.close.assert_called_once()

    def test_old_constructor_and_bounded_typed_metadata_are_compatible(self):
        error = ClientError("existing safe message")
        self.assertIsInstance(error, ValueError)
        self.assertEqual(str(error), "existing safe message")
        self.assert_diagnostic(error, "unknown")
        self.assertIsNone(error.retry_after_seconds)
        for bad_code, bad_status, bad_finish in (
            (CANARY, 600, CANARY), ([], True, []), (None, "429", None),
        ):
            with self.subTest(status=bad_status):
                error = ClientError("safe message", code=bad_code, http_status=bad_status,
                                    finish_reason=bad_finish)
                self.assert_diagnostic(error, "unknown")

    def test_http_status_is_preserved_without_reading_provider_error_bodies(self):
        for status, expected in ((429, "rate_limit"), (502, "http_error"), (302, "http_error")):
            with self.subTest(status=status):
                self.factory.reset_mock()
                self.response.status = status
                self.response.read.return_value = CANARY.encode()
                with self.assertRaises(ClientError) as caught:
                    self.complete()
                self.assert_diagnostic(caught.exception, expected, status=status)
                self.response.read.assert_not_called()
                if status == 429:
                    self.response.getheader.assert_called_once_with("Retry-After")
                else:
                    self.response.getheader.assert_not_called()
                self.assert_one_request()

    def test_retry_after_metadata_accepts_only_finite_nonnegative_numbers(self):
        for value, expected in ((0, 0.0), (12, 12.0), (3.5, 3.5),
                                (None, None), (True, None), (-1, None),
                                (float("inf"), None), (float("nan"), None),
                                (10 ** 1000, None), (CANARY, None), ([], None)):
            with self.subTest(value_type=type(value).__name__, expected=expected):
                error = ClientError("safe message", code="rate_limit", http_status=429,
                                    retry_after_seconds=value)
                self.assertEqual(error.retry_after_seconds, expected)
                self.assert_diagnostic(error, "rate_limit", status=429)

    def test_rate_limit_preserves_delay_for_stream_and_nonstream_without_retry(self):
        for stream in (False, True):
            for header, expected in (("90", 90.0), (" 3.5 ", 3.5), ("0", 0.0),
                                     ("Thu, 05 Nov 2026 12:02:00 GMT", 120.0),
                                     ("Thu, 05 Nov 2026 11:00:00 GMT", 0.0)):
                with self.subTest(stream=stream, header=header):
                    self.factory.reset_mock()
                    self.response.status = 429
                    self.headers["Retry-After"] = header
                    self.response.read.return_value = CANARY.encode()
                    # This timestamp is exactly 2026-11-05 12:00:00 UTC.
                    with patch("eth_harness.client.time.time", return_value=1793880000), \
                         self.assertRaises(ClientError) as caught:
                        self.stream(event(CANARY)) if stream else self.complete()
                    self.assertEqual(caught.exception.retry_after_seconds, expected)
                    self.assert_diagnostic(caught.exception, "rate_limit", status=429)
                    if "GMT" in header:
                        self.assertNotIn(header, repr(vars(caught.exception)))
                    self.response.read.assert_not_called()
                    self.response.readline.assert_not_called()
                    self.assert_one_request()

    def test_invalid_retry_after_is_discarded_without_losing_rate_limit_error(self):
        for header in (None, "", "-1", "nan", "inf", "1e999", CANARY,
                       "30\r\n" + CANARY, "１２", [], 30,
                       "Thu, 05 Nov 2026 12:02:00"):
            with self.subTest(header_type=type(header).__name__):
                self.factory.reset_mock()
                self.response.status = 429
                self.headers["Retry-After"] = header
                with self.assertRaises(ClientError) as caught:
                    self.complete()
                self.assertIsNone(caught.exception.retry_after_seconds)
                self.assert_diagnostic(caught.exception, "rate_limit", status=429)
                self.response.read.assert_not_called()
                self.assert_one_request()

    def test_socket_timeout_preserves_category_without_raw_exception_text(self):
        self.response.read.side_effect = TimeoutError(CANARY)
        with self.assertRaises(ClientError) as caught:
            self.complete()
        self.assert_diagnostic(caught.exception, "timeout")
        self.assertTrue(caught.exception.__suppress_context__)
        self.assert_one_request()

    def test_connection_failures_are_typed_and_sanitized_before_credentials(self):
        for underlying in (OSError(CANARY), socket.gaierror(CANARY), ssl.SSLError(CANARY)):
            with self.subTest(kind=type(underlying).__name__):
                self.factory.reset_mock()
                self.connection.connect.side_effect = underlying
                with self.assertRaises(ClientError) as caught:
                    self.complete()
                self.assert_diagnostic(caught.exception, "connection_error")
                self.assertTrue(caught.exception.__suppress_context__)
                self.connection.request.assert_not_called()
                self.connection.close.assert_called_once()

    def test_invalid_nonstream_json_and_completion_fields_are_distinguishable(self):
        for wire, expected in ((CANARY.encode(), "invalid_json"),
                               (json.dumps({"private": CANARY}).encode(), "invalid_fields")):
            with self.subTest(code=expected):
                self.factory.reset_mock()
                self.response.read.return_value = wire
                with self.assertRaises(ClientError) as caught:
                    self.complete()
                self.assert_diagnostic(caught.exception, expected)
                self.assert_one_request()

    def test_empty_final_answer_has_typed_output_limit_or_empty_answer(self):
        for finish, expected in (("length", "output_limit"), ("stop", "empty_answer")):
            with self.subTest(finish=finish):
                self.factory.reset_mock()
                self.response.read.return_value = json.dumps({
                    "choices": [{"message": {"content": "", "reasoning": CANARY},
                                 "finish_reason": finish}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 7},
                }).encode()
                with self.assertRaises(EmptyAnswerError) as caught:
                    self.complete()
                self.assert_diagnostic(caught.exception, expected, finish=finish)
                self.assertEqual(caught.exception.input_tokens, 12)
                self.assertEqual(caught.exception.output_tokens, 7)
                self.assertTrue(caught.exception.reasoning_present)
                self.assert_one_request()

    def test_refusal_keeps_only_recognized_finish_reason(self):
        self.response.read.return_value = json.dumps({
            "choices": [{"message": {"content": CANARY}, "finish_reason": "content_filter"}],
        }).encode()
        with self.assertRaises(ClientError) as caught:
            self.complete()
        self.assert_diagnostic(caught.exception, "refused", finish="content_filter")
        self.assert_one_request()

    def test_stream_json_fields_incomplete_and_length_have_distinct_codes(self):
        cases = (
            (b"data: " + CANARY.encode() + b"\n\n", None, "invalid_json", None),
            (event(CANARY), None, "invalid_json", None),
            (event('{"score":1}'), Mock(side_effect=ValueError(CANARY)), "invalid_fields", None),
            (event('{"score":', finish="stop"), None, "incomplete_stream", None),
            (b"data: [DONE]\n\n", None, "incomplete_stream", None),
            (event('{"score":1}', finish="length"), None, "output_limit", "length"),
        )
        for wire, validator, expected, finish in cases:
            with self.subTest(code=expected, finish=finish):
                self.factory.reset_mock()
                with self.assertRaises(ClientError) as caught:
                    self.stream(wire, validator)
                self.assert_diagnostic(caught.exception, expected, finish=finish)
                self.assert_one_request()

    def test_stream_transport_timeout_retains_typed_error(self):
        self.headers["Content-Type"] = "text/event-stream"
        self.response.readline.side_effect = TimeoutError(CANARY)
        with self.assertRaises(ClientError) as caught:
            self.client.complete_json(self.messages, validate=lambda value: value)
        self.assert_diagnostic(caught.exception, "timeout")
        self.assert_one_request()

    def test_stream_rate_limit_retains_status_without_reading_error_body(self):
        self.response.status = 429
        with self.assertRaises(ClientError) as caught:
            self.stream(event(CANARY))
        self.assert_diagnostic(caught.exception, "rate_limit", status=429)
        self.response.readline.assert_not_called()
        self.response.read.assert_not_called()
        self.assert_one_request()

    def test_negative_declared_length_remains_an_invalid_header_diagnostic(self):
        self.headers["Content-Length"] = "-1"
        with self.assertRaises(ClientError) as caught:
            self.complete()
        self.assert_diagnostic(caught.exception, "invalid_fields")
        self.response.read.assert_not_called()
        self.assert_one_request()

    def test_unsupported_stream_and_provider_error_have_distinct_codes(self):
        with self.assertRaises(ClientError) as caught:
            self.client.complete_json(self.messages, validate=lambda value: value)
        self.assert_diagnostic(caught.exception, "unsupported_stream")
        self.assert_one_request()
        self.factory.reset_mock()
        with self.assertRaises(ClientError) as caught:
            self.stream(b"event: error\ndata: " + CANARY.encode() + b"\n\n")
        self.assert_diagnostic(caught.exception, "provider_error")
        self.assert_one_request()

    def test_request_validation_is_typed_without_network_access(self):
        with self.assertRaises(ClientError) as caught:
            self.client.complete([{"role": "user", "content": {"private": CANARY}}])
        self.assert_diagnostic(caught.exception, "request_error")
        self.factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
