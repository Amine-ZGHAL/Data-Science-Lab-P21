"""Full solver-stream tests with invented input and a mocked HTTPS transport."""

import http.client
import json
import unittest

from eth_harness.client import API_HOST, BASE_URL, ClientError, EmptyAnswerError, SwissClient
from eth_harness.question_controls import request_group_scope
from eth_harness.storage import HarnessError
import test_streaming_client
from test_streaming_client import chunk, event


DONE = b"data: [DONE]\n\n"


class FullSolverStreamTests(unittest.TestCase):
    setUp = test_streaming_client.StreamingClientTests.setUp
    set_stream = test_streaming_client.StreamingClientTests.set_stream
    assert_closed_once = test_streaming_client.StreamingClientTests.assert_closed_once

    def complete(self, max_tokens=None):
        return self.client.complete_stream(self.messages, max_tokens=max_tokens)

    def test_normal_stream_preserves_final_content_and_usage(self):
        body = (event(chunk(reasoning_content="private invented reasoning"))
                + event(chunk("Invented ")) + event(chunk("answer", finish="stop", tool_calls=[]))
                + event({"choices": [], "usage": {"prompt_tokens": 0, "completion_tokens": 9,
                    "completion_tokens_details": {"reasoning_tokens": 7}}}) + DONE)
        trailing = event({"error": "past end of completed stream"})
        self.set_stream(body + trailing)
        result = self.complete()
        self.assertEqual((result.content, result.finish_reason), ("Invented answer", "stop"))
        self.assertEqual((result.input_tokens, result.output_tokens), (0, 9))
        self.assertEqual(self.body.tell(), len(body))
        self.assertNotIn("private", result.content)
        self.assertNotIn("private", repr(result))
        self.assertFalse(hasattr(result, "reasoning_content"))
        self.assert_closed_once()

    def test_trailing_usage_with_empty_single_choice_preserves_finished_answer(self):
        terminal = {"object": "chat.completion.chunk", "choices": [
            {"index": 0, "delta": {}, "finish_reason": "stop"}]}
        usage_trailer = {"object": "chat.completion.chunk", "choices": [
            {"index": 0, "delta": {}, "finish_reason": None}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18,
                      "completion_tokens_details": {"reasoning_tokens": 3}}}
        body = (event(chunk("Invented ")) + event(chunk("answer"))
                + event(terminal) + event(usage_trailer) + DONE)
        self.set_stream(body + event(chunk("past the completed stream")))
        result = self.complete()
        self.assertEqual((result.content, result.finish_reason), ("Invented answer", "stop"))
        self.assertEqual((result.input_tokens, result.output_tokens), (11, 7))
        self.assertEqual(self.body.tell(), len(body))
        self.assert_closed_once()

    def test_usage_trailer_never_allows_late_content_or_invalid_choice_fields(self):
        invalid_choices = [
            {"index": 0, "delta": {"content": "private late answer"}, "finish_reason": None},
            {"index": 0, "delta": {"reasoning_content": "private late reasoning"}, "finish_reason": None},
            {"index": 0, "delta": {"tool_calls": [{"id": "private"}]}, "finish_reason": None},
            {"index": 0, "delta": {"function_call": {}}, "finish_reason": None},
            {"index": 0, "delta": {"refusal": "private refusal"}, "finish_reason": None},
            {"index": 0, "delta": None, "finish_reason": None},
            {"index": 0, "delta": [], "finish_reason": None},
            {"index": 1, "delta": {}, "finish_reason": None},
            {"index": False, "delta": {}, "finish_reason": None},
            {"delta": {}, "finish_reason": None},
            {"index": 0, "delta": {}, "finish_reason": "stop"},
            {"index": 0, "delta": {}, "finish_reason": "length"},
            {"index": 0, "delta": {}, "finish_reason": "content_filter"},
        ]
        for case_index, choice in enumerate(invalid_choices):
            with self.subTest(case=case_index):
                self.factory.reset_mock()
                trailer = {"object": "chat.completion.chunk", "choices": [choice],
                           "usage": {"prompt_tokens": 11, "completion_tokens": 7}}
                self.set_stream(event(chunk("Invented answer", finish="stop")) + event(trailer) + DONE)
                with self.assertRaises(ClientError) as caught:
                    self.complete()
                self.assertEqual(caught.exception.code, "invalid_fields")
                self.assertNotIn("private", str(caught.exception))
                self.assert_closed_once()

    def test_empty_trailing_choice_requires_valid_usage_metadata(self):
        for case_index, usage in enumerate((None, [], {"prompt_tokens": True},
                                           {"completion_tokens": -1},
                                           {"completion_tokens_details": []})):
            with self.subTest(case=case_index):
                self.factory.reset_mock()
                trailer = {"object": "chat.completion.chunk", "choices": [
                    {"index": 0, "delta": {}, "finish_reason": None}], "usage": usage}
                self.set_stream(event(chunk("Invented answer", finish="stop")) + event(trailer) + DONE)
                with self.assertRaises(ClientError) as caught:
                    self.complete()
                self.assertEqual(caught.exception.code, "invalid_fields")
                self.assert_closed_once()

    def test_visible_answer_and_usage_survive_missing_terminal_markers(self):
        trailer = {"object": "chat.completion.chunk", "choices": [
            {"index": 0, "delta": {}, "finish_reason": None}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7}}
        for has_stop, has_done in ((True, False), (False, True), (False, False)):
            with self.subTest(stop=has_stop, done=has_done):
                self.factory.reset_mock()
                self.set_stream(event(chunk("Invented answer", finish="stop" if has_stop else None))
                                + event(trailer) + (DONE if has_done else b""))
                result = self.complete()
                self.assertEqual(result.content, "Invented answer")
                self.assertEqual(result.finish_reason, "stop" if has_stop else "stream_interrupted")
                self.assertEqual((result.input_tokens, result.output_tokens), (11, 7))
                self.assert_closed_once()

    def test_wire_matches_nonstreaming_payload_except_stream_and_uses_same_unlimited_tls_transport(self):
        self.set_stream(event(chunk("Invented final", finish="stop")) + DONE)
        self.complete()
        args, kwargs = self.connection.request.call_args
        expected = self.client._completion_payload(self.messages, None, stream=False)
        self.assertEqual(json.loads(kwargs["body"]), {**expected, "stream": True})
        self.assertEqual(args, ("POST", "/v1/chat/completions"))
        self.assertEqual(kwargs["headers"]["Accept"], "text/event-stream")
        self.assertEqual(self.factory.call_args.args, (API_HOST,))
        self.assertEqual(self.factory.call_args.kwargs["port"], 443)
        self.assertIsNone(self.factory.call_args.kwargs["timeout"])
        self.assertTrue(self.factory.call_args.kwargs["context"].check_hostname)
        self.connection.sock.settimeout.assert_called_once_with(None)

    def test_explicit_supported_settings_are_preserved_without_adding_caps(self):
        self.client = SwissClient(BASE_URL, "synthetic-test-key", "CSCS-Inference/zai-org/GLM-5.3",
                                  reasoning_effort="low", temperature=0.25)
        self.set_stream(event(chunk("Invented final", finish="stop")) + DONE)
        self.complete(max_tokens=100_000_000)
        payload = json.loads(self.connection.request.call_args.kwargs["body"])
        self.assertEqual(payload, self.client._completion_payload(self.messages, 100_000_000, stream=True))
        self.assertNotIn("stream_options", payload)

    def test_no_visible_answer_is_returned_from_unfinished_stream(self):
        for body in (b"", DONE, event(chunk("   ")),
                     event(chunk(reasoning_content="private reasoning")) + DONE):
            with self.subTest(body=body):
                self.factory.reset_mock()
                self.set_stream(body)
                with self.assertRaises(ClientError) as caught:
                    self.complete()
                self.assertEqual(caught.exception.code, "incomplete_stream")
                self.assertNotIn("private reasoning", str(caught.exception))
                self.assert_closed_once()

    def test_final_valid_content_event_is_kept_at_eof_without_blank_line(self):
        self.set_stream(event(chunk("Invented ")) + event(chunk("answer")).rstrip(b"\n"))
        result = self.complete()
        self.assertEqual((result.content, result.finish_reason), ("Invented answer", "stream_interrupted"))
        self.assert_closed_once()

    def test_torn_final_frame_contributes_no_text(self):
        self.set_stream(event(chunk("visible")) + b'data: {"choices":[{"delta":{"content":"private')
        result = self.complete()
        self.assertEqual((result.content, result.finish_reason), ("visible", "stream_interrupted"))
        self.assert_closed_once()

    def test_empty_and_reasoning_only_terminal_streams_keep_only_safe_usage(self):
        for reasoning in (None, "private invented reasoning"):
            with self.subTest(has_reasoning=reasoning is not None):
                self.factory.reset_mock()
                self.set_stream(event(chunk(reasoning_content=reasoning, finish="stop"))
                    + event({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 20,
                        "completion_tokens_details": {"reasoning_tokens": 20 if reasoning else 0}}}) + DONE)
                with self.assertRaises(EmptyAnswerError) as caught:
                    self.complete()
                self.assertEqual(caught.exception.reasoning_present, reasoning is not None)
                self.assertEqual((caught.exception.input_tokens, caught.exception.output_tokens), (10, 20))
                self.assertEqual(caught.exception.code, "empty_answer")
                self.assertNotIn("private", str(caught.exception))
                self.assert_closed_once()

    def test_absent_usage_is_unknown_not_zero(self):
        self.set_stream(event(chunk("Invented final", finish="stop")) + DONE)
        result = self.complete()
        self.assertIsNone(result.input_tokens)
        self.assertIsNone(result.output_tokens)

    def test_nullable_optional_role_and_empty_tool_metadata_are_accepted(self):
        self.set_stream(event(chunk(role=None, tool_calls=[]))
                        + event(chunk("Invented final", finish="stop", role=None)) + DONE)
        self.assertEqual(self.complete().content, "Invented final")
        self.assert_closed_once()

    def test_provider_error_after_headers_or_final_finish_cannot_be_accepted(self):
        for prefix in (b"", event(chunk("<python>print(7)</python>", finish="stop"))):
            with self.subTest(after_finish=bool(prefix)):
                self.factory.reset_mock()
                self.set_stream(prefix + event({"error": "private provider error"}) + DONE)
                with self.assertRaises(ClientError) as caught:
                    self.complete()
                self.assertEqual(caught.exception.code, "provider_error")
                self.assertIsNone(caught.exception.http_status)
                self.assertNotIn("private", str(caught.exception))
                self.assert_closed_once()

    def test_refusal_limit_native_tools_and_late_choices_fail_without_partial_answer(self):
        cases = [(chunk("private", finish="length"), "output_limit"),
                 (chunk("private", finish="content_filter"), "refused"),
                 (chunk("private", refusal="private refusal"), "refused"),
                 (chunk("private", tool_calls=[{"id": "private"}]), "unsupported_stream"),
                 (chunk("private", function_call={}), "unsupported_stream"),
                 (chunk("private", finish="tool_calls"), "invalid_fields")]
        for value, code in cases:
            with self.subTest(code=code):
                self.factory.reset_mock()
                self.set_stream(event(chunk("visible prefix")) + event(value) + DONE)
                with self.assertRaises(ClientError) as caught:
                    self.complete()
                self.assertEqual(caught.exception.code, code)
                self.assertNotIn("private", str(caught.exception))
                self.assert_closed_once()
        self.factory.reset_mock()
        self.set_stream(event(chunk("finished", finish="stop")) + event(chunk("late")) + DONE)
        with self.assertRaises(ClientError) as caught:
            self.complete()
        self.assertEqual(caught.exception.code, "invalid_fields")

    def test_malformed_fields_json_and_sse_are_rejected_without_echoing_text(self):
        invalid = [event([]), event({"choices": []}), event({"choices": [None]}),
                   event(chunk([], finish="stop")), event(chunk("private", role="user")),
                   event(chunk("private", reasoning_content={"private": 1})),
                   b"event: error\ndata: private provider error\n\n",
                   b"data: private invalid JSON\n\n", b"data: \xff\n\n",
                   b'data: {"choices":[],"choices":[]}\n\n']
        for usage in ([], {"prompt_tokens": True}, {"completion_tokens": -1},
                      {"completion_tokens_details": []}, {"completion_tokens_details": {"reasoning_tokens": "private"}}):
            value = chunk("private", finish="stop")
            value["usage"] = usage
            invalid.append(event(value))
        for body in invalid:
            with self.subTest(case=invalid.index(body)):
                self.factory.reset_mock()
                self.set_stream(event(chunk("visible prefix")) + body + DONE)
                with self.assertRaises(ClientError) as caught:
                    self.complete()
                self.assertNotIn("private", str(caught.exception))
                self.assert_closed_once()

    def test_body_disconnect_preserves_only_received_visible_content(self):
        self.response.readline.side_effect = [*event(chunk("visible", reasoning_content="private")).splitlines(keepends=True),
                                              http.client.IncompleteRead(b"private body")]
        result = self.complete()
        self.assertEqual((result.content, result.finish_reason), ("visible", "stream_interrupted"))
        self.assert_closed_once()

    def test_body_disconnect_without_answer_keeps_typed_transport_failure(self):
        self.response.readline.side_effect = [*event(chunk(reasoning_content="private reasoning")).splitlines(keepends=True),
                                            http.client.IncompleteRead(b"private body")]
        with self.assertRaises(ClientError) as caught:
            self.complete()
        self.assertEqual((caught.exception.code, caught.exception.transport_error, caught.exception.transport_phase),
                         ("connection_error", "incomplete_response_body", "read_body"))
        self.assertNotIn("private", str(caught.exception))
        self.assert_closed_once()

    def test_explicit_cancellation_cannot_return_a_received_answer_prefix(self):
        lines = iter(event(chunk("discard this prefix")).splitlines(keepends=True))
        with request_group_scope() as group:
            def readline():
                line = next(lines, None)
                if line is not None:
                    return line
                group.abort()
                return b""

            self.response.readline.side_effect = readline
            with self.assertRaises(HarnessError):
                self.complete()
        self.assert_closed_once()

    def test_wrong_content_type_does_not_read_provider_body(self):
        self.headers["Content-Type"] = "application/json"
        with self.assertRaises(ClientError) as caught:
            self.complete()
        self.assertEqual(caught.exception.code, "unsupported_stream")
        self.response.readline.assert_not_called()
        self.assert_closed_once()


if __name__ == "__main__":
    unittest.main()
