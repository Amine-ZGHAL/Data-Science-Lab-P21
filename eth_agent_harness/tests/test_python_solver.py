"""Synthetic Qwen/Python control-flow tests; no credentials, files, or network."""
from copy import deepcopy
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import json
import threading
from types import SimpleNamespace
import unittest

from eth_harness.client import ClientError, Completion, EmptyAnswerError
from eth_harness.python_solver import (LEGACY_PYTHON_SOLVER_POLICY, PYTHON_SOLVER_POLICY,
                                       PERSISTENT_PYTHON_SOLVER_POLICY, PYTHON_FREEFORM_TASK_SYSTEM,
                                       PYTHON_SOLVER_SYSTEM, _PERSISTENT_INSTRUCTIONS,
                                       QWEN_SOLVER_MODEL, solve_python)
from eth_harness.storage import HarnessError


QUESTION = {"id": "invented_1", "_sha256": "a" * 64, "split": "test",
            "_content": [{"type": "text", "text": "Calculate two plus three."}],
            "reference": "REFERENCE_SENTINEL", "rubric": "RUBRIC_SENTINEL"}


def result(status="ok", stdout="5\n", **kwargs):
    return {"status": status, "stdout": stdout, "stderr": "", "truncated": False,
            "elapsed_seconds": 0.01, **kwargs}


class Client:
    model = QWEN_SOLVER_MODEL

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []
        self.stream_calls = 0

    def complete_stream(self, messages, max_tokens=None):
        self.stream_calls += 1
        return self.complete(messages, max_tokens=max_tokens)

    def complete(self, messages, max_tokens=None):
        self.calls.append((deepcopy(messages), max_tokens))
        value = self.responses.pop(0)
        if isinstance(value, Exception):
            raise value
        return value if isinstance(value, Completion) else Completion(value, 10, 5, "stop")


class Tool:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []
        self.sessions_opened = 0
        self.sessions_closed = 0

    @contextmanager
    def session(self):
        self.sessions_opened += 1
        try:
            yield self
        finally:
            self.sessions_closed += 1

    def execute(self, code):
        self.calls.append(code)
        if not self.responses:
            return result()
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class StatefulTool:
    """Only executes the invented programs below; never accepts model output."""
    def __init__(self):
        self.closed = []

    @contextmanager
    def session(self):
        scope = {}

        def execute(code):
            lines = []
            scope["print"] = lambda value: lines.append(str(value))
            try:
                exec(code, scope, scope)
            except Exception as exc:
                return result("error", stdout="\n".join(lines), stderr=type(exc).__name__)
            return result(stdout="\n".join(lines))

        try:
            yield SimpleNamespace(execute=execute)
        finally:
            scope.clear()
            self.closed.append(True)

    def execute(self, code):
        with self.session() as session:
            return session.execute(code)


class PythonSolverTests(unittest.TestCase):
    def test_request_errors_keep_only_typed_diagnostic_reason(self):
        for code, status in (("http_error", 502), ("connection_error", None),
                             ("invalid_fields", None), ("timeout", None)):
            with self.subTest(code=code):
                error = ClientError("PRIVATE_PROVIDER_BODY", code=code, http_status=status)
                record = solve_python(Client(error), QUESTION, python_tool=Tool())
                details = record["failure_diagnostics"]
                self.assertEqual(record["error_code"], "api_error")
                self.assertEqual(details["source"], "client_error")
                self.assertEqual(details["code"], code)
                self.assertEqual(details["exception_type"], "ClientError")
                self.assertEqual(details["http_status"], status)
                self.assertEqual(record["http_status"], status)
                self.assertNotIn("PRIVATE_PROVIDER_BODY", json.dumps(record))

    def test_empty_answer_distinguishes_output_limit_and_reasoning_only_response(self):
        for finish, reasoning, tokens in (("length", True, 4096), ("stop", True, 512), ("stop", False, 0)):
            with self.subTest(finish=finish, reasoning=reasoning):
                error = EmptyAnswerError(finish_reason=finish, input_tokens=10, output_tokens=20,
                                         reasoning_present=reasoning, reasoning_tokens=tokens)
                record = solve_python(Client(error), QUESTION, python_tool=Tool())
                details = record["failure_diagnostics"]
                self.assertEqual(details["code"], "output_limit" if finish == "length" else "empty_answer")
                self.assertEqual(details["finish_reason"], finish)
                self.assertEqual(details["exception_type"], "EmptyAnswerError")
                self.assertIs(details["reasoning_present"], reasoning)
                self.assertEqual(details["reasoning_tokens"], tokens)
                self.assertIs(details["final_answer_present"], False)
                self.assertEqual(record["usage"], {"input_tokens": 10, "output_tokens": 20})

    def test_transport_diagnostics_survive_without_private_error_text(self):
        error = ClientError("PRIVATE", code="connection_error",
                            transport_error="incomplete_response_body", transport_phase="read_body")
        record = solve_python(Client(error), QUESTION, python_tool=Tool())
        self.assertEqual(record["failure_diagnostics"]["transport_error"], "incomplete_response_body")
        self.assertEqual(record["failure_diagnostics"]["transport_phase"], "read_body")
        self.assertEqual(record["error_code"], "api_error")
        self.assertNotIn("PRIVATE", json.dumps(record))

    def test_nonempty_cutoff_keeps_length_without_retaining_response(self):
        record = solve_python(Client(Completion("PRIVATE_TRUNCATED_RESPONSE", 3, 5, "length")),
                              QUESTION, python_tool=Tool())
        self.assertEqual(record["error_code"], "incomplete_response")
        self.assertEqual(record["failure_diagnostics"]["code"], "output_limit")
        self.assertEqual(record["failure_diagnostics"]["finish_reason"], "length")
        self.assertIs(record["failure_diagnostics"]["final_answer_present"], True)
        self.assertNotIn("PRIVATE_TRUNCATED_RESPONSE", json.dumps(record))

    def test_nonclient_exception_class_is_allowlisted_not_arbitrary_text(self):
        private_type = type("PRIVATE_EXCEPTION_CLASS", (Exception,), {})
        for error, expected in ((RuntimeError("PRIVATE_ERROR"), "RuntimeError"),
                                (private_type("PRIVATE_ERROR"), "other_exception")):
            with self.subTest(expected=expected):
                record = solve_python(Client(error), QUESTION, python_tool=Tool())
                details = record["failure_diagnostics"]
                self.assertEqual(details["source"], "local_exception")
                self.assertEqual(details["exception_type"], expected)
                self.assertEqual(details["code"], "local_exception")
                self.assertNotIn("PRIVATE_", json.dumps(record))

    def test_untrusted_client_diagnostic_values_are_sanitized(self):
        error = ClientError("PRIVATE_BODY")
        error.code, error.finish_reason, error.http_status = ["PRIVATE_CODE"], "PRIVATE_FINISH", True
        error.transport_error, error.transport_phase = ["PRIVATE"], "PRIVATE"
        record = solve_python(Client(error), QUESTION, python_tool=Tool())
        details = record["failure_diagnostics"]
        self.assertEqual(details["code"], "unknown")
        self.assertIsNone(details["finish_reason"])
        self.assertIsNone(details["http_status"])
        self.assertIsNone(details["transport_error"])
        self.assertIsNone(details["transport_phase"])
        self.assertNotIn("PRIVATE_", json.dumps(record))

    def test_direct_free_form_answer_needs_no_python_or_formatting_call(self):
        client, tool = Client("The answer is **5**."), Tool()
        record = solve_python(client, QUESTION, python_tool=tool)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["prediction"], {"answer": "The answer is **5**.", "value": None, "unit": ""})
        self.assertEqual(record["mode"], "qwen_python")
        self.assertEqual(record["policy"], PYTHON_SOLVER_POLICY)
        self.assertEqual(record["model"], QWEN_SOLVER_MODEL)
        self.assertEqual(record["question_sha256"], QUESTION["_sha256"])
        self.assertEqual(record["split"], "test")
        self.assertEqual(record["api_calls"], 1)
        self.assertEqual(record["model_calls"], 1)
        self.assertEqual(record["python_calls"], 0)
        self.assertEqual(record["python_failures"], 0)
        self.assertEqual(record["usage"], {"input_tokens": 10, "output_tokens": 5})
        self.assertEqual(tool.calls, [])
        self.assertEqual(tool.sessions_opened, 0)
        self.assertIsNone(client.calls[0][1])
        self.assertGreaterEqual(record["latency_seconds"], 0)

    def test_solver_receives_only_prepared_question_not_reference_fields(self):
        client = Client("5")
        original = deepcopy(QUESTION)
        solve_python(client, QUESTION, python_tool=Tool())
        messages = client.calls[0][0]
        self.assertEqual(messages[1]["content"][:-1], QUESTION["_content"])
        self.assertEqual(QUESTION, original)
        serialized = json.dumps(messages)
        self.assertNotIn("REFERENCE_SENTINEL", serialized)
        self.assertNotIn("RUBRIC_SENTINEL", serialized)
        self.assertNotIn("Return only one JSON", messages[0]["content"])
        self.assertEqual(messages[0]["content"], PYTHON_FREEFORM_TASK_SYSTEM)
        self.assertEqual(client.stream_calls, 1)
        system = messages[1]["content"][-1]["text"]
        for library in ("Python standard library", "NumPy", "SymPy", "mpmath"):
            self.assertIn(library, system)
        self.assertIn("No other\nthird-party libraries are available", system)
        self.assertIn("persist across calls", system)
        self.assertIn("Each new question or retry starts with a separate empty session", system)
        self.assertNotIn("Each Python call starts fresh", system)

    def test_python_request_then_final_answer_tracks_usage_and_passes_output(self):
        client = Client("<python>\nprint(2 + 3)\n</python>", "The result is 5.")
        tool = Tool(result(extra_secret="unused"))
        record = solve_python(client, QUESTION, python_tool=tool, budget=1024)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["model_calls"], 2)
        self.assertEqual(record["api_calls"], 2)
        self.assertEqual(record["python_calls"], 1)
        self.assertEqual(record["python_failures"], 0)
        self.assertEqual(record["usage"], {"input_tokens": 20, "output_tokens": 10})
        self.assertEqual(tool.calls, ["print(2 + 3)"])
        self.assertEqual([call[1] for call in client.calls], [1024, 1024])
        tool_message = client.calls[1][0][-1]["content"]
        self.assertIn('"stdout": "5\\n"', tool_message)
        self.assertNotIn("unused", tool_message)
        self.assertNotIn("extra_secret", tool_message)
        self.assertEqual(len(client.calls[0][0]), 2)
        self.assertEqual(len(client.calls[1][0]), 4)
        self.assertEqual(tool.sessions_opened, 1)
        self.assertEqual(tool.sessions_closed, 1)

    def test_v3_keeps_task_system_images_and_user_protocol_once_across_turns(self):
        question = deepcopy(QUESTION)
        question["_content"].append({"type": "image_url", "image_url": {"url": "data:image/png;base64,SYNTHETIC"}})
        before = deepcopy(question)
        client = Client("<python>x = 2</python>", "<python>print(x + 3)</python>", "5")
        record = solve_python(client, question, python_tool=StatefulTool(), task_instructions="EXACT_STANDARD_SYSTEM")
        self.assertEqual(record["status"], "ok")
        self.assertEqual(client.stream_calls, 3)
        for messages, budget in client.calls:
            self.assertEqual(messages[0], {"role": "system", "content": "EXACT_STANDARD_SYSTEM"})
            self.assertEqual(messages[1]["content"][:-1], before["_content"])
            self.assertEqual(messages[1]["content"][-1], {"type": "text", "text": PYTHON_SOLVER_SYSTEM.format(
                max_model_calls=8, max_python_calls=6, session_instructions=_PERSISTENT_INSTRUCTIONS)})
            self.assertEqual(json.dumps(messages).count("To call Python, return ONLY"), 1)
            self.assertIsNone(budget)
        self.assertEqual(client.calls[1][0][2]["content"], "<python>x = 2</python>")
        self.assertEqual(client.calls[2][0][2:4], client.calls[1][0][2:4])
        self.assertEqual(question, before)

    def test_v3_text_only_question_stays_verbatim_before_protocol(self):
        client = Client("5")
        solve_python(client, {**QUESTION, "_content": "Exact invented question."}, python_tool=Tool())
        self.assertEqual(client.calls[0][0][1]["content"][0],
                         {"type": "text", "text": "Exact invented question."})

    def test_v3_missing_stream_transport_never_falls_back_to_nonstream(self):
        class NonstreamOnly:
            model = QWEN_SOLVER_MODEL
            def complete(self, *args, **kwargs):
                raise AssertionError("Must not fall back")
        tool = Tool()
        record = solve_python(NonstreamOnly(), QUESTION, python_tool=tool)
        self.assertEqual(record["error_code"], "api_error")
        self.assertEqual(record["failure_diagnostics"]["exception_type"], "AttributeError")
        self.assertEqual(tool.calls, [])

    def test_saved_v2_keeps_exact_system_nonstream_and_persistent_session(self):
        client = Client("<python>x = 2</python>", "<python>print(x + 3)</python>", "5")
        tool = StatefulTool()
        record = solve_python(client, QUESTION, python_tool=tool, task_instructions="OLD_TASK_SYSTEM",
                              python_policy=PERSISTENT_PYTHON_SOLVER_POLICY)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["policy"], "qwen-python-persistent-v2")
        self.assertEqual(client.stream_calls, 0)
        expected = PYTHON_SOLVER_SYSTEM.format(max_model_calls=8, max_python_calls=6,
                                               session_instructions=_PERSISTENT_INSTRUCTIONS) + "\nOLD_TASK_SYSTEM"
        for messages, _ in client.calls:
            self.assertEqual(messages[0]["content"], expected)
            self.assertEqual(messages[1]["content"], QUESTION["_content"])
        self.assertEqual(tool.closed, [True])

    def test_normal_error_or_legacy_timeout_can_be_corrected_in_next_turn(self):
        for status, policy in (("error", PYTHON_SOLVER_POLICY), ("timeout", LEGACY_PYTHON_SOLVER_POLICY)):
            with self.subTest(status=status, policy=policy):
                tool = Tool(result(status, "", stderr="Calculation did not complete."), result())
                client = Client("<python>print(missing)</python>", "<python>print(2+3)</python>", "5")
                record = solve_python(client, QUESTION, python_tool=tool, python_policy=policy)
                self.assertEqual(record["status"], "ok")
                self.assertEqual(record["model_calls"], 3)
                self.assertEqual(record["python_calls"], 2)
                self.assertEqual(record["python_failures"], 1)
                self.assertIn(f'"status": "{status}"', client.calls[1][0][-1]["content"])

    def test_lost_persistent_session_is_not_replaced_or_replayed(self):
        tool = Tool(result("timeout", "", stderr="Python session closed; state lost."),
                    result("unavailable", "", stderr="Python session closed; state lost."))
        client = Client("<python>while True: pass</python>", "<python>print(2+3)</python>", "must not run")
        record = solve_python(client, QUESTION, python_tool=tool)
        self.assertEqual(record["error_code"], "python_unavailable")
        self.assertEqual(record["python_calls"], 2)
        self.assertEqual(record["python_failures"], 2)
        self.assertEqual(tool.sessions_opened, 1)
        self.assertEqual(tool.sessions_closed, 1)
        self.assertEqual(len(tool.calls), 2)
        self.assertEqual(len(client.calls), 2)

    def test_tool_implementation_exception_is_suppressed_and_counted(self):
        tool = Tool(RuntimeError("HOST_SECRET"))
        client = Client("<python>print(2+3)</python>", "Using arithmetic, the answer is 5.")
        record = solve_python(client, QUESTION, python_tool=tool)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["python_failures"], 1)
        self.assertNotIn("HOST_SECRET", json.dumps(client.calls))
        self.assertNotIn("HOST_SECRET", json.dumps(record))

    def test_unavailable_is_a_terminal_failure_without_unisolated_fallback(self):
        client = Client("<python>print(2+3)</python>", "must not run")
        tool = Tool(result("unavailable", ""))
        record = solve_python(client, QUESTION, python_tool=tool)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["error_code"], "python_unavailable")
        self.assertEqual(record["python_calls"], 1)
        self.assertEqual(record["python_failures"], 1)
        self.assertEqual(len(client.calls), 1)
        self.assertIsNone(record["prediction"])

    def test_model_limit_never_fabricates_a_final_or_executes_an_unusable_tool(self):
        client = Client("<python>print(2+3)</python>", "<python>print(3+4)</python>")
        tool = Tool()
        record = solve_python(client, QUESTION, python_tool=tool, max_model_calls=2)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["error_code"], "model_call_limit")
        self.assertEqual(record["model_calls"], 2)
        self.assertEqual(record["python_calls"], 1)
        self.assertIsNone(record["prediction"])
        self.assertEqual(tool.calls, ["print(2+3)"])

    def test_python_limit_never_executes_beyond_limit(self):
        client = Client("<python>print(2+3)</python>", "<python>print(3+4)</python>")
        tool = Tool()
        record = solve_python(client, QUESTION, python_tool=tool, max_python_calls=1)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["error_code"], "python_call_limit")
        self.assertEqual(record["model_calls"], 2)
        self.assertEqual(record["python_calls"], 1)
        self.assertIsNone(record["prediction"])

    def test_zero_python_limit_allows_plain_answer_but_no_tool(self):
        good = solve_python(Client("5"), QUESTION, python_tool=Tool(), max_python_calls=0)
        self.assertEqual(good["status"], "ok")
        tool = Tool()
        bad = solve_python(Client("<python>print(5)</python>"), QUESTION, python_tool=tool, max_python_calls=0)
        self.assertEqual(bad["error_code"], "python_call_limit")
        self.assertEqual(bad["python_calls"], 0)
        self.assertEqual(tool.calls, [])

    def test_malformed_or_mixed_requests_never_execute_or_become_final_answers(self):
        invalid = {"<python></python>": "empty_block", "<python>print(5)": "missing_close_tag",
                   "</python>": "missing_open_tag", "<python>print(5)</python> extra": "surrounding_text",
                   "Before <python>print(5)</python>": "surrounding_text",
                   "<python>print(5)</python><python>print(6)</python>": "repeated_marker",
                   "<Python>print(5)</Python>": "invalid_tags", "<python a='b'>print(5)</python>": "invalid_tags",
                   "```python\n<python>print(5)</python>\n```": "surrounding_text"}
        for response, expected_issue in invalid.items():
            with self.subTest(response=response):
                tool = Tool()
                record = solve_python(Client(response), QUESTION, python_tool=tool, max_model_calls=1)
                self.assertEqual(record["status"], "failed")
                self.assertEqual(record["error_code"], "invalid_tool_request")
                self.assertEqual(record["tool_format_issue"], expected_issue)
                self.assertEqual(record["python_calls"], 0)
                self.assertEqual(tool.calls, [])
                self.assertIsNone(record["prediction"])

    def test_malformed_turn_can_be_corrected_without_executing_the_rejected_code(self):
        rejected = "First I will calculate <python>print('REJECTED_CODE')</python>"
        for repaired, expected_python in ((["The answer is five."], []),
                                          (["<python>print(5)</python>", "The answer is five."], ["print(5)"])):
            with self.subTest(repaired=repaired[0]):
                client, tool = Client(rejected, *repaired), Tool()
                record = solve_python(client, QUESTION, python_tool=tool, max_model_calls=len(repaired) + 1)
                self.assertEqual(record["status"], "ok")
                self.assertEqual(record["prediction"]["answer"], "The answer is five.")
                self.assertEqual(tool.calls, expected_python)
                self.assertEqual(record["model_calls"], client.stream_calls)
                self.assertEqual(record["model_calls"], len(repaired) + 1)
                self.assertEqual(record["python_calls"], len(expected_python))
                self.assertEqual(record["tool_format_issue"], "surrounding_text")
                self.assertNotIn("REJECTED_CODE", json.dumps(record))
                retry_messages, _ = client.calls[1]
                self.assertEqual(retry_messages[-2], {"role": "assistant", "content": rejected})
                self.assertEqual(retry_messages[-1]["role"], "user")
                self.assertIn("No code from that reply was executed", retry_messages[-1]["content"])
                self.assertEqual("resend exactly one" in retry_messages[-1]["content"], bool(expected_python))

    def test_a_second_malformed_tool_turn_stops_even_with_budget_remaining(self):
        rejected = "First <python>print('REJECTED_CODE')</python>"
        client, tool = Client(rejected, "<python>print('REJECTED_CODE')", "must never run"), Tool()
        record = solve_python(client, QUESTION, python_tool=tool, max_model_calls=3)
        self.assertEqual(record["error_code"], "invalid_tool_request")
        self.assertEqual(record["tool_format_issue"], "missing_close_tag")
        self.assertEqual(record["model_calls"], 2)
        self.assertEqual(record["usage"], {"input_tokens": 20, "output_tokens": 10})
        self.assertEqual(client.stream_calls, 2)
        self.assertEqual(tool.calls, [])
        self.assertIsNone(record["prediction"])
        self.assertNotIn("REJECTED_CODE", json.dumps(record))

    def test_older_policies_keep_their_single_malformed_turn(self):
        for policy in (LEGACY_PYTHON_SOLVER_POLICY, PERSISTENT_PYTHON_SOLVER_POLICY):
            with self.subTest(policy=policy):
                tool = Tool()
                client = Client("<python>print(5)", "must never run")
                record = solve_python(client, QUESTION, python_tool=tool, python_policy=policy)
                self.assertEqual(record["error_code"], "invalid_tool_request")
                self.assertEqual(len(client.calls), 1)
                self.assertEqual(tool.calls, [])

    def test_python_code_in_a_freeform_final_is_not_executed(self):
        response = "The implementation is:\n```python\nprint(2 + 3)\n```"
        tool = Tool()
        record = solve_python(Client(response), QUESTION, python_tool=tool)
        self.assertEqual(record["prediction"]["answer"], response)
        self.assertEqual(tool.calls, [])

    def test_surrounding_whitespace_is_allowed_for_a_whole_tool_request(self):
        tool = Tool()
        record = solve_python(Client(" \n<python> print(5) </python>\n", "5"), QUESTION, python_tool=tool)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(tool.calls, ["print(5)"])

    def test_truncated_response_does_not_execute_python(self):
        tool = Tool()
        client = Client(Completion("<python>print(5)</python>", 12, 8, "length"))
        record = solve_python(client, QUESTION, python_tool=tool)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["error_code"], "incomplete_response")
        self.assertEqual(record["usage"], {"input_tokens": 12, "output_tokens": 8})
        self.assertEqual(tool.calls, [])

    def test_interrupted_python_turns_require_a_complete_standalone_tool_request(self):
        for response in ("<pyth", "<python>print(5)", "prefix <python>print(5)</python>"):
            with self.subTest(response=response):
                tool = Tool()
                client = Client(Completion(response, 12, 8, "stream_interrupted"))
                record = solve_python(client, QUESTION, python_tool=tool, max_model_calls=1)
                self.assertEqual(record["status"], "failed")
                self.assertIsNone(record["prediction"])
                if response == "<pyth":
                    self.assertEqual(record["tool_format_issue"], "incomplete_tag")
                self.assertEqual(tool.calls, [])
                self.assertEqual(client.stream_calls, 1)

        tool = Tool()
        client = Client(Completion("<python>print(5)</python>", 12, 8, "stream_interrupted"),
                        Completion("5", 12, 1, "stream_interrupted"))
        record = solve_python(client, QUESTION, python_tool=tool)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["prediction"]["answer"], "5")
        self.assertEqual(tool.calls, ["print(5)"])
        self.assertEqual(client.stream_calls, 2)

    def test_api_error_counts_attempt_and_leaves_usage_unknown(self):
        client = Client("<python>print(5)</python>", RuntimeError("PROVIDER_SECRET"))
        record = solve_python(client, QUESTION, python_tool=Tool())
        self.assertEqual(record["error_code"], "api_error")
        self.assertEqual(record["api_calls"], 2)
        self.assertEqual(record["model_calls"], 2)
        self.assertEqual(record["usage"], {"input_tokens": None, "output_tokens": None})
        self.assertIsNone(record["prediction"])
        self.assertNotIn("PROVIDER_SECRET", json.dumps(record))

    def test_empty_answer_error_keeps_valid_usage_metadata(self):
        error = EmptyAnswerError(finish_reason="length", input_tokens=20, output_tokens=30,
                                 reasoning_present=True)
        record = solve_python(Client(error), QUESTION, python_tool=Tool())
        self.assertEqual(record["usage"], {"input_tokens": 20, "output_tokens": 30})
        self.assertEqual(record["error_code"], "api_error")

    def test_unknown_usage_remains_unknown_in_later_turns(self):
        client = Client(Completion("<python>print(5)</python>", None, 4, "stop"),
                        Completion("5", 10, None, "stop"))
        record = solve_python(client, QUESTION, python_tool=Tool())
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["usage"], {"input_tokens": None, "output_tokens": None})
        for value in (-1, True, 2.5):
            with self.subTest(value=value):
                client = Client(Completion("5", value, 4, "stop"))
                record = solve_python(client, QUESTION, python_tool=Tool())
                self.assertIsNone(record["usage"]["input_tokens"])
                self.assertEqual(record["usage"]["output_tokens"], 4)

    def test_empty_response_is_failure(self):
        for response in ("", "  \n", None):
            with self.subTest(response=response):
                client = Client(Completion(response, 3, 0, "stop"))
                record = solve_python(client, QUESTION, python_tool=Tool())
                self.assertEqual(record["error_code"], "empty_response")
                self.assertIsNone(record["prediction"])

    def test_progress_and_trace_are_content_free_cumulative_snapshots(self):
        events = []
        client = Client("<python>print('CODE_SENTINEL')</python>", "ANSWER_SENTINEL")
        tool = Tool(result(stdout="OUTPUT_SENTINEL", stderr="STDERR_SENTINEL"))
        record = solve_python(client, QUESTION, python_tool=tool, progress=events.append)
        self.assertEqual([event["kind"] for event in events], [
            "model_start", "model_end", "python_start", "python_end", "model_start", "model_end", "finished"])
        self.assertEqual(record["events"], events)
        self.assertEqual(record["trace"], events)
        self.assertEqual(events[0]["model_calls"], 1)
        self.assertEqual(events[0]["usage"], {"input_tokens": 0, "output_tokens": 0})
        self.assertEqual(events[2]["python_calls"], 1)
        self.assertEqual(events[-1]["model_calls"], 2)
        self.assertEqual(events[-1]["usage"], {"input_tokens": 20, "output_tokens": 10})
        for event in events:
            self.assertTrue({"model_calls", "python_calls", "python_failures", "usage"} <= set(event))
        serialized = json.dumps(events)
        for private in ("CODE_SENTINEL", "ANSWER_SENTINEL", "OUTPUT_SENTINEL", "STDERR_SENTINEL",
                        "REFERENCE_SENTINEL", "RUBRIC_SENTINEL", "Calculate two plus three"):
            self.assertNotIn(private, serialized)
        events[0]["usage"]["input_tokens"] = -999
        self.assertEqual(record["events"][0]["usage"]["input_tokens"], 0)

    def test_monitor_failure_cannot_cancel_or_repeat_a_model_call(self):
        def broken(event):
            raise RuntimeError("monitor is disconnected")
        client = Client("5")
        record = solve_python(client, QUESTION, python_tool=Tool(), progress=broken)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(len(client.calls), 1)

    def test_strict_checkpoint_failure_before_model_dispatch_prevents_request(self):
        events = []

        def checkpoint(event):
            events.append(event)
            raise OSError("Checkpoint unavailable")

        client, tool = Client("5"), Tool()
        with self.assertRaisesRegex(OSError, "Checkpoint unavailable"):
            solve_python(client, QUESTION, python_tool=tool, progress=checkpoint, strict_progress=True)
        self.assertEqual(client.calls, [])
        self.assertEqual(tool.calls, [])
        self.assertEqual(events[0]["kind"], "model_start")
        self.assertEqual(events[0]["model_calls"], 1)
        for private in ("REFERENCE_SENTINEL", "RUBRIC_SENTINEL", "Calculate two plus three"):
            self.assertNotIn(private, json.dumps(events))

    def test_strict_checkpoint_failure_before_python_dispatch_prevents_execution(self):
        events = []

        def checkpoint(event):
            events.append(event)
            if event["kind"] == "python_start":
                raise OSError("Checkpoint unavailable")

        client, tool = Client("<python>print('CODE_SENTINEL')</python>", "must not run"), Tool()
        with self.assertRaisesRegex(OSError, "Checkpoint unavailable"):
            solve_python(client, QUESTION, python_tool=tool, progress=checkpoint, strict_progress=True)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(tool.calls, [])
        self.assertEqual(events[-1]["kind"], "python_start")
        self.assertEqual(events[-1]["python_calls"], 1)
        self.assertNotIn("CODE_SENTINEL", json.dumps(events))

    def test_failed_attempt_has_start_end_and_terminal_events(self):
        record = solve_python(Client(RuntimeError()), QUESTION, python_tool=Tool())
        self.assertEqual([e["kind"] for e in record["events"]], ["model_start", "model_end", "finished"])
        self.assertEqual(record["events"][-1]["status"], "failed")
        self.assertEqual(record["events"][-1]["model_calls"], 1)

    def test_tool_output_truncation_is_reported_to_model_and_monitor(self):
        tool = Tool(result(stdout="5", truncated=True))
        client = Client("<python>print(5)</python>", "5")
        record = solve_python(client, QUESTION, python_tool=tool)
        self.assertTrue(next(e for e in record["events"] if e["kind"] == "python_end")["truncated"])
        self.assertIn('"truncated": true', client.calls[1][0][-1]["content"])

    def test_invalid_tool_results_fail_without_becoming_evidence(self):
        invalid = (None, {}, result(status="unexpected"), result(status=[]), result(stdout=[]), result(truncated="yes"),
                   result(elapsed_seconds=-1), result(elapsed_seconds=float("nan")), result(elapsed_seconds=True))
        for value in invalid:
            with self.subTest(value=value):
                client = Client("<python>print(5)</python>")
                record = solve_python(client, QUESTION, python_tool=Tool(value))
                self.assertEqual(record["error_code"], "invalid_tool_result")
                self.assertEqual(record["python_failures"], 1)
                self.assertIsNone(record["prediction"])
                self.assertEqual(len(client.calls), 1)

    def test_other_model_or_invalid_limits_are_rejected_before_calls(self):
        for options in ({"max_model_calls": 0}, {"max_model_calls": True}, {"max_model_calls": 101},
                        {"max_python_calls": -1}, {"max_python_calls": False}, {"max_python_calls": 101},
                        {"budget": 511}, {"budget": True}, {"budget": "512"}):
            with self.subTest(options=options):
                client = Client("5")
                with self.assertRaises(HarnessError):
                    solve_python(client, QUESTION, python_tool=Tool(), **options)
                self.assertEqual(client.calls, [])
        client = Client("5")
        client.model = "other"
        with self.assertRaises(HarnessError):
            solve_python(client, QUESTION, python_tool=Tool())
        self.assertEqual(client.calls, [])

    def test_missing_tool_or_question_is_rejected_before_requests(self):
        for question in ({}, {**QUESTION, "_content": ""}, {**QUESTION, "id": None}):
            with self.subTest(question=question):
                client = Client("5")
                with self.assertRaises(HarnessError):
                    solve_python(client, question, python_tool=Tool())
                self.assertEqual(client.calls, [])
        with self.assertRaises(HarnessError):
            solve_python(Client("5"), QUESTION, python_tool=None)

    def test_persistent_variables_survive_error_and_each_attempt_starts_empty(self):
        tool = StatefulTool()
        for value in (7, 11):
            client = Client(
                f"<python>assert 'x' not in globals()\nx = {value}\n1 / 0</python>",
                "<python>print(x + 1)</python>", "Done.")
            record = solve_python(client, QUESTION, python_tool=tool)
            self.assertEqual(record["status"], "ok")
            self.assertEqual(record["python_failures"], 1)
            output = client.calls[-1][0][-1]["content"]
            self.assertIn(f'"stdout": "{value + 1}"', output)
        self.assertEqual(tool.closed, [True, True])

    def test_concurrent_attempts_never_share_their_namespace(self):
        tool, barrier = StatefulTool(), threading.Barrier(2)

        def run(value):
            def progress(event):
                if event["kind"] == "python_end" and event["python_calls"] == 1:
                    barrier.wait(timeout=5)

            client = Client(f"<python>x = {value}</python>", "<python>print(x)</python>", "Done.")
            record = solve_python(client, QUESTION, python_tool=tool, progress=progress,
                                  strict_progress=True)
            return record, client.calls[-1][0][-1]["content"]

        with ThreadPoolExecutor(max_workers=2) as executor:
            outcomes = list(executor.map(run, (17, 29)))
        for value, (record, output) in zip((17, 29), outcomes):
            self.assertEqual(record["status"], "ok")
            self.assertIn(f'"stdout": "{value}"', output)
        self.assertEqual(len(tool.closed), 2)

    def test_saved_legacy_policy_uses_fresh_calls_and_original_instructions(self):
        class FreshOnlyTool:
            def __init__(self):
                self.tool = StatefulTool()

            def execute(self, code):
                return self.tool.execute(code)

        client = Client("<python>x = 7</python>", "<python>print(x)</python>", "Done.")
        tool = FreshOnlyTool()
        record = solve_python(client, QUESTION, python_tool=tool,
                              python_policy=LEGACY_PYTHON_SOLVER_POLICY)
        self.assertEqual(record["policy"], LEGACY_PYTHON_SOLVER_POLICY)
        self.assertEqual(record["python_failures"], 1)
        self.assertIn("NameError", client.calls[-1][0][-1]["content"])
        system = client.calls[0][0][0]["content"]
        self.assertIn("Each Python call starts fresh", system)
        self.assertNotIn("persist across calls", system)
        self.assertNotIn("final expression", system)

    def test_invalid_policy_or_session_capability_fails_before_model_call(self):
        for policy in (None, [], "future-policy"):
            client = Client("5")
            with self.subTest(policy=policy), self.assertRaises(HarnessError):
                solve_python(client, QUESTION, python_tool=Tool(), python_policy=policy)
            self.assertEqual(client.calls, [])
        client = Client("5")
        with self.assertRaises(HarnessError):
            solve_python(client, QUESTION, python_tool=SimpleNamespace(execute=lambda code: result()))
        self.assertEqual(client.calls, [])

    def test_session_is_closed_after_model_or_protocol_failure(self):
        for response, code in ((RuntimeError("private"), "api_error"),
                               ("bad <python>mixed</python>", "invalid_tool_request")):
            with self.subTest(code=code):
                tool = Tool()
                record = solve_python(Client("<python>x = 1</python>", response), QUESTION,
                                      python_tool=tool, max_model_calls=2)
                self.assertEqual(record["error_code"], code)
                self.assertEqual(tool.sessions_opened, 1)
                self.assertEqual(tool.sessions_closed, 1)

    def test_strict_progress_failure_closes_an_existing_session(self):
        def progress(event):
            if event["kind"] == "model_start" and event["model_calls"] == 2:
                raise OSError("Checkpoint unavailable")

        tool = Tool()
        client = Client("<python>x = 1</python>", "must not run")
        with self.assertRaisesRegex(OSError, "Checkpoint unavailable"):
            solve_python(client, QUESTION, python_tool=tool, progress=progress, strict_progress=True)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(tool.sessions_closed, 1)

    def test_session_start_failure_is_terminal_without_fresh_fallback(self):
        class BrokenTool(Tool):
            @contextmanager
            def session(self):
                raise OSError("HOST_SECRET")
                yield

        tool, client = BrokenTool(), Client("<python>x = 1</python>", "must not run")
        record = solve_python(client, QUESTION, python_tool=tool)
        self.assertEqual(record["error_code"], "python_unavailable")
        self.assertEqual(record["python_calls"], 1)
        self.assertEqual(record["python_failures"], 1)
        self.assertEqual(tool.calls, [])
        self.assertEqual(len(client.calls), 1)
        self.assertNotIn("HOST_SECRET", json.dumps(record))


if __name__ == "__main__":
    unittest.main()
