"""Synthetic Qwen/Python control-flow tests; no credentials, files, or network."""
from copy import deepcopy
import json
import unittest

from eth_harness.client import Completion, EmptyAnswerError
from eth_harness.python_solver import QWEN_SOLVER_MODEL, solve_python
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

    def execute(self, code):
        self.calls.append(code)
        if not self.responses:
            return result()
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class PythonSolverTests(unittest.TestCase):
    def test_direct_free_form_answer_needs_no_python_or_formatting_call(self):
        client, tool = Client("The answer is **5**."), Tool()
        record = solve_python(client, QUESTION, python_tool=tool)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["prediction"], {"answer": "The answer is **5**.", "value": None, "unit": ""})
        self.assertEqual(record["mode"], "qwen_python")
        self.assertEqual(record["model"], QWEN_SOLVER_MODEL)
        self.assertEqual(record["question_sha256"], QUESTION["_sha256"])
        self.assertEqual(record["split"], "test")
        self.assertEqual(record["api_calls"], 1)
        self.assertEqual(record["model_calls"], 1)
        self.assertEqual(record["python_calls"], 0)
        self.assertEqual(record["python_failures"], 0)
        self.assertEqual(record["usage"], {"input_tokens": 10, "output_tokens": 5})
        self.assertEqual(tool.calls, [])
        self.assertIsNone(client.calls[0][1])
        self.assertGreaterEqual(record["latency_seconds"], 0)

    def test_solver_receives_only_prepared_question_not_reference_fields(self):
        client = Client("5")
        original = deepcopy(QUESTION)
        solve_python(client, QUESTION, python_tool=Tool())
        messages = client.calls[0][0]
        self.assertEqual(messages[1]["content"], QUESTION["_content"])
        self.assertEqual(QUESTION, original)
        serialized = json.dumps(messages)
        self.assertNotIn("REFERENCE_SENTINEL", serialized)
        self.assertNotIn("RUBRIC_SENTINEL", serialized)
        self.assertNotIn("Return only one JSON", messages[0]["content"])
        system = messages[0]["content"]
        for library in ("Python standard library", "NumPy", "SymPy", "mpmath"):
            self.assertIn(library, system)
        self.assertIn("No other\nthird-party libraries are available", system)
        self.assertIn("Each Python call starts fresh", system)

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

    def test_python_error_or_timeout_can_be_corrected_in_next_turn(self):
        for status in ("error", "timeout"):
            with self.subTest(status=status):
                tool = Tool(result(status, "", stderr="Calculation did not complete."), result())
                client = Client("<python>print(missing)</python>", "<python>print(2+3)</python>", "5")
                record = solve_python(client, QUESTION, python_tool=tool)
                self.assertEqual(record["status"], "ok")
                self.assertEqual(record["model_calls"], 3)
                self.assertEqual(record["python_calls"], 2)
                self.assertEqual(record["python_failures"], 1)
                self.assertIn(f'"status": "{status}"', client.calls[1][0][-1]["content"])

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
        invalid = ("<python></python>", "<python>print(5)", "</python>",
                   "<python>print(5)</python> extra", "Before <python>print(5)</python>",
                   "<python>print(5)</python><python>print(6)</python>",
                   "<Python>print(5)</Python>", "<python a='b'>print(5)</python>",
                   "```python\n<python>print(5)</python>\n```")
        for response in invalid:
            with self.subTest(response=response):
                tool = Tool()
                record = solve_python(Client(response), QUESTION, python_tool=tool)
                self.assertEqual(record["status"], "failed")
                self.assertEqual(record["error_code"], "invalid_tool_request")
                self.assertEqual(record["python_calls"], 0)
                self.assertEqual(tool.calls, [])
                self.assertIsNone(record["prediction"])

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


if __name__ == "__main__":
    unittest.main()
