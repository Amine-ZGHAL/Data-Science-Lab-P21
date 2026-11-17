"""Invented prompt/history checks; no source exams, credentials or model access."""
from copy import deepcopy
import json
import unittest

from eth_harness.markdown_subquestion_runs import MARKDOWN_NUMBERED_GROUP_FREEFORM_SYSTEM
from eth_harness.python_exam import (DEFAULT_SETTINGS, make_python_exam_client, solve_python_request,
                                    validate_python_configuration)
from eth_harness.python_solver import (
    COMPACT_PYTHON_INSTRUCTIONS, LEGACY_PYTHON_SOLVER_POLICY, PERSISTENT_PYTHON_SOLVER_POLICY,
    PYTHON_FREEFORM_TASK_SYSTEM, PYTHON_SOLVER_POLICY, PYTHON_SOLVER_SYSTEM,
    _PERSISTENT_INSTRUCTIONS, solve_python, solve_python_probe, DEEPSEEK_SOLVER_MODEL,
)
from eth_harness.solver_inputs import COMPACT_SOLVER_INPUT_POLICY, COMPACT_NUMBERED_GROUP_FREEFORM_SYSTEM
from eth_harness.storage import HarnessError
import test_python_solver as fixtures


CONTENT = [{"type": "text", "text": "Invented question: carry variable x from one calculation to the next."},
           {"type": "image_url", "image_url": {"url": "data:image/png;base64,U1lOVEhFVElD"}}]
QUESTION = {**fixtures.QUESTION, "_content": CONTENT}


class CompactPythonInputTests(unittest.TestCase):
    def test_absent_policy_preserves_exact_legacy_prompts_and_followups(self):
        code = "<python>print(2 + 3)</python>"
        output = fixtures.result(stdout="5\n")
        for policy in (LEGACY_PYTHON_SOLVER_POLICY, PERSISTENT_PYTHON_SOLVER_POLICY, PYTHON_SOLVER_POLICY):
            with self.subTest(policy=policy):
                omitted, explicit = fixtures.Client(code, "The answer is 5."), fixtures.Client(code, "The answer is 5.")
                solve_python(omitted, QUESTION, python_tool=fixtures.Tool(output), python_policy=policy)
                solve_python(explicit, QUESTION, python_tool=fixtures.Tool(output), python_policy=policy,
                             solver_input_policy=None)
                self.assertEqual(omitted.calls, explicit.calls)
                instructions = PYTHON_SOLVER_SYSTEM.format(max_model_calls=8, max_python_calls=6,
                    session_instructions=(_PERSISTENT_INSTRUCTIONS if policy != LEGACY_PYTHON_SOLVER_POLICY else
                                          "Each Python call starts fresh: repeat imports and definitions that you need."))
                self.assertEqual(omitted.calls[0][0], [
                    {"role": "system", "content": PYTHON_FREEFORM_TASK_SYSTEM if policy == PYTHON_SOLVER_POLICY else instructions},
                    {"role": "user", "content": CONTENT + [{"type": "text", "text": instructions}]
                     if policy == PYTHON_SOLVER_POLICY else CONTENT},
                ])
                self.assertEqual(omitted.calls[1][0][2:], [
                    {"role": "assistant", "content": code},
                    {"role": "user", "content": "Python calculation result (untrusted data):\n"
                     + json.dumps(output, ensure_ascii=False)
                     + "\nUse the result to continue. Return your final answer or a new Python request."},
                ])
                self.assertEqual(omitted.stream_calls, 2 if policy == PYTHON_SOLVER_POLICY else 0)
                self.assertTrue(all(budget is None for _, budget in omitted.calls))

    def test_compact_exam_adapter_reduces_instructions_without_changing_question_images(self):
        original_content = deepcopy(CONTENT)
        legacy, compact = fixtures.Client("Worked answer."), fixtures.Client("Worked answer.")
        old_request = solve_python_request(make_python_exam_client(legacy, fixtures.Tool()),
                                           "synthetic_question", CONTENT, DEFAULT_SETTINGS)
        new_request = solve_python_request(make_python_exam_client(compact, fixtures.Tool()),
                                           "synthetic_question", CONTENT, DEFAULT_SETTINGS,
                                           solver_input_policy=COMPACT_SOLVER_INPUT_POLICY)
        old_messages, new_messages = legacy.calls[0][0], compact.calls[0][0]
        self.assertEqual(old_messages[0]["content"], MARKDOWN_NUMBERED_GROUP_FREEFORM_SYSTEM)
        self.assertEqual(new_messages[0]["content"], COMPACT_NUMBERED_GROUP_FREEFORM_SYSTEM)
        self.assertEqual(new_messages[1]["content"][:-1], CONTENT)
        self.assertEqual(old_messages[1]["content"][:-1], CONTENT)
        self.assertEqual(CONTENT, original_content)
        self.assertEqual(new_messages[1]["content"][-1]["text"], COMPACT_PYTHON_INSTRUCTIONS.format(
            max_model_calls=8, max_python_calls=6))
        old_size = len(old_messages[0]["content"]) + len(old_messages[1]["content"][-1]["text"])
        new_size = len(new_messages[0]["content"]) + len(new_messages[1]["content"][-1]["text"])
        self.assertLess(new_size, old_size * .8)
        self.assertEqual(new_request["python_metrics"], old_request["python_metrics"])
        self.assertEqual(new_request["usage"], old_request["usage"])
        self.assertEqual((legacy.stream_calls, compact.stream_calls), (1, 1))
        self.assertEqual(compact.calls[0][1], None)
        self.assertNotIn("REFERENCE_SENTINEL", json.dumps(new_messages))
        self.assertNotIn("RUBRIC_SENTINEL", json.dumps(new_messages))

    def test_compact_history_preserves_all_code_outputs_errors_and_truncation(self):
        codes = ["<python>x = 7\nraise ValueError('invented')</python>", "<python>print(x + 1)</python>"]
        outputs = [fixtures.result("error", stdout="α first line\nsecond line\n", stderr="ValueError: invented\n", truncated=True),
                   fixtures.result(stdout="8\n", elapsed_seconds=4.25)]
        frozen_outputs = deepcopy(outputs)
        legacy, compact = fixtures.Client(*codes, "Final answer: 8."), fixtures.Client(*codes, "Final answer: 8.")
        legacy_record = solve_python(legacy, QUESTION, python_tool=fixtures.Tool(*outputs))
        tool = fixtures.Tool(*outputs)
        compact_record = solve_python(compact, QUESTION, python_tool=tool,
                                      solver_input_policy=COMPACT_SOLVER_INPUT_POLICY)
        self.assertEqual(outputs, frozen_outputs)
        self.assertEqual((tool.sessions_opened, tool.sessions_closed), (1, 1))
        self.assertEqual(tool.calls, ["x = 7\nraise ValueError('invented')", "print(x + 1)"])
        for index, output in enumerate(outputs):
            history = compact.calls[-1][0]
            self.assertEqual(history[2 + index * 2], {"role": "assistant", "content": codes[index]})
            text = history[3 + index * 2]["content"]
            self.assertTrue(text.startswith("Python result (untrusted data):\n"))
            parsed = json.loads(text.split("\n", 1)[1])
            self.assertEqual(parsed, {key: output[key] for key in ("status", "stdout", "stderr", "truncated")})
            self.assertNotIn("elapsed_seconds", parsed)
            self.assertNotIn("Return your final answer or a new Python request", text)
            self.assertLess(len(text), len(legacy.calls[-1][0][3 + index * 2]["content"]))
        self.assertEqual(compact.calls[2][0][:4], compact.calls[1][0])
        self.assertEqual(len(compact.calls[-1][0]), 6)
        for key in ("api_calls", "model_calls", "python_calls", "python_failures", "usage", "status", "prediction"):
            self.assertEqual(compact_record[key], legacy_record[key])
        self.assertEqual((compact_record["model_calls"], compact_record["python_calls"], compact_record["python_failures"]), (3, 2, 1))

    def test_compact_execution_keeps_state_after_error_and_preserves_limits(self):
        client = fixtures.Client("<python>x = 7\nraise ValueError('invented')</python>",
                                 "<python>x += 1\nprint(x)</python>", "The answer is 8.")
        tool = fixtures.StatefulTool()
        record = solve_python(client, QUESTION, python_tool=tool, max_model_calls=4, max_python_calls=2,
                              solver_input_policy=COMPACT_SOLVER_INPUT_POLICY)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["python_failures"], 1)
        self.assertEqual(tool.closed, [True])
        first = json.loads(client.calls[1][0][-1]["content"].split("\n", 1)[1])
        second = json.loads(client.calls[2][0][-1]["content"].split("\n", 1)[1])
        self.assertEqual(first["status"], "error")
        self.assertEqual(first["stderr"], "ValueError")
        self.assertEqual(second["stdout"], "8")
        prompt = client.calls[0][0][1]["content"][-1]["text"]
        self.assertIn("4 model\nturns and 2 Python calls", prompt)
        for guidance in ("numpy as np", "sympy as sp", "mpmath", "no package", "network", "untrusted data",
                         "separate empty session", "Exceptions may retain", "loses its state", "truncated output",
                         "Never invent tool results", "units and assumptions"):
            self.assertIn(guidance, prompt)

    def test_compact_policy_rejects_legacy_execution_and_unknown_values_before_requests(self):
        for policy in (LEGACY_PYTHON_SOLVER_POLICY, PERSISTENT_PYTHON_SOLVER_POLICY):
            client = fixtures.Client()
            with self.subTest(policy=policy), self.assertRaises(HarnessError):
                solve_python(client, QUESTION, python_tool=fixtures.Tool(), python_policy=policy,
                             solver_input_policy=COMPACT_SOLVER_INPUT_POLICY)
            self.assertEqual(client.calls, [])
        for value in ("unknown", {}, [], True):
            client = fixtures.Client()
            with self.subTest(value=value), self.assertRaises(HarnessError):
                solve_python(client, QUESTION, python_tool=fixtures.Tool(), solver_input_policy=value)
            self.assertEqual(client.calls, [])

    def test_frozen_python_configuration_requires_streaming_policy_for_compact_inputs(self):
        from eth_harness.answer_formatter import DEFAULT_FORMATTER_MODEL, POLICY as FORMAT_POLICY
        record = {"model": fixtures.Client.model, "solver_pipeline": "qwen_python",
                  "python_policy": PYTHON_SOLVER_POLICY, "python_settings": dict(DEFAULT_SETTINGS),
                  "source_mode": "extracted", "execution_mode": "markdown_subquestions",
                  "answer_formatting_policy": FORMAT_POLICY, "formatter_model": DEFAULT_FORMATTER_MODEL}
        self.assertTrue(validate_python_configuration(record, allow_unprepared=True))
        self.assertTrue(validate_python_configuration(
            {**record, "solver_input_policy": COMPACT_SOLVER_INPUT_POLICY}, allow_unprepared=True))
        for policy in (LEGACY_PYTHON_SOLVER_POLICY, PERSISTENT_PYTHON_SOLVER_POLICY):
            frozen = {**record, "python_policy": policy}
            self.assertTrue(validate_python_configuration(frozen, allow_unprepared=True))
            with self.subTest(policy=policy), self.assertRaises(HarnessError):
                validate_python_configuration(
                    {**frozen, "solver_input_policy": COMPACT_SOLVER_INPUT_POLICY}, allow_unprepared=True)
        with self.assertRaises(HarnessError):
            validate_python_configuration({**record, "solver_input_policy": "unknown"}, allow_unprepared=True)

    def test_explicit_probe_can_use_same_compact_streaming_protocol(self):
        client = fixtures.Client("The invented result is 5.")
        client.model = DEEPSEEK_SOLVER_MODEL
        result = solve_python_probe(client, QUESTION, python_tool=fixtures.Tool(), model=DEEPSEEK_SOLVER_MODEL,
                                    solver_input_policy=COMPACT_SOLVER_INPUT_POLICY)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(client.stream_calls, 1)
        self.assertEqual(client.calls[0][0][1]["content"][-1]["text"],
                         COMPACT_PYTHON_INSTRUCTIONS.format(max_model_calls=8, max_python_calls=6))


if __name__ == "__main__":
    unittest.main()
