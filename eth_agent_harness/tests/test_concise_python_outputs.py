"""Synthetic output-guidance and frozen-protocol checks; no network or exams."""
from copy import deepcopy
import hashlib
import json
import unittest

from eth_harness.python_solver import (
    CONCISE_PYTHON_INSTRUCTIONS, LEGACY_PYTHON_SOLVER_POLICY,
    PERSISTENT_PYTHON_SOLVER_POLICY, PYTHON_SOLVER_POLICY, solve_python,
)
from eth_harness.solver_inputs import (
    COMPACT_SOLVER_INPUT_POLICY, CONCISE_SOLVER_INPUT_POLICY,
    CONCISE_NUMBERED_GROUP_FREEFORM_SYSTEM, CONCISE_SOLUTION_INSTRUCTIONS,
)
from eth_harness.solver_mode_comparison import _ObservedClient
from eth_harness.storage import HarnessError
import test_python_solver as fixtures


class ConcisePythonOutputTests(unittest.TestCase):
    def test_saved_legacy_and_compact_v1_keep_frozen_wire_hashes(self):
        # Computed from HEAD before adding compact-v2, including the tool follow-up.
        expected = {
            None: "3b25369afa991dc8228fca687988de1b905027bb93dce46a5e9c6f4a42149967",
            COMPACT_SOLVER_INPUT_POLICY: "3d42afee7628a1a22fd2a04ca1c904391093c6b6737eedfadbee0cb48cd467a7",
        }
        for policy, frozen_hash in expected.items():
            with self.subTest(policy=policy):
                client = fixtures.Client("<python>print(2 + 3)</python>", "The answer is 5.")
                solve_python(client, fixtures.QUESTION, python_tool=fixtures.Tool(fixtures.result()),
                             solver_input_policy=policy)
                payload = json.dumps(client.calls, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                self.assertEqual(hashlib.sha256(payload.encode()).hexdigest(), frozen_hash)

    def test_v2_guidance_is_once_and_protocol_stays_in_user_message(self):
        content = deepcopy(fixtures.QUESTION["_content"]) + [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,U1lOVEhFVElD"}}]
        question = {**fixtures.QUESTION, "_content": content}
        original = deepcopy(question)
        client = fixtures.Client("The answer is 5.")
        result = solve_python(client, question, python_tool=fixtures.Tool(),
                              task_instructions=CONCISE_NUMBERED_GROUP_FREEFORM_SYSTEM,
                              solver_input_policy=CONCISE_SOLVER_INPUT_POLICY)
        messages, budget = client.calls[0]
        self.assertEqual(result["status"], "ok")
        self.assertEqual(messages[0]["content"], CONCISE_NUMBERED_GROUP_FREEFORM_SYSTEM)
        self.assertEqual(messages[1]["content"][:-1], content)
        instructions = messages[1]["content"][-1]["text"]
        self.assertEqual(instructions, CONCISE_PYTHON_INSTRUCTIONS.format(max_model_calls=8, max_python_calls=6))
        self.assertEqual(messages[0]["content"].count(CONCISE_SOLUTION_INSTRUCTIONS), 1)
        self.assertNotIn(CONCISE_SOLUTION_INSTRUCTIONS, instructions)
        for guidance in ("Combine related calculations", "Print only quantities needed", "Do not copy",
                         "question requires", "numpy as np", "sympy as sp", "<python>", "untrusted data"):
            self.assertIn(guidance, instructions)
        self.assertEqual(question, original)
        self.assertEqual(client.stream_calls, 1)
        self.assertIsNone(budget)
        self.assertNotIn("REFERENCE_SENTINEL", json.dumps(messages))
        self.assertNotIn("RUBRIC_SENTINEL", json.dumps(messages))

    def test_v2_guidance_does_not_truncate_answers_or_tool_history(self):
        output = fixtures.result(stdout="invented measurement\n" * 500,
                                 stderr="invented warning\n", truncated=True)
        answer = "An essential invented proof step. " * 500
        client = fixtures.Client("<python>print(2 + 3)</python>", answer)
        result = solve_python(client, fixtures.QUESTION, python_tool=fixtures.Tool(output),
                              max_model_calls=4, max_python_calls=2,
                              solver_input_policy=CONCISE_SOLVER_INPUT_POLICY)
        self.assertEqual(result["prediction"]["answer"], answer.strip())
        self.assertEqual((result["model_calls"], result["python_calls"]), (2, 1))
        self.assertEqual((result["max_model_calls"], result["max_python_calls"]), (4, 2))
        self.assertIn(CONCISE_SOLUTION_INSTRUCTIONS, client.calls[0][0][0]["content"])
        history = client.calls[-1][0]
        self.assertEqual(history[-2], {"role": "assistant", "content": "<python>print(2 + 3)</python>"})
        feedback = json.loads(history[-1]["content"].split("\n", 1)[1])
        self.assertEqual(feedback, {key: output[key] for key in ("status", "stdout", "stderr", "truncated")})
        self.assertNotIn("elapsed_seconds", feedback)
        self.assertTrue(all(budget is None for _, budget in client.calls))

    def test_v2_cannot_change_saved_nonstreaming_python_policies(self):
        for policy in (LEGACY_PYTHON_SOLVER_POLICY, PERSISTENT_PYTHON_SOLVER_POLICY):
            with self.subTest(policy=policy):
                client = fixtures.Client()
                with self.assertRaises(HarnessError):
                    solve_python(client, fixtures.QUESTION, python_tool=fixtures.Tool(),
                                 python_policy=policy, solver_input_policy=CONCISE_SOLVER_INPUT_POLICY)
                self.assertEqual(client.calls, [])

    def test_paired_probe_checks_actual_v1_and_v2_user_protocol(self):
        for policy in (None, COMPACT_SOLVER_INPUT_POLICY, CONCISE_SOLVER_INPUT_POLICY):
            with self.subTest(policy=policy):
                client = fixtures.Client("The answer is 5.")
                client.temperature = 0.0
                row = {"model_calls": 0}
                initial = {
                    "content": deepcopy(fixtures.QUESTION["_content"]),
                    "settings": (client.model, 0.0, None, None, False),
                    "state": {"settings": {
                        "python_policy": PYTHON_SOLVER_POLICY,
                        "solver_input_policy": policy,
                        "python_limits": {"max_model_calls": 8, "max_python_calls": 6},
                    }},
                }
                observed = _ObservedClient(client, row, lambda: None, initial, "python")
                result = solve_python(observed, fixtures.QUESTION, python_tool=fixtures.Tool(),
                                      solver_input_policy=policy)
                self.assertEqual(result["status"], "ok")
                self.assertEqual(client.stream_calls, 1)
                self.assertEqual(row["model_calls"], 1)
                self.assertGreater(row["initial_request_json_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
