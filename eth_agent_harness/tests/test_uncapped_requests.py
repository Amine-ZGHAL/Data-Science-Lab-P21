"""Default UI requests reach the real client without an output-token cap.

All exam data is invented, persistence uses temporary directories, and the real
SwissClient transport is replaced before any request. No environment is loaded.
"""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from eth_harness.client import BASE_URL, Completion, SwissClient
from eth_harness.ui_server import UIApp
from test_request_limiter import auto_advance_limiter
from marking_fixtures import neutral_marking


MODEL = "synthetic-model-for-payload-tests"
EXAM = "# Invented arithmetic exam\n## Problem 1\nWhat is two plus two?"
SOLVER_RESPONSE = "SYNTHETIC-CANDIDATE: Two plus two is four."
FORMATTER_RESPONSE = {"answers": [{"id": "md_1_q_1_part_1", "ranges": [{"start_line": 1, "end_line": 1}]}]}
STRUCTURING_RESPONSE = {"questions": [{"problem": "1", "start_line": 2, "end_line": 3}],
                        "context_ranges": [{"start_line": 1, "end_line": 1}], "warnings": []}
GROUPING_RESPONSE = {"questions": [{"parent_id": "md_1", "subproblem": "", "answer_labels": [""],
                                    "start_line": 2, "end_line": 3, "context_ranges": [],
                                    "depends_on": []}], "warnings": []}
RUBRIC_RESPONSE = {"scores": [{"criterion_id": "sum", "points": 2,
                               "reason": "The invented addition is correct."}],
                   "review_required": False, "review_reason": ""}
REFERENCE_RESPONSE = {"reference_solution": "SYNTHETIC-INDEPENDENT-REFERENCE: 2 + 2 = 4.",
                      "assessable": True, "reason": "Both operands are given."}
MARKING_RESPONSE = neutral_marking([{"content": ""}, {"content": json.dumps({"questions": [{"question_id": "md_1_q_1_part_1"}]})}])
ASSESSMENT_RESPONSE = {"verdict": "correct", "reason": "The candidate gives the correct sum.",
                       "review_required": False, "review_reason": ""}


class RecordingTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.payloads = []

    def __call__(self, method, path, payload=None):
        if method != "POST" or path != "chat/completions":
            raise AssertionError("Unexpected synthetic transport route")
        # JSON round-trip captures the actual outgoing request shape, including
        # absent fields versus fields explicitly set to null.
        self.payloads.append(json.loads(json.dumps(payload, allow_nan=False)))
        if not self.responses:
            raise AssertionError("Unexpected extra request or retry")
        content = self.responses.pop(0)
        return {"choices": [{"message": {"role": "assistant", "content": content if isinstance(content, str) else json.dumps(content)},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 25, "completion_tokens": 15}}

    def stream(self, path, payload, *, validate):
        response = self("POST", path, payload)
        content = response["choices"][0]["message"]["content"]
        validate(json.loads(content))
        return Completion(content, 25, 15, "stop")


class UncappedUIRequestsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source = self.root / "invented-source"
        self.source.mkdir()
        (self.source / "invented-arithmetic.md").write_text(EXAM, encoding="utf-8")
        self.app = UIApp(self.root, exam_output=self.source)
        self.app._request_limiter = auto_advance_limiter()
        self.exam_id = self.app.state()["exams"][0]["id"]
        self.client = SwissClient(BASE_URL, "synthetic-test-key", MODEL)
        env_guard = patch("eth_harness.__main__.load_env",
                          side_effect=AssertionError("Synthetic tests must not load credentials"))
        network_guard = patch("http.client.HTTPSConnection",
                              side_effect=AssertionError("Synthetic tests must not open a network connection"))
        env_guard.start()
        network_guard.start()
        self.addCleanup(env_guard.stop)
        self.addCleanup(network_guard.stop)

    def finish(self, started):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            job = self.app.job(started["job_id"])
            if job["status"] != "running":
                self.assertEqual(job["status"], "done", job)
                return job
            time.sleep(0.01)
        self.fail("Synthetic UI worker did not finish")

    def run_action(self, action, responses):
        transport = RecordingTransport(responses)
        with patch("eth_harness.__main__.make_client", return_value=self.client), \
                patch.object(SwissClient, "_request", side_effect=transport), \
                patch.object(SwissClient, "_stream_request", side_effect=transport.stream):
            job = self.finish(action())
        self.assertFalse(transport.responses, "Not all expected synthetic responses were consumed")
        return job, transport.payloads

    def solve(self):
        job, payloads = self.run_action(lambda: self.app.start_exam_run({
            "exam_id": self.exam_id, "model": MODEL,
        }), [STRUCTURING_RESPONSE, GROUPING_RESPONSE, SOLVER_RESPONSE, FORMATTER_RESPONSE])
        run = self.app.exam_run_detail(job["run_id"])
        self.assertEqual(run["status"], "ok")
        return run, payloads

    def material(self, mode):
        return {"answer_id": "md_1_q_1_part_1", "question": "What is two plus two?",
                "rubric": ([{"id": "sum", "description": "Give the correct sum.", "max_points": 2}]
                           if mode == "rubric" else []),
                "reference_solution": "Two plus two is four." if mode == "solution" else ""}

    def assert_uncapped(self, payloads, count):
        self.assertEqual(len(payloads), count)
        for payload in payloads:
            self.assertNotIn("max_tokens", payload)
            self.assertNotIn("max_completion_tokens", payload)
            self.assertEqual(payload["model"], MODEL)

    def test_default_structuring_and_question_requests_omit_token_fields_and_reload_null_budget(self):
        run, payloads = self.solve()
        self.assert_uncapped(payloads, 4)
        numbered = json.loads(payloads[0]["messages"][1]["content"])["lines"]
        self.assertEqual("".join(line["text"] for line in numbered), EXAM)
        question = json.loads(payloads[2]["messages"][1]["content"])
        self.assertEqual(question["question_id"], "md_1_q_1")
        self.assertEqual(question["subquestion_markdown"], "## Problem 1\nWhat is two plus two?")
        self.assertEqual(question["answer_labels"], [""])
        self.assertEqual(question["previous_answers"], [])
        self.assertEqual(question["shared_context"], "# Invented arithmetic exam\n")
        self.assertTrue(all(payload["stream"] is False for payload in payloads))
        self.assertIsNone(run["budget"])
        reopened = UIApp(self.root, exam_output=self.source)
        self.assertEqual(reopened.exam_run_detail(run["id"]), run)
        self.assertIsNone(reopened.exam_run_detail(run["id"])["budget"])

    def test_all_default_grading_modes_omit_token_fields_and_reload_null_budget(self):
        run, _ = self.solve()
        for mode, responses in (("rubric", [RUBRIC_RESPONSE] * 3),
                                ("solution", [ASSESSMENT_RESPONSE] * 3),
                                ("reference_free", [REFERENCE_RESPONSE] + [ASSESSMENT_RESPONSE] * 3)):
            with self.subTest(mode=mode):
                job, payloads = self.run_action(lambda: self.app.start_exam_assessment({
                    "run_id": run["id"], "model": MODEL, "materials": [self.material(mode)],
                }), [MARKING_RESPONSE] + responses)
                self.assertEqual(job["run_id"], run["id"])
                self.assert_uncapped(payloads, len(responses) + 1)
                self.assertTrue(all(payload["stream"] is True for payload in payloads))
                saved = self.app.exam_assessments(run["id"])["assessments"][0]
                self.assertEqual(saved["status"], "complete")
                self.assertIsNone(saved["budget"])
                self.assertEqual(saved["results"][0]["mode"], mode)
                self.assertEqual(saved["results"][0]["api_calls"], len(responses))
                self.assertNotIn("SYNTHETIC-CANDIDATE", json.dumps(payloads[0]))
                if mode == "reference_free":
                    self.assertNotIn("SYNTHETIC-CANDIDATE", json.dumps(payloads[1]))
                    self.assertIn("SYNTHETIC-CANDIDATE", json.dumps(payloads[2]))
                reopened = UIApp(self.root, exam_output=self.source)
                self.assertEqual(reopened.assessment_store.get(saved["id"]), saved)
                self.assertEqual(reopened.exam_run_detail(run["id"]), run)

    def test_retry_removes_historical_cap_but_preserves_parent_and_generated_reference(self):
        run, _ = self.solve()
        _, initial_payloads = self.run_action(lambda: self.app.start_exam_assessment({
            "run_id": run["id"], "model": MODEL, "budget": 4096,
            "materials": [self.material("reference_free")],
        }), [MARKING_RESPONSE, REFERENCE_RESPONSE] + [{"invalid_assessment": "Invented malformed grading response."}] * 3)
        self.assertNotIn("max_tokens", initial_payloads[0])
        self.assertEqual([payload["max_tokens"] for payload in initial_payloads[1:]], [4096] * 4)
        parent = deepcopy(self.app.exam_assessments(run["id"])["assessments"][0])
        self.assertEqual(parent["status"], "failed")
        self.assertEqual(parent["budget"], 4096)
        reference = parent["results"][0]["reference_solution"]
        self.assertEqual(reference, REFERENCE_RESPONSE["reference_solution"])

        _, retry_payloads = self.run_action(lambda: self.app.retry_exam_assessment({
            "assessment_id": parent["id"],
        }), [ASSESSMENT_RESPONSE] * 3)
        self.assert_uncapped(retry_payloads, 3)
        child = self.app.exam_assessments(run["id"])["assessments"][0]
        self.assertEqual(child["parent_id"], parent["id"])
        self.assertEqual(child["status"], "complete")
        self.assertIsNone(child["budget"])
        result = child["results"][0]
        self.assertEqual((result["mode"], result["status"]), ("reference_free", "needs_review"))
        self.assertTrue(result["reference_reused"])
        self.assertEqual(result["reference_solution"], reference)
        self.assertEqual(result["api_calls"], 3)
        self.assertEqual(result["usage"], {"input_tokens": 75, "output_tokens": 45})
        self.assertIsNone(result["points"])
        self.assertEqual(self.app.assessment_store.get(parent["id"]), parent)
        reopened = UIApp(self.root, exam_output=self.source)
        self.assertEqual(reopened.assessment_store.get(child["id"]), child)
        self.assertEqual(reopened.assessment_store.get(parent["id"])["budget"], 4096)


if __name__ == "__main__":
    unittest.main()
