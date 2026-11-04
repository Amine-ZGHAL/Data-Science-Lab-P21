"""Subquestion UI routing, dependency retries and weighted grading, invented data only."""

from copy import deepcopy
import json
import threading
from unittest.mock import patch

from eth_harness.client import Completion
from eth_harness.markdown_subquestion_runs import MARKDOWN_SUBQUESTION_SOLVER_SYSTEM
from eth_harness.structured_exams import prepare_grading
from eth_harness.ui_server import UIApp
from marking_fixtures import is_marking
from test_exam_ui import RecordingExamClient
from test_request_limiter import auto_advance_limiter
import test_ui as fixtures


EXAM = """# Invented dependency exam
## Problem 1
Given x = 2. Use SI units.
(a) Calculate the first value, 2*x. (2 points)
(b) Use (a) to calculate the second value, first + 1. (8 points)
## Problem 2
Select the SI unit of force: A. kg B. N C. J. (4 points)
"""


def data(messages):
    content = messages[1]["content"]
    if isinstance(content, str):
        return json.loads(content)
    return next(json.loads(part["text"]) for part in content
                if part["type"] == "text" and part["text"].startswith("{"))


class PointsGrader:
    model = "invented-subquestion-grader"

    def __init__(self):
        self.marking_calls, self.calls = [], []
        self.lock = threading.Lock()

    def complete_json(self, messages, max_tokens=None, *, validate):
        with self.lock:
            if is_marking(messages):
                self.marking_calls.append((deepcopy(messages), max_tokens))
                targets = data(messages)["questions"]
                maxima = [2 if target["subproblem"] == "a" else 8 if target["subproblem"] == "b" else 4
                          for target in targets]
                response = {"questions": [{"question_id": target["question_id"], "max_points": maximum,
                    "evidence": f"{target['problem']}{target['subproblem']}: {maximum} points",
                    "marking_instructions": ""} for target, maximum in zip(targets, maxima)],
                    "problem_max_points": sum(maxima), "problem_evidence": "Invented printed total",
                    "marking_instructions": "", "supported": True, "reason": ""}
            else:
                self.calls.append((deepcopy(messages), max_tokens))
                response = {"scores": [{"criterion_id": "printed_points", "points": 1,
                                        "reason": "One point of demonstrated invented work."}],
                            "review_required": False, "review_reason": ""}
        validate(response)
        return Completion(json.dumps(response), 20, 10, "stop")


class SubquestionUIWorkflowTests(fixtures.UITestCase):
    def setUp(self):
        super().setUp()
        self.output = self.root / "invented-extractions"
        self.output.mkdir()
        self.source = self.output / "invented.md"
        self.source.write_text(EXAM)
        self.app = UIApp(self.root, exam_output=self.output)
        self.app._request_limiter = auto_advance_limiter()
        self.exam_id = self.app.state()["exams"][0]["id"]

    def solve(self, solver=None):
        solver = solver or RecordingExamClient()
        structurer = RecordingExamClient()
        structurer.model = "invented-dependency-planner"
        with patch("eth_harness.__main__.make_client", side_effect=[solver, structurer]):
            job = self.finish(self.app, self.app.start_exam_run({"exam_id": self.exam_id, "model": solver.model}))
        return self.app.exam_run_detail(job["run_id"]), solver, structurer

    def test_ui_routes_to_subquestions_and_passes_only_related_previous_work(self):
        run, solver, structurer = self.solve()
        self.assertEqual((run["execution_mode"], run["status"]), ("markdown_subquestions", "ok"))
        self.assertEqual(len(structurer.calls), 2)
        self.assertTrue(all(budget is None for _, budget in solver.calls + structurer.calls))
        requests = {data(messages)["question_id"]: data(messages) for messages, _ in solver.calls}
        self.assertEqual(requests["md_1_q_1"]["previous_answers"], [])
        self.assertEqual(requests["md_2_q_1"]["previous_answers"], [])
        previous = requests["md_1_q_2"]["previous_answers"]
        self.assertEqual([item["question_id"] for item in previous], ["md_1_q_1"])
        self.assertEqual(previous[0]["answer"]["text"], run["answers"][0]["answer"])
        self.assertNotIn("(b)", requests["md_1_q_1"]["subquestion_markdown"])
        self.assertIn("Given x = 2", requests["md_1_q_2"]["context"])
        self.assertEqual(run["markdown_answer_questions"],
                         {"md_1_q_1": "md_1", "md_1_q_2": "md_1", "md_2_q_1": "md_2"})
        grader = PointsGrader()
        with patch("eth_harness.__main__.make_client", return_value=grader):
            self.finish(self.app, self.app.start_exam_assessment({"run_id": run["id"], "model": grader.model}))
        assessment = self.app.assessment_store.for_run(run)["assessments"][0]
        self.assertEqual((assessment["exam_score"]["points"], assessment["exam_score"]["max_points"]), (3, 14))
        self.assertEqual(len(grader.marking_calls), 2)
        self.assertEqual(len(grader.calls), 9)
        self.assertTrue(all(cap is None for _, cap in grader.calls + grader.marking_calls))
        self.assertEqual(self.app.exam_run_detail(run["id"]), run)

    def test_failed_prerequisite_keeps_denominator_and_retry_unblocks_only_descendants(self):
        class FailedFirst(RecordingExamClient):
            def complete(self, messages, max_tokens):
                if messages[0]["content"] == MARKDOWN_SUBQUESTION_SOLVER_SYSTEM and data(messages)["question_id"] == "md_1_q_1":
                    self.calls.append((deepcopy(messages), max_tokens))
                    return Completion("Invented invalid answer.", 10, 5, "stop")
                return super().complete(messages, max_tokens)

        parent, solver, _ = self.solve(FailedFirst())
        self.assertEqual(parent["status"], "truncated")
        self.assertEqual(len(solver.calls), 2)
        self.assertEqual(parent["markdown_results"][1]["api_calls"], 0)
        self.assertEqual(parent["markdown_results"][1]["blocked_by"], ["md_1_q_1"])
        questions = deepcopy(parent["solver_questions"])
        for index, question in enumerate(questions["questions"]):
            question["question_id"] = "official_" + str(index)
            question["max_points"] = (2, 8, 4)[index]
        aligned = prepare_grading(parent, {"questions": questions})
        self.assertEqual([item["solver_status"] for item in aligned["inventory"]],
                         ["invalid_output", "failed", "ok"])
        self.source.unlink()
        retry = RecordingExamClient()
        with patch("eth_harness.__main__.make_client", return_value=retry), \
                patch("eth_harness.markdown_subquestions.prepare_subquestions", side_effect=AssertionError("No replanning")):
            job = self.finish(self.app, self.app.retry_exam_run({"run_id": parent["id"], "question_id": "md_1_q_1"}))
        child = self.app.exam_run_detail(job["run_id"])
        self.assertEqual([data(messages)["question_id"] for messages, _ in retry.calls], ["md_1_q_1", "md_1_q_2"])
        self.assertEqual(child["markdown_results"][2], parent["markdown_results"][2])
        self.assertEqual((child["status"], child["parent_id"]), ("ok", parent["id"]))
        self.assertEqual(child["subquestion_plan"], parent["subquestion_plan"])
        self.assertEqual(data(retry.calls[1][0])["previous_answers"][0]["answer"]["text"], child["answers"][0]["answer"])
        self.assertEqual(self.app.exam_run_detail(parent["id"]), parent)
