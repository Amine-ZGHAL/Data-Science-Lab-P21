"""Numbered groups and legacy subquestion history, invented data only."""

from copy import deepcopy
import json
import threading
from unittest.mock import patch

from eth_harness.client import Completion, ClientError
from eth_harness.markdown_subquestion_runs import MARKDOWN_SUBQUESTION_SOLVER_SYSTEM, MARKDOWN_NUMBERED_GROUP_FREEFORM_SYSTEM
from eth_harness.solver_inputs import (COMPACT_NUMBERED_GROUP_FREEFORM_SYSTEM,
                                      CONCISE_NUMBERED_GROUP_FREEFORM_SYSTEM)
from eth_harness.markdown_subquestions import MARKDOWN_NUMBERED_GROUP_SYSTEM, INHERITED_DIAGRAM_POLICY
from eth_harness.inherited_planning import INHERITED_SYSTEM
from eth_harness.structured_exams import prepare_grading
from eth_harness.ui_server import UIApp
from marking_fixtures import is_marking
from test_exam_ui import RecordingExamClient
from test_exams import FakeFormatter, exam_clients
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

NUMBERED_EXAM = """# Invented numbered-question exam
## Problem 1
Given x = 2. Use SI units.
### 1.1 First values
(a) Calculate x + 1. (2 points)
(b) Calculate x + 2. (8 points)
### 1.2 Use the two answers from 1.1
(c) Add the two previous values. (4 points)
(d) Subtract them. (4 points)
### 1.3 Independent value
Calculate 10*x. (4 points)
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
                maxima = [2 if target["subproblem"] == "a" or target["subproblem"].endswith("(a)")
                          else 8 if target["subproblem"] == "b" or target["subproblem"].endswith("(b)") else 4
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
                if "questions" in data(messages):
                    response = {"results": [dict(response, question_id=target["question_id"])
                                            for target in data(messages)["questions"]]}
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
        identifier = self.app.exam_store.run_exam(
            self.exam_id, solver, per_question=True, markdown_groups=True,
            markdown_subquestions=True, preparation_client=structurer, solver_input_policy=None)
        return self.app.exam_run_detail(identifier), solver, structurer

    def test_legacy_subquestion_run_retains_related_context_and_weighted_grading(self):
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


class NumberedClient(RecordingExamClient):
    def __init__(self, *, fail_first=False):
        super().__init__()
        self.fail_first = fail_first
        self.content = json.dumps({"answers": [
            {"id": f"invented_{index}", "problem": "1", "subproblem": label,
             "answer": f"Invented answer for {label}.", "selected_option": None}
            for index, label in enumerate(("1.1(a)", "1.1(b)", "1.2(c)", "1.2(d)", "1.3"))]})

    def complete(self, messages, max_tokens):
        if messages[0]["content"] in (MARKDOWN_NUMBERED_GROUP_SYSTEM, INHERITED_SYSTEM):
            self.calls.append((deepcopy(messages), max_tokens))
            return Completion(json.dumps({"questions": [
                {"parent_id": "md_1", "subproblem": label, "answer_labels": labels,
                 "start_line": start, "end_line": end,
                 "context_ranges": [{"start_line": 2, "end_line": 3}], "depends_on": dependencies}
                for label, labels, start, end, dependencies in (
                    ("1.1", ["a", "b"], 4, 6, []),
                    ("1.2", ["c", "d"], 7, 9, ["1.1"]),
                    ("1.3", [""], 10, 11, []))], "warnings": []}), 20, 10, "stop")
        if (self.fail_first and messages[0]["content"] in
                (MARKDOWN_NUMBERED_GROUP_FREEFORM_SYSTEM, COMPACT_NUMBERED_GROUP_FREEFORM_SYSTEM,
                 CONCISE_NUMBERED_GROUP_FREEFORM_SYSTEM)
                and data(messages)["subproblem"] == "1.1"):
            self.calls.append((deepcopy(messages), max_tokens))
            raise ClientError("Invented HTTP 502 from the solver")
        return super().complete(messages, max_tokens)


class NumberedGroupUIWorkflowTests(fixtures.UITestCase):
    def setUp(self):
        super().setUp()
        self.output = self.root / "invented-numbered-extractions"
        self.output.mkdir()
        self.source = self.output / "invented-numbered.md"
        self.source.write_text(NUMBERED_EXAM)
        self.app = UIApp(self.root, exam_output=self.output)
        self.app._request_limiter = auto_advance_limiter()
        self.exam_id = self.app.state()["exams"][0]["id"]

    def solve(self, solver=None, formatter=None):
        solver = solver or NumberedClient()
        structurer = NumberedClient()
        with patch("eth_harness.__main__.make_client", side_effect=exam_clients(solver, structurer, formatter)):
            job = self.finish(self.app, self.app.start_exam_run({
                "exam_id": self.exam_id, "model": solver.model}))
        return self.app.exam_run_detail(job["run_id"]), solver

    def test_ui_sends_numbered_groups_preserves_all_dependency_answers_and_grades_each_part(self):
        formatter = FakeFormatter()
        run, solver = self.solve(formatter=formatter)
        self.assertEqual(run["status"], "ok")
        self.assertEqual(run["subquestion_plan"]["policy"], INHERITED_DIAGRAM_POLICY)
        requests = {data(messages)["subproblem"]: data(messages) for messages, _ in solver.calls}
        self.assertEqual(set(requests), {"1.1", "1.2", "1.3"})
        self.assertTrue(all("expected_answers" not in request for request in requests.values()))
        self.assertTrue(all(messages[0]["content"] == CONCISE_NUMBERED_GROUP_FREEFORM_SYSTEM
                            for messages, _ in solver.calls))
        self.assertIn("(a) Calculate", requests["1.1"]["subquestion_markdown"])
        self.assertIn("(b) Calculate", requests["1.1"]["subquestion_markdown"])
        self.assertNotIn("### 1.2", requests["1.1"]["subquestion_markdown"])
        self.assertEqual(requests["1.1"]["answer_labels"], ["a", "b"])
        self.assertNotIn("previous_answers", requests["1.1"])
        self.assertNotIn("previous_answers", requests["1.3"])
        previous = requests["1.2"]["previous_answers"]
        self.assertEqual(len(previous), 1)
        self.assertEqual(previous[0]["answer"]["text"], run["markdown_results"][0]["raw_response"])
        self.assertEqual(run["markdown_results"][1]["dependency_context"][0]["answers"],
                         run["markdown_results"][0]["answers"])
        self.assertEqual(previous[0]["answer_labels"], ["1.1(a)", "1.1(b)"])
        self.assertIn("Given x = 2", requests["1.2"]["context"])
        self.assertEqual(len(run["answers"]), 5)
        self.assertEqual(len(run["grading"]["items"]), 5)
        self.assertIsNone(run.get("formatter_model"))
        self.assertEqual(run["answer_formatting_policy"], "full-response-v1")
        self.assertEqual(formatter.calls, [])
        grader = PointsGrader()
        with patch("eth_harness.__main__.make_client", return_value=grader):
            self.finish(self.app, self.app.start_exam_assessment({"run_id": run["id"], "model": grader.model}))
        assessment = self.app.assessment_store.for_run(run)["assessments"][0]
        self.assertEqual((assessment["exam_score"]["points"], assessment["exam_score"]["max_points"]), (5, 22))
        self.assertEqual(len(assessment["results"]), 5)
        self.assertEqual(len(grader.calls), 9)
        for part in run["markdown_results"]:
            ids = {answer["id"] for answer in part["answers"]}
            votes = [data(messages) for messages, _ in grader.calls
                     if {q["question_id"] for q in data(messages)["questions"]} == ids]
            self.assertEqual([v["candidate_answer"]["text"] for v in votes], [part["raw_response"]] * 3)
        self.assertTrue(all(cap is None for _, cap in solver.calls + grader.calls))
        self.assertEqual(self.app.exam_run_detail(run["id"]), run)

    def test_retry_replaces_whole_numbered_group_and_dependents_but_preserves_independent_question(self):
        parent, solver = self.solve(NumberedClient(fail_first=True))
        self.assertEqual(parent["markdown_results"][0]["status"], "failed")
        self.assertEqual(parent["markdown_results"][1]["blocked_by"], ["md_1_q_1"])
        self.assertEqual(len(solver.calls), 2)
        self.source.unlink()
        retry = NumberedClient()
        with patch("eth_harness.__main__.make_client", side_effect=exam_clients(retry)), \
                patch("eth_harness.markdown_subquestions.prepare_subquestions", side_effect=AssertionError("No replanning")):
            job = self.finish(self.app, self.app.retry_exam_run({"run_id": parent["id"], "question_id": "md_1_q_1"}))
        child = self.app.exam_run_detail(job["run_id"])
        self.assertEqual([data(messages)["subproblem"] for messages, _ in retry.calls], ["1.1", "1.2"])
        self.assertEqual(data(retry.calls[0][0])["answer_labels"], ["a", "b"])
        self.assertEqual(data(retry.calls[1][0])["previous_answers"][0]["answer"]["text"], child["markdown_results"][0]["raw_response"])
        self.assertEqual(child["markdown_results"][1]["dependency_context"][0]["answers"],
                         child["markdown_results"][0]["answers"])
        self.assertEqual(child["markdown_results"][2], parent["markdown_results"][2])
        self.assertEqual((child["status"], len(child["answers"])), ("ok", 5))
        self.assertEqual(child["subquestion_plan"], parent["subquestion_plan"])
        self.assertEqual(self.app.exam_run_detail(parent["id"]), parent)

    def test_formatter_retry_reuses_original_solver_response_and_unblocks_related_group(self):
        class BadFirstFormatter(FakeFormatter):
            def complete(self, messages, max_tokens):
                if data(messages)["expected_answers"][0]["subproblem"] == "1.1(a)":
                    self.calls.append((deepcopy(messages), max_tokens))
                    return Completion("Invented malformed formatting map.", 10, 5, "stop")
                return super().complete(messages, max_tokens)

        # Reopen a historical formatted run through the current UI.
        solver = NumberedClient()
        identifier = self.app.exam_store.run_exam(
            self.exam_id, solver, None, markdown_numbered_groups=True, markdown_subquestions=True,
            markdown_groups=True, per_question=True, preparation_factory=NumberedClient,
            formatter_factory=BadFirstFormatter)
        parent = self.app.exam_run_detail(identifier)
        failed = parent["markdown_results"][0]
        self.assertEqual(failed["solver_request"]["status"], "ok")
        self.assertEqual(failed["formatting"]["status"], "invalid_output")
        self.assertEqual(parent["markdown_results"][1]["blocked_by"], ["md_1_q_1"])
        self.assertEqual(len(solver.calls), 2)
        self.source.unlink()
        retry, formatter = NumberedClient(), FakeFormatter()
        with patch("eth_harness.__main__.make_client", side_effect=exam_clients(retry, formatter=formatter)), \
                patch("eth_harness.markdown_subquestions.prepare_subquestions", side_effect=AssertionError("No replanning")):
            job = self.finish(self.app, self.app.retry_exam_run({"run_id": parent["id"], "question_id": "md_1_q_1"}))
        child = self.app.exam_run_detail(job["run_id"])
        self.assertEqual([data(messages)["subproblem"] for messages, _ in retry.calls], ["1.2"])
        self.assertEqual(len(formatter.calls), 2)
        self.assertEqual(child["markdown_results"][0]["solver_request"], failed["solver_request"])
        self.assertTrue(child["markdown_results"][0]["solver_reused"])
        self.assertEqual(child["markdown_results"][2], parent["markdown_results"][2])
        self.assertEqual((child["status"], len(child["answers"])), ("ok", 5))
