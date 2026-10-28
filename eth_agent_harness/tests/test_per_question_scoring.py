"""Request failures are distinct from unanswered questions in frozen scores."""

from copy import deepcopy
import unittest

from eth_harness.exam_scoring import build_exam_score, validate_inventory
from eth_harness.storage import HarnessError
from eth_harness.structured_exams import prepare_grading
import test_structured_exams as structured_fixtures


def inventory():
    return [{"question_id": str(index), "answer_id": "1" if index == 1 else None,
             "problem": str(index), "subproblem": "", "max_points": 1,
             "rubric_max_points": None} for index in (1, 2)]


def result(**updates):
    return {"question_id": "1", "mode": "solution", "status": "graded",
            "verdict": "correct", "points": None, "max_points": None, **updates}


class PerQuestionScoringTests(unittest.TestCase):
    def test_failed_solver_request_is_unscored_instead_of_missing_zero(self):
        for status in ("failed", "truncated", "invalid_output"):
            with self.subTest(status=status):
                expected = inventory()
                expected[1]["solver_status"] = status
                score = build_exam_score(expected, [result()])
                self.assertEqual(score["status"], "incomplete")
                self.assertIsNone(score["percent"])
                self.assertIsNone(score["items"][1]["points"])
                self.assertEqual(score["items"][1]["status"], "solver_failed")
                self.assertEqual(score["failed_count"], 1)
                self.assertEqual(score["missing_count"], 0)
                self.assertEqual(score["points"], 1)
                self.assertEqual(score["max_points"], 2)

    def test_unfinished_solver_request_remains_pending(self):
        for status in ("pending", "running"):
            with self.subTest(status=status):
                expected = inventory()
                expected[1]["solver_status"] = status
                score = build_exam_score(expected, [result()])
                self.assertEqual(score["pending_count"], 1)
                self.assertIsNone(score["percent"])
                self.assertEqual(score["items"][1]["status"], "solver_pending")

    def test_legacy_missing_answer_still_receives_zero(self):
        score = build_exam_score(inventory(), [result()])
        self.assertEqual(score["percent"], 50)
        self.assertEqual(score["missing_count"], 1)

    def test_inventory_preserves_detached_solver_status_and_rejects_unknown_values(self):
        expected = inventory()
        expected[0]["solver_status"] = "ok"
        normalized = validate_inventory(expected)
        self.assertEqual(normalized, expected)
        normalized[0]["solver_status"] = "failed"
        self.assertEqual(expected[0]["solver_status"], "ok")
        for invalid in (None, "unknown", [], True):
            changed = deepcopy(expected)
            changed[0]["solver_status"] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(HarnessError):
                validate_inventory(changed)

    def test_rubric_majority_without_consensus_remains_unscored(self):
        expected = inventory()[:1]
        score = build_exam_score(expected, [result(mode="rubric", status="needs_review", verdict="unassessable")])
        self.assertEqual(score["status"], "incomplete")
        self.assertIsNone(score["percent"])
        self.assertEqual(score["unassessable_count"], 1)

    def test_grading_adapter_freezes_solver_failures_in_complete_inventory(self):
        run = structured_fixtures.run()
        run.update(status="truncated", execution_mode="per_question",
                   question_results=[{"question_id": "1a", "problem": "1", "subproblem": "a", "status": "ok"},
                                     {"question_id": "1b", "problem": "1", "subproblem": "b", "status": "failed"},
                                     {"question_id": "2", "problem": "2", "subproblem": "", "status": "pending"}])
        run["answers"] = [{**run["answers"][0], "id": "1a"}]
        plan = prepare_grading(run, {"questions": structured_fixtures.questions()})
        self.assertEqual([item["solver_status"] for item in plan["inventory"]], ["ok", "failed", "pending"])
        score = build_exam_score(plan["inventory"], [result(question_id="1a")])
        self.assertEqual(score["failed_count"], 1)
        self.assertEqual(score["pending_count"], 1)
        self.assertEqual(score["missing_count"], 0)
        self.assertIsNone(score["percent"])

    def test_new_bundle_question_ids_preserve_status_by_original_answer_and_labels(self):
        run = structured_fixtures.run()
        run.update(status="truncated", execution_mode="per_question",
                   question_results=[{"question_id": "legacy-a", "problem": "1", "subproblem": "a", "status": "ok"},
                                     {"question_id": "old-b", "problem": "1", "subproblem": "b", "status": "failed"},
                                     {"question_id": "2", "problem": "2", "subproblem": "", "status": "ok"}])
        plan = prepare_grading(run, {"questions": structured_fixtures.questions()})
        self.assertEqual([item["solver_status"] for item in plan["inventory"]], ["ok", "failed", "ok"])


if __name__ == "__main__":
    unittest.main()
