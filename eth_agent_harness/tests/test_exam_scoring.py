"""Pure scoring checks with invented questions and grades; no files or APIs."""
from copy import deepcopy
import unittest

from eth_harness.exam_scoring import build_exam_score, validate_inventory
from eth_harness.storage import HarnessError


def question(identifier, *, answer_id=None, maximum=None, rubric_maximum=None, missing=False):
    return {"question_id": identifier, "answer_id": None if missing else answer_id or "answer-" + identifier,
            "problem": identifier, "subproblem": "", "max_points": maximum, "rubric_max_points": rubric_maximum}


def verdict(identifier, value="correct", *, mode="solution", status="needs_review"):
    return {"question_id": "answer-" + identifier, "mode": mode, "status": status,
            "verdict": value, "points": None, "max_points": None, "review_required": True}


def rubric(identifier, points, maximum, *, value="partially_correct"):
    return {"question_id": "answer-" + identifier, "mode": "rubric", "status": "graded",
            "verdict": value, "points": points, "max_points": maximum, "review_required": True}


class ExamScoringTests(unittest.TestCase):
    def test_complete_official_rubric_scores_are_aggregated_without_review_gate(self):
        inventory = [question("q1", maximum=2, rubric_maximum=2), question("q2", rubric_maximum=6)]
        results = [rubric("q1", 2, 2, value="correct"), rubric("q2", 3, 6)]
        score = build_exam_score(inventory, results)
        self.assertEqual(score["status"], "complete")
        self.assertEqual(score["policy"], "provided_points")
        self.assertEqual((score["points"], score["max_points"], score["percent"]), (5, 8, 62.5))
        self.assertEqual(score["graded_count"], 2)
        self.assertTrue(score["review_required"])
        self.assertFalse(score["points_are_subtotal"])
        self.assertEqual([item["basis"] for item in score["items"]], ["rubric", "rubric"])

    def test_reference_free_verdicts_automatically_get_equal_weight_provisional_score(self):
        inventory = [question("q1"), question("q2"), question("q3")]
        results = [verdict("q1", mode="reference_free"), verdict("q2", "partially_correct", mode="reference_free"),
                   verdict("q3", "incorrect", mode="reference_free")]
        score = build_exam_score(inventory, results)
        self.assertEqual(score["status"], "complete")
        self.assertEqual(score["policy"], "equal_weight")
        self.assertEqual((score["points"], score["max_points"], score["percent"]), (1.5, 3, 50))
        self.assertTrue(all(item["basis"] == "estimated_verdict" for item in score["items"]))
        self.assertTrue(score["warnings"])

    def test_printed_weights_scale_qualitative_verdicts(self):
        score = build_exam_score([question("q1", maximum=3), question("q2", maximum=7)],
                                 [verdict("q1"), verdict("q2", "partially_correct")])
        self.assertEqual(score["policy"], "provided_points")
        self.assertEqual((score["points"], score["max_points"], score["percent"]), (6.5, 10, 65))

    def test_mixed_rubric_and_verdict_grades_share_official_weights(self):
        score = build_exam_score([question("q1", rubric_maximum=4), question("q2", maximum=6)],
                                 [rubric("q1", 1, 4), verdict("q2", "partially_correct")])
        self.assertEqual(score["percent"], 40)
        self.assertEqual([item["points"] for item in score["items"]], [1, 3])
        self.assertEqual([item["basis"] for item in score["items"]], ["rubric", "estimated_verdict"])

    def test_one_missing_official_weight_makes_every_question_equal_weight(self):
        inventory = [question("q1", maximum=100), question("q2"), question("q3", rubric_maximum=20)]
        results = [verdict("q1", "incorrect"), verdict("q2"), rubric("q3", 10, 20)]
        score = build_exam_score(inventory, results)
        self.assertEqual(score["policy"], "equal_weight")
        self.assertEqual([item["max_points"] for item in score["items"]], [1, 1, 1])
        self.assertEqual(score["percent"], 50)

    def test_missing_solver_answer_receives_zero_and_keeps_full_denominator(self):
        score = build_exam_score([question("q1", maximum=2), question("q2", maximum=6, missing=True)], [verdict("q1")])
        self.assertEqual(score["status"], "complete")
        self.assertEqual(score["percent"], 25)
        self.assertEqual((score["total"], score["graded_count"], score["missing_count"]), (2, 2, 1))
        self.assertEqual(score["items"][1]["basis"], "missing_answer")
        self.assertEqual(score["items"][1]["points"], 0)

    def test_every_answer_missing_is_zero_without_grading_results(self):
        score = build_exam_score([question("q1", missing=True), question("q2", missing=True)], [])
        self.assertEqual(score["status"], "complete")
        self.assertEqual(score["percent"], 0)
        self.assertEqual(score["missing_count"], 2)

    def test_failed_assessment_stays_unscored_and_never_becomes_zero(self):
        score = build_exam_score([question("q1", maximum=2), question("q2", maximum=3)],
                                 [verdict("q1"), verdict("q2", "unassessable", status="failed")])
        self.assertEqual(score["status"], "incomplete")
        self.assertEqual(score["failed_count"], 1)
        self.assertEqual(score["unassessable_count"], 0)
        self.assertEqual(score["points"], 2)
        self.assertEqual(score["max_points"], 5)
        self.assertIsNone(score["percent"])
        self.assertIsNone(score["items"][1]["points"])
        self.assertTrue(score["points_are_subtotal"])

    def test_unfinished_assessment_stays_unscored(self):
        score = build_exam_score([question("q1"), question("q2")], [verdict("q1")])
        self.assertEqual(score["status"], "incomplete")
        self.assertEqual(score["pending_count"], 1)
        self.assertEqual(score["failed_count"], 0)
        self.assertIsNone(score["percent"])
        self.assertIsNone(score["items"][1]["points"])

    def test_unassessable_reference_free_result_stays_unscored(self):
        score = build_exam_score([question("q1")], [verdict("q1", "unassessable", mode="reference_free")])
        self.assertEqual(score["status"], "incomplete")
        self.assertEqual(score["unassessable_count"], 1)
        self.assertEqual(score["graded_count"], 0)
        self.assertIsNone(score["points"])
        self.assertIsNone(score["percent"])

    def test_unassessable_rubric_cannot_create_score_from_its_numeric_fields(self):
        score = build_exam_score([question("q1", maximum=2)], [rubric("q1", 1, 2, value="unassessable")])
        self.assertIsNone(score["items"][0]["points"])
        self.assertIsNone(score["percent"])
        self.assertEqual(score["unassessable_count"], 1)

    def test_conflicting_printed_and_rubric_points_make_exam_score_unavailable(self):
        score = build_exam_score([question("q1", maximum=2, rubric_maximum=3), question("q2", maximum=1)],
                                 [rubric("q1", 3, 3, value="correct"), verdict("q2")])
        self.assertEqual(score["status"], "unavailable")
        self.assertEqual(score["conflict_count"], 1)
        self.assertIsNone(score["points"])
        self.assertIsNone(score["percent"])
        self.assertEqual(score["items"][0]["status"], "point_conflict")
        self.assertTrue(any("conflict" in warning for warning in score["warnings"]))

    def test_equal_weight_fallback_does_not_hide_official_point_conflict(self):
        score = build_exam_score([question("q1", maximum=2, rubric_maximum=3), question("q2")],
                                 [rubric("q1", 3, 3, value="correct"), verdict("q2")])
        self.assertEqual(score["policy"], "equal_weight")
        self.assertEqual(score["status"], "unavailable")
        self.assertIsNone(score["percent"])

    def test_ids_map_results_to_saved_answers_without_relying_on_list_order(self):
        first, second = question("q1", answer_id="solver-a"), question("q2", answer_id="solver-b")
        results = [dict(verdict("q2", "incorrect"), question_id="solver-b"),
                   dict(verdict("q1"), question_id="solver-a")]
        score = build_exam_score([first, second], results)
        self.assertEqual([item["question_id"] for item in score["items"]], ["q1", "q2"])
        self.assertEqual([item["points"] for item in score["items"]], [1, 0])

    def test_inventory_and_results_remain_unchanged(self):
        inventory, results = [question("q1", maximum=2)], [verdict("q1")]
        before_inventory, before_results = deepcopy(inventory), deepcopy(results)
        detached = validate_inventory(inventory)
        detached[0]["problem"] = "changed copy"
        score = build_exam_score(inventory, results)
        score["items"][0]["problem"] = "changed score"
        self.assertEqual(inventory, before_inventory)
        self.assertEqual(results, before_results)

    def test_invalid_inventory_is_rejected(self):
        invalid = [None, {}, [], [None], [question("bad/id")],
                   [question("q1"), question("q1")],
                   [question("q1", answer_id="same"), question("q2", answer_id="same")]]
        for field in ("max_points", "rubric_max_points"):
            for value in (True, 0, -1, float("nan"), float("inf"), "2"):
                invalid.append([{**question("q1"), field: value}])
        for inventory in invalid:
            with self.subTest(inventory=inventory), self.assertRaises(HarnessError):
                build_exam_score(inventory, [])

    def test_duplicate_unknown_or_invalid_results_are_rejected(self):
        inventory = [question("q1", maximum=2)]
        invalid = (None, {}, [None], [verdict("q1"), verdict("q1")], [verdict("unknown")],
                   [dict(verdict("q1"), mode="unknown")], [dict(verdict("q1"), status="running")],
                   [dict(verdict("q1"), verdict="maybe")], [dict(verdict("q1"), points=1)],
                   [dict(verdict("q1"), max_points=2)])
        for results in invalid:
            with self.subTest(results=results), self.assertRaises(HarnessError):
                build_exam_score(inventory, results)

    def test_invalid_rubric_numbers_are_rejected(self):
        for points, maximum in ((True, 2), (float("nan"), 2), (1, float("inf")),
                                (-1, 2), (3, 2), (1, 0), (None, 2), (1, None)):
            with self.subTest(points=points, maximum=maximum), self.assertRaises(HarnessError):
                build_exam_score([question("q1", maximum=2)], [rubric("q1", points, maximum)])

    def test_overflowing_official_total_is_rejected(self):
        with self.assertRaises(HarnessError):
            build_exam_score([question("q1", maximum=1e308), question("q2", maximum=1e308)], [])


if __name__ == "__main__":
    unittest.main()
