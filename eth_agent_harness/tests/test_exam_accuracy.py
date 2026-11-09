"""Invented weighted examples only: no files, credentials or network access."""
from copy import deepcopy
import json
import unittest

from eth_harness.exam_accuracy import aggregate_exam_accuracy
from eth_harness.exam_scoring import build_exam_score


def question(identifier, maximum, *, solver_status="ok", missing=False, group=None):
    return {"question_id": identifier, "answer_id": None if missing else "answer-" + identifier,
            "problem": "PRIVATE LABEL MUST NOT ESCAPE", "subproblem": "",
            "max_points": maximum, "rubric_max_points": None, "solver_status": solver_status,
            **({"point_group": group} if group is not None else {})}


def grade(identifier, verdict="correct", *, status="needs_review"):
    return {"question_id": "answer-" + identifier, "mode": "solution", "status": status,
            "verdict": verdict, "points": None, "max_points": None}


class ExamAccuracyTests(unittest.TestCase):
    def test_partial_exam_keeps_successes_and_uses_their_weights(self):
        score = build_exam_score([question("a", 2), question("b", 6, solver_status="failed"),
                                  question("c", 2)], [grade("a"), grade("c", "partially_correct")])
        result = aggregate_exam_accuracy(score)
        self.assertEqual(result["status"], "available")
        self.assertEqual((result["earned_points"], result["full_max_points"], result["assessed_max_points"]), (3, 10, 4))
        self.assertEqual((result["overall_percent"], result["failure_excluded_percent"]), (30, 75))
        self.assertEqual(result["counts"], {"total": 3, "assessed": 2, "solver_failed": 1,
                                           "missing": 0, "solver_pending": 0, "grading_unresolved": 0})

    def test_complete_exam_contributes_identically_to_both_metrics(self):
        score = build_exam_score([question("a", 2), question("b", 8)],
                                 [grade("a"), grade("b", "partially_correct")])
        result = aggregate_exam_accuracy(score)
        self.assertEqual((result["overall_percent"], result["failure_excluded_percent"]), (60, 60))

    def test_incorrect_and_review_flagged_grades_remain_in_denominator(self):
        score = build_exam_score([question("a", 2), question("b", 6), question("c", 2, solver_status="invalid_output")],
                                 [grade("a"), grade("b", "incorrect")])
        result = aggregate_exam_accuracy(score)
        self.assertEqual((result["earned_points"], result["assessed_max_points"]), (2, 8))
        self.assertEqual((result["overall_percent"], result["failure_excluded_percent"]), (20, 25))

    def test_rubric_partial_credit_uses_canonical_points_without_reclassifying(self):
        rubric = {"question_id": "answer-a", "mode": "rubric", "status": "needs_review",
                  "verdict": "partially_correct", "points": 1, "max_points": 4}
        score = build_exam_score([question("a", 8), question("b", 2, solver_status="failed")], [rubric])
        result = aggregate_exam_accuracy(score)
        self.assertEqual((result["earned_points"], result["assessed_max_points"]), (2, 8))
        self.assertEqual((result["overall_percent"], result["failure_excluded_percent"]), (20, 25))

    def test_absent_answer_is_excluded_but_preserves_inclusive_zero(self):
        score = build_exam_score([question("a", 2), question("b", 8, missing=True)], [grade("a")])
        result = aggregate_exam_accuracy(score)
        self.assertEqual((result["overall_percent"], result["failure_excluded_percent"]), (20, 100))
        self.assertEqual(result["counts"]["missing"], 1)

    def test_all_failed_has_zero_overall_and_no_conditional_accuracy(self):
        score = build_exam_score([question("a", 2, solver_status="failed"), question("b", 8, solver_status="failed")], [])
        result = aggregate_exam_accuracy(score)
        self.assertEqual(result["status"], "available")
        self.assertEqual((result["overall_percent"], result["assessed_max_points"]), (0, 0))
        self.assertIsNone(result["failure_excluded_percent"])

    def test_missing_pending_failed_or_unassessable_grading_never_becomes_zero(self):
        for results in ([grade("a")], [grade("a"), grade("b", "unassessable")],
                        [grade("a"), grade("b", "unassessable", status="failed")]):
            with self.subTest(results=results):
                score = build_exam_score([question("a", 2), question("b", 8)], results)
                result = aggregate_exam_accuracy(score)
                self.assertEqual(result["reason"], "grading_incomplete")
                self.assertIsNone(result["overall_percent"])
                self.assertIsNone(result["failure_excluded_percent"])

    def test_pending_solver_is_not_misreported_as_finished_failure(self):
        score = build_exam_score([question("a", 2), question("b", 8, solver_status="running")], [grade("a")])
        self.assertEqual(aggregate_exam_accuracy(score)["reason"], "solver_work_pending")

    def test_known_parent_group_is_preserved_without_double_counting(self):
        group = {"id": "parent", "max_points": 10, "supported": True}
        score = build_exam_score([question("a", 2, group=group), question("b", 8, solver_status="failed", group=group)], [grade("a")])
        result = aggregate_exam_accuracy(score)
        self.assertEqual((result["full_max_points"], result["assessed_max_points"]), (10, 2))
        self.assertEqual((result["overall_percent"], result["failure_excluded_percent"]), (20, 100))

    def test_unknown_and_underallocated_parent_fail_closed(self):
        group = {"id": "parent", "max_points": 10, "supported": True}
        for maximum, reason in ((None, "unknown_point_allocations"), (6, "incomplete_point_allocations")):
            with self.subTest(maximum=maximum):
                score = build_exam_score([question("a", 2, group=group), question("b", maximum, group=group)], [grade("a"), grade("b")])
                result = aggregate_exam_accuracy(score)
                self.assertEqual(result["reason"], reason)
                self.assertIsNone(result["overall_percent"])

    def test_unsupported_and_conflicting_allocations_fail_closed(self):
        for maximum, supported in ((8, False), (12, True)):
            with self.subTest(maximum=maximum, supported=supported):
                group = {"id": "parent", "max_points": 10, "supported": supported}
                score = build_exam_score([question("a", 2, group=group), question("b", maximum, group=group)], [grade("a"), grade("b")])
                self.assertEqual(aggregate_exam_accuracy(score)["reason"], "conflicting_or_unsupported_allocations")

    def test_equal_weight_fallback_does_not_invent_official_point_coverage(self):
        score = build_exam_score([question("a", None), question("b", None)], [grade("a"), grade("b")])
        self.assertEqual(aggregate_exam_accuracy(score)["reason"], "official_point_weights_unavailable")

    def test_invalid_duplicates_nonfinite_and_inconsistent_totals_fail_closed(self):
        original = build_exam_score([question("a", 2), question("b", 8)], [grade("a"), grade("b")])
        changes = [lambda s: s["items"][1].update(question_id=s["items"][0]["question_id"]),
                   lambda s: s["items"][1].update(answer_id=s["items"][0]["answer_id"]),
                   lambda s: s["items"][1].update(max_points=float("inf")),
                   lambda s: s["items"][1].update(points=float("nan")),
                   lambda s: s.update(max_points=float("nan")),
                   lambda s: s.update(points=9), lambda s: s.update(graded_count=1)]
        for change in changes:
            score = deepcopy(original)
            change(score)
            with self.subTest(score=score):
                result = aggregate_exam_accuracy(score)
                self.assertEqual(result["status"], "unavailable")
                self.assertIsNone(result["overall_percent"])
                self.assertIsNone(result["failure_excluded_percent"])

    def test_float_roundoff_and_zero_marks_are_valid(self):
        group = {"id": "parent", "max_points": 0.3, "supported": True}
        score = build_exam_score([question("a", 0.1, group=group), question("b", 0.2, group=group)], [grade("a"), grade("b")])
        result = aggregate_exam_accuracy(score)
        self.assertAlmostEqual(result["overall_percent"], 100)
        self.assertAlmostEqual(result["failure_excluded_percent"], 100)
        score = build_exam_score([question("a", 2)], [grade("a", "incorrect")])
        result = aggregate_exam_accuracy(score)
        self.assertEqual((result["overall_percent"], result["failure_excluded_percent"]), (0, 0))

    def test_projection_is_content_free_and_does_not_mutate_input(self):
        score = build_exam_score([question("a", 2)], [grade("a")])
        before = deepcopy(score)
        result = aggregate_exam_accuracy(score)
        self.assertEqual(score, before)
        serialized = json.dumps(result)
        self.assertNotIn("PRIVATE", serialized)
        self.assertNotIn("answer-a", serialized)
        self.assertNotIn("question_id", serialized)
        self.assertNotIn("warnings", result)


if __name__ == "__main__":
    unittest.main()
