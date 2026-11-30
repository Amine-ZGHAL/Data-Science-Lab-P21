"""Diagnostic retry closure checks use only small invented records."""
from copy import deepcopy
import json
import unittest

from eth_harness.solver_retry_policy import diagnostic_retry_candidates, retry_candidates


class DiagnosticBlockedClosureTests(unittest.TestCase):
    def setUp(self):
        self.run = {
            "execution_mode": "markdown_subquestions",
            "subquestion_plan": {"questions": [
                {"id": "A", "depends_on": []}, {"id": "B", "depends_on": ["A"]},
                {"id": "C", "depends_on": []}]},
            "markdown_results": [
                {"question_id": "A", "status": "failed", "api_calls": 1,
                 "error": "invented-private-failure", "answers": []},
                {"question_id": "B", "status": "failed", "api_calls": 0,
                 "blocked_by": ["A"], "answers": [], "raw_response": ""},
                {"question_id": "C", "status": "ok", "api_calls": 1,
                 "answers": [{"id": "C", "answer": "invented-private-answer"}]}],
        }

    def rows(self):
        return {row["question_id"]: row for row in diagnostic_retry_candidates(self.run)}

    def test_failed_root_can_include_unanswered_blocked_child_but_child_is_not_a_root(self):
        before = deepcopy(self.run)
        rows = self.rows()
        self.assertEqual({"A", "B"}, set(rows))
        self.assertEqual({"question_id": "A", "code": "failed_solver", "eligible": True,
                          "excluded_reason": None, "affected_question_ids": ["A", "B"]}, rows["A"])
        self.assertEqual({"question_id": "B", "code": "blocked", "eligible": False,
                          "excluded_reason": "blocked", "affected_question_ids": ["B"]}, rows["B"])
        self.assertEqual(before, self.run)
        self.assertNotIn("invented-private", json.dumps(rows))

    def test_transitive_blocked_children_stay_in_one_failed_root_closure(self):
        self.run["subquestion_plan"]["questions"][2]["depends_on"] = ["B"]
        self.run["markdown_results"][2] = {
            "question_id": "C", "status": "failed", "api_calls": 0,
            "blocked_by": ["A", "B"], "answers": [], "raw_response": ""}
        rows = self.rows()
        self.assertTrue(rows["A"]["eligible"])
        self.assertEqual(["A", "B", "C"], rows["A"]["affected_question_ids"])
        self.assertEqual(["A"], [identifier for identifier, row in rows.items() if row["eligible"]])

    def test_successful_descendant_prevents_retrying_the_root(self):
        self.run["markdown_results"][1] = {
            "question_id": "B", "status": "ok", "api_calls": 1,
            "answers": [{"id": "B", "answer": "invented-private-answer"}]}
        self.assertEqual("affected_excluded_work", self.rows()["A"]["excluded_reason"])
        self.assertNotIn("B", self.rows())

    def test_blocked_child_with_saved_work_is_excluded(self):
        original = deepcopy(self.run["markdown_results"][1])
        variants = [
            {"answers": [{"id": "B", "answer": "invented-private-answer"}]},
            {"raw_response": "invented-private-response"},
            {"solver_request": {"status": "ok", "api_calls": 1}},
            {"formatting": {"status": "failed"}},
            {"api_calls": 1}, {"api_calls": False}, {"status": "ok"},
        ]
        for index, change in enumerate(variants):
            with self.subTest(case=index):
                self.run["markdown_results"][1] = {**original, **change}
                rows = self.rows()
                self.assertEqual("affected_excluded_work", rows["A"]["excluded_reason"])
                self.assertNotIn("B", rows)

    def test_absent_and_unattempted_descendants_are_not_blocked_failures(self):
        original = deepcopy(self.run["markdown_results"])
        variants = [None, {"question_id": "B", "status": "pending", "api_calls": 0},
                    {"question_id": "B", "status": "failed", "api_calls": 0, "answers": []}]
        for index, part in enumerate(variants):
            with self.subTest(case=index):
                self.run["markdown_results"] = [original[0], original[2]]
                if part is not None:
                    self.run["markdown_results"].append(part)
                self.assertEqual("affected_excluded_work", self.rows()["A"]["excluded_reason"])
                self.assertNotIn("B", self.rows())

    def test_malformed_blockers_cannot_authorize_unattempted_work(self):
        for blocked in ([], "A", [None], ["absent"]):
            with self.subTest(kind=type(blocked).__name__):
                self.run["markdown_results"][1]["blocked_by"] = blocked
                self.assertEqual("affected_excluded_work", self.rows()["A"]["excluded_reason"])
                self.assertNotIn("B", self.rows())

    def test_external_failed_prerequisite_blocks_the_whole_closure(self):
        self.run["subquestion_plan"]["questions"][1]["depends_on"] = ["A", "C"]
        self.run["markdown_results"][1]["blocked_by"] = ["A", "C"]
        self.run["markdown_results"][2] = {
            "question_id": "C", "status": "failed", "api_calls": 1, "answers": []}
        self.assertEqual("blocked", self.rows()["A"]["excluded_reason"])

    def test_recorded_external_blocker_must_be_resolved_even_if_not_a_direct_dependency(self):
        self.run["markdown_results"][1]["blocked_by"] = ["A", "C"]
        self.run["markdown_results"][2] = {
            "question_id": "C", "status": "failed", "api_calls": 1, "answers": []}
        self.assertEqual("blocked", self.rows()["A"]["excluded_reason"])
        self.run["markdown_results"][2]["status"] = "ok"
        self.assertTrue(self.rows()["A"]["eligible"])

    def test_unrelated_blocked_group_cannot_start_a_diagnostic_retry(self):
        self.run["subquestion_plan"]["questions"][1]["depends_on"] = []
        rows = self.rows()
        self.assertEqual(["A"], rows["A"]["affected_question_ids"])
        self.assertFalse(rows["B"]["eligible"])

    def test_normal_non504_policy_is_unchanged(self):
        normal = {row["question_id"]: row for row in retry_candidates(self.run)}
        self.assertEqual("unknown", normal["A"]["excluded_reason"])
        self.assertEqual("blocked", normal["B"]["excluded_reason"])
        self.assertTrue(self.rows()["A"]["eligible"])
        self.run["markdown_results"][0]["error"] = "API connection failed; no retry was attempted."
        self.assertTrue(retry_candidates(self.run)[0]["eligible"])


if __name__ == "__main__":
    unittest.main()
