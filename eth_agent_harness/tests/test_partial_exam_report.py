"""A provisional reporting percentage must never complete pending grading."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from eth_harness.exam_batches import BatchManager, SCORE_FIELDS
from eth_harness.exam_scoring import build_exam_score, unanswered_report_score
from eth_harness.ui_server import UIApp
from test_exam_batches import App, EXAM_A
from test_exam_scoring import question, verdict


class PartialExamReportTests(unittest.TestCase):
    def assessment(self, *, answer=False, solver_status="failed", weight=2, grade=None):
        inventory = [question("first", maximum=5),
                     dict(question("second", maximum=weight, missing=not answer), solver_status=solver_status)]
        results = [verdict("first")] + ([grade] if grade else [])
        return {"id": "assessment_" + "b" * 32, "run_id": "run_" + "c" * 32, "status": "complete",
                "grading_context": {"inventory": inventory}, "exam_score": build_exam_score(inventory, results)}

    def test_report_requires_all_outstanding_parts_to_be_failed_unanswered_with_known_weights(self):
        original = self.assessment()
        before = deepcopy(original)
        report = unanswered_report_score(original)
        self.assertEqual((report["points"], report["max_points"], report["graded_count"], report["total"]), (5, 7, 1, 2))
        self.assertAlmostEqual(report["percent"], 100 * 5 / 7)
        self.assertEqual(report["scoring_basis"], "missing_answers_zero")
        self.assertEqual(original, before)
        for assessment in (
            self.assessment(answer=True), self.assessment(weight=None), self.assessment(solver_status="pending"),
            self.assessment(answer=True, solver_status="ok"), dict(original, status="running"),
            dict(original, kind="test"), self.assessment(answer=True, solver_status="ok",
                grade=verdict("second", "unassessable", status="failed")),
            self.assessment(answer=True, solver_status="ok", grade=verdict("second", "unassessable")),
        ):
            with self.subTest(score=assessment["exam_score"]):
                self.assertIsNone(unanswered_report_score(assessment))

    def test_parent_point_gap_is_unsafe_even_when_all_subparts_have_printed_weights(self):
        assessment = self.assessment()
        inventory = assessment["grading_context"]["inventory"]
        for row in inventory:
            row["point_group"] = {"id": "all", "max_points": 8, "supported": True}
        assessment["exam_score"] = build_exam_score(inventory, [verdict("first")])
        self.assertIsNone(unanswered_report_score(assessment))

    def test_individual_and_batch_present_same_report_and_preserve_raw_grades_and_retries(self):
        a = self.assessment()
        with tempfile.TemporaryDirectory() as directory:
            app = App(Path(directory).resolve())
            manager = BatchManager(app, autostart=False)
            self.addCleanup(manager.close)
            batch = manager.create({"name": "Partial", "exam_ids": [EXAM_A], "models": ["invented"],
                                    "grader_model": "invented-grader"})
            row = manager._records[batch["id"]]["items"][0]
            row.update(status="partial", run_id=a["run_id"], assessment_id=a["id"],
                       score={k: v for k, v in a["exam_score"].items() if k in SCORE_FIELDS})
            app.assessment_store.get = Mock(return_value=a)
            app.assessment_store.for_run = Mock(return_value={"assessments": [deepcopy(a)], "warnings": []})
            app.exam_store.run = Mock(return_value={"id": a["run_id"]})
            app.exam_store.structured_bundle_for_run = Mock(return_value=None)
            individual = UIApp.exam_assessments(app, a["run_id"])["assessments"][0]
            report_row = manager.get(batch["id"])["items"][0]
            self.assertEqual(individual["report_score"], report_row["score"])
            self.assertEqual(individual["exam_score"], a["exam_score"])
            self.assertEqual((report_row["status"], report_row["assessment_score_status"]), ("partial", "incomplete"))
            self.assertIsNone(row["score"]["percent"])
            row["status"] = "queued_grading"
            self.assertIsNone(manager.get(batch["id"])["items"][0]["score"]["percent"])
