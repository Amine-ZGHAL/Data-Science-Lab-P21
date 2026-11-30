"""Explicit scoring-only campaign upgrades use synthetic jobs and snapshots."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from eth_harness.exam_batches import BatchManager
from eth_harness.storage import HarnessError
from test_exam_batches import App, EXAM_A


class PointResolutionBatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.app = App(self.root)
        self.manager = BatchManager(self.app, autostart=False)
        self.addCleanup(self.manager.close)
        batch = self.manager.create({"name": "Invented points", "exam_ids": [EXAM_A],
            "models": ["invented-model"], "grader_model": "invented-grader",
            "grading_retry_policy": "until_graded"})
        self.batch_id = batch["id"]
        self.manager.tick()
        self.app.finish_solver("1")
        self.manager.tick()
        parent = self.app.finish_grader("2", score_status="incomplete")
        parent["results"][0].update(question_id="1a", status="graded", verdict="correct")
        parent["cases"][0]["question_id"] = "1a"
        self.manager.tick()
        self.item_id = self.manager.get(self.batch_id)["items"][0]["id"]
        self.parent_id = parent["id"]
        self.app.assessment_store.point_resolution_source = lambda identifier, run: self.app.assessment_store.get(identifier)
        self.app.resolve_exam_points = lambda payload: self.app._start("point_resolution", {
            **payload, "run_id": self.app.assessment_store.get(payload["assessment_id"])["run_id"],
            "model": "invented-grader"})
        self.payload = {"batch_id": self.batch_id, "item_ids": [self.item_id]}

    def test_queue_survives_reload_and_repeated_request_does_not_duplicate_work(self):
        before = deepcopy(self.manager.get(self.batch_id)["items"][0])
        queued = self.manager.resolve_points(self.payload)
        self.assertTrue(queued["items"][0]["point_resolution_pending"])
        self.assertEqual(queued["items"][0]["status"], "queued_grading")
        self.assertEqual(len(self.app.calls), 2)
        self.assertEqual(queued["items"][0]["solver_attempt_counts"], before["solver_attempt_counts"])
        restarted = BatchManager(self.app, autostart=False)
        self.addCleanup(restarted.close)
        restarted.resolve_points(self.payload)
        restarted.tick()
        restarted.resolve_points(self.payload)
        self.assertEqual([kind for kind, _ in self.app.calls], ["solver", "grader", "point_resolution"])

    def test_finish_counts_only_new_grading_and_allocation_requests(self):
        before = deepcopy(self.manager.get(self.batch_id)["items"][0])
        self.manager.resolve_points(self.payload)
        self.manager.tick()
        child = self.app.finish_grader("3")
        child.update(parent_id=self.parent_id, new_result_ids=["1a"], grouped_scoring={"groups": [
            {"api_calls": 1, "usage": {"input_tokens": 5, "output_tokens": 6}, "latency_seconds": 1}]})
        child["results"][0].update(question_id="1a", status="graded", verdict="correct")
        child["cases"][0]["question_id"] = "1a"
        child["exam_score"].update(scoring_basis="grader_estimated", estimated_group_count=1,
            grouped_parent_count=1, original_question_count=2, estimated_total_count=0)
        self.manager.tick()
        item = self.manager.get(self.batch_id)["items"][0]
        self.assertEqual(item["status"], "complete")
        self.assertNotIn("point_resolution_pending", item)
        self.assertEqual(item["score"]["scoring_basis"], "grader_estimated")
        self.assertEqual(item["attempts"]["grading"][-1]["api_calls"], 4)
        self.assertEqual(item["attempts"]["grading"][-1]["usage"], {"input_tokens": 35, "output_tokens": 46})
        self.assertEqual(item["solver_attempt_counts"], before["solver_attempt_counts"])
        self.manager.resolve_points(self.payload)
        self.manager.tick()
        self.assertEqual(len(self.app.calls), 3)

    def test_active_same_run_and_invalid_scope_rejected(self):
        run_id = self.manager.get(self.batch_id)["items"][0]["run_id"]
        self.app.jobs["external"] = {"status": "running", "run_id": run_id}
        with self.assertRaises(HarnessError):
            self.manager.resolve_points(self.payload)
        del self.app.jobs["external"]
        for payload in ({**self.payload, "item_ids": ["unknown"]},
                        {**self.payload, "reset_attempts": True},
                        {**self.payload, "item_ids": [self.item_id, self.item_id]}):
            with self.assertRaises(HarnessError):
                self.manager.resolve_points(payload)

    def test_interrupted_grouped_child_reuses_allocation_and_queues_saved_grade(self):
        self.manager.resolve_points(self.payload)
        self.manager.tick()
        child = self.app.finish_grader("3")
        child.update(parent_id=self.parent_id, status="running", results=[], new_result_ids=["1a"],
                     grouped_scoring={"groups": [{"api_calls": 1,
                         "usage": {"input_tokens": 5, "output_tokens": 6}, "latency_seconds": 1}]})
        child["cases"][0]["question_id"] = "1a"
        self.app.jobs.pop("3")
        self.manager.tick()
        result = self.manager.retry_unfinished_grading(self.payload)
        item = result["items"][0]
        self.assertNotIn("point_resolution_pending", item)
        self.assertEqual(item["assessment_id"], child["id"])
        self.assertEqual(item["retry_phase"], "grading")
        self.assertEqual(item["retry_question_id"], "1a")
        self.assertEqual(item["attempts"]["grading"][-1]["api_calls"], 1)
        self.manager.retry_unfinished_grading(self.payload)
        self.assertEqual(len(self.app.calls), 3)

    def test_finished_resolution_child_is_adopted_after_lost_job_without_regrading(self):
        self.manager.resolve_points(self.payload)
        self.manager.tick()
        child = self.app.finish_grader("3")
        child.update(parent_id=self.parent_id, new_result_ids=["1a"], grouped_scoring={"groups": [
            {"api_calls": 1, "usage": {"input_tokens": 5, "output_tokens": 6}, "latency_seconds": 1}]})
        child["results"][0].update(question_id="1a", status="graded", verdict="correct")
        child["cases"][0]["question_id"] = "1a"
        child["exam_score"].update(scoring_basis="grader_estimated", estimated_group_count=1,
            grouped_parent_count=1, original_question_count=2, estimated_total_count=0)
        self.app.jobs.pop("3")
        self.manager.tick()
        result = self.manager.retry_unfinished_grading(self.payload)
        self.assertEqual(result["items"][0]["status"], "complete")
        self.assertNotIn("point_resolution_pending", result["items"][0])
        self.assertEqual(len(self.app.calls), 3)

    def test_explicit_failed_preparation_retry_requires_no_saved_child(self):
        self.manager.resolve_points(self.payload)
        self.manager.tick()
        self.app.jobs["3"].update(status="failed", assessment_id=None)
        self.manager.tick()
        result = self.manager.resolve_points(self.payload)
        self.assertEqual(result["items"][0]["status"], "queued_grading")
        self.manager.tick()
        self.assertEqual([kind for kind, _ in self.app.calls][-1], "point_resolution")

    def test_manual_resolution_job_binds_only_latest_terminal_assessment(self):
        self.manager.bind_point_resolution(self.parent_id, "manual", "2026-01-01T00:00:00+00:00")
        item = self.manager.get(self.batch_id)["items"][0]
        self.assertEqual(item["job_id"], "manual")
        self.assertTrue(item["point_resolution_pending"])
        self.assertEqual(item["status"], "grading")


if __name__ == "__main__":
    unittest.main()
