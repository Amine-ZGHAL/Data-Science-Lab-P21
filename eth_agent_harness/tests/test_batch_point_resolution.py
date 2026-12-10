"""Scoring-only campaign upgrades use synthetic jobs and snapshots."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eth_harness.assessment_store import AssessmentStore
from eth_harness.exam_batches import BATCH_ASSESSMENT, BatchManager
from eth_harness.storage import HarnessError
from test_exam_batches import App, EXAM_A
from test_estimated_points import fixture, process


class AutomaticPointResolutionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.app = App(Path(tmp.name).resolve())
        self.manager = BatchManager(self.app, autostart=False)
        self.addCleanup(self.manager.close)
        store = self.app.assessment_store
        store.point_resolution_source = lambda key, run: AssessmentStore.point_resolution_source(store, key, run)

        def resolve(payload):
            self.assertTrue(BATCH_ASSESSMENT.get())
            parent = store.get(payload["assessment_id"])
            return self.app._start("point_resolution", {
                **payload, "run_id": parent["run_id"], "model": parent["model"]})

        self.app.resolve_exam_points = resolve
        batch = self.manager.create({"name": "Synthetic", "exam_ids": [EXAM_A],
            "models": ["invented-model"], "grader_model": "invented-grader",
            "reference_policy": "solution_pdf", "grading_retry_policy": "bounded"})
        self.batch_id = batch["id"]
        self.manager.tick()
        self.run = self.app.finish_solver("1")
        self.manager.tick()

    def grade(self, job, *, failed=False, total=10, grouped=False):
        parent_id = self.app.jobs[job].get("assessment_id")
        grade = self.app.finish_grader(job, score_status="complete" if grouped and not failed else "incomplete")
        inputs = fixture(parent=total)
        _, materials, cases, inventory, marking = inputs
        if grouped:
            prepared, _ = process(inputs)
            materials, cases, inventory = (prepared[key] for key in ("materials", "cases", "inventory"))
            grade.update(parent_id=parent_id, new_result_ids=["solver_a"],
                         grouped_scoring=prepared["grouped_scoring"])
        grade.update(exam_id=EXAM_A, exam_sha256=self.run["exam_sha256"],
                     materials=materials, cases=cases, printed_marking=marking,
                     grading_context={"inventory": inventory},
                     results=[dict(grade["results"][0], question_id=case["question_id"],
                                   status="graded", verdict="correct") for case in cases])
        if failed:
            grade.update(status="partial")
            grade["results"][0].update(status="failed", verdict=None)
        return grade

    def item(self):
        return self.manager.get(self.batch_id)["items"][0]

    def reload(self):
        self.manager.close()
        self.manager = BatchManager(self.app, autostart=False)
        self.addCleanup(self.manager.close)

    def test_initial_grade_queues_known_totals_once_across_reload(self):
        parent = deepcopy(self.grade("2"))
        self.app.external = 4
        self.manager.tick()
        self.assertTrue(self.item()["point_resolution_pending"])
        self.reload()
        self.app.external = 0
        self.manager.tick()
        self.manager.tick()
        self.assertFalse(BATCH_ASSESSMENT.get())
        self.assertEqual([kind for kind, _ in self.app.calls], ["solver", "grader", "point_resolution"])
        self.assertTrue(self.app.calls[-1][1]["known_totals_only"])
        self.grade("3", grouped=True)
        self.manager.tick()
        self.assertEqual(self.item()["status"], "complete")
        self.assertEqual(self.app.assessment_store.get(parent["id"]), parent)
        self.assertEqual(len(self.app.calls), 3)

    def test_final_retry_then_composite_has_separate_bounded_budget(self):
        before = self.item()
        for job in ("2", "3", "4"):
            parent = self.grade(job, failed=job != "4")
            self.manager.tick()
        self.assertEqual(self.app.calls[-1][1]["assessment_id"], parent["id"])
        for job in ("5", "6", "7"):
            self.grade(job, grouped=True, failed=True)
            self.manager.tick()
        self.reload()
        self.manager.tick()
        item = self.item()
        self.assertEqual([kind for kind, _ in self.app.calls], ["solver", "grader", "grader_retry",
                         "grader_retry", "point_resolution", "grader_retry", "grader_retry"])
        self.assertEqual(item["status"], "partial")
        self.assertEqual(item["grading_attempt_counts"], {"solver_a": 6, "solver_b": 1})
        self.assertEqual(item["attempts"]["solver"], before["attempts"]["solver"])
        self.assertEqual(item["solver_attempt_counts"], before["solver_attempt_counts"])

    def test_unknown_totals_and_finished_batches_are_left_alone(self):
        parent = self.grade("2", total=None)
        self.manager.tick()
        self.assertEqual(self.item()["status"], "partial")
        # An old terminal record with eligible inputs must stay terminal on load.
        self.grade("2")
        self.reload()
        self.manager.tick()
        self.assertEqual(self.item()["assessment_id"], parent["id"])
        self.assertEqual(len(self.app.calls), 2)

    def test_original_score_survives_group_retries_and_legacy_reload_without_repeated_reads(self):
        parent = self.grade("2")
        parent["results"][0]["verdict"] = "incorrect"
        self.manager.tick()
        expected = {"points": 8, "total": 10, "count": 2}
        for job in ("3", "4"):
            child = self.grade(job, grouped=True, failed=job == "3")
            child["exam_score"].update(scoring_basis="grader_estimated", max_points=10, points=5)
            self.manager.tick()
            with patch.object(self.app.assessment_store, "get", side_effect=AssertionError):
                self.assertEqual(self.item()["original_grade_score"], expected)
                self.assertEqual(self.item()["score"]["points"], 5)
        self.assertEqual(self.item()["status"], "complete")
        self.assertEqual(self.item()["score"]["percent"], 50)
        self.reload()
        self.assertEqual(self.item()["original_grade_score"], expected)
        self.item()["original_grade_score"]["points"] = 99
        with patch.object(self.app.assessment_store, "get", side_effect=AssertionError):
            self.assertEqual(self.item()["original_grade_score"], expected)

    def test_original_score_requires_same_run_complete_binary_grades_and_printed_totals(self):
        parent = self.grade("2")
        self.manager.tick()
        child = self.grade("3", grouped=True)
        child["exam_score"].update(scoring_basis="grader_estimated", max_points=10)
        self.manager.tick()
        group = child["grouped_scoring"]["groups"][0]
        for target, changes in (
                (parent, {"run_id": "different"}), (parent, {"status": "partial"}),
                (parent, {"kind": "test"}), (parent, {"results": parent["results"][:1]}),
                (parent["results"][0], {"points": 1}), (parent["results"][0], {"status": "failed"}),
                (parent["results"][0], {"verdict": "partially_correct"}),
                (child, {"run_id": "different"}), (child, {"parent_id": child["id"]}),
                (group, {"total_basis": "estimated"}), (group, {"total": 11}),
                (group["allocations"][0], {"max_points": float("nan")}),
                (group["allocations"][0], {"question_id": group["allocations"][1]["question_id"]})):
            with self.subTest(changes=changes), patch.dict(target, changes):
                self.reload()
                self.assertNotIn("original_grade_score", self.item())
                with patch.object(self.app.assessment_store, "get", side_effect=AssertionError):
                    self.assertEqual(self.item()["status"], "complete")

    def test_existing_child_prevents_automatic_duplicate(self):
        parent = self.grade("2")
        self.app.assessment_store.assessments["existing"] = {
            **parent, "id": "existing", "parent_id": parent["id"], "grouped_scoring": {}}
        self.manager.tick()
        self.assertEqual(self.item()["status"], "partial")
        self.assertEqual(len(self.app.calls), 2)

    def test_wrong_total_basis_does_not_replace_parent_or_loop(self):
        parent = self.grade("2")
        self.manager.tick()
        self.grade("3", grouped=True)["grouped_scoring"]["groups"][0]["total_basis"] = "estimated"
        self.manager.tick()
        self.manager.tick()
        self.assertEqual(self.item()["status"], "failed")
        self.assertEqual(self.item()["assessment_id"], parent["id"])
        self.assertEqual(len(self.app.calls), 3)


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
