"""Official-reference preparation recovery with invented saved answers only."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eth_harness.client import ClientError
from eth_harness.preparation_diagnostics import PreparationFailure
from eth_harness.storage import HarnessError
import test_batch_grading_recovery as recovery
import test_concurrent_jobs as jobs
import test_solution_pdf_preparation as solution
from test_exam_batches import SECRET
from test_question_solver import FakeClient, completed


class GradingPreparationRetryTests(unittest.TestCase):
    result = staticmethod(recovery.GradingRecoveryTests.result)
    restart = recovery.GradingRecoveryTests.restart
    item = recovery.GradingRecoveryTests.item
    launch_due_retry = recovery.GradingRecoveryTests.launch_due_retry

    def setUp(self):
        recovery.GradingRecoveryTests.setUp(self)
        self.app.assessment_store.assessments.clear()
        record = self.record()
        record.update(reference_policy="solution_pdf", grading_retry_policy="until_graded")
        record["items"][0]["grading_reference_policy"] = "solution_pdf"
        self.manager._save(record)

    def record(self):
        return self.manager._records[self.batch["id"]]

    def stored_item(self):
        return self.record()["items"][0]

    def fail_preparation(self, *, code="invalid_plan", typed=True):
        job = self.app.jobs[self.stored_item()["job_id"]]
        job.update(status="failed", run_id=None, error=SECRET)
        if typed:
            job["preparation_failure"] = {"stage": "solution_map", "code": code,
                                          "http_status": None, "retryable": True}
        else:
            job.pop("preparation_failure", None)
        return job

    def test_retry_uses_same_saved_answers_and_only_then_creates_first_assessment(self):
        source = deepcopy(self.run)
        before = deepcopy(self.item())
        self.fail_preparation()
        now = datetime.now(timezone.utc)
        with patch("eth_harness.exam_batches._now", return_value=now.isoformat()):
            self.manager.tick()
            accepted = deepcopy(self.item())
            self.manager.tick()
        self.assertEqual(self.item(), accepted)
        self.assertEqual(accepted["status"], "queued_grading")
        self.assertEqual(accepted["run_id"], source["id"])
        self.assertIsNone(accepted["assessment_id"])
        self.assertEqual(accepted["attempts"], before["attempts"])
        self.assertEqual(accepted["solver_attempt_counts"], before["solver_attempt_counts"])
        self.assertEqual(accepted["grading_attempt_counts"], {})
        self.assertEqual(datetime.fromisoformat(accepted["retry_not_before"]) - now, timedelta(seconds=5))
        self.assertEqual(len(self.app.calls), 2)
        self.assertNotIn(SECRET, json.dumps(accepted))
        self.launch_due_retry()
        self.assertEqual(self.app.calls[-1], ("grader", {"run_id": source["id"],
            "model": "invented-grader", "solution_pdf": True}))
        assessment = self.app.finish_grader("3")
        frozen = deepcopy(assessment)
        self.manager.tick()
        self.assertEqual(self.item()["status"], "complete")
        self.manager.tick()
        self.assertEqual(len(self.app.calls), 3)
        self.assertEqual(self.app.exam_store.run(source["id"]), source)
        self.assertEqual(self.app.assessment_store.get(assessment["id"]), frozen)
        self.assertEqual(sum(kind == "solver" for kind, _ in self.app.calls), 1)

    def test_preparation_backoff_has_no_attempt_cap_and_persists_without_grade_counts(self):
        source, solver_counts = deepcopy(self.run), deepcopy(self.item()["solver_attempt_counts"])
        now = datetime.now(timezone.utc)
        for count, delay in enumerate((5, 10, 20, 40, 60, 60, 60), start=1):
            self.fail_preparation(code="http_error" if count % 2 else "invalid_plan")
            with patch("eth_harness.exam_batches._now", return_value=now.isoformat()):
                self.manager.tick()
            item = self.item()
            self.assertEqual(self.stored_item()["_grading_preparation_retry_count"], count)
            self.assertEqual(datetime.fromisoformat(item["retry_not_before"]) - now, timedelta(seconds=delay))
            self.assertEqual(item["grading_attempt_counts"], {})
            self.assertEqual(item["attempts"]["grading"], [])
            self.assertEqual(item["solver_attempt_counts"], solver_counts)
            self.assertNotIn("_grading_preparation_retry_count", item)
            self.restart()
            self.assertEqual(self.stored_item()["_grading_preparation_retry_count"], count)
            self.assertEqual(self.item()["retry_not_before"], item["retry_not_before"])
            self.launch_due_retry()
            now = datetime.fromisoformat(item["retry_not_before"]) + timedelta(seconds=1)
        self.assertEqual(sum(kind == "solver" for kind, _ in self.app.calls), 1)
        self.assertEqual(self.app.exam_store.run(source["id"]), source)

    def test_untyped_static_or_disabled_failures_do_not_automatically_repeat(self):
        job = self.fail_preparation()
        pristine = deepcopy(self.record())
        cases = [({}, None), ({"grading_retry_policy": "bounded"}, job["preparation_failure"]),
                 ({"reference_policy": "available_materials"}, job["preparation_failure"]),
                 ({}, {**job["preparation_failure"], "retryable": False}),
                 ({}, {**job["preparation_failure"], "stage": "local_pdf"})]
        for record_change, diagnostic in cases:
            record = deepcopy(pristine)
            record.update(record_change)
            candidate = {**job}
            candidate.pop("preparation_failure", None)
            if diagnostic is not None:
                candidate["preparation_failure"] = diagnostic
            before = deepcopy(record)
            with self.subTest(change=record_change, diagnostic=diagnostic):
                self.assertFalse(self.manager._retry_grading_preparation(record, record["items"][0], candidate))
            self.assertEqual(record, before)
        self.fail_preparation(typed=False)
        self.manager.tick()
        self.assertEqual(self.item()["status"], "failed")
        self.assertEqual(len(self.app.calls), 2)

    def test_automatic_retry_requires_verified_empty_assessment_history(self):
        job = self.fail_preparation()
        histories = (None, [], {}, {"assessments": None}, {"assessments": {}},
            {"assessments": [], "warnings": "unknown"},
            {"assessments": [], "warnings": ["unreadable"]},
            {"assessments": [deepcopy(self.parent)]},
            {"assessments": [deepcopy(self.parent), deepcopy(self.parent)]})
        for history in histories:
            before = deepcopy(self.record())
            with self.subTest(history=type(history).__name__), \
                    patch.object(self.app.assessment_store, "for_run", return_value=history):
                self.assertFalse(self.manager._retry_grading_preparation(self.record(), self.stored_item(), job))
            self.assertEqual(self.record(), before)
        for warnings in (None, "unknown", ["unreadable"]):
            self.app.assessment_store.history_warnings = warnings
            self.assertFalse(self.manager._retry_grading_preparation(self.record(), self.stored_item(), job))

    def test_failed_initial_preparation_manual_recovery_is_durable_and_idempotent(self):
        self.fail_preparation(typed=False)
        self.manager.tick()
        self.assertEqual(self.item()["status"], "failed")
        saved_run = deepcopy(self.run)
        accepted = self.manager.retry_unfinished_grading(self.payload)
        self.assertEqual(accepted["items"][0]["status"], "queued_grading")
        self.assertEqual(self.manager.retry_unfinished_grading(self.payload), accepted)
        self.restart()
        self.assertEqual(self.manager.retry_unfinished_grading(self.payload)["items"], accepted["items"])
        self.manager.tick()
        calls = deepcopy(self.app.calls)
        self.manager.retry_unfinished_grading(self.payload)
        self.manager.tick()
        self.assertEqual(self.app.calls, calls)
        self.assertEqual(self.app.exam_store.run(saved_run["id"]), saved_run)
        self.assertEqual(self.item()["attempts"]["grading"], [])
        self.assertEqual(sum(kind == "solver" for kind, _ in calls), 1)

    def test_failed_preparation_cannot_bypass_existing_or_ambiguous_checkpoint(self):
        self.fail_preparation(typed=False)
        self.manager.tick()
        self.assertEqual(self.item()["status"], "failed")
        before = deepcopy(self.item())
        for records in ([self.parent], [self.parent, {**self.parent, "id": "assessment_" + "f" * 32}]):
            self.app.assessment_store.assessments = {value["id"]: deepcopy(value) for value in records}
            with self.subTest(count=len(records)), self.assertRaises(HarnessError):
                self.manager.retry_unfinished_grading(self.payload)
            self.assertEqual(self.item(), before)
            self.assertEqual(list(self.app.assessment_store.assessments.values()), records)

    def test_preparation_retry_counter_migrates_and_rejects_invalid_values(self):
        legacy = deepcopy(self.record())
        legacy["items"][0].pop("_grading_preparation_retry_count")
        self.manager._migrate(legacy)
        self.assertEqual(legacy["items"][0]["_grading_preparation_retry_count"], 0)
        self.manager._validate(legacy, legacy["id"])
        for value in (None, True, -1, 1.5, "1"):
            invalid = deepcopy(legacy)
            invalid["items"][0]["_grading_preparation_retry_count"] = value
            with self.subTest(value=value), self.assertRaises(HarnessError):
                self.manager._validate(invalid, invalid["id"])


class SolutionMappingDiagnosticTests(unittest.TestCase):
    setUp = solution.SolutionPdfPreparationTests.setUp
    prepare = solution.SolutionPdfPreparationTests.prepare

    def test_invalid_or_incomplete_map_is_typed_without_exposing_model_text(self):
        for payload, code in (({"assignments": [], "unexpected": SECRET}, "invalid_plan"),
                              (solution.mapping(("problem_1", [solution.region()])), "incomplete_plan")):
            with self.subTest(code=code), self.assertRaises(PreparationFailure) as caught:
                self.prepare(client=FakeClient(completed(payload)))
            self.assertEqual(caught.exception.diagnostic, {"stage": "solution_map", "code": code,
                "http_status": None, "retryable": True})
            self.assertNotIn(SECRET, str(caught.exception))
            self.assertNotIn(SECRET, json.dumps(caught.exception.diagnostic))
            self.assertFalse((self.root / "results" / "solution_pdf_runs").exists())

    def test_missing_local_solution_remains_static_untyped_failure(self):
        self.pdf.unlink()
        with self.assertRaises(HarnessError) as caught:
            self.prepare()
        self.assertNotIsInstance(caught.exception, PreparationFailure)
        self.assertEqual(self.client.calls, [])

    def test_mapping_transport_failure_is_retryable_without_returning_response_text(self):
        frozen = deepcopy(self.run)
        for status in (502, 504):
            failed = ClientError(f"API request failed (HTTP {status}); no retry was attempted.",
                                 code="http_error", http_status=status)
            with self.subTest(status=status), self.assertRaises(PreparationFailure) as caught:
                self.prepare(client=FakeClient(failed))
            self.assertEqual(caught.exception.diagnostic, {"stage": "solution_map",
                "code": "http_504" if status == 504 else "http_error", "http_status": status,
                "retryable": True})
            self.assertEqual(self.run, frozen)
            self.assertNotIn("PRIVATE_CANDIDATE_SENTINEL", str(caught.exception))
            self.assertFalse((self.root / "results" / "solution_pdf_runs").exists())


class PreparationFailureJobTests(jobs.JobsFixture, unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.setup_jobs()

    def test_ui_job_preserves_only_fixed_preparation_failure_metadata(self):
        error = PreparationFailure("Official solution preparation failed.", code="invalid_plan")
        identifier, worker = self.held(error=error, kind="grading", run_id="invented-saved-run",
                                       model="invented-grader", exam_id="invented-exam")
        worker.release.set()
        result = self.await_job(identifier)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["preparation_failure"], {"stage": "solution_map", "code": "invalid_plan",
                                                        "http_status": None, "retryable": True})
        self.assertFalse(self.app.status()["busy"])


if __name__ == "__main__":
    unittest.main()
