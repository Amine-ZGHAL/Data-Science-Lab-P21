"""Interrupted grading recovery with invented in-memory inputs only."""
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eth_harness.exam_batches import BatchManager
from eth_harness.storage import HarnessError
from test_exam_batches import App, EXAM_A, SECRET


class GradingRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.app = App(Path(self.temp.name).resolve())
        self.manager = BatchManager(self.app, autostart=False)
        self.addCleanup(self.manager.close)
        self.batch = self.manager.create({"name": "Invented recovery", "exam_ids": [EXAM_A],
                                         "models": ["invented-solver"], "grader_model": "invented-grader",
                                         "grading_retry_policy": "bounded"})
        self.manager.tick()
        self.run = self.app.finish_solver("1")
        self.manager.tick()
        self.parent = self.app.finish_grader("2")
        self.parent.update(status="running", summary={"completed": 1, "failed": 1, "total": 4},
                           cases=[{"question_id": key, "question": SECRET, "reference_solution": SECRET,
                                   "reference_images": [{"path": SECRET}], "rubric": [{"description": SECRET}]}
                                  for key in ("done", "old_failed", "missing_a", "missing_b")],
                           results=[self.result("done"), self.result("old_failed", "failed")])
        self.parent["exam_score"].update(status="incomplete", percent=None)
        self.app.jobs["2"].update(status="running")
        self.app.jobs["2"].pop("assessment_id", None)
        self.item_id = self.batch["items"][0]["id"]
        self.payload = {"batch_id": self.batch["id"], "item_ids": [self.item_id]}

    @staticmethod
    def result(identifier, status="graded", calls=3):
        return {"question_id": identifier, "status": status, "mode": "rubric", "reason": SECRET,
                "usage": {"input_tokens": 10, "output_tokens": 20}, "api_calls": calls,
                "latency_seconds": 1}

    def restart(self):
        self.manager.close()
        self.app.jobs.clear()
        self.manager = BatchManager(self.app, autostart=False)
        self.addCleanup(self.manager.close)

    def item(self):
        return self.manager.get(self.batch["id"])["items"][0]

    def finish_retry(self, status="graded"):
        identifier = str(len(self.app.calls))
        job = self.app.jobs[identifier]
        self.assertEqual(job["kind"], "grader_retry")
        parent = self.app.assessment_store.get(job["assessment_id"])
        child = deepcopy(parent)
        child.update(id="assessment_" + format(int(identifier), "032x"), parent_id=parent["id"],
                     created_at=datetime.now(timezone.utc).isoformat())
        results = {entry["question_id"]: entry for entry in child["results"]}
        results[job["question_id"]] = self.result(job["question_id"], status)
        for case in child["cases"]:
            results.setdefault(case["question_id"], self.result(case["question_id"], "failed", calls=0))
        child["results"] = [results[case["question_id"]] for case in child["cases"]]
        failed = sum(result["status"] == "failed" for result in child["results"])
        child.update(status="partial" if failed else "complete",
                     summary={"total": len(results), "failed": failed, "completed": len(results) - failed})
        child["exam_score"].update(status="incomplete" if failed else "complete", percent=None if failed else 50)
        self.app.assessment_store.assessments[child["id"]] = child
        job.update(status="done", assessment_id=child["id"])
        return child

    def prepare_exhausted_grading(self):
        self.parent["status"] = "partial"
        self.app.jobs["2"].update(status="done", assessment_id=self.parent["id"])
        stored = self.manager._records[self.batch["id"]]["items"][0]
        stored["grading_attempt_counts"]["old_failed"] = 2
        self.manager.tick()
        self.assertEqual(self.item()["status"], "partial")
        self.assertEqual(self.item()["grading_attempt_counts"]["old_failed"], 3)

    def launch_due_retry(self):
        ready = self.item()["retry_not_before"]
        with patch("eth_harness.exam_batches._now", return_value=ready):
            self.manager.tick()

    def targeted_checkpoint(self, *, verdict="failed", initial=True):
        """Mirror a retry worker's first write: old results are still present."""
        if initial:
            self.parent["results"] = [self.result(case["question_id"]) for case in self.parent["cases"]]
            self.parent["results"][0].update(status="needs_review", verdict="partially_correct")
            self.parent["results"][1].update(status="failed" if verdict == "failed" else "needs_review",
                                              verdict="unassessable")
            self.parent["status"] = "partial"
            self.app.jobs["2"].update(status="done", assessment_id=self.parent["id"])
            self.manager.enable_continuous_grading(self.batch["id"])
            self.manager.tick()
        self.launch_due_retry()
        item = self.manager._records[self.batch["id"]]["items"][0]
        parent = self.app.assessment_store.get(item["assessment_id"])
        child = deepcopy(parent)
        child.update(id="assessment_" + format(len(self.app.calls), "032x"),
                     parent_id=parent["id"], status="running", created_at=item["_phase_started_at"])
        self.app.assessment_store.assessments[child["id"]] = child
        return child

    def assert_retained_target_recovers(self, verdict):
        child = self.targeted_checkpoint(verdict=verdict)
        before = deepcopy(self.item())
        saved = deepcopy(child)
        self.restart()
        accepted = self.manager.retry_unfinished_grading(self.payload)
        item = self.item()
        self.assertEqual(item["status"], "queued_grading")
        self.assertEqual(item["assessment_id"], child["id"])
        self.assertEqual(item["retry_question_id"], "old_failed")
        self.assertEqual(item["grading_attempt_counts"], {**before["grading_attempt_counts"], "old_failed": 2})
        self.assertEqual(item["attempts"]["grading"][:-1], before["attempts"]["grading"])
        attempt = item["attempts"]["grading"][-1]
        self.assertEqual(attempt["question_ids"], ["old_failed"])
        self.assertEqual(attempt["api_calls"], 0)
        self.assertEqual(attempt["usage"], {"input_tokens": None, "output_tokens": None})
        self.assertEqual(self.manager.retry_unfinished_grading(self.payload), accepted)
        self.restart()  # Unknown POST outcome followed by a restart before launching.
        self.assertEqual(self.manager.retry_unfinished_grading(self.payload)["items"], accepted["items"])
        self.launch_due_retry()
        final = self.finish_retry()
        self.manager.tick()
        self.assertEqual(self.item()["status"], "complete")
        self.assertEqual(final["cases"], saved["cases"])
        self.assertEqual(final["materials"], saved["materials"])
        self.assertEqual([result for result in final["results"] if result["question_id"] != "old_failed"],
                         [result for result in saved["results"] if result["question_id"] != "old_failed"])
        self.assertEqual(child, saved)
        self.assertNotIn(SECRET, json.dumps(accepted))

    def test_interrupted_targeted_retry_recovers_retained_failed_result(self):
        self.assert_retained_target_recovers("failed")

    def test_interrupted_targeted_retry_recovers_retained_unassessable_result(self):
        self.assert_retained_target_recovers("unassessable")

    def test_targeted_recovery_counts_new_failed_checkpoint_once(self):
        child = self.targeted_checkpoint()
        child["results"][1]["usage"] = {"input_tokens": 31, "output_tokens": 41}
        self.restart()
        self.manager.retry_unfinished_grading(self.payload)
        self.assertEqual(self.item()["grading_attempt_counts"]["old_failed"], 2)
        attempt = self.item()["attempts"]["grading"][-1]
        self.assertEqual(attempt["question_ids"], ["old_failed"])
        self.assertEqual(attempt["api_calls"], 3)

    def test_bounded_unassessable_recovery_is_rejected_without_partial_mutation(self):
        self.targeted_checkpoint(verdict="unassessable")
        record = self.manager._records[self.batch["id"]]
        record["grading_retry_policy"] = "bounded"
        self.manager._save(record)
        self.restart()
        before = deepcopy(self.item())
        with self.assertRaisesRegex(HarnessError, "no eligible continuation"):
            self.manager.retry_unfinished_grading(self.payload)
        self.assertEqual(self.item(), before)

    def test_repeated_bounded_interruption_preserves_other_authorized_missing_targets(self):
        self.restart()
        self.manager.retry_unfinished_grading(self.payload)
        self.manager.tick()
        stored = self.manager._records[self.batch["id"]]["items"][0]
        child = deepcopy(self.parent)
        child.update(id="assessment_" + "3".zfill(32), parent_id=self.parent["id"],
                     created_at=stored["_phase_started_at"])
        self.app.assessment_store.assessments[child["id"]] = child
        self.restart()
        self.manager.retry_unfinished_grading(self.payload)
        self.manager.tick()
        self.assertEqual(self.app.calls[-1][1]["question_id"], "missing_a")
        self.finish_retry()
        self.manager.tick()
        self.assertEqual(self.app.calls[-1][1]["question_id"], "missing_b")
        self.finish_retry()
        self.manager.tick()
        self.assertEqual(self.item()["grading_attempt_counts"],
                         {"done": 1, "old_failed": 1, "missing_a": 3, "missing_b": 2})
        self.assertEqual(self.item()["status"], "partial")

    def test_later_targeted_interruption_reuses_new_child_without_resetting_history_or_cap(self):
        self.targeted_checkpoint()
        self.restart()
        self.manager.retry_unfinished_grading(self.payload)
        for count in (3, 4):
            previous = deepcopy(self.item())
            child = self.targeted_checkpoint(initial=False)
            self.restart()
            accepted = self.manager.retry_unfinished_grading(self.payload)
            self.assertEqual(self.item()["assessment_id"], child["id"])
            self.assertEqual(self.item()["grading_attempt_counts"]["old_failed"], count)
            self.assertEqual(self.item()["attempts"]["grading"][:-1], previous["attempts"]["grading"])
            self.assertEqual(self.manager.retry_unfinished_grading(self.payload), accepted)
        self.assertEqual(self.manager.get(self.batch["id"])["grading_retry_policy"], "until_graded")
        self.assertEqual(sum(kind == "solver" for kind, _ in self.app.calls), 1)

    def test_targeted_recovery_rejects_substantive_or_changed_unrelated_grades_and_inputs(self):
        child = self.targeted_checkpoint()
        self.restart()
        original = deepcopy(child)
        before = deepcopy(self.item())
        for mutate in (
            lambda record: record["results"][1].update(status="needs_review", verdict="partially_correct"),
            lambda record: record["results"][0].update(verdict="incorrect"),
            lambda record: record["cases"][0].update(reference_solution="Changed synthetic reference"),
            lambda record: record.update(parent_id="assessment_" + "f" * 32),
        ):
            changed = deepcopy(original)
            mutate(changed)
            self.app.assessment_store.assessments[child["id"]] = changed
            with self.assertRaises(HarnessError):
                self.manager.retry_unfinished_grading(self.payload)
            self.assertEqual(self.item(), before)

    def test_continuous_grading_requeues_exhausted_and_missing_cases_fairly(self):
        self.prepare_exhausted_grading()
        original = deepcopy(self.parent)
        before = deepcopy(self.item())
        enabled = self.manager.enable_continuous_grading(self.batch["id"])
        self.assertEqual(enabled["grading_retry_policy"], "until_graded")
        self.assertEqual(self.item()["grading_attempt_counts"], before["grading_attempt_counts"])
        self.assertEqual(self.item()["attempts"], before["attempts"])
        self.assertEqual(self.item()["retry_question_id"], "missing_a")
        self.assertEqual(self.manager.enable_continuous_grading(self.batch["id"]), enabled)
        self.manager.tick()  # Delayed retries cannot spin against instant failures.
        self.assertEqual(len(self.app.calls), 2)
        targets = []
        for _ in range(10):
            targets.append(self.item()["retry_question_id"])
            self.launch_due_retry()
            child = self.finish_retry("failed")
            self.manager.tick()
            self.assertEqual(child["cases"], original["cases"])
            self.assertEqual(child["results"][0], original["results"][0])
        self.assertEqual(targets[:6], ["missing_a", "missing_b"] * 3)
        self.assertEqual(targets[6:9], ["old_failed", "missing_a", "missing_b"])
        self.assertGreater(self.item()["grading_attempt_counts"]["old_failed"], 3)
        self.assertEqual(self.item()["status"], "queued_grading")
        self.assertEqual(self.parent, original)
        self.assertEqual(sum(kind == "solver" for kind, _ in self.app.calls), 1)
        self.assertNotIn(SECRET, json.dumps(self.manager.get(self.batch["id"])))

    def test_continuous_grading_survives_restart_and_finishes_without_resampling_successes(self):
        self.prepare_exhausted_grading()
        self.manager.enable_continuous_grading(self.batch["id"])
        self.launch_due_retry()
        self.finish_retry()
        self.manager.tick()
        before = deepcopy(self.item())
        self.restart()
        self.assertEqual(self.manager.get(self.batch["id"])["grading_retry_policy"], "until_graded")
        self.assertEqual(self.item()["retry_not_before"], before["retry_not_before"])
        self.assertEqual(self.item()["grading_attempt_counts"], before["grading_attempt_counts"])
        self.launch_due_retry()
        self.finish_retry()
        self.manager.tick()
        self.launch_due_retry()
        self.finish_retry()
        self.manager.tick()
        self.assertEqual(self.item()["status"], "complete")
        self.assertEqual(self.item()["grading_attempt_counts"],
                         {"done": 1, "old_failed": 4, "missing_a": 1, "missing_b": 1})
        self.assertIsNone(self.item()["retry_not_before"])
        count = len(self.app.calls)
        self.manager.enable_continuous_grading(self.batch["id"])
        self.manager.tick()
        self.assertEqual(len(self.app.calls), count)

    def test_enabling_continuous_grading_does_not_interrupt_active_pass(self):
        before = deepcopy(self.item())
        self.manager.enable_continuous_grading(self.batch["id"])
        self.assertEqual(self.item(), before)
        self.manager.tick()
        self.assertEqual(len(self.app.calls), 2)
        self.app.jobs["2"].update(status="done", assessment_id=self.parent["id"])
        self.manager.tick()
        self.assertEqual(self.item()["status"], "queued_grading")
        self.assertEqual(self.item()["grading_attempt_counts"],
                         {"done": 1, "old_failed": 1, "missing_a": 1, "missing_b": 1})

    def test_continuous_grading_retries_unassessable_but_preserves_substantive_review_verdict(self):
        self.prepare_exhausted_grading()
        self.parent["results"] = [self.result(case["question_id"]) for case in self.parent["cases"]]
        for result in self.parent["results"]:
            result["verdict"] = "correct"
        self.parent["results"][0].update(status="needs_review", verdict="partially_correct")
        self.parent["results"][1].update(status="complete", verdict="unassessable")
        self.parent["status"] = "complete"
        self.parent["exam_score"].update(status="complete", percent=100)
        self.manager.enable_continuous_grading(self.batch["id"])
        self.assertEqual(self.item()["retry_question_id"], "old_failed")
        self.launch_due_retry()
        child = self.finish_retry()
        self.manager.tick()
        self.assertEqual(child["results"][0], self.parent["results"][0])
        self.assertEqual(self.item()["status"], "complete")

    def test_legacy_campaign_load_preserves_bounded_grading_retry_policy(self):
        self.prepare_exhausted_grading()
        path = self.manager.area / (self.batch["id"] + ".json")
        old = json.loads(path.read_text())
        old.pop("grading_retry_policy")
        for item in old["items"]:
            item.pop("retry_not_before")
        path.write_text(json.dumps(old))
        self.restart()
        self.assertEqual(self.manager.get(self.batch["id"])["grading_retry_policy"], "bounded")
        self.manager.tick()
        self.assertEqual(self.item()["status"], "partial")
        self.assertEqual(len(self.app.calls), 2)

    def test_only_missing_answers_chain_and_keep_references_and_completed_grades(self):
        original = deepcopy(self.parent)
        self.restart()
        result = self.manager.retry_unfinished_grading(self.payload)
        item = result["items"][0]
        self.assertEqual(item["status"], "queued_grading")
        self.assertEqual(item["assessment_id"], self.parent["id"])
        self.assertEqual(item["grading_attempt_counts"], {key: 1 for key in
                         ("done", "old_failed", "missing_a", "missing_b")})
        self.assertNotIn(SECRET, json.dumps(result))
        self.assertNotIn("_grading_recovery_targets", item)
        self.assertEqual(item["attempts"]["grading"][0]["api_calls"], 6)
        self.manager.tick()
        self.assertEqual(self.app.calls[-1], ("grader_retry", {
            "assessment_id": self.parent["id"], "question_id": "missing_a",
            "run_id": self.run["id"], "model": "invented-grader"}))
        first = self.finish_retry()
        self.manager.tick()
        self.assertEqual(self.app.calls[-1], ("grader_retry", {
            "assessment_id": first["id"], "question_id": "missing_b",
            "run_id": self.run["id"], "model": "invented-grader"}))
        last = self.finish_retry()
        self.manager.tick()
        self.assertEqual(self.item()["assessment_id"], last["id"])
        self.assertEqual(self.item()["status"], "partial")  # Unrelated old failure remains untouched.
        self.assertEqual(self.item()["grading_attempt_counts"],
                         {"done": 1, "old_failed": 1, "missing_a": 2, "missing_b": 2})
        self.assertEqual(last["cases"], original["cases"])
        self.assertEqual(last["results"][:2], original["results"])
        self.assertEqual(self.parent, original)
        self.assertEqual(len(self.app.calls), 4)

    def test_repeated_request_and_restart_keep_scope_and_attempt_counts(self):
        self.restart()
        expected = self.manager.retry_unfinished_grading(self.payload)
        self.assertEqual(self.manager.retry_unfinished_grading(self.payload), expected)
        self.restart()
        self.assertEqual(self.manager.retry_unfinished_grading(self.payload)["items"], expected["items"])
        self.manager.tick()
        self.manager.retry_unfinished_grading(self.payload)
        self.manager.tick()
        self.assertEqual(len(self.app.calls), 3)
        self.finish_retry()
        self.manager.tick()
        self.finish_retry()
        self.manager.tick()
        before = self.item()
        self.manager.retry_unfinished_grading(self.payload)
        self.manager.tick()
        self.assertEqual(self.item(), before)
        self.assertEqual(len(self.app.calls), 4)

    def test_scoped_failures_stop_at_three_total_passes(self):
        self.restart()
        self.manager.retry_unfinished_grading(self.payload)
        self.manager.tick()
        for _ in range(4):
            self.finish_retry("failed")
            self.manager.tick()
        self.assertEqual([payload["question_id"] for kind, payload in self.app.calls if kind == "grader_retry"],
                         ["missing_a", "missing_a", "missing_b", "missing_b"])
        self.assertEqual(self.item()["grading_attempt_counts"],
                         {"done": 1, "old_failed": 1, "missing_a": 3, "missing_b": 3})
        self.assertEqual(self.item()["status"], "partial")

    def test_recovery_requires_stopped_interrupted_job(self):
        with self.assertRaises(HarnessError):
            self.manager.retry_unfinished_grading(self.payload)
        self.restart()
        self.app.jobs["other"] = {"status": "running", "run_id": self.run["id"]}
        with self.assertRaises(HarnessError):
            self.manager.retry_unfinished_grading(self.payload)
        self.assertEqual(self.item()["grading_attempt_counts"], {})

    def test_multiple_checkpoints_fail_without_state_changes(self):
        self.restart()
        original = self.item()
        other = deepcopy(self.parent)
        other["id"] = "assessment_" + "f" * 32
        self.app.assessment_store.assessments[other["id"]] = other
        with self.assertRaises(HarnessError):
            self.manager.retry_unfinished_grading(self.payload)
        self.assertEqual(self.item(), original)

    def preparation_interrupted(self):
        self.app.assessment_store.assessments.clear()
        record = self.manager._records[self.batch["id"]]
        record.update(reference_policy="solution_pdf", grading_retry_policy="until_graded")
        record["items"][0]["grading_reference_policy"] = "solution_pdf"
        self.manager._save(record)
        self.restart()

    def test_initial_preparation_without_any_checkpoint_requeues_only_saved_run(self):
        self.preparation_interrupted()
        before, solver = deepcopy(self.item()), deepcopy(self.run)
        history = self.app.assessment_store.for_run
        with patch.object(self.app.assessment_store, "for_run", wraps=history) as lookup:
            result = self.manager.retry_unfinished_grading(self.payload)
        self.assertEqual(lookup.call_count, 1)
        item = result["items"][0]
        self.assertEqual(item, {**before, "status": "queued_grading", "job_id": None,
                                "error": None, "finished_at": None, "retry_not_before": None})
        self.assertEqual(result["reference_policy"], "solution_pdf")
        self.assertEqual(result["grading_retry_policy"], "until_graded")
        self.assertNotIn(SECRET, json.dumps(result))
        self.assertEqual(self.manager.retry_unfinished_grading(self.payload), result)
        self.restart()  # The private recovery receipt survives a queued restart.
        self.assertEqual(self.manager.retry_unfinished_grading(self.payload)["items"], result["items"])
        self.manager.tick()
        self.assertEqual(self.app.calls[-1], ("grader", {"run_id": self.run["id"],
                          "model": "invented-grader", "solution_pdf": True}))
        self.assertEqual(self.item()["status"], "grading")
        calls, active = deepcopy(self.app.calls), deepcopy(self.item())
        self.manager.retry_unfinished_grading(self.payload)
        self.manager.tick()
        self.assertEqual(self.app.calls, calls)
        self.assertEqual(self.item(), active)
        self.assertEqual(sum(kind == "solver" for kind, _ in self.app.calls), 1)
        self.assertEqual(self.app.exam_store.run(self.run["id"]), solver)

    def test_preparation_receipt_migrates_false_and_rejects_nonboolean(self):
        legacy = deepcopy(self.manager._records[self.batch["id"]])
        legacy["items"][0].pop("_grading_preparation_recovered")
        self.manager._migrate(legacy)
        self.assertIs(legacy["items"][0]["_grading_preparation_recovered"], False)
        self.manager._validate(legacy, legacy["id"])
        for value in (None, 1, "true", []):
            changed = deepcopy(legacy)
            changed["items"][0]["_grading_preparation_recovered"] = value
            with self.subTest(value=value), self.assertRaises(HarnessError):
                self.manager._validate(changed, changed["id"])

    def test_initial_preparation_repeated_post_during_starting_is_a_noop(self):
        self.preparation_interrupted()
        self.manager.retry_unfinished_grading(self.payload)
        stored = self.manager._records[self.batch["id"]]["items"][0]
        stored["status"] = "starting_grader"
        before = deepcopy(stored)
        with patch.object(self.app.assessment_store, "for_run", side_effect=AssertionError("No duplicate lookup")):
            self.manager.retry_unfinished_grading(self.payload)
        self.assertEqual(stored, before)
        self.assertEqual(len(self.app.calls), 2)

    def test_initial_preparation_rejects_warning_corrupt_or_unreadable_history(self):
        self.preparation_interrupted()
        before = deepcopy(self.item())
        for response in ({"assessments": [], "warnings": ["unreadable"]},
                         {"assessments": [], "warnings": "invalid"},
                         {"assessments": None}, {}, None):
            with self.subTest(response=response), patch.object(self.app.assessment_store, "for_run", return_value=response):
                with self.assertRaises(HarnessError):
                    self.manager.retry_unfinished_grading(self.payload)
            self.assertEqual(self.item(), before)
        self.app.assessment_store.history_warnings = ["unreadable"]
        with self.assertRaises(HarnessError):
            self.manager.retry_unfinished_grading(self.payload)
        self.assertEqual(self.item(), before)
        self.app.assessment_store.history_warnings = []
        with patch.object(self.app.assessment_store, "for_run", side_effect=HarnessError("Synthetic failure")):
            with self.assertRaises(HarnessError):
                self.manager.retry_unfinished_grading(self.payload)
        self.assertEqual(self.item(), before)

    def test_initial_preparation_cannot_treat_filtered_assessments_as_absent(self):
        self.preparation_interrupted()
        before = deepcopy(self.item())
        for update in ({"kind": "test"}, {"model": "different-grader"},
                       {"created_at": "2000-01-01T00:00:00+00:00"}):
            self.app.assessment_store.assessments = {self.parent["id"]: {**deepcopy(self.parent), **update}}
            with self.subTest(update=update), self.assertRaises(HarnessError):
                self.manager.retry_unfinished_grading(self.payload)
            self.assertEqual(self.item(), before)

    def test_initial_preparation_rejects_prior_grading_or_targeted_operation(self):
        self.preparation_interrupted()
        pristine = deepcopy(self.manager._records[self.batch["id"]])
        for update in ({"assessment_id": self.parent["id"]}, {"retry_phase": "grading", "retry_question_id": "done"},
                       {"_solver_retry": {"assessment_id": self.parent["id"]}},
                       {"_known_assessments": [self.parent["id"]]},
                       {"grading_attempt_counts": {"done": 1}}, {"attempts": {"solver": [], "grading": [{}]}},
                       {"grading_history": [{}]}, {"grading": {"status": "complete"}},
                       {"score": {"status": "complete"}}, {"human_score": {"finalized": True}}):
            self.manager._records[self.batch["id"]] = deepcopy(pristine)
            self.manager._records[self.batch["id"]]["items"][0].update(update)
            before = deepcopy(self.item())
            with self.subTest(update=update), self.assertRaises(HarnessError):
                self.manager.retry_unfinished_grading(self.payload)
            self.assertEqual(self.item(), before)

    def test_initial_preparation_rejects_unfinished_empty_changed_or_active_run(self):
        self.preparation_interrupted()
        before, source = deepcopy(self.item()), deepcopy(self.run)
        for update in ({"status": "running"}, {"answers": []}, {"exam_sha256": "b" * 64},
                       {"model": "different-model"}, {"solver_pipeline": "qwen_python"}):
            self.app.exam_store.runs[source["id"]] = {**deepcopy(source), **update}
            with self.subTest(update=update), self.assertRaises(HarnessError):
                self.manager.retry_unfinished_grading(self.payload)
            self.assertEqual(self.item(), before)
        self.app.exam_store.runs[source["id"]] = source
        for field in ("run_id", "source_run_id"):
            self.app.jobs["other"] = {"status": "running", field: source["id"]}
            with self.subTest(field=field), self.assertRaises(HarnessError):
                self.manager.retry_unfinished_grading(self.payload)
            self.assertEqual(self.item(), before)
        self.app.jobs.clear()
        self.manager._records[self.batch["id"]]["items"][0]["grading_reference_policy"] = "available_materials"
        with self.assertRaises(HarnessError):
            self.manager.retry_unfinished_grading(self.payload)

    def test_existing_initial_checkpoint_recovery_scans_history_once(self):
        self.restart()
        history = self.app.assessment_store.for_run
        with patch.object(self.app.assessment_store, "for_run", wraps=history) as lookup:
            result = self.manager.retry_unfinished_grading(self.payload)
        self.assertEqual(lookup.call_count, 1)
        self.assertEqual(result["items"][0]["assessment_id"], self.parent["id"])

    def test_checkpointed_failure_is_not_an_unfinished_target(self):
        self.parent["results"].extend([self.result("missing_a", "failed"), self.result("missing_b")])
        self.restart()
        with self.assertRaisesRegex(HarnessError, "no unfinished"):
            self.manager.retry_unfinished_grading(self.payload)
        self.assertEqual(self.item()["grading_attempt_counts"], {})

    def test_retry_allowance_is_not_reset(self):
        record = self.manager._records[self.batch["id"]]
        record["items"][0]["grading_attempt_counts"] = {"missing_a": 2}
        self.manager._save(record)
        self.restart()
        with self.assertRaisesRegex(HarnessError, "no grading retries"):
            self.manager.retry_unfinished_grading(self.payload)
        self.assertEqual(self.item()["grading_attempt_counts"], {"missing_a": 2})
        self.assertEqual(len(self.app.calls), 2)

    def test_old_records_and_archives_migrate_without_recovery_targets(self):
        path = self.manager._path(self.batch["id"])
        record = json.loads(path.read_text())
        item = record["items"][0]
        item.pop("_grading_recovery_targets")
        item["grading_history"] = [{"reference_policy": "available_materials", "assessment_id": None,
                                    "grading": None, "score": None, "human_score": None,
                                    "attempts": [], "attempt_counts": {}}]
        path.write_text(json.dumps(record))
        self.restart()
        recovered = self.manager.retry_unfinished_grading(self.payload)
        self.assertEqual(len(recovered["items"][0]["grading_history"]), 1)

    def test_payload_selection_is_strict_and_atomic(self):
        self.restart()
        for payload in ({}, {**self.payload, "item_ids": []},
                        {**self.payload, "item_ids": [self.item_id, self.item_id]},
                        {**self.payload, "item_ids": [self.item_id, "not-this-batch"]},
                        {**self.payload, "unexpected": True}):
            with self.assertRaises(HarnessError):
                self.manager.retry_unfinished_grading(payload)
        self.assertEqual(self.item()["grading_attempt_counts"], {})

    def add_second_interrupted_entry(self, *, prior_count=0):
        record = self.manager._records[self.batch["id"]]
        item = deepcopy(record["items"][0])
        item.update(id="b" * 32, model="another-invented-solver", run_id="run_" + "e" * 32,
                    grading_attempt_counts={"missing_b": prior_count} if prior_count else {})
        record["models"].append(item["model"])
        record["items"].append(item)
        run = deepcopy(self.run)
        run.update(id=item["run_id"], model=item["model"])
        self.app.exam_store.runs[run["id"]] = run
        checkpoint = deepcopy(self.parent)
        checkpoint.update(id="assessment_" + "e" * 32, run_id=run["id"],
                          cases=[case for case in checkpoint["cases"] if case["question_id"] in {"done", "missing_b"}],
                          results=[self.result("done")], summary={"total": 2, "completed": 1, "failed": 0})
        self.app.assessment_store.assessments[checkpoint["id"]] = checkpoint
        self.manager._save(record)
        self.payload["item_ids"].append(item["id"])
        return checkpoint

    def test_two_entries_start_only_three_missing_targets_and_preserve_shared_capacity(self):
        second = self.add_second_interrupted_entry()
        self.restart()
        self.manager.retry_unfinished_grading(self.payload)
        self.manager.tick()
        requests = [payload for kind, payload in self.app.calls if kind == "grader_retry"]
        self.assertEqual([(request["assessment_id"], request["question_id"]) for request in requests],
                         [(self.parent["id"], "missing_a"), (second["id"], "missing_b")])
        self.assertEqual(len(self.app.status()["active_jobs"]), 2)
        self.assertTrue(all(item["status"] == "grading"
                            for item in self.manager.get(self.batch["id"])["items"]))

    def test_exhausted_second_entry_rejects_entire_recovery_atomically(self):
        self.add_second_interrupted_entry(prior_count=2)
        self.restart()
        before = self.manager.get(self.batch["id"])
        with self.assertRaisesRegex(HarnessError, "no grading retries"):
            self.manager.retry_unfinished_grading(self.payload)
        self.assertEqual(self.manager.get(self.batch["id"]), before)
        self.assertEqual(len(self.app.calls), 2)

    def finish_missing_recovery(self):
        self.restart()
        self.manager.retry_unfinished_grading(self.payload)
        self.manager.tick()
        self.finish_retry()
        self.manager.tick()
        final = self.finish_retry()
        self.manager.tick()
        return final

    def test_failed_recovery_replaces_old_scope_and_preserves_every_completed_grade(self):
        original = deepcopy(self.finish_missing_recovery())
        before = self.item()
        accepted = self.manager.retry_failed_grading(self.payload)["items"][0]
        self.assertEqual(accepted["grading_attempt_counts"], before["grading_attempt_counts"])
        self.assertEqual(accepted["retry_question_id"], "old_failed")
        self.assertNotIn(SECRET, json.dumps(accepted))
        self.manager.tick()
        self.assertEqual(self.app.calls[-1][1]["assessment_id"], original["id"])
        self.assertEqual(self.app.calls[-1][1]["question_id"], "old_failed")
        child = self.finish_retry()
        self.manager.tick()
        self.assertEqual(self.item()["status"], "complete")
        self.assertEqual(self.item()["assessment_id"], child["id"])
        self.assertEqual(child["cases"], original["cases"])
        self.assertEqual(child["materials"], original["materials"])
        self.assertEqual([row for row in child["results"] if row["question_id"] != "old_failed"],
                         [row for row in original["results"] if row["question_id"] != "old_failed"])
        self.assertEqual(self.item()["grading_attempt_counts"],
                         {"done": 1, "old_failed": 2, "missing_a": 2, "missing_b": 2})
        self.assertEqual(len(self.app.calls), 5)

    def test_failed_recovery_is_idempotent_queued_running_and_after_queued_restart(self):
        self.finish_missing_recovery()
        accepted = self.manager.retry_failed_grading(self.payload)
        self.assertEqual(self.manager.retry_failed_grading(self.payload), accepted)
        self.restart()
        self.assertEqual(self.manager.retry_failed_grading(self.payload)["items"], accepted["items"])
        self.manager.tick()
        self.manager.retry_failed_grading(self.payload)
        self.manager.tick()
        self.assertEqual(len(self.app.calls), 5)
        self.assertEqual(self.item()["grading_attempt_counts"]["old_failed"], 1)

    def test_failed_recovery_exhausts_remaining_allowance_without_reset(self):
        self.finish_missing_recovery()
        self.manager.retry_failed_grading(self.payload)
        self.manager.tick()
        for _ in range(2):
            self.finish_retry("failed")
            self.manager.tick()
        self.assertEqual(self.item()["grading_attempt_counts"]["old_failed"], 3)
        before = self.item()
        with self.assertRaisesRegex(HarnessError, "no grading retries"):
            self.manager.retry_failed_grading(self.payload)
        self.assertEqual(self.item(), before)
        self.assertEqual(len(self.app.calls), 6)

    def test_failed_recovery_chains_only_checkpointed_failure_ids(self):
        self.parent["cases"].append({"question_id": "old_failed_b", "reference_solution": SECRET})
        self.parent["results"].append(self.result("old_failed_b", "failed"))
        latest = self.finish_missing_recovery()
        self.manager.retry_failed_grading(self.payload)
        self.manager.tick()
        self.assertEqual(self.app.calls[-1][1]["assessment_id"], latest["id"])
        self.assertEqual(self.app.calls[-1][1]["question_id"], "old_failed")
        first = self.finish_retry()
        self.manager.tick()
        self.assertEqual(self.app.calls[-1][1]["assessment_id"], first["id"])
        self.assertEqual(self.app.calls[-1][1]["question_id"], "old_failed_b")
        self.finish_retry()
        self.manager.tick()
        self.assertEqual(self.item()["status"], "complete")
        self.assertEqual(len(self.app.calls), 6)

    def test_failed_recovery_rejects_wrong_parent_active_work_and_no_failures(self):
        latest = self.finish_missing_recovery()
        before = self.item()
        latest["model"] = "unrelated-grader"
        with self.assertRaises(HarnessError):
            self.manager.retry_failed_grading(self.payload)
        latest["model"] = "invented-grader"
        self.app.jobs["unrelated"] = {"status": "running", "run_id": self.run["id"]}
        with self.assertRaises(HarnessError):
            self.manager.retry_failed_grading(self.payload)
        self.app.jobs.pop("unrelated")
        latest["results"] = [self.result(row["question_id"]) for row in latest["results"]]
        with self.assertRaisesRegex(HarnessError, "no failed grades"):
            self.manager.retry_failed_grading(self.payload)
        self.assertEqual(self.item(), before)

    def test_failed_recovery_rejects_initial_or_unrelated_active_campaign_pass(self):
        self.restart()
        with self.assertRaises(HarnessError):
            self.manager.retry_failed_grading(self.payload)
        self.manager.retry_unfinished_grading(self.payload)
        self.manager.tick()
        with self.assertRaises(HarnessError):
            self.manager.retry_failed_grading(self.payload)
        self.assertEqual(len(self.app.calls), 3)

    def test_failed_recovery_validates_selection_and_keeps_unselected_entries_untouched(self):
        latest = self.finish_missing_recovery()
        record = self.manager._records[self.batch["id"]]
        other = deepcopy(record["items"][0])
        other.update(id="c" * 32, model="unselected-model", run_id="run_" + "d" * 32)
        record["models"].append(other["model"])
        record["items"].append(other)
        self.manager._save(record)
        for payload in ({}, {**self.payload, "item_ids": []},
                        {**self.payload, "item_ids": [self.item_id, self.item_id]},
                        {**self.payload, "item_ids": [self.item_id, "missing-entry"]}):
            with self.assertRaises(HarnessError):
                self.manager.retry_failed_grading(payload)
        before = deepcopy(other)
        self.manager.retry_failed_grading(self.payload)
        self.assertEqual(self.manager._records[self.batch["id"]]["items"][1], before)
        self.assertEqual(self.item()["assessment_id"], latest["id"])

    def test_failed_recovery_exhausted_second_selection_rejects_atomically(self):
        latest = self.finish_missing_recovery()
        record = self.manager._records[self.batch["id"]]
        other = deepcopy(record["items"][0])
        other.update(id="c" * 32, model="second-model", run_id="run_" + "d" * 32,
                     assessment_id="assessment_" + "d" * 32)
        other["grading_attempt_counts"]["old_failed"] = 3
        record["models"].append(other["model"])
        record["items"].append(other)
        run = deepcopy(self.run)
        run.update(id=other["run_id"], model=other["model"])
        self.app.exam_store.runs[run["id"]] = run
        assessment = deepcopy(latest)
        assessment.update(id=other["assessment_id"], run_id=run["id"])
        self.app.assessment_store.assessments[assessment["id"]] = assessment
        self.manager._save(record)
        before = self.manager.get(self.batch["id"])
        with self.assertRaisesRegex(HarnessError, "no grading retries"):
            self.manager.retry_failed_grading({**self.payload, "item_ids": [self.item_id, other["id"]]})
        self.assertEqual(self.manager.get(self.batch["id"]), before)
        self.assertEqual(len(self.app.calls), 4)


if __name__ == "__main__":
    unittest.main()
