"""Explicit diagnostic retries use only invented saved runs and assessments."""
from copy import deepcopy
from datetime import datetime, timezone
import json
import unittest
import uuid
from unittest.mock import patch

from eth_harness.exam_batches import BatchManager
from eth_harness.grading_pipeline import MAJORITY_PROMPT_VERSION
from eth_harness.solver_retry_policy import diagnostic_retry_candidates, retry_candidates
from eth_harness.storage import HarnessError
import test_batch_solver_authorization as authorization
from test_exam_batches import SECRET
import test_exam_batches as fixtures


class DiagnosticSolverRetryTests(unittest.TestCase):
    current = authorization.BatchSolverAuthorizationTests.current

    def setUp(self):
        authorization.BatchSolverAuthorizationTests.setUp(self)
        self.run["markdown_results"][0]["error"] = SECRET
        self.previous = {"id": "assessment_" + "a" * 32, "run_id": self.run["id"],
                         "model": "synthetic-grader", "status": "complete", "kind": "grading",
                         "prompt_version": MAJORITY_PROMPT_VERSION, "grading_context": {"inventory": []},
                         "cases": [{"reference_images": [SECRET], "reference_solution": ""}],
                         "results": [{"reason": SECRET}]}
        self.app.assessment_store.assessments[self.previous["id"]] = self.previous
        self.item["assessment_id"] = self.previous["id"]
        self.app.continue_exam_assessment = lambda payload: self.app._start("continuation", payload)
        self.manager._save(self.record)

    def payload(self, targets=("A",), request_id=None):
        return {"batch_id": self.batch["id"], "item_id": self.item["id"],
                "question_ids": list(targets), "request_id": request_id or str(uuid.uuid4())}

    def authorize(self, targets=("A",), request_id=None):
        return self.manager.authorize_diagnostic_solving(self.payload(targets, request_id))

    def test_unknown_retry_is_narrow_durable_and_idempotent(self):
        request_id = str(uuid.uuid4())
        before = deepcopy(self.item["solver_attempt_counts"])
        answer = self.authorize(request_id=request_id)
        item = self.current()
        self.assertEqual(before, item["solver_attempt_counts"])
        self.assertEqual({"A": 1}, item["solver_retry_allowances"])
        self.assertEqual(("queued", "A"), (item["status"], item["retry_question_id"]))
        self.assertEqual(answer, self.authorize(request_id=request_id))
        self.assertNotIn(SECRET, json.dumps(answer))
        receipt = answer["solver_retry_requests"][-1]
        self.assertEqual({"item_id": self.item["id"], "question_ids": ["A"]}, receipt["diagnostic_selection"])
        loaded = BatchManager(self.app, autostart=False)
        self.addCleanup(loaded.close)
        self.assertEqual(item, loaded.get(self.batch["id"])["items"][0])
        self.assertEqual(loaded.get(self.batch["id"]),
                         loaded.authorize_diagnostic_solving(self.payload(request_id=request_id)))

    def test_receipt_rejects_a_different_selection_or_authorization_kind(self):
        request_id = str(uuid.uuid4())
        self.authorize(request_id=request_id)
        with self.assertRaises(HarnessError):
            self.authorize(("B",), request_id=request_id)
        with self.assertRaises(HarnessError):
            self.manager.authorize_missing_solving(self.payload(request_id=request_id))
        with self.assertRaises(HarnessError):
            self.manager.authorize_solver_retries({"batch_id": self.batch["id"], "request_id": request_id})

    def test_old_receipt_cannot_be_repurposed_for_unknown_failures(self):
        request_id = str(uuid.uuid4())
        self.manager.authorize_solver_retries({"batch_id": self.batch["id"], "request_id": request_id})
        self.assertEqual([], self.manager.get(self.batch["id"])["solver_retry_requests"][-1]["item_ids"])
        with self.assertRaises(HarnessError):
            self.authorize(request_id=request_id)

    def test_failed_additional_attempt_preserves_counts_and_original_assessment(self):
        self.authorize()
        self.manager.tick()
        child = self.app.finish_solver("2")
        fixtures.BatchTests.solver_parts(child, {"A": "failed", "B": "failed", "C": "ok"})
        child["markdown_results"][0]["error"] = SECRET
        self.manager.tick()
        self.assertEqual({"A": 4, "B": 3, "C": 1}, self.current()["solver_attempt_counts"])
        self.assertEqual(("continuation", {"run_id": child["id"], "assessment_id": self.previous["id"]}), self.app.calls[-1])
        self.assertEqual(["A"], [payload["question_id"] for kind, payload in self.app.calls if kind == "solver_retry"])
        self.assertEqual(self.previous, self.app.assessment_store.assessments[self.previous["id"]])

    def test_success_preserves_unselected_failure_and_uses_incremental_grading(self):
        self.authorize()
        self.manager.tick()
        child = self.app.finish_solver("2")
        fixtures.BatchTests.solver_parts(child, {"A": "ok", "B": "failed", "C": "ok"})
        self.manager.tick()
        self.assertEqual({"A": 4, "B": 3, "C": 1}, self.current()["solver_attempt_counts"])
        self.assertEqual("continuation", self.app.calls[-1][0])
        self.assertEqual(self.previous["id"], self.app.calls[-1][1]["assessment_id"])

    def test_success_formatter_missing_and_unattempted_work_are_rejected(self):
        original = deepcopy(self.run["markdown_results"][0])
        variants = [{"status": "ok"}, {"api_calls": 0}, {"status": "pending"},
                    {"solver_request": {"status": "ok", "api_calls": 1}, "formatting": {"status": "failed"}},
                    {"formatting": {"missing_answer_ids": ["a"]}}, {"blocked_by": ["B"]}]
        for changes in variants:
            self.run["markdown_results"][0] = {**original, **changes}
            with self.subTest(changes=changes), self.assertRaises(HarnessError):
                self.authorize()
        self.assertEqual([], self.manager.get(self.batch["id"])["solver_retry_requests"])

    def test_dependency_closure_cannot_repeat_successful_or_unselected_work(self):
        questions = self.run["subquestion_plan"]["questions"]
        questions[2]["depends_on"] = ["A"]
        with self.assertRaises(HarnessError):
            self.authorize()
        questions[2]["depends_on"] = []
        questions[1]["depends_on"] = ["A"]
        with self.assertRaises(HarnessError):
            self.authorize()
        self.authorize(("A", "B"))
        self.assertEqual(["A", "B"], self.manager._records[self.batch["id"]]["items"][0]["_retry_affected"])
        self.assertEqual({"A": 1, "B": 1}, self.current()["solver_retry_allowances"])

    def test_explicit_failed_root_can_include_its_unattempted_blocked_descendant(self):
        self.run["subquestion_plan"]["questions"][1]["depends_on"] = ["A"]
        self.run["markdown_results"][1].update(status="failed", api_calls=0, blocked_by=["A"],
                                                answers=[], raw_response="")
        self.item["solver_attempt_counts"].pop("B")
        before = deepcopy(self.item["solver_attempt_counts"])
        request_id = str(uuid.uuid4())
        with self.assertRaises(HarnessError):
            self.authorize(("B",))
        with self.assertRaises(HarnessError):
            self.authorize(("A",))
        accepted = self.authorize(("A", "B"), request_id)
        self.assertEqual(before, self.current()["solver_attempt_counts"])
        self.assertEqual({"A": 1}, self.current()["solver_retry_allowances"])
        state = self.manager._records[self.batch["id"]]["items"][0]["_solver_retry"]
        self.assertEqual({"A": 4, "B": 1}, state["ceilings"])
        self.assertEqual(accepted, self.authorize(("A", "B"), request_id))
        loaded = BatchManager(self.app, autostart=False)
        self.addCleanup(loaded.close)
        self.assertEqual(accepted["items"], loaded.get(self.batch["id"])["items"])
        self.assertEqual(accepted["solver_retry_requests"],
                         loaded.get(self.batch["id"])["solver_retry_requests"])
        self.manager.tick()
        child = self.app.finish_solver("2")
        fixtures.BatchTests.solver_parts(child, {"A": "ok", "B": "ok", "C": "ok"})
        self.manager.tick()
        self.assertEqual({"A": 4, "B": 1, "C": 1}, self.current()["solver_attempt_counts"])
        self.assertEqual(["A"], [p["question_id"] for kind, p in self.app.calls if kind == "solver_retry"])
        self.assertEqual(("continuation", {"run_id": child["id"], "assessment_id": self.previous["id"]}),
                         self.app.calls[-1])
        self.assertEqual(self.previous, self.app.assessment_store.assessments[self.previous["id"]])

    def test_blocked_child_without_a_selected_failed_dependency_is_rejected(self):
        self.run["markdown_results"][1].update(status="failed", api_calls=0, blocked_by=["A"],
                                                answers=[], raw_response="")
        self.item["solver_attempt_counts"].pop("B")
        # A forged blocked marker alone does not establish a dependency closure.
        with self.assertRaises(HarnessError):
            self.authorize(("A", "B"))
        self.assertEqual([], self.manager.get(self.batch["id"])["solver_retry_requests"])

    def test_active_job_or_missing_original_assessment_blocks_without_mutation(self):
        before = deepcopy(self.record)
        self.app.jobs["active"] = {"status": "running", "run_id": self.run["id"]}
        with self.assertRaises(HarnessError):
            self.authorize()

        self.assertEqual(before, self.record)
        del self.app.jobs["active"]
        self.item["assessment_id"] = None
        with self.assertRaises(HarnessError):
            self.authorize()

    def test_noncontinuable_original_reference_assessment_blocks_before_retry(self):
        original = deepcopy(self.previous)
        for changes in ({"prompt_version": "older-pipeline"}, {"grading_context": None},
                        {"cases": [{"reference_images": [], "reference_solution": ""}]},
                        {"cases": [{"reference_images": [SECRET], "reference_solution": SECRET}]}):
            self.app.assessment_store.assessments[self.previous["id"]] = {**original, **changes}
            with self.subTest(changes=changes), self.assertRaises(HarnessError):
                self.authorize()
        self.assertEqual(["solver"], [kind for kind, _ in self.app.calls])

    def test_normal_non504_eligibility_is_unchanged(self):
        self.assertEqual({"A": "unknown", "B": "http_504"},
                         {row["question_id"]: row["excluded_reason"] for row in retry_candidates(self.run)})
        self.assertEqual(["A", "B"], [row["question_id"] for row in diagnostic_retry_candidates(self.run) if row["eligible"]])

    def test_receipt_and_scope_tampering_is_rejected_on_reload(self):
        self.authorize()
        record = deepcopy(self.manager._records[self.batch["id"]])
        state = record["items"][0]["_solver_retry"]
        state["diagnostic_targets"] = ["B"]
        with self.assertRaises(HarnessError):
            BatchManager._validate(record, record["id"])

    def targeted_grade(self, *, active=True):
        self.previous.update(
            cases=[{"question_id": target, "reference_images": [SECRET], "reference_solution": ""}
                   for target in ("C", "saved")],
            results=[{"question_id": target, "status": "needs_review", "mode": "reference",
                      "verdict": "unassessable" if target == "C" else "partially_correct",
                      "reason": SECRET, "api_calls": 3, "latency_seconds": 1,
                      "usage": {"input_tokens": 2, "output_tokens": 3}}
                     for target in ("C", "saved")],
            summary={"completed": 2, "failed": 0, "total": 2},
            exam_score={"status": "incomplete", "points": 1, "max_points": 4, "percent": None})
        self.item["grading_attempt_counts"] = {"C": 2, "saved": 1}
        self.manager._queue_grading_retry(self.item, self.previous, policy="until_graded", target_id="C")
        self.manager._save(self.record)
        if active:
            with patch("eth_harness.exam_batches._now", return_value=self.item["retry_not_before"]):
                self.manager.tick()
            self.owned_grade()

    def owned_grade(self):
        item = self.manager._records[self.batch["id"]]["items"][0]
        job = self.app.jobs[item["job_id"]]
        job.update(id=item["job_id"], kind="assessment", exam_id=item["exam_id"],
                   retry_part={"question_id": item["retry_question_id"]})
        return job

    def finish_owned_grade(self, verdict="correct", *, running=False):
        item = self.manager._records[self.batch["id"]]["items"][0]
        job = self.app.jobs[item["job_id"]]
        child = self.app.assessment_store.get(item["assessment_id"])
        child.update(id="assessment_" + format(len(self.app.calls), "032x"),
                     parent_id=child["id"], created_at=item["_phase_started_at"],
                     status="running" if running else "complete")
        if not running:
            child["results"][0].update(verdict=verdict, status="graded" if verdict == "correct" else "needs_review")
            child["exam_score"]["points"] = 2
        self.app.assessment_store.assessments[child["id"]] = child
        if not running:
            job.update(status="done", assessment_id=child["id"])
        return child

    def test_active_grade_defers_exact_receipt_without_changing_live_work(self):
        self.targeted_grade()
        before = deepcopy(self.current())
        job = deepcopy(self.app.jobs[before["job_id"]])
        request_id = str(uuid.uuid4())
        accepted = self.authorize(request_id=request_id)
        self.assertEqual(accepted, self.authorize(request_id=request_id))
        for key in ("status", "job_id", "retry_phase", "retry_question_id", "retry_not_before",
                    "assessment_id", "attempts", "grading_attempt_counts", "solver_attempt_counts"):
            self.assertEqual(before[key], self.current()[key], key)
        self.assertEqual(job, self.app.jobs[before["job_id"]])
        self.assertEqual(2, len(self.app.calls))
        self.assertEqual(1, len(accepted["solver_retry_requests"]))
        self.assertNotIn(SECRET, json.dumps(accepted))
        with self.assertRaises(HarnessError):
            self.authorize(("B",))  # One unfinished authorization per entry.

    def test_finished_grade_is_preserved_before_solver_handoff_even_if_unassessable(self):
        for verdict in ("correct", "unassessable"):
            with self.subTest(verdict=verdict):
                if verdict == "unassessable":
                    self.setUp()
                self.targeted_grade()
                original = deepcopy(self.previous)
                self.authorize()
                child = self.finish_owned_grade(verdict)
                frozen = deepcopy(child)
                self.manager.tick()
                item = self.current()
                self.assertEqual(("solving", "A"), (item["status"], item["retry_question_id"]))
                self.assertEqual(child["id"], item["assessment_id"])
                self.assertEqual({"C": 3, "saved": 1}, item["grading_attempt_counts"])
                self.assertEqual({"A": 3, "B": 3, "C": 1}, item["solver_attempt_counts"])
                self.assertEqual(child["exam_score"], item["score"])
                self.assertEqual(3, item["attempts"]["grading"][-1]["api_calls"])
                self.assertEqual(["C"], item["attempts"]["grading"][-1]["question_ids"])
                state = self.manager._records[self.batch["id"]]["items"][0]["_solver_retry"]
                self.assertNotIn("deferred_grading", state)
                self.assertEqual(child["id"], state["assessment_id"])
                solved = self.app.finish_solver("3")
                fixtures.BatchTests.solver_parts(solved, {"A": "ok", "B": "failed", "C": "ok"})
                self.manager.tick()
                self.assertEqual(("continuation", {"run_id": solved["id"], "assessment_id": child["id"]}),
                                 self.app.calls[-1])
                self.assertEqual({"A": 4, "B": 3, "C": 1}, self.current()["solver_attempt_counts"])
                self.assertEqual(original, self.app.assessment_store.assessments[original["id"]])
                self.assertEqual(frozen, self.app.assessment_store.assessments[child["id"]])

    def test_queued_grading_backoff_yields_to_solver_without_another_grade_call(self):
        self.targeted_grade(active=False)
        before = deepcopy(self.current())
        self.authorize()
        self.assertEqual(("queued", "solver", "A"),
                         tuple(self.current()[key] for key in ("status", "retry_phase", "retry_question_id")))
        self.assertEqual(before["grading_attempt_counts"], self.current()["grading_attempt_counts"])
        self.assertEqual(before["attempts"], self.current()["attempts"])
        loaded = BatchManager(self.app, autostart=False)
        self.addCleanup(loaded.close)
        loaded.tick()
        self.assertEqual(["solver", "solver_retry"], [kind for kind, _ in self.app.calls])

    def test_deferred_authorization_survives_interrupted_grade_recovery(self):
        self.targeted_grade()
        request_id = str(uuid.uuid4())
        self.authorize(request_id=request_id)
        checkpoint = self.finish_owned_grade(running=True)
        self.manager.close()
        self.app.jobs.clear()
        self.manager = BatchManager(self.app, autostart=False)
        self.addCleanup(self.manager.close)
        self.assertEqual("interrupted", self.current()["status"])
        self.assertEqual(self.manager.get(self.batch["id"]), self.authorize(request_id=request_id))
        payload = {"batch_id": self.batch["id"], "item_ids": [self.item["id"]]}
        recovered = self.manager.retry_unfinished_grading(payload)
        self.assertEqual(recovered, self.manager.retry_unfinished_grading(payload))
        state = self.manager._records[self.batch["id"]]["items"][0]["_solver_retry"]
        self.assertTrue(state["deferred_grading"])
        self.assertEqual(checkpoint["id"], state["assessment_id"])
        self.assertEqual({"A": 4}, state["ceilings"])
        with patch("eth_harness.exam_batches._now", return_value=self.current()["retry_not_before"]):
            self.manager.tick()
        self.owned_grade()
        child = self.finish_owned_grade()
        self.manager.tick()
        self.assertEqual("solving", self.current()["status"])
        self.assertEqual({"C": 4, "saved": 1}, self.current()["grading_attempt_counts"])
        self.assertEqual(child["id"], self.current()["assessment_id"])
        self.assertEqual(1, len(self.manager.get(self.batch["id"])["solver_retry_requests"]))

    def test_malformed_initial_or_external_grading_cannot_defer_authorization(self):
        self.targeted_grade()
        original = deepcopy(self.item)
        job = deepcopy(self.app.jobs[self.item["job_id"]])
        for changes in ({"retry_phase": None}, {"_retry_affected": ["C", "saved"]},
                        {"assessment_id": None}, {"status": "starting_grader"}):
            self.item.update(original)
            self.item.update(changes)
            with self.subTest(changes=changes), self.assertRaises(HarnessError):
                self.authorize()
        self.item.update(original)
        for changes in ({"kind": "exam"}, {"retry_part": {"question_id": "saved"}},
                        {"model": "another-grader"}, {"id": "external"}):
            self.app.jobs[self.item["job_id"]] = {**job, **changes}
            with self.subTest(changes=changes), self.assertRaises(HarnessError):
                self.authorize()
        self.app.jobs[self.item["job_id"]] = job
        self.app.jobs["external"] = {"id": "external", "status": "running", "run_id": self.run["id"]}
        with self.assertRaises(HarnessError):
            self.authorize()
        self.assertEqual([], self.manager.get(self.batch["id"])["solver_retry_requests"])

    def test_deferred_handoff_rejects_changed_frozen_inputs_or_other_grades(self):
        for field in ("cases", "results"):
            with self.subTest(field=field):
                if field == "results":
                    self.setUp()
                self.targeted_grade()
                self.authorize()
                child = self.finish_owned_grade()
                child[field][-1]["new_field"] = "invented change"
                self.manager.tick()
                self.assertEqual("failed", self.current()["status"])
                self.assertEqual(self.previous["id"], self.current()["assessment_id"])
                self.assertEqual(2, len(self.app.calls))
                self.assertEqual({"A": 3, "B": 3, "C": 1}, self.current()["solver_attempt_counts"])

    def test_deferred_flag_validation_rejects_invalid_state(self):
        self.targeted_grade()
        self.authorize()
        original = deepcopy(self.manager._records[self.batch["id"]])
        for value in (False, 1, "yes"):
            record = deepcopy(original)
            record["items"][0]["_solver_retry"]["deferred_grading"] = value
            with self.subTest(value=value), self.assertRaises(HarnessError):
                BatchManager._validate(record, record["id"])
        for changes in ({"remaining": []}, {"assessment_id": "other"}):
            record = deepcopy(original)
            record["items"][0]["_solver_retry"].update(changes)
            with self.subTest(changes=changes), self.assertRaises(HarnessError):
                BatchManager._validate(record, record["id"])

    def test_authorization_after_grading_recovery_waits_for_finished_child(self):
        for active in (False, True):
            with self.subTest(active=active):
                if active:
                    self.setUp()
                self.targeted_grade()
                checkpoint = self.finish_owned_grade(running=True)
                self.manager.close()
                self.app.jobs.clear()
                self.manager = BatchManager(self.app, autostart=False)
                self.addCleanup(self.manager.close)
                recovery = {"batch_id": self.batch["id"], "item_ids": [self.item["id"]]}
                self.manager.retry_unfinished_grading(recovery)
                if active:
                    with patch("eth_harness.exam_batches._now", return_value=self.current()["retry_not_before"]):
                        self.manager.tick()
                    self.owned_grade()
                before = deepcopy(self.current())
                request_id = str(uuid.uuid4())
                self.authorize(request_id=request_id)
                self.assertEqual(before["status"], self.current()["status"])
                self.assertEqual(before["grading_attempt_counts"], self.current()["grading_attempt_counts"])
                state = self.manager._records[self.batch["id"]]["items"][0]["_solver_retry"]
                self.assertTrue(state["deferred_grading"])
                self.assertEqual(checkpoint["id"], state["assessment_id"])
                self.assertFalse(any(kind == "solver_retry" for kind, _ in self.app.calls))
                if not active:
                    # The pending receipt and recovery state also survive a
                    # second restart before the recovered grader launches.
                    self.manager.close()
                    self.manager = BatchManager(self.app, autostart=False)
                    self.addCleanup(self.manager.close)
                    with patch("eth_harness.exam_batches._now", return_value=self.current()["retry_not_before"]):
                        self.manager.tick()
                    self.owned_grade()
                child = self.finish_owned_grade("unassessable")
                self.manager.tick()
                self.assertEqual("solving", self.current()["status"])
                self.assertEqual(child["id"], self.current()["assessment_id"])
                self.assertEqual({"C": 4, "saved": 1}, self.current()["grading_attempt_counts"])
                self.assertEqual(child["exam_score"], self.current()["score"])
                self.assertEqual(self.manager.get(self.batch["id"]), self.authorize(request_id=request_id))

    def test_running_baseline_without_recorded_recovery_never_authorizes(self):
        self.targeted_grade(active=False)
        self.previous["status"] = "running"
        with self.assertRaises(HarnessError):
            self.authorize()
        self.assertEqual([], self.manager.get(self.batch["id"])["solver_retry_requests"])
        self.assertEqual(["solver"], [kind for kind, _ in self.app.calls])

    def test_recovered_parent_missing_unrelated_grade_rejects_deferral_atomically(self):
        for active in (False, True):
            with self.subTest(active=active):
                if active:
                    self.setUp()
                self.targeted_grade(active=active)
                self.previous.update(status="running", results=self.previous["results"][:1])
                self.item["_grading_recovery_targets"] = ["C"]
                self.item["attempts"]["grading"].append({
                    "assessment_id": self.previous["id"], "question_id": "C", "question_ids": ["C"],
                    "status": "interrupted", "usage": {"input_tokens": None, "output_tokens": None},
                    "latency_seconds": 0, "api_calls": 0})
                self.manager._save(self.record)
                before, calls, jobs = deepcopy(self.record), deepcopy(self.app.calls), deepcopy(self.app.jobs)
                with self.assertRaisesRegex(HarnessError, "missing unrelated grading checkpoints"):
                    self.authorize()
                self.assertEqual(before, self.manager._records[self.batch["id"]])
                self.assertEqual(calls, self.app.calls)
                self.assertEqual(jobs, self.app.jobs)
                self.assertEqual([], self.manager.get(self.batch["id"])["solver_retry_requests"])

    def test_finished_child_before_restart_is_adopted_once_without_another_grade(self):
        self.targeted_grade()
        request_id = str(uuid.uuid4())
        self.authorize(request_id=request_id)
        child = self.finish_owned_grade("unassessable")
        self.manager.close()
        self.app.jobs.clear()
        self.manager = BatchManager(self.app, autostart=False)
        self.addCleanup(self.manager.close)
        payload = {"batch_id": self.batch["id"], "item_ids": [self.item["id"]]}
        accepted = self.manager.retry_unfinished_grading(payload)
        self.assertEqual(accepted, self.manager.retry_unfinished_grading(payload))
        self.assertEqual(accepted, self.authorize(request_id=request_id))
        self.assertEqual(("queued", "A", child["id"]),
                         tuple(self.current()[key] for key in ("status", "retry_question_id", "assessment_id")))
        self.assertEqual({"C": 3, "saved": 1}, self.current()["grading_attempt_counts"])
        self.assertEqual(child["exam_score"], self.current()["score"])
        self.manager.tick()
        self.assertEqual(["solver", "grader_retry", "solver_retry"], [kind for kind, _ in self.app.calls])

    def test_handoff_preparation_failure_retains_valid_record_and_latest_grades(self):
        self.targeted_grade()
        self.authorize()
        child = self.finish_owned_grade()
        with patch.object(self.app.exam_store, "run", side_effect=HarnessError("Invented unavailable checkpoint")):
            self.manager.tick()
        item = self.current()
        self.assertEqual("failed", item["status"])
        self.assertEqual(child["id"], item["assessment_id"])
        self.assertEqual(child["exam_score"], item["score"])
        self.assertEqual({"C": 3, "saved": 1}, item["grading_attempt_counts"])
        self.assertEqual(2, len(self.app.calls))
        saved = self.manager._records[self.batch["id"]]
        BatchManager._validate(saved, saved["id"])
        state = saved["items"][0]["_solver_retry"]
        self.assertEqual(child["id"], state["assessment_id"])
        self.assertNotIn("deferred_grading", state)
        self.assertEqual(["A"], state["remaining"])
        loaded = BatchManager(self.app, autostart=False)
        self.addCleanup(loaded.close)
        self.assertEqual(item, loaded.get(self.batch["id"])["items"][0])

    def interrupted_child(self, *, selected_result="absent"):
        self.authorize()
        self.manager.tick()
        child = deepcopy(self.run)
        child.update(id="run_" + "e" * 32, parent_id=self.run["id"],
                     created_at=datetime.now(timezone.utc).isoformat(), status="running",
                     retried_part={"question_id": "A"})
        if selected_result == "absent":
            child["markdown_results"] = [part for part in child["markdown_results"] if part["question_id"] != "A"]
        elif selected_result == "new_failure":
            child["markdown_results"][0]["error"] = "new invented failure"
        elif selected_result == "success":
            child["markdown_results"][0]["status"] = "ok"
        self.app.exam_store.runs[child["id"]] = child
        self.app.exam_store._history = lambda: deepcopy(list(self.app.exam_store.runs.values()))
        self.manager.close()
        self.app.jobs.clear()
        self.manager = BatchManager(self.app, autostart=False)
        self.addCleanup(self.manager.close)
        return child

    def test_interrupted_diagnostic_resumes_unreturned_attempt_without_new_allowance(self):
        for selected_result in ("absent", "copied"):
            with self.subTest(selected_result=selected_result):
                if selected_result == "copied":
                    self.setUp()
                child = self.interrupted_child(selected_result=selected_result)
                payload = {"batch_id": self.batch["id"], "item_ids": [self.item["id"]]}
                recovered = self.manager.retry_unfinished_solving(payload)
                item = recovered["items"][0]
                self.assertEqual(("queued", "A", child["id"]),
                                 (item["status"], item["retry_question_id"], item["run_id"]))
                self.assertEqual({"A": 3, "B": 3, "C": 1}, item["solver_attempt_counts"])
                self.assertEqual({"A": 1}, item["solver_retry_allowances"])
                self.assertEqual([], item["attempts"]["solver"][-1]["question_ids"])
                self.assertEqual(recovered, self.manager.retry_unfinished_solving(payload))
                self.manager.tick()
                self.assertEqual(("solver_retry", "A"),
                                 (self.app.calls[-1][0], self.app.calls[-1][1]["question_id"]))
                resumed = self.app.finish_solver(str(len(self.app.calls)))
                fixtures.BatchTests.solver_parts(resumed, {"A": "ok", "B": "failed", "C": "ok"})
                self.manager.tick()
                self.assertEqual({"A": 4, "B": 3, "C": 1}, self.current()["solver_attempt_counts"])
                self.assertEqual(self.previous["id"], self.app.calls[-1][1]["assessment_id"])

    def test_interrupted_diagnostic_does_not_repeat_newly_returned_failure_or_success(self):
        for selected_result in ("new_failure", "success"):
            with self.subTest(selected_result=selected_result):
                if selected_result == "success":
                    self.setUp()
                self.interrupted_child(selected_result=selected_result)
                before = deepcopy(self.manager._records[self.batch["id"]])
                with self.assertRaises(HarnessError):
                    self.manager.retry_unfinished_solving({"batch_id": self.batch["id"], "item_ids": [self.item["id"]]})
                self.assertEqual(before, self.manager._records[self.batch["id"]])


if __name__ == "__main__":
    unittest.main()
