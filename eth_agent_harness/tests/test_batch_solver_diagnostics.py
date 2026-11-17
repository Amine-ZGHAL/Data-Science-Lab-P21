"""Explicit diagnostic retries use only invented saved runs and assessments."""
from copy import deepcopy
from datetime import datetime, timezone
import json
import unittest
import uuid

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
