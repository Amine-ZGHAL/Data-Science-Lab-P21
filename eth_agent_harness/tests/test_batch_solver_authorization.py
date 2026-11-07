"""Explicit non-504 retries use synthetic records and fake clients only."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
import uuid

from eth_harness.exam_batches import BatchManager, _solver_summary
from eth_harness.solver_retry_policy import failure_diagnostic, retry_candidates
from eth_harness.storage import HarnessError
from test_exam_batches import App, EXAM_A, SECRET
import test_exam_batches as fixtures


NON504 = "API connection failed; no retry was attempted."
HTTP504 = "API request failed (HTTP 504); no retry was attempted."


class SolverRetryPolicyTests(unittest.TestCase):
    def part(self, error=NON504, **extra):
        return {"question_id": "A", "status": "failed", "error": error, "api_calls": 1, **extra}

    def test_known_non504_is_eligible_and_unknown_errors_are_not_classified(self):
        for error, code in ((NON504, "connection_error"), (HTTP504, "http_504"),
                            ("API request failed (HTTP 503); no retry was attempted.", "http_error"),
                            (SECRET, "unknown"), ("hidden provider details", "unknown")):
            with self.subTest(code=code):
                actual = failure_diagnostic(self.part(error))
                self.assertEqual(code, actual["code"])
                self.assertNotIn(error, json.dumps(actual))

    def test_formatter_failure_classifies_formatter_not_successful_solver(self):
        part = self.part(HTTP504, solver_request={"status": "ok", "error": None},
                         formatting={"status": "failed", "error": HTTP504})
        self.assertEqual({"code": "http_504", "stage": "formatter", "http_status": 504}, failure_diagnostic(part))
        part["formatting"]["error"] = "The answer formatter returned invalid source ranges. Its output was saved."
        self.assertEqual("invalid_format", failure_diagnostic(part)["code"])

    def test_omitted_answers_are_not_failed_calls(self):
        self.assertEqual("missing_answer", failure_diagnostic(self.part(status="ok", formatting={"missing_answer_ids": ["a"]}))["code"])

    def test_pending_or_unattempted_http_text_is_not_a_confirmed_failed_call(self):
        self.assertEqual("unknown", failure_diagnostic(self.part(HTTP504, status="pending"))["code"])
        self.assertEqual("unknown", failure_diagnostic(self.part(NON504, api_calls=0))["code"])

    def test_fixed_streaming_diagnostics_are_known_but_suppressed_causes_are_not(self):
        self.assertEqual("invalid_json", failure_diagnostic(self.part("API returned invalid streaming JSON. No retry was attempted."))["code"])
        self.assertEqual("unknown", failure_diagnostic(self.part("API returned a streaming error; details were suppressed. No retry was attempted."))["code"])

    def test_dependency_closure_protects_success_504_unknown_and_omitted_work(self):
        for other, expected in (({"status": "ok"}, "affected_successful"),
                                ({"status": "failed", "error": HTTP504, "api_calls": 1}, "affected_http_504"),
                                ({"status": "failed", "error": SECRET, "api_calls": 1}, "affected_unknown")):
            run = {"execution_mode": "markdown_subquestions", "subquestion_plan": {"questions": [
                {"id": "A", "depends_on": []}, {"id": "B", "depends_on": ["A"]}]},
                   "markdown_results": [self.part(), {"question_id": "B", **other}]}
            root = retry_candidates(run)[0]
            self.assertFalse(root["eligible"])
            self.assertEqual(expected, root["excluded_reason"])

    def test_blocked_descendants_are_included_without_sending_them_independently(self):
        run = {"execution_mode": "markdown_subquestions", "subquestion_plan": {"questions": [
            {"id": "A", "depends_on": []}, {"id": "B", "depends_on": ["A"]}]},
               "markdown_results": [self.part(), {"question_id": "B", "status": "failed", "blocked_by": ["A"], "api_calls": 0}]}
        candidates = retry_candidates(run)
        self.assertTrue(candidates[0]["eligible"])
        self.assertEqual(["A", "B"], candidates[0]["affected_question_ids"])
        self.assertFalse(candidates[1]["eligible"])


class BatchSolverAuthorizationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.app = App(Path(self.temp.name).resolve())
        self.manager = BatchManager(self.app, autostart=False)
        self.addCleanup(self.manager.close)
        self.batch = self.manager.create({"name": "Invented retry", "exam_ids": [EXAM_A],
                                          "models": ["synthetic"], "grader_model": "synthetic-grader",
                                          "grading_retry_policy": "until_graded", "reference_policy": "solution_pdf"})
        self.record = self.manager._records[self.batch["id"]]
        self.item = self.record["items"][0]
        self.manager.tick()
        self.run = self.app.finish_solver("1")
        fixtures.BatchTests.solver_parts(self.run, {"A": "failed", "B": "failed", "C": "ok"})
        self.run["markdown_results"][0]["error"] = NON504
        self.run["markdown_results"][1]["error"] = HTTP504
        self.item.update(status="partial", job_id=None, run_id=self.run["id"], exam_sha256=self.run["exam_sha256"],
                         solver=_solver_summary(self.run), solver_attempt_counts={"A": 3, "B": 3, "C": 1})
        self.manager._save(self.record)

    def authorize(self, request_id=None):
        return self.manager.authorize_solver_retries({"batch_id": self.batch["id"],
                                                     "request_id": request_id or str(uuid.uuid4())})

    def current(self):
        return self.manager.get(self.batch["id"])["items"][0]

    def test_candidates_expose_safe_metadata_only_and_do_not_mutate(self):
        before = deepcopy(self.record)
        metadata = self.manager.solver_retry_candidates(self.batch["id"])
        self.assertEqual({"eligible": 1, "http_504": 1}, metadata["summary"])
        self.assertNotIn(SECRET, json.dumps(metadata))
        self.assertNotIn(NON504, json.dumps(metadata))
        self.assertEqual(before, self.record)

    def test_authorization_is_durable_idempotent_and_preserves_counts(self):
        request_id = str(uuid.uuid4())
        before = deepcopy(self.current()["solver_attempt_counts"])
        self.authorize(request_id)
        item = self.current()
        self.assertEqual(before, item["solver_attempt_counts"])
        self.assertEqual({"A": 1}, item["solver_retry_allowances"])
        self.assertEqual("A", item["retry_question_id"])
        self.assertEqual("queued", item["status"])
        self.assertEqual(self.manager.get(self.batch["id"]), self.authorize(request_id))
        loaded = BatchManager(self.app, autostart=False)
        self.addCleanup(loaded.close)
        self.assertEqual(item, loaded.get(self.batch["id"])["items"][0])

    def test_successful_retry_stops_after_one_and_never_retries_504(self):
        self.authorize()
        self.manager.tick()
        self.assertEqual(("solver_retry", "A"), (self.app.calls[-1][0], self.app.calls[-1][1]["question_id"]))
        child = self.app.finish_solver("2")
        fixtures.BatchTests.solver_parts(child, {"A": "ok", "B": "failed", "C": "ok"})
        child["markdown_results"][1]["error"] = HTTP504
        self.manager.tick()
        item = self.current()
        self.assertEqual({"A": 4, "B": 3, "C": 1}, item["solver_attempt_counts"])
        self.assertEqual("grader", self.app.calls[-1][0])
        self.assertEqual("grading", item["status"])
        self.assertEqual(["A"], [call[1]["question_id"] for call in self.app.calls if call[0] == "solver_retry"])

    def test_failed_additional_attempt_does_not_loop_or_reset_counts(self):
        self.authorize()
        self.manager.tick()
        child = self.app.finish_solver("2")
        fixtures.BatchTests.solver_parts(child, {"A": "failed", "B": "failed", "C": "ok"})
        child["markdown_results"][0]["error"] = NON504
        child["markdown_results"][1]["error"] = HTTP504
        self.manager.tick()
        self.assertEqual(4, self.current()["solver_attempt_counts"]["A"])
        self.assertEqual("grader", self.app.calls[-1][0])

    def test_zero_answer_terminal_retry_releases_state_without_losing_receipt(self):
        fixtures.BatchTests.solver_parts(self.run, {"A": "failed"})
        self.run["markdown_results"][0]["error"] = NON504
        self.item.update(solver=_solver_summary(self.run), solver_attempt_counts={"A": 3})
        request_id = str(uuid.uuid4())
        self.authorize(request_id)
        self.manager.tick()
        child = self.app.finish_solver("2", answers=False)
        fixtures.BatchTests.solver_parts(child, {"A": "failed"})
        child["markdown_results"][0]["error"] = NON504
        self.manager.tick()
        self.assertEqual("failed", self.current()["status"])
        self.assertIsNone(self.manager._records[self.batch["id"]]["items"][0]["_solver_retry"])
        self.assertEqual(4, self.current()["solver_attempt_counts"]["A"])
        self.assertEqual(request_id, self.manager.get(self.batch["id"])["solver_retry_requests"][-1]["request_id"])
        self.assertEqual({"eligible": 1}, self.manager.solver_retry_candidates(self.batch["id"])["summary"])

    def test_active_entries_are_not_changed(self):
        self.item.update(status="grading", job_id="active-grade")
        before = deepcopy(self.item)
        self.authorize()
        self.assertEqual(before, self.manager._records[self.batch["id"]]["items"][0])
        self.assertEqual([], self.manager.get(self.batch["id"])["solver_retry_requests"][-1]["item_ids"])

    def test_invalid_payload_does_not_mutate_or_launch(self):
        for payload in ({"batch_id": self.batch["id"], "request_id": "invalid"},
                        {"batch_id": self.batch["id"], "request_id": str(uuid.uuid4()), "force": True}):
            with self.assertRaises(HarnessError):
                self.manager.authorize_solver_retries(payload)
        self.assertEqual(["solver"], [kind for kind, _ in self.app.calls])

    def test_saved_assessment_uses_incremental_continuation_not_fresh_grading(self):
        previous = {"id": "assessment_" + "a" * 32, "run_id": self.run["id"], "model": "synthetic-grader",
                    "status": "complete", "kind": "grading"}
        self.app.assessment_store.assessments[previous["id"]] = previous
        self.item["assessment_id"] = previous["id"]
        self.manager._save(self.record)
        self.app.continue_exam_assessment = lambda payload: self.app._start("continuation", payload)
        self.authorize()
        self.manager.tick()
        child = self.app.finish_solver("2")
        fixtures.BatchTests.solver_parts(child, {"A": "ok", "B": "failed", "C": "ok"})
        child["markdown_results"][1]["error"] = HTTP504
        self.manager.tick()
        self.assertEqual(("continuation", {"run_id": child["id"], "assessment_id": previous["id"]}), self.app.calls[-1])
        self.assertEqual(previous, self.app.assessment_store.assessments[previous["id"]])

    def test_continuation_accounts_only_new_results_and_not_copied_marking(self):
        item = deepcopy(self.item)
        item["grading_attempt_counts"] = {"C": 1}
        assessment = {"id": "assessment_" + "b" * 32, "status": "complete", "model": "synthetic-grader",
                      "cases": [{"question_id": "A"}, {"question_id": "C"}], "new_result_ids": ["A"],
                      "results": [{"question_id": q, "status": "graded", "mode": "rubric", "api_calls": 3,
                                   "usage": {"input_tokens": 2, "output_tokens": 3}, "latency_seconds": 1} for q in ("A", "C")],
                      "printed_marking": {"batches": [{"api_calls": 99, "usage": {"input_tokens": 99, "output_tokens": 99}}]}}
        self.manager._record_grading_attempt(item, assessment, policy="until_graded")
        self.assertEqual({"A": 1, "C": 1}, item["grading_attempt_counts"])
        self.assertEqual(["A"], item["attempts"]["grading"][-1]["question_ids"])
        self.assertEqual(3, item["attempts"]["grading"][-1]["api_calls"])
        self.assertEqual({"input_tokens": 2, "output_tokens": 3}, item["attempts"]["grading"][-1]["usage"])

    def test_later_targeted_retry_ignores_stale_continuation_metadata(self):
        item = deepcopy(self.item)
        item.update(retry_phase="grading", retry_question_id="old", _retry_affected=["old"])
        assessment = {"id": "assessment_" + "c" * 32, "status": "complete", "model": "synthetic-grader",
                      "new_result_ids": ["new"], "cases": [{"question_id": "old"}, {"question_id": "new"}],
                      "results": [{"question_id": q, "status": "graded", "api_calls": 3,
                                   "usage": {"input_tokens": 2, "output_tokens": 3}, "latency_seconds": 1} for q in ("old", "new")]}
        self.manager._record_grading_attempt(item, assessment, policy="until_graded")
        self.assertEqual(["old"], item["attempts"]["grading"][-1]["question_ids"])
        self.assertEqual(3, item["attempts"]["grading"][-1]["api_calls"])


if __name__ == "__main__":
    unittest.main()
