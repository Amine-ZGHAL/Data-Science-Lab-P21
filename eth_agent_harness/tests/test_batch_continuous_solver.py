"""Opt-in continuous failure retries use invented checkpoints and fake jobs only."""
from copy import deepcopy
from datetime import datetime, timezone
import json
import unittest
from unittest.mock import patch

from eth_harness.exam_batches import BatchManager, CONTINUOUS_SOLVER_RETRY_POLICY
from eth_harness.storage import HarnessError
import test_batch_solver_diagnostics as diagnostics
from test_batch_solver_authorization import HTTP504
import test_exam_batches as fixtures


class ContinuousSolverTests(unittest.TestCase):
    current = diagnostics.DiagnosticSolverRetryTests.current

    def setUp(self):
        diagnostics.DiagnosticSolverRetryTests.setUp(self)
        self.previous.update(
            cases=[{"question_id": "C", "reference_images": [fixtures.SECRET], "reference_solution": ""}],
            results=[self.result("C")], summary={"completed": 1, "failed": 0, "total": 1},
            exam_score={"status": "incomplete", "points": 1, "max_points": 3, "percent": None})
        self.item["grading_attempt_counts"] = {"C": 1}
        self.manager._save(self.record)

    @staticmethod
    def result(identifier, verdict="correct"):
        return {"question_id": identifier, "status": "needs_review" if verdict == "unassessable" else "graded",
                "mode": "solution", "verdict": verdict, "reason": fixtures.SECRET,
                "api_calls": 3, "latency_seconds": 1, "usage": {"input_tokens": 2, "output_tokens": 3}}

    def enable(self):
        return self.manager.enable_continuous_solving({"batch_id": self.batch["id"],
                                                     "solver_retry_policy": CONTINUOUS_SOLVER_RETRY_POLICY})

    def due(self):
        ready = self.current()["retry_not_before"]
        with patch("eth_harness.exam_batches._now", return_value=ready):
            self.manager.tick()

    def finish_solver(self, status="failed", error=fixtures.SECRET):
        child = self.app.finish_solver(str(len(self.app.calls)))
        fixtures.BatchTests.solver_parts(child, {"A": status, "B": "failed", "C": "ok"})
        child["markdown_results"][0]["error"] = error
        child["markdown_results"][1]["error"] = HTTP504
        return child

    def finish_grading(self, *, new_answer=False, verdict="correct"):
        identifier = str(len(self.app.calls))
        job = self.app.jobs[identifier]
        parent = self.app.assessment_store.get(job["assessment_id"])
        child = deepcopy(parent)
        child.update(id="assessment_" + format(int(identifier), "032x"), parent_id=parent["id"],
                     run_id=job["run_id"], status="complete", created_at=datetime.now(timezone.utc).isoformat())
        if job["kind"] == "continuation":
            child["new_result_ids"] = ["A"] if new_answer else []
            if new_answer:
                child["cases"].append({"question_id": "A", "reference_images": [fixtures.SECRET], "reference_solution": ""})
                child["results"].append(self.result("A", verdict))
        else:
            target = job["question_id"]
            child["results"] = [self.result(target, verdict) if result["question_id"] == target else result
                                for result in child["results"]]
        child["summary"] = {"completed": len(child["results"]), "failed": 0, "total": len(child["cases"])}
        self.app.assessment_store.assessments[child["id"]] = child
        job.update(status="done", assessment_id=child["id"])
        return child

    def test_enable_is_durable_idempotent_and_preserves_counts(self):
        before = deepcopy(self.current())
        accepted = self.enable()
        self.assertEqual(accepted, self.enable())
        self.assertEqual(CONTINUOUS_SOLVER_RETRY_POLICY, accepted["solver_retry_policy"])
        self.assertEqual(before["attempts"], self.current()["attempts"])
        self.assertEqual(before["solver_attempt_counts"], self.current()["solver_attempt_counts"])
        self.assertEqual({}, self.current()["solver_retry_allowances"])
        self.assertEqual(("queued", "A"), (self.current()["status"], self.current()["retry_question_id"]))
        self.assertNotIn(fixtures.SECRET, json.dumps(accepted))
        self.manager.tick()
        self.assertEqual(1, len(self.app.calls))  # Persisted backoff is honored.
        loaded = BatchManager(self.app, autostart=False)
        self.addCleanup(loaded.close)
        self.assertEqual(self.current(), loaded.get(self.batch["id"])["items"][0])

    def test_active_policy_rechecks_newly_available_saved_candidates_once(self):
        from eth_harness.answer_selection import validate_selection_config, validate_checkpoint, outcome_request
        from eth_harness.exam_batches import _solver_summary
        from eth_harness.storage import digest
        from test_answer_selection import request

        config = validate_selection_config({"policy": "three-solver-judge-v1", "candidate_count": 3})
        self.record.update(solver_retry_policy=CONTINUOUS_SOLVER_RETRY_POLICY, answer_selection=deepcopy(config))
        failed = request(status="failed")
        failed["error"] = HTTP504
        checkpoint = {"policy": config["policy"], "config": deepcopy(config), "judge_model": self.run["model"],
                      "input_sha256": digest("Invented frozen input"),
                      "candidates": [{"id": i, "attempts": [request() if i == 2 else deepcopy(failed)]}
                                     for i in (1, 2, 3)],
                      "judge_attempts": [], "selected_candidate": None}
        validate_checkpoint(config, checkpoint)
        self.run.update(answer_selection=deepcopy(config), answer_selection_results={"B": checkpoint})
        self.run["markdown_results"][1]["solver_request"] = outcome_request(checkpoint)
        # A saved candidate can precede its outer group completion/count.
        self.item["solver_attempt_counts"].pop("B")
        self.item["solver"] = _solver_summary(self.run)
        before = deepcopy(self.current())
        assessment = deepcopy(self.previous)
        self.manager._save(self.record)
        public = self.manager.solver_retry_candidates(self.batch["id"])
        candidate = next(row for row in public["items"][0]["candidates"] if row["question_id"] == "B")
        self.assertEqual(("saved_candidates", "selection", True),
                         (candidate["code"], candidate["stage"], candidate["eligible"]))
        accepted = self.enable()
        self.assertEqual(("queued", "B"), (self.current()["status"], self.current()["retry_question_id"]))
        self.assertEqual(before["solver_attempt_counts"], self.current()["solver_attempt_counts"])
        self.assertEqual(before["attempts"], self.current()["attempts"])
        self.assertEqual(assessment, self.previous)
        frozen = deepcopy(self.manager._records[self.batch["id"]])
        self.assertEqual(accepted, self.enable())
        self.assertEqual(frozen, self.manager._records[self.batch["id"]])
        self.assertEqual(1, len(self.app.calls))

    def test_rechecking_active_policy_without_eligible_work_does_not_write(self):
        self.record["solver_retry_policy"] = CONTINUOUS_SOLVER_RETRY_POLICY
        self.run["markdown_results"][0]["error"] = HTTP504
        self.manager._save(self.record)
        before = deepcopy(self.record)
        with patch.object(self.manager, "_save", wraps=self.manager._save) as save:
            self.enable()
        save.assert_not_called()
        self.assertEqual(before, self.record)

    def test_saved_formatter_rescan_preserves_solver_counts_and_continues_only_new_grade(self):
        from eth_harness.exam_batches import _solver_summary
        from eth_harness.markdown_subquestion_runs import _pending_format
        from test_continuous_solver_retry_policy import selected_formatter_run, request
        selected = selected_formatter_run()
        checkpoint = selected["answer_selection_results"]["A"]
        checkpoint["judge_model"] = self.run["model"]
        self.record.update(solver_retry_policy=CONTINUOUS_SOLVER_RETRY_POLICY,
                           answer_selection=deepcopy(selected["answer_selection"]))
        self.run.update(answer_selection=deepcopy(selected["answer_selection"]),
                        answer_selection_results={"A": deepcopy(checkpoint)})
        question = self.run["subquestion_plan"]["questions"][0]
        question.update(parent_id="md_1", problem="1", subproblem="1.1")
        self.run["markdown_results"][0] = deepcopy(selected["markdown_results"][0])
        self.run["answers"] = [{"id": "C", "answer": fixtures.SECRET}]
        self.run["markdown_results"][1]["error"] = HTTP504
        self.item["solver"] = _solver_summary(self.run)
        self.manager._save(self.record)
        old_run, old_grade = deepcopy(self.run), deepcopy(self.previous)
        before_counts = deepcopy(self.item["solver_attempt_counts"])
        accepted = self.enable()
        self.assertEqual(accepted, self.enable())
        self.assertEqual(self.current()["retry_question_id"], "A")
        self.due()
        job_id = self.current()["job_id"]
        child = self.app.finish_solver(job_id)
        child_id = child["id"]
        child.update(deepcopy(self.run))
        child.update(id=child_id, parent_id=self.run["id"], status="truncated")
        frozen = child["markdown_results"][0]["solver_request"]
        formatted = _pending_format(question, frozen, [], reused=True)
        formatted.update(status="ok", error=None, answers=[{"id": "A", "answer": fixtures.SECRET}],
                         formatting=request(status="ok"))
        child["markdown_results"][0] = formatted
        child["answers"].append({"id": "A", "answer": fixtures.SECRET})
        self.manager.tick()
        self.assertEqual(self.current()["solver_attempt_counts"], before_counts)
        self.assertEqual(self.current()["attempts"]["solver"][-1]["api_calls"], 1)
        self.assertEqual(self.app.calls[-1][0], "continuation")
        grade = self.finish_grading(new_answer=True)
        self.manager.tick()
        self.assertEqual(grade["results"][0], old_grade["results"][0])
        self.assertEqual(self.current()["grading_attempt_counts"], {"C": 1, "A": 1})
        self.assertEqual(self.current()["attempts"]["grading"][-1]["question_ids"], ["A"])
        self.assertEqual(self.run, old_run)
        self.assertEqual(self.previous, old_grade)
        self.assertEqual(child["answer_selection_results"], old_run["answer_selection_results"])

    def test_unknown_failures_repeat_past_old_cap_without_regrading_saved_answers(self):
        original = deepcopy(self.previous)
        self.enable()
        for count in range(4, 8):
            self.due()
            self.assertEqual(("solver_retry", "A"), (self.app.calls[-1][0], self.app.calls[-1][1]["question_id"]))
            self.finish_solver()
            self.manager.tick()
            self.assertEqual("continuation", self.app.calls[-1][0])
            parent_id = self.app.calls[-1][1]["assessment_id"]
            previous = deepcopy(self.app.assessment_store.assessments[parent_id])
            self.finish_grading()
            self.manager.tick()
            self.assertEqual({"A": count, "B": 3, "C": 1}, self.current()["solver_attempt_counts"])
            self.assertEqual({"C": 1}, self.current()["grading_attempt_counts"])
            self.assertEqual([], self.current()["attempts"]["grading"][-1]["question_ids"])
            self.assertEqual(0, self.current()["attempts"]["grading"][-1]["api_calls"])
            self.assertEqual(previous, self.app.assessment_store.assessments[parent_id])
        self.assertEqual(original, self.app.assessment_store.assessments[original["id"]])
        self.assertEqual(["A"] * 4, [p["question_id"] for kind, p in self.app.calls if kind == "solver_retry"])

    def test_four_retries_after_first_attempt_per_question(self):
        self.item["solver_attempt_counts"] = {"A": 1, "B": 3, "C": 1}
        self.run["markdown_results"][1]["error"] = fixtures.SECRET
        self.enable()
        self.manager.set_solver_retry_limit({"batch_id": self.batch["id"], "solver_retry_limit": 4})
        original_grade = deepcopy(self.previous)
        for _ in range(6):  # A has four retries left and B has two.
            self.assertEqual("queued", self.current()["status"])
            self.due()
            self.assertEqual("solver_retry", self.app.calls[-1][0])
            child = self.finish_solver()
            child["markdown_results"][1]["error"] = fixtures.SECRET
            self.manager.tick()
            self.finish_grading()
            self.manager.tick()
        targets = [p["question_id"] for kind, p in self.app.calls if kind == "solver_retry"]
        self.assertCountEqual(["A"] * 4 + ["B"] * 2, targets)
        self.assertEqual({"A": 5, "B": 5, "C": 1}, self.current()["solver_attempt_counts"])
        self.assertEqual("partial", self.current()["status"])
        self.assertEqual(original_grade, self.app.assessment_store.get(original_grade["id"]))
        self.assertEqual({"C": 1}, self.current()["grading_attempt_counts"])

    def cap_two_more(self):
        return self.manager.set_solver_retry_limit({"batch_id": self.batch["id"],
                                                   "solver_retry_limit": 2, "from_now": True})

    def test_two_more_retries_freezes_distinct_counts_across_reload_and_repeat(self):
        self.item["solver_attempt_counts"].update(A=100, B=17)
        self.run["markdown_results"][1]["error"] = fixtures.SECRET
        self.enable()
        self.assertEqual("queued", self.current()["status"])
        prior_grade = deepcopy(self.previous)
        before = self.current()
        self.cap_two_more()
        self.assertEqual(before["attempts"], self.current()["attempts"])
        original_baseline = deepcopy(self.current()["solver_retry_baseline"])
        for index in range(4):
            self.due()
            child = self.finish_solver()
            child["markdown_results"][1]["error"] = fixtures.SECRET
            self.manager.tick()
            self.finish_grading()
            self.manager.tick()
            if index == 0:
                self.manager.close()
                self.manager = BatchManager(self.app, autostart=False)
                self.addCleanup(self.manager.close)
                self.cap_two_more()
                self.assertEqual(original_baseline, self.current()["solver_retry_baseline"])
        self.assertCountEqual(["A", "A", "B", "B"], [p["question_id"] for kind, p in self.app.calls
                                                   if kind == "solver_retry"])
        self.assertEqual({"A": 102, "B": 19, "C": 1}, self.current()["solver_attempt_counts"])
        self.assertEqual("partial", self.current()["status"])
        self.assertEqual(before["grading_attempt_counts"], self.current()["grading_attempt_counts"])
        self.assertEqual(prior_grade, self.app.assessment_store.get(prior_grade["id"]))

    def test_inflight_retry_finishes_before_two_more_retries_begin(self):
        self.item["solver_attempt_counts"]["A"] = 100
        self.enable()
        self.due()
        in_flight = self.current()
        self.assertEqual("solving", in_flight["status"])
        self.cap_two_more()
        self.assertEqual(in_flight["job_id"], self.current()["job_id"])
        self.assertEqual(in_flight["attempts"], self.current()["attempts"])
        for index in range(3):
            if index:
                self.due()
            self.finish_solver()
            self.manager.tick()
            self.finish_grading()
            self.manager.tick()
        self.assertEqual(["A"] * 3, [p["question_id"] for kind, p in self.app.calls if kind == "solver_retry"])
        self.assertEqual(103, self.current()["solver_attempt_counts"]["A"])
        self.assertEqual("partial", self.current()["status"])

    def test_delayed_activation_uses_request_time_snapshot_instead_of_current_count(self):
        self.item["solver_attempt_counts"]["A"] = 102
        self.enable()
        record = self.manager._records[self.batch["id"]]
        item = record["items"][0]
        row = {"exam_id": item["exam_id"], "counts": {"A": 100, "B": 3, "C": 1}, "status": "solving",
               "job_id": "old_job", "run_id": self.run["id"], "started": "2026-12-08T09:00:00+00:00",
               "retry_phase": "solver", "target": "A", "affected": ["A"]}
        snapshot = {"batch_id": record["id"], "activated_at": "2026-12-08T09:01:00+00:00",
                    "additional_retries": 2, "items": {item["id"]: row}}
        BatchManager.install_solver_retry_baseline(record, snapshot)
        BatchManager.install_solver_retry_baseline(record, deepcopy(snapshot))
        self.manager._save(record)
        self.assertEqual(101, self.current()["solver_retry_baseline"]["A"])
        self.assertEqual(102, self.current()["solver_attempt_counts"]["A"])
        self.due()
        self.finish_solver()
        self.manager.tick()
        self.finish_grading()
        self.manager.tick()
        self.assertEqual(103, self.current()["solver_attempt_counts"]["A"])
        self.assertEqual("partial", self.current()["status"])
        self.assertEqual(["A"], [p["question_id"] for kind, p in self.app.calls if kind == "solver_retry"])

    def test_first_attempt_for_blocked_child_still_leaves_two_retries(self):
        self.run["subquestion_plan"]["questions"][1]["depends_on"] = ["A"]
        self.run["markdown_results"][1].update(status="failed", api_calls=0, blocked_by=["A"], answers=[],
                                               raw_response="")
        self.item["solver_attempt_counts"].pop("B")
        self.enable()
        self.cap_two_more()
        for index in range(3):
            self.due()
            child = self.finish_solver("ok")
            child["markdown_results"][1]["error"] = fixtures.SECRET
            self.manager.tick()
            self.finish_grading(new_answer=index == 0)
            self.manager.tick()
        self.assertEqual(["A", "B", "B"], [p["question_id"] for kind, p in self.app.calls if kind == "solver_retry"])
        self.assertEqual(3, self.current()["solver_attempt_counts"]["B"])
        self.assertEqual("partial", self.current()["status"])

    def test_absolute_cap_replaces_prospective_limit_without_reopening_completed_work(self):
        self.item["solver_attempt_counts"]["A"] = 100
        self.enable()
        self.cap_two_more()
        self.manager.set_solver_retry_limit({"batch_id": self.batch["id"], "solver_retry_limit": 4})
        self.assertNotIn("solver_retry_baseline", self.current())
        self.assertEqual("partial", self.current()["status"])
        self.assertEqual(100, self.current()["solver_attempt_counts"]["A"])
        self.assertFalse(any(kind == "solver_retry" for kind, _ in self.app.calls))

    def test_prospective_zero_retries_still_allows_ongoing_grading_repairs(self):
        self.item["grading_attempt_counts"]["C"] = 11
        self.previous["results"][0] = self.result("C", "unassessable")
        self.enable()
        self.manager.set_solver_retry_limit({"batch_id": self.batch["id"], "solver_retry_limit": 0,
                                             "from_now": True})
        self.assertEqual(("queued_grading", "C"), (self.current()["status"], self.current()["retry_question_id"]))
        self.due()
        self.assertEqual("grader_retry", self.app.calls[-1][0])
        self.finish_grading()
        self.manager.tick()
        self.assertEqual(12, self.current()["grading_attempt_counts"]["C"])
        self.assertEqual(3, self.current()["solver_attempt_counts"]["A"])

    def test_limiting_queued_over_budget_retry_preserves_history_across_reload(self):
        self.record["solver_retry_policy"] = CONTINUOUS_SOLVER_RETRY_POLICY
        self.item["solver_attempt_counts"]["A"] = 19
        self.item["score"] = deepcopy(self.previous["exam_score"])
        self.enable()
        before = self.current()
        self.assertEqual(("queued", "A"), (before["status"], before["retry_question_id"]))
        payload = {"batch_id": self.batch["id"], "solver_retry_limit": 4}
        self.manager.set_solver_retry_limit(payload)
        after = self.manager.set_solver_retry_limit(payload)
        self.assertEqual(4, after["solver_retry_limit"])
        self.assertEqual("partial", after["items"][0]["status"])
        for field in ("solver_attempt_counts", "grading_attempt_counts", "attempts",
                      "run_id", "assessment_id", "score"):
            self.assertEqual(before[field], after["items"][0][field], field)
        recovered = BatchManager(self.app, autostart=False)
        self.addCleanup(recovered.close)
        recovered.tick()
        saved = recovered.get(self.batch["id"])
        self.assertEqual(4, saved["solver_retry_limit"])
        self.assertEqual(after["items"], saved["items"])
        self.assertEqual([], [p for kind, p in self.app.calls if kind == "solver_retry"])

    def test_exhausted_solver_budget_still_allows_unresolved_grading(self):
        self.record["solver_retry_policy"] = CONTINUOUS_SOLVER_RETRY_POLICY
        self.item["solver_attempt_counts"]["A"] = 5
        self.item["grading_attempt_counts"]["C"] = 11
        self.previous["results"][0] = self.result("C", "unassessable")
        self.enable()
        self.manager.set_solver_retry_limit({"batch_id": self.batch["id"], "solver_retry_limit": 4})
        self.assertEqual(("queued_grading", "C"),
                         (self.current()["status"], self.current()["retry_question_id"]))
        self.due()
        self.assertEqual("grader_retry", self.app.calls[-1][0])
        self.finish_grading()
        self.manager.tick()
        self.assertEqual("partial", self.current()["status"])
        self.assertEqual(12, self.current()["grading_attempt_counts"]["C"])

    def test_confirmed_504_stops_after_new_failure(self):
        self.enable()
        self.due()
        self.finish_solver(error=HTTP504)
        self.manager.tick()
        self.finish_grading()
        self.manager.tick()
        self.assertEqual("partial", self.current()["status"])
        self.assertEqual({"A": 4, "B": 3, "C": 1}, self.current()["solver_attempt_counts"])
        calls = deepcopy(self.app.calls)
        self.manager.tick()
        self.assertEqual(calls, self.app.calls)
        self.assertEqual(self.manager.get(self.batch["id"]), self.enable())

    def test_success_ends_retry_and_incrementally_grades_only_new_answer(self):
        self.enable()
        self.due()
        self.finish_solver("ok")
        self.manager.tick()
        child = self.finish_grading(new_answer=True)
        self.manager.tick()
        self.assertEqual("partial", self.current()["status"])  # B remains excluded HTTP 504.
        self.assertEqual({"C": 1, "A": 1}, self.current()["grading_attempt_counts"])
        self.assertEqual(self.previous["results"][0], child["results"][0])
        self.assertEqual(self.previous["cases"][0], child["cases"][0])
        self.assertIsNone(self.manager._records[self.batch["id"]]["items"][0]["_continuous_solver"])

    def test_active_grade_is_untouched_then_yields_after_finished_result(self):
        diagnostics.DiagnosticSolverRetryTests.targeted_grade(self)
        before = deepcopy(self.current())
        jobs = deepcopy(self.app.jobs)
        self.enable()
        self.assertEqual(before, self.current())
        self.assertEqual(jobs, self.app.jobs)
        child = diagnostics.DiagnosticSolverRetryTests.finish_owned_grade(self, "unassessable")
        self.manager.tick()
        self.assertEqual(("queued", "solver", "A"),
                         tuple(self.current()[key] for key in ("status", "retry_phase", "retry_question_id")))
        self.assertEqual(child["id"], self.current()["assessment_id"])
        self.assertEqual({"C": 3, "saved": 1}, self.current()["grading_attempt_counts"])
        self.assertEqual(child["exam_score"], self.current()["score"])

    owned_grade = diagnostics.DiagnosticSolverRetryTests.owned_grade

    def test_solver_and_unresolved_grader_get_alternating_turns(self):
        self.previous["results"][0] = self.result("C", "unassessable")
        self.enable()
        self.due()
        self.finish_solver()
        self.manager.tick()
        self.finish_grading()
        self.manager.tick()
        self.assertEqual(("queued_grading", "grading", "C"),
                         tuple(self.current()[key] for key in ("status", "retry_phase", "retry_question_id")))
        self.due()
        self.assertEqual("grader_retry", self.app.calls[-1][0])
        self.finish_grading(verdict="unassessable")
        self.manager.tick()
        self.assertEqual(("queued", "solver", "A"),
                         tuple(self.current()[key] for key in ("status", "retry_phase", "retry_question_id")))

    def test_explicit_diagnostic_finishes_before_continuous_policy_takes_over(self):
        payload = diagnostics.DiagnosticSolverRetryTests.payload(self)
        self.manager.authorize_diagnostic_solving(payload)
        before = deepcopy(self.current())
        self.enable()
        self.assertEqual(before, self.current())
        self.manager.tick()
        self.finish_solver()
        self.manager.tick()
        self.finish_grading()
        self.manager.tick()
        self.assertEqual(4, self.current()["solver_attempt_counts"]["A"])
        self.assertEqual("queued", self.current()["status"])
        record = self.manager._records[self.batch["id"]]
        self.assertIsNone(record["items"][0]["_solver_retry"])
        self.assertIsNotNone(record["items"][0]["_continuous_solver"])
        self.assertEqual([payload["request_id"]], [r["request_id"] for r in record["solver_retry_requests"]])

    def test_formatter_retry_keeps_saved_solver_and_counts_only_new_formatter(self):
        self.run["markdown_results"][0].update(
            solver_request={"status": "ok", "api_calls": 1, "finish_reason": "stop", "raw_response": fixtures.SECRET,
                            "usage": {"input_tokens": 100, "output_tokens": 200}},
            formatting={"status": "failed", "api_calls": 1, "error": fixtures.SECRET})
        self.enable()
        self.due()
        child = self.finish_solver("ok")
        child["markdown_results"][0].update(
            solver_request=deepcopy(self.run["markdown_results"][0]["solver_request"]), solver_reused=True,
            formatting={"status": "ok", "api_calls": 1, "usage": {"input_tokens": 2, "output_tokens": 3}})
        self.manager.tick()
        attempt = self.current()["attempts"]["solver"][-1]
        self.assertEqual(1, attempt["api_calls"])
        self.assertEqual({"input_tokens": 2, "output_tokens": 3}, attempt["usage"])
        self.assertEqual(self.run["markdown_results"][0]["solver_request"], child["markdown_results"][0]["solver_request"])

    def test_bounded_defaults_migrate_without_changing_other_campaigns(self):
        self.assertEqual("bounded", self.manager.get(self.batch["id"])["solver_retry_policy"])
        old = deepcopy(self.record)
        del old["solver_retry_policy"]
        del old["items"][0]["_continuous_solver"]
        BatchManager._migrate(old)
        BatchManager._validate(old, old["id"])
        self.assertEqual("bounded", old["solver_retry_policy"])
        old["items"][0]["solver_attempt_counts"]["A"] = 4
        with self.assertRaises(HarnessError):
            BatchManager._validate(old, old["id"])
        another = self.manager.create({"name": "Other invented batch", "exam_ids": [fixtures.EXAM_B],
                                       "models": ["synthetic"], "grader_model": "synthetic-grader"})
        self.enable()
        self.assertEqual(another, self.manager.get(another["id"]))

    def test_creation_can_explicitly_opt_in_and_enable_rejects_other_payloads(self):
        created = self.manager.create({"name": "Explicit invented policy", "exam_ids": [fixtures.EXAM_B],
                                       "models": ["synthetic"], "grader_model": "synthetic-grader",
                                       "reference_policy": "solution_pdf",
                                       "solver_retry_policy": CONTINUOUS_SOLVER_RETRY_POLICY})
        self.assertEqual(CONTINUOUS_SOLVER_RETRY_POLICY, created["solver_retry_policy"])
        before = deepcopy(self.record)
        for value in ("bounded", "unlimited", None):
            with self.subTest(value=value), self.assertRaises(HarnessError):
                self.manager.enable_continuous_solving({"batch_id": self.batch["id"], "solver_retry_policy": value})
        self.assertEqual(before, self.record)

    def test_nonofficial_reference_policy_cannot_enable_continuous_solving(self):
        other = self.manager.create({"name": "Invented nonofficial", "exam_ids": [fixtures.EXAM_B],
                                     "models": ["synthetic"], "grader_model": "synthetic-grader"})
        with self.assertRaises(HarnessError):
            self.manager.enable_continuous_solving({"batch_id": other["id"],
                                                   "solver_retry_policy": CONTINUOUS_SOLVER_RETRY_POLICY})
        self.assertEqual(other, self.manager.get(other["id"]))
        with self.assertRaises(HarnessError):
            self.manager.create({"name": "Wrong reference", "exam_ids": [fixtures.EXAM_B],
                                 "models": ["synthetic"], "grader_model": "synthetic-grader",
                                 "solver_retry_policy": CONTINUOUS_SOLVER_RETRY_POLICY})

    def interrupted_solver(self, *, returned_504=False):
        self.enable()
        self.due()
        item = self.manager._records[self.batch["id"]]["items"][0]
        child = deepcopy(self.run)
        child.update(id="run_" + "e" * 32, parent_id=self.run["id"], status="running",
                     created_at=item["_phase_started_at"], retried_part={"question_id": "A"})
        if returned_504:
            child["markdown_results"][0]["error"] = HTTP504
        else:
            child["markdown_results"] = [part for part in child["markdown_results"] if part["question_id"] != "A"]
        self.app.exam_store.runs[child["id"]] = child
        self.app.exam_store._history = lambda: deepcopy(list(self.app.exam_store.runs.values()))
        self.manager.close()
        self.app.jobs.clear()
        with patch("eth_harness.exam_batches._now", return_value=child["created_at"]):
            self.manager = BatchManager(self.app, autostart=False)
        self.addCleanup(self.manager.close)
        return child

    def test_interrupted_cycle_resumes_only_frozen_unreturned_scope(self):
        child = self.interrupted_solver()
        payload = {"batch_id": self.batch["id"], "item_ids": [self.item["id"]]}
        recovered = self.manager.retry_unfinished_solving(payload)
        self.assertEqual(recovered, self.manager.retry_unfinished_solving(payload))
        self.assertEqual({"A": 3, "B": 3, "C": 1}, self.current()["solver_attempt_counts"])
        self.assertEqual(child["id"], self.current()["run_id"])
        self.assertEqual("A", self.current()["retry_question_id"])
        self.assertEqual([], self.current()["attempts"]["solver"][-1]["question_ids"])
        self.due()
        self.finish_solver("ok")
        self.manager.tick()
        self.assertEqual({"A": 4, "B": 3, "C": 1}, self.current()["solver_attempt_counts"])
        self.assertEqual(self.previous["id"], self.app.calls[-1][1]["assessment_id"])

    def test_over_budget_interrupted_solver_with_no_new_result_finishes_from_parent(self):
        self.record["solver_retry_policy"] = CONTINUOUS_SOLVER_RETRY_POLICY
        self.item["solver_attempt_counts"]["A"] = 19
        self.interrupted_solver()
        before = self.current()
        self.manager.set_solver_retry_limit({"batch_id": self.batch["id"], "solver_retry_limit": 4})
        payload = {"batch_id": self.batch["id"], "item_ids": [self.item["id"]]}
        recovered = self.manager.retry_unfinished_solving(payload)
        self.assertEqual(recovered, self.manager.retry_unfinished_solving(payload))
        after = recovered["items"][0]
        self.assertEqual("partial", after["status"])
        self.assertEqual(self.run["id"], after["run_id"])
        self.assertEqual(self.previous["id"], after["assessment_id"])
        self.assertEqual(before["solver_attempt_counts"], after["solver_attempt_counts"])
        self.assertEqual(before["attempts"], after["attempts"])
        self.manager.tick()
        self.assertEqual(2, len(self.app.calls))

    def test_interrupted_cycle_with_returned_504_preserves_attempt_without_retry(self):
        child = self.interrupted_solver(returned_504=True)
        payload = {"batch_id": self.batch["id"], "item_ids": [self.item["id"]]}
        recovered = self.manager.retry_unfinished_solving(payload)
        self.assertEqual(recovered, self.manager.retry_unfinished_solving(payload))
        self.assertEqual("interrupted", self.current()["status"])
        self.assertEqual(child["id"], self.current()["run_id"])
        self.assertEqual({"A": 4, "B": 3, "C": 1}, self.current()["solver_attempt_counts"])
        self.assertEqual(["A"], self.current()["attempts"]["solver"][-1]["question_ids"])
        self.manager.tick()
        self.assertEqual(2, len(self.app.calls))

    def test_successful_and_unattempted_dependency_work_is_never_repeated(self):
        self.run["subquestion_plan"]["questions"][2]["depends_on"] = ["A"]
        self.enable()
        self.assertEqual("partial", self.current()["status"])
        self.assertEqual(1, len(self.app.calls))
        self.assertEqual({"A": 3, "B": 3, "C": 1}, self.current()["solver_attempt_counts"])

    def test_blocked_child_gets_first_attempt_without_resetting_failed_parent(self):
        self.run["subquestion_plan"]["questions"][1]["depends_on"] = ["A"]
        self.run["markdown_results"][1].update(status="failed", api_calls=0, blocked_by=["A"], answers=[], raw_response="")
        self.item["solver_attempt_counts"].pop("B")
        self.enable()
        self.due()
        child = self.finish_solver("ok")
        child["markdown_results"][1].update(status="ok", error=None)
        self.manager.tick()
        self.assertEqual({"A": 4, "B": 1, "C": 1}, self.current()["solver_attempt_counts"])
        self.assertEqual(["A"], [p["question_id"] for kind, p in self.app.calls if kind == "solver_retry"])


if __name__ == "__main__":
    unittest.main()
