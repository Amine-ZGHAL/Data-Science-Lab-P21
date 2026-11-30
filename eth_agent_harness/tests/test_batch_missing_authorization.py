"""Explicitly scoped missing-work continuation with invented in-memory records."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
import uuid

from eth_harness.exam_batches import BatchManager, _solver_summary
from eth_harness.solver_retry_policy import unattempted_retry_candidates
from eth_harness.storage import HarnessError
from test_exam_batches import App, EXAM_A, SECRET
import test_exam_batches as fixtures


class BatchMissingAuthorizationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.app = App(Path(self.temp.name).resolve())
        self.manager = BatchManager(self.app, autostart=False)
        self.addCleanup(self.manager.close)
        self.batch = self.manager.create({"name": "Invented missing groups", "exam_ids": [EXAM_A],
                                          "models": ["synthetic"], "grader_model": "synthetic-grader",
                                          "grading_retry_policy": "until_graded", "reference_policy": "solution_pdf"})
        self.record = self.manager._records[self.batch["id"]]
        self.item = self.record["items"][0]
        self.manager.tick()
        self.run = self.app.finish_solver("1")
        fixtures.BatchTests.solver_parts(self.run, {"saved": "ok", "A": "ok", "B": "ok", "C": "ok"})
        self.run["markdown_results"] = self.run["markdown_results"][:1]
        self.run["answers"] = self.run["answers"][:1]
        self.run["status"] = "truncated"
        self.previous = {"id": "assessment_" + "a" * 32, "run_id": self.run["id"],
                         "model": "synthetic-grader", "status": "complete", "kind": "grading"}
        self.app.assessment_store.assessments[self.previous["id"]] = self.previous
        self.item.update(status="partial", job_id=None, run_id=self.run["id"],
                         exam_sha256=self.run["exam_sha256"], solver=_solver_summary(self.run),
                         solver_attempt_counts={"saved": 1}, assessment_id=self.previous["id"],
                         grading_attempt_counts={"saved": 1})
        self.manager._save(self.record)
        self.app.continue_exam_assessment = lambda payload: self.app._start("continuation", payload)
        self.request_id = str(uuid.uuid4())

    def payload(self, **extra):
        return {"batch_id": self.batch["id"], "item_id": self.item["id"],
                "question_ids": ["A", "B", "C"], "request_id": self.request_id, **extra}

    def authorize(self, **extra):
        return self.manager.authorize_missing_solving(self.payload(**extra))

    def current(self):
        return self.manager.get(self.batch["id"])["items"][0]

    def assert_rejected_unchanged(self, **extra):
        before = deepcopy(self.manager._records[self.batch["id"]])
        calls = deepcopy(self.app.calls)
        with self.assertRaises(HarnessError):
            self.authorize(**extra)
        self.assertEqual(before, self.manager._records[self.batch["id"]])
        self.assertEqual(calls, self.app.calls)

    def finish_target(self, job_id, status="ok"):
        job = self.app.jobs[job_id]
        parent = self.app.exam_store.run(job["run_id"])
        child = self.app.finish_solver(job_id)
        identifier = child["id"]
        child.update(deepcopy(parent))
        child.update(id=identifier, parent_id=parent["id"], latency_seconds=parent["latency_seconds"] + 1)
        target = job["question_id"]
        child["markdown_results"].append({"question_id": target, "status": status,
                                          "blocked_by": [], "api_calls": 1, "latency_seconds": 1,
                                          "usage": {"input_tokens": 1, "output_tokens": 1},
                                          "error": None if status == "ok" else "API connection failed; no retry was attempted."})
        if status == "ok":
            child["answers"].append({"id": target, "answer": SECRET})
        child["status"] = "ok" if len(child["answers"]) == 4 else "truncated"
        return child

    def test_authorization_is_scoped_durable_idempotent_and_content_free(self):
        before = deepcopy(self.current())
        result = self.authorize()
        item = result["items"][0]
        self.assertEqual("queued", item["status"])
        self.assertEqual("A", item["retry_question_id"])
        self.assertEqual(before["solver_attempt_counts"], item["solver_attempt_counts"])
        self.assertEqual(before["grading_attempt_counts"], item["grading_attempt_counts"])
        self.assertEqual(before["assessment_id"], item["assessment_id"])
        self.assertEqual({}, item["solver_retry_allowances"])
        self.assertNotIn(SECRET, json.dumps(result))
        self.assertEqual(result, self.authorize())
        loaded = BatchManager(self.app, autostart=False)
        self.addCleanup(loaded.close)
        self.assertEqual(item, loaded.get(self.batch["id"])["items"][0])

    def test_each_missing_group_runs_once_then_continues_original_assessment(self):
        saved = deepcopy(self.run["answers"][0])
        self.authorize()
        self.manager.tick()
        for job_id, target in (("2", "A"), ("3", "B"), ("4", "C")):
            self.assertEqual(target, self.app.jobs[job_id]["question_id"])
            child = self.finish_target(job_id)
            self.assertEqual(saved, child["answers"][0])
            self.manager.tick()
        item = self.current()
        self.assertEqual({"saved": 1, "A": 1, "B": 1, "C": 1}, item["solver_attempt_counts"])
        self.assertEqual({"saved": 1}, item["grading_attempt_counts"])
        self.assertEqual("grading", item["status"])
        self.assertEqual(("continuation", {"run_id": child["id"], "assessment_id": self.previous["id"]}), self.app.calls[-1])
        self.assertEqual(self.previous, self.app.assessment_store.assessments[self.previous["id"]])
        self.authorize()
        self.assertEqual(3, len([kind for kind, _ in self.app.calls if kind == "solver_retry"]))

    def test_failed_first_attempt_is_not_repeated_and_other_selected_groups_continue(self):
        self.authorize()
        self.manager.tick()
        self.finish_target("2", status="failed")
        self.manager.tick()
        self.assertEqual("B", self.app.jobs["3"]["question_id"])
        self.finish_target("3")
        self.manager.tick()
        self.finish_target("4")
        self.manager.tick()
        self.assertEqual("continuation", self.app.calls[-1][0])
        self.assertEqual(["A", "B", "C"], [payload["question_id"] for kind, payload in self.app.calls if kind == "solver_retry"])
        self.assertEqual(1, self.current()["solver_attempt_counts"]["A"])

    def test_scope_does_not_include_other_missing_groups(self):
        self.authorize(question_ids=["B"])
        self.manager.tick()
        self.finish_target("2")
        self.manager.tick()
        self.assertEqual(["B"], [payload["question_id"] for kind, payload in self.app.calls if kind == "solver_retry"])
        self.assertEqual({"saved": 1, "B": 1}, self.current()["solver_attempt_counts"])
        self.assertEqual("continuation", self.app.calls[-1][0])

    def test_saved_success_failure_504_unknown_pending_or_omitted_result_are_rejected(self):
        original = deepcopy(self.run["markdown_results"])
        for status, error in (("ok", None), ("failed", "API request failed (HTTP 504); no retry was attempted."),
                              ("failed", SECRET), ("pending", None), ("truncated", None)):
            with self.subTest(status=status, error=error):
                self.run["markdown_results"] = original + [{"question_id": "A", "status": status, "error": error,
                                                            "api_calls": 0, "answers": []}]
                self.assert_rejected_unchanged()
        self.run["markdown_results"] = original
        self.assert_rejected_unchanged(question_ids=["saved"])

    def test_answer_without_result_is_not_unattempted(self):
        self.run["answers"].append({"id": "A", "answer": SECRET})
        self.assert_rejected_unchanged()

    def test_nested_answer_without_result_is_not_unattempted(self):
        self.run["subquestion_plan"]["questions"][1]["answer_labels"] = ["a", "b"]
        self.run["answers"].append({"id": "A_part_2", "answer": SECRET})
        self.assert_rejected_unchanged()

    def test_recorded_attempt_without_result_is_not_unattempted(self):
        self.item["solver_attempt_counts"]["A"] = 1
        self.assert_rejected_unchanged()

    def test_dependency_closure_must_stay_within_explicit_selection(self):
        self.run["subquestion_plan"]["questions"][2]["depends_on"] = ["A"]
        self.assert_rejected_unchanged(question_ids=["A"])
        self.assert_rejected_unchanged(question_ids=["B"])
        result = self.authorize(question_ids=["A", "B"])
        self.assertEqual("A", result["items"][0]["retry_question_id"])
        self.assertEqual(["A", "B"], self.manager._records[self.batch["id"]]["items"][0]["_retry_affected"])

    def test_successful_or_failed_descendant_cannot_be_replaced(self):
        self.run["subquestion_plan"]["questions"][0]["depends_on"] = ["A"]
        self.assert_rejected_unchanged()

    def test_diamond_with_another_missing_root_is_rejected_atomically(self):
        self.run["subquestion_plan"]["questions"][3]["depends_on"] = ["A", "B"]
        self.assert_rejected_unchanged()

    def test_independent_group_does_not_partially_authorize_a_bad_diamond(self):
        self.run["subquestion_plan"]["questions"].insert(1, {"id": "D", "depends_on": []})
        self.run["subquestion_plan"]["questions"][4]["depends_on"] = ["A", "B"]
        self.assert_rejected_unchanged(question_ids=["D", "A", "B", "C"])

    def test_missing_chain_and_independent_root_are_safe(self):
        self.run["subquestion_plan"]["questions"][2]["depends_on"] = ["A"]
        self.run["subquestion_plan"]["questions"][3]["depends_on"] = ["B"]
        self.run["subquestion_plan"]["questions"].append({"id": "D", "depends_on": []})
        self.authorize(question_ids=["A", "B", "C", "D"])
        item = self.manager._records[self.batch["id"]]["items"][0]
        self.assertEqual("A", item["retry_question_id"])
        self.assertEqual(["A", "B", "C"], item["_retry_affected"])

    def test_queue_rechecks_prerequisites_of_every_missing_descendant(self):
        self.run["subquestion_plan"]["questions"][3]["depends_on"] = ["A", "B"]
        item = deepcopy(self.item)
        item["_solver_retry"] = {"request_id": self.request_id, "remaining": ["A", "B", "C"],
                                  "ceilings": {"A": 1, "B": 1, "C": 1}, "assessment_id": self.previous["id"]}
        self.assertFalse(self.manager._queue_solver_retry(item, self.run))
        self.assertEqual("partial", item["status"])

    def test_successful_prerequisite_is_reused_without_scheduling_it(self):
        self.run["subquestion_plan"]["questions"][1]["depends_on"] = ["saved"]
        self.authorize(question_ids=["A"])
        self.assertEqual(["A"], self.manager._records[self.batch["id"]]["items"][0]["_retry_affected"])

    def test_active_entry_and_source_run_conflict_are_rejected(self):
        self.item["status"] = "grading"
        self.assert_rejected_unchanged()
        self.item["status"] = "partial"
        self.app.jobs["foreign"] = {"status": "running", "source_run_id": self.run["id"]}
        self.assert_rejected_unchanged()

    def test_running_mismatched_or_preflight_invalid_checkpoint_is_rejected(self):
        self.run["status"] = "running"
        self.assert_rejected_unchanged()
        self.run["status"] = "truncated"
        self.run["exam_sha256"] = "b" * 64
        self.assert_rejected_unchanged()
        self.run["exam_sha256"] = self.item["exam_sha256"]
        self.run["markdown_preflight_error"] = SECRET
        self.assert_rejected_unchanged()

    def test_missing_running_or_mismatched_assessment_is_rejected(self):
        self.item["assessment_id"] = None
        self.assert_rejected_unchanged()
        self.item["assessment_id"] = self.previous["id"]
        self.previous["status"] = "running"
        self.assert_rejected_unchanged()
        self.previous["status"] = "complete"
        self.previous["run_id"] = "run_" + "b" * 32
        self.assert_rejected_unchanged()

    def test_invalid_payload_and_unknown_item_do_not_mutate(self):
        for extra in ({"question_ids": []}, {"question_ids": ["A", "A"]}, {"question_ids": ["absent"]},
                      {"question_ids": "A"}, {"request_id": "invalid"}, {"item_id": "other"}, {"force": True}):
            with self.subTest(extra=extra):
                self.assert_rejected_unchanged(**extra)

    def test_new_request_does_not_overwrite_in_progress_authorization(self):
        self.authorize()
        self.assert_rejected_unchanged(request_id=str(uuid.uuid4()))

    def test_non504_authorization_still_excludes_unattempted_groups(self):
        result = self.manager.authorize_solver_retries({"batch_id": self.batch["id"], "request_id": self.request_id})
        self.assertEqual([], result["solver_retry_requests"][0]["item_ids"])
        self.assertEqual("partial", result["items"][0]["status"])

    def test_candidates_reveal_only_operational_ids(self):
        rows = unattempted_retry_candidates(self.run)
        self.assertEqual(["A", "B", "C"], [row["question_id"] for row in rows])
        self.assertNotIn(SECRET, json.dumps(rows))

    def empty_candidate_placeholders(self):
        from eth_harness.answer_selection import outcome_request
        from eth_harness.markdown_subquestion_runs import _pending_format
        from test_unattempted_solver_structure import empty_selection_run
        template = empty_selection_run()
        self.run.update(answer_selection=deepcopy(template["answer_selection"]), answer_selection_results={})
        self.record["answer_selection"] = deepcopy(template["answer_selection"])
        for question in self.run["subquestion_plan"]["questions"][1:]:
            question.update(parent_id="md_2", problem="2", subproblem="2.1")
            checkpoint = deepcopy(template["answer_selection_results"]["md_2_q_1"])
            checkpoint["judge_model"] = self.run["model"]
            self.run["answer_selection_results"][question["id"]] = checkpoint
            self.run["markdown_results"].append(_pending_format(question, outcome_request(checkpoint), []))
        self.item["solver"] = _solver_summary(self.run)
        self.manager._save(self.record)

    def test_empty_candidate_placeholders_run_once_and_keep_saved_answers_grades(self):
        from test_answer_selection import request
        self.empty_candidate_placeholders()
        original = deepcopy(self.run)
        old_grades = deepcopy(self.previous)
        self.authorize()
        accepted = self.current()
        self.assertEqual(accepted, self.authorize()["items"][0])
        self.manager.tick()
        for job_id, target in (("2", "A"), ("3", "B"), ("4", "C")):
            child = self.finish_target(job_id)
            child["markdown_results"] = [part for part in child["markdown_results"]
                if part["question_id"] != target or part["api_calls"] > 0]
            checkpoint = child["answer_selection_results"][target]
            checkpoint["candidates"][0]["attempts"].append(request())
            checkpoint.update(selected_candidate=1, selection_method="sole_candidate")
            self.manager.tick()
        self.assertEqual({"saved": 1, "A": 1, "B": 1, "C": 1}, self.current()["solver_attempt_counts"])
        self.assertEqual({"saved": 1}, self.current()["grading_attempt_counts"])
        self.assertEqual(self.run, original)
        self.assertEqual(self.previous, old_grades)
        self.assertEqual(("continuation", {"run_id": child["id"], "assessment_id": self.previous["id"]}), self.app.calls[-1])
        self.authorize()
        self.assertEqual(["A", "B", "C"], [payload["question_id"] for kind, payload in self.app.calls if kind == "solver_retry"])

    def test_empty_candidate_placeholder_still_requires_zero_counts_and_idle_scope(self):
        self.empty_candidate_placeholders()
        self.item["solver_attempt_counts"]["A"] = 1
        self.assert_rejected_unchanged()
        self.item["solver_attempt_counts"].pop("A")
        self.app.jobs["foreign"] = {"status": "running", "source_run_id": self.run["id"]}
        self.assert_rejected_unchanged()


if __name__ == "__main__":
    unittest.main()
