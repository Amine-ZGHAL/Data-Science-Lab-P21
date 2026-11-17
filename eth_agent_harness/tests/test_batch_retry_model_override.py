"""One explicit endpoint retry uses invented records and fake jobs only."""
from copy import deepcopy
from datetime import datetime, timezone
import json
import unittest
import uuid

from eth_harness.exam_batches import BatchManager, PYTHON_GRADER_MODEL, _check_solver_pipeline, _solver_summary
from eth_harness.grading_pipeline import MAJORITY_PROMPT_VERSION
from eth_harness.python_solver import QWEN_SOLVER_MODEL
from eth_harness.retry_models import QWEN_FP8_MODEL
from eth_harness.storage import HarnessError
import test_exam_batches as fixtures
import test_python_batches as python_fixtures


class BatchRetryModelOverrideTests(unittest.TestCase):
    create = python_fixtures.PythonBatchTests.create
    finish_python_solver = python_fixtures.PythonBatchTests.finish_python_solver

    def setUp(self):
        python_fixtures.PythonBatchTests.setUp(self)
        self.batch = self.create()
        self.manager.tick()
        self.run = self.finish_python_solver("1")
        fixtures.BatchTests.solver_parts(self.run, {"A": "failed", "B": "ok", "C": "ok"})
        self.run["subquestion_plan"]["policy"] = "markdown-numbered-groups-v1"
        self.run["markdown_question_statuses"] = {"A": "failed", "B": "ok", "C": "ok"}
        for question in self.run["subquestion_plan"]["questions"]:
            question["answer_labels"] = ["a"]
        for part in self.run["markdown_results"]:
            part["solver_request"] = {"status": part["status"], "api_calls": 1,
                                      "usage": {"input_tokens": 10, "output_tokens": 20},
                                      "latency_seconds": 1, "raw_response": fixtures.SECRET,
                                      "python_metrics": {"counts": {"model_calls": 1, "http_attempts": 1,
                                                                    "python_calls": 0, "python_failures": 0}}}
            part["formatting"] = None
        self.record = self.manager._records[self.batch["id"]]
        self.item = self.record["items"][0]
        self.previous = {"id": "assessment_" + "a" * 32, "run_id": self.run["id"],
                         "model": PYTHON_GRADER_MODEL, "status": "complete", "kind": "grading",
                         "prompt_version": MAJORITY_PROMPT_VERSION, "grading_context": {"inventory": []},
                         "cases": [{"reference_images": [fixtures.SECRET], "reference_solution": ""}],
                         "results": [{"reason": fixtures.SECRET}]}
        self.app.assessment_store.assessments[self.previous["id"]] = self.previous
        self.app.continue_exam_assessment = lambda payload: self.app._start("continuation", payload)
        self.item.update(status="partial", job_id=None, run_id=self.run["id"],
                         exam_sha256=self.run["exam_sha256"], assessment_id=self.previous["id"],
                         solver=_solver_summary(self.run), solver_attempt_counts={"A": 5, "B": 1, "C": 1},
                         solver_retry_allowances={"A": 2})
        self.manager._save(self.record)

    def payload(self, **changes):
        return {"batch_id": self.batch["id"], "item_id": self.item["id"], "question_ids": ["A"],
                "request_id": str(uuid.uuid4()), "model_override": QWEN_FP8_MODEL, **changes}

    def authorize(self, payload=None):
        return self.manager.authorize_diagnostic_solving(payload or self.payload())

    def current(self):
        return self.manager.get(self.batch["id"])["items"][0]

    def complete_child(self, *, status="ok", mapping=True, model=QWEN_FP8_MODEL):
        self.manager.tick()
        job_id = self.current()["job_id"]
        child = deepcopy(self.run)
        child.update(id="run_" + uuid.uuid4().hex, parent_id=self.run["id"], retried_part={"question_id": "A"},
                     created_at=datetime.now(timezone.utc).isoformat(), status="ok" if status == "ok" else "truncated",
                     latency_seconds=self.run["latency_seconds"] + 1)
        if mapping:
            child["question_model_overrides"] = {"A": {"solver_model": model, "formatter_model": model}}
        part = child["markdown_results"][0]
        part["status"] = status
        part["solver_request"]["status"] = status
        part["solver_request"]["raw_response"] = "invented changed result"
        child["markdown_question_statuses"]["A"] = status
        if status == "ok":
            child["answers"].append({"id": "A", "answer": "invented answer"})
        self.app.exam_store.runs[child["id"]] = child
        self.app.jobs[job_id].update(status="done", run_id=child["id"])
        return child

    def prepare_failed_fp8(self):
        self.authorize()
        child = self.complete_child(status="failed")
        self.manager.tick()
        self.record = self.manager._records[self.batch["id"]]
        self.item = self.record["items"][0]
        self.app.jobs[self.item["job_id"]]["status"] = "done"
        self.previous = {**deepcopy(self.previous), "id": "assessment_" + "b" * 32, "run_id": child["id"]}
        self.app.assessment_store.assessments[self.previous["id"]] = self.previous
        self.item.update(status="partial", job_id=None, assessment_id=self.previous["id"], _solver_retry=None)
        self.manager._save(self.record)
        self.run = child
        return child

    def test_one_extra_attempt_is_durable_bound_to_model_and_preserves_frozen_state(self):
        payload = self.payload()
        before = deepcopy(self.current())
        source, assessment = deepcopy(self.run), deepcopy(self.previous)
        result = self.authorize(payload)
        item = result["items"][0]
        self.assertEqual(before["solver_attempt_counts"], item["solver_attempt_counts"])
        self.assertEqual({"A": 3}, item["solver_retry_allowances"])
        self.assertEqual(("queued", "A"), (item["status"], item["retry_question_id"]))
        self.assertEqual(source, self.run)
        self.assertEqual(assessment, self.previous)
        self.assertEqual(QWEN_FP8_MODEL, result["solver_retry_requests"][-1]["diagnostic_selection"]["model_override"])
        self.assertEqual(result, self.authorize(payload))
        restarted = BatchManager(self.app, autostart=False)
        self.addCleanup(restarted.close)
        restored = restarted.get(self.batch["id"])
        self.assertEqual(result["items"], restored["items"])
        self.assertEqual(result["solver_retry_requests"], restored["solver_retry_requests"])
        self.assertEqual(restored, restarted.authorize_diagnostic_solving(payload))
        self.manager.tick()
        self.assertEqual({"run_id": self.run["id"], "question_id": "A", "model_override": QWEN_FP8_MODEL,
                          "exam_id": self.run["exam_id"], "model": QWEN_SOLVER_MODEL}, self.app.calls[-1][1])
        self.assertNotIn(fixtures.SECRET, json.dumps(result))

    def test_same_receipt_cannot_change_endpoint_selection_or_authorization_kind(self):
        payload = self.payload()
        self.authorize(payload)
        for changes in ({"model_override": QWEN_SOLVER_MODEL}, {"question_ids": ["B"]}):
            with self.subTest(changes=changes), self.assertRaises(HarnessError):
                self.authorize({**payload, **changes})
        absent = {key: value for key, value in payload.items() if key != "model_override"}
        with self.assertRaises(HarnessError):
            self.authorize(absent)
        with self.assertRaises(HarnessError):
            self.manager.authorize_solver_retries({"batch_id": self.batch["id"], "request_id": payload["request_id"]})

    def test_invalid_endpoint_multiple_targets_and_success_are_rejected_without_mutation(self):
        before = deepcopy(self.record)
        for changes in ({"model_override": "unapproved-model"}, {"model_override": None},
                        {"question_ids": ["A", "B"]}, {"question_ids": ["B"]}):
            with self.subTest(changes=changes), self.assertRaises(HarnessError):
                self.authorize(self.payload(**changes))
        self.assertEqual(before, self.record)
        self.assertEqual(1, len(self.app.calls))

    def test_legacy_python_and_other_base_models_are_not_upgraded(self):
        for changes in ({"python_policy": "qwen-python-persistent-v2"},
                        {"solver_pipeline": "deepseek_python", "models": [PYTHON_GRADER_MODEL]}):
            frozen = deepcopy(self.record)
            self.record.update(changes)
            with self.subTest(changes=changes), self.assertRaises(HarnessError):
                self.authorize()
            self.record.clear()
            self.record.update(frozen)

    def test_descendants_cannot_be_repeated_even_if_also_failed(self):
        self.run["subquestion_plan"]["questions"][1]["depends_on"] = ["A"]
        for status in ("ok", "failed"):
            self.run["markdown_results"][1]["status"] = status
            self.run["markdown_results"][1]["solver_request"]["status"] = status
            with self.subTest(status=status), self.assertRaises(HarnessError):
                self.authorize()
        self.assertEqual([], self.record["solver_retry_requests"])

    def test_success_adds_exact_provenance_and_incrementally_grades_new_answer_only(self):
        self.authorize()
        before, previous = deepcopy(self.run), deepcopy(self.previous)
        child = self.complete_child()
        self.manager.tick()
        item = self.current()
        self.assertEqual({"A": 6, "B": 1, "C": 1}, item["solver_attempt_counts"])
        self.assertEqual(QWEN_SOLVER_MODEL, item["model"])
        self.assertEqual(child["question_model_overrides"], item["solver"]["question_model_overrides"])
        self.assertEqual(before, self.run)
        self.assertEqual(previous, self.previous)
        self.assertEqual(before["markdown_results"][1:], child["markdown_results"][1:])
        self.assertEqual(("continuation", {"run_id": child["id"], "assessment_id": self.previous["id"]}), self.app.calls[-1])
        self.assertEqual(["A"], [payload["question_id"] for kind, payload in self.app.calls if kind == "solver_retry"])
        self.assertNotIn(fixtures.SECRET, json.dumps(self.manager.get(self.batch["id"])))

    def test_failed_extra_attempt_does_not_loop_or_regrade_old_answers(self):
        self.authorize()
        child = self.complete_child(status="failed")
        self.manager.tick()
        self.assertEqual(6, self.current()["solver_attempt_counts"]["A"])
        self.assertEqual(("continuation", {"run_id": child["id"], "assessment_id": self.previous["id"]}), self.app.calls[-1])
        self.assertEqual(1, sum(kind == "solver_retry" for kind, _ in self.app.calls))

    def test_saved_provenance_needs_matching_receipt_and_cannot_expose_arbitrary_metadata(self):
        self.authorize()
        child = self.complete_child()
        _check_solver_pipeline(self.manager._records[self.batch["id"]], child)
        unauthorized = deepcopy(self.manager._records[self.batch["id"]])
        unauthorized["solver_retry_requests"] = []
        with self.assertRaises(HarnessError):
            _check_solver_pipeline(unauthorized, child)
        self.manager.tick()
        stored = deepcopy(self.manager._records[self.batch["id"]])
        for value in ({"solver_model": QWEN_FP8_MODEL, "formatter_model": fixtures.SECRET}, {}, fixtures.SECRET):
            damaged = deepcopy(stored)
            damaged["items"][0]["solver"]["question_model_overrides"]["A"] = value
            with self.subTest(value=value), self.assertRaises(HarnessError):
                BatchManager._validate(damaged, damaged["id"])

    def test_saved_retry_model_and_receipt_must_stay_bound(self):
        self.authorize()
        stored = deepcopy(self.manager._records[self.batch["id"]])
        damaged = deepcopy(stored)
        damaged["items"][0]["_solver_retry"].pop("model_override")
        with self.assertRaises(HarnessError):
            BatchManager._validate(damaged, damaged["id"])
        damaged = deepcopy(stored)
        damaged["solver_retry_requests"][0]["diagnostic_selection"].pop("model_override")
        with self.assertRaises(HarnessError):
            BatchManager._validate(damaged, damaged["id"])

    def test_return_to_base_requires_previously_fp8_failed_target(self):
        with self.assertRaises(HarnessError):
            self.authorize(self.payload(model_override=QWEN_SOLVER_MODEL))
        self.prepare_failed_fp8()
        before = deepcopy(self.record)
        self.run["markdown_results"][0]["status"] = "ok"
        self.run["markdown_results"][0]["solver_request"]["status"] = "ok"
        with self.assertRaises(HarnessError):
            self.authorize(self.payload(model_override=QWEN_SOLVER_MODEL))
        self.assertEqual(before, self.record)

    def test_return_to_base_is_one_extra_attempt_and_preserves_fp8_history(self):
        self.prepare_failed_fp8()
        source, assessment, before = deepcopy(self.run), deepcopy(self.previous), deepcopy(self.current())
        payload = self.payload(model_override=QWEN_SOLVER_MODEL)
        result = self.authorize(payload)
        self.assertEqual(result, self.authorize(payload))
        self.assertEqual(before["solver_attempt_counts"], result["items"][0]["solver_attempt_counts"])
        self.assertEqual({"A": 4}, result["items"][0]["solver_retry_allowances"])
        self.assertEqual([QWEN_FP8_MODEL, QWEN_SOLVER_MODEL],
                         [receipt["diagnostic_selection"]["model_override"] for receipt in result["solver_retry_requests"]])
        restarted = BatchManager(self.app, autostart=False)
        self.addCleanup(restarted.close)
        self.assertEqual(result["items"], restarted.get(self.batch["id"])["items"])
        child = self.complete_child(model=QWEN_SOLVER_MODEL)
        self.assertEqual(QWEN_SOLVER_MODEL, self.app.calls[-1][1]["model_override"])
        self.manager.tick()
        item = self.current()
        self.assertEqual({"A": 7, "B": 1, "C": 1}, item["solver_attempt_counts"])
        self.assertEqual(child["question_model_overrides"], item["solver"]["question_model_overrides"])
        self.assertEqual(source, self.run)
        self.assertEqual(assessment, self.previous)
        self.assertEqual(before["attempts"]["solver"], item["attempts"]["solver"][:-1])
        self.assertEqual(("continuation", {"run_id": child["id"], "assessment_id": self.previous["id"]}), self.app.calls[-1])
        self.assertEqual(2, sum(kind == "solver_retry" for kind, _ in self.app.calls))

    def test_base_provenance_requires_base_receipt_after_original_fp8_receipt(self):
        self.prepare_failed_fp8()
        self.authorize(self.payload(model_override=QWEN_SOLVER_MODEL))
        child = self.complete_child(model=QWEN_SOLVER_MODEL)
        self.manager.tick()
        stored = deepcopy(self.manager._records[self.batch["id"]])
        for receipts in (stored["solver_retry_requests"][:1], stored["solver_retry_requests"][1:],
                         list(reversed(stored["solver_retry_requests"]))):
            damaged = deepcopy(stored)
            damaged["solver_retry_requests"] = receipts
            with self.subTest(receipts=len(receipts)), self.assertRaises(HarnessError):
                BatchManager._validate(damaged, damaged["id"])
        wrong = deepcopy(child)
        wrong["question_model_overrides"]["A"] = {"solver_model": QWEN_FP8_MODEL, "formatter_model": QWEN_SOLVER_MODEL}
        with self.assertRaises(HarnessError):
            _check_solver_pipeline(self.manager._records[self.batch["id"]], wrong)

    def test_returned_child_cannot_omit_authorized_model_or_change_copied_success(self):
        self.authorize()
        child = self.complete_child(mapping=False)
        self.manager.tick()
        self.assertEqual("failed", self.current()["status"])
        self.assertEqual(5, self.current()["solver_attempt_counts"]["A"])
        self.assertFalse(any(kind == "continuation" for kind, _ in self.app.calls))
        child["question_model_overrides"] = {"A": {"solver_model": QWEN_FP8_MODEL,
                                                   "formatter_model": QWEN_FP8_MODEL}}
        child["markdown_results"][1]["solver_request"]["raw_response"] = "changed successful response"
        from eth_harness.exam_batches import _check_retry_model_result
        with self.assertRaises(HarnessError):
            _check_retry_model_result(self.manager._records[self.batch["id"]]["items"][0], self.run, child)

    def test_interrupted_unreturned_group_preserves_override_and_remaining_attempt(self):
        self.assert_unreturned_recovery(QWEN_FP8_MODEL, 5)

    def test_interrupted_base_return_inherits_base_without_new_authorization(self):
        self.prepare_failed_fp8()
        self.assert_unreturned_recovery(QWEN_SOLVER_MODEL, 6)

    def assert_unreturned_recovery(self, model, count):
        payload = self.payload(model_override=model)
        self.authorize(payload)
        child = self.complete_child(status="failed", model=model)
        child["status"] = "running"
        child["markdown_results"] = deepcopy(self.run["markdown_results"][1:])
        self.app.exam_store._history = lambda: deepcopy(list(self.app.exam_store.runs.values()))
        self.manager.close()
        self.app.jobs.clear()
        restarted = BatchManager(self.app, autostart=False)
        self.addCleanup(restarted.close)
        recovered = restarted.retry_unfinished_solving({"batch_id": self.batch["id"], "item_ids": [self.item["id"]]})
        item = recovered["items"][0]
        self.assertEqual(("queued", "A", child["id"]), (item["status"], item["retry_question_id"], item["run_id"]))
        self.assertEqual({"A": count, "B": 1, "C": 1}, item["solver_attempt_counts"])
        self.assertEqual({"A": count - 2}, item["solver_retry_allowances"])
        self.assertEqual(child["question_model_overrides"], item["solver"]["question_model_overrides"])
        self.assertEqual(recovered, restarted.retry_unfinished_solving({"batch_id": self.batch["id"],
                                                                     "item_ids": [self.item["id"]]}))
        restarted.tick()
        self.assertNotIn("model_override", self.app.calls[-1][1])
        self.assertEqual(child["id"], self.app.calls[-1][1]["run_id"])
        self.assertEqual(self.previous["id"], restarted._records[self.batch["id"]]["items"][0]["_solver_retry"]["assessment_id"])


if __name__ == "__main__":
    unittest.main()
