"""Preparation recovery uses synthetic source metadata and fake workers only."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eth_harness.exam_batches import BatchManager, CONTINUOUS_SOLVER_RETRY_POLICY
from eth_harness.storage import HarnessError
import test_exam_batches as fixtures


HTTP504 = "API request failed (HTTP 504); no retry was attempted."
CONNECTION = "API connection failed; no retry was attempted."


def request(error=CONNECTION, *, status="failed"):
    return {"status": status, "error": error, "raw_response": fixtures.SECRET,
            "source": "model", "api_calls": 1, "usage": {"input_tokens": 2, "output_tokens": 3},
            "latency_seconds": 2, "finish_reason": None, "response_diagnostics": None}


class App(fixtures.App):
    def retry_exam_preparation(self, payload):
        parent = self.exam_store.run(payload["run_id"])
        return self._start("preparation", {**payload, "exam_id": parent["exam_id"], "model": parent["model"]})


class PreparationRetryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.app = App(Path(temporary.name).resolve())
        self.app.exam_store._history = lambda: [deepcopy(run) for run in self.app.exam_store.runs.values()]
        self.manager = BatchManager(self.app, autostart=False)
        self.addCleanup(self.manager.close)
        self.batch = self.manager.create({"name": "Invented preparation", "exam_ids": [fixtures.EXAM_A],
            "models": ["synthetic-model"], "grader_model": "synthetic-grader", "reference_policy": "solution_pdf"})
        self.record = self.manager._records[self.batch["id"]]
        self.item = self.record["items"][0]
        self.run = {"id": "run_" + "1" * 32, "exam_id": fixtures.EXAM_A,
            "exam_filename": "Invented.md", "exam_sha256": "a" * 64, "exam_markdown": fixtures.SECRET,
            "model": "synthetic-model", "status": "failed", "error": CONNECTION, "budget": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "execution_mode": "markdown_subquestions", "solver_input_policy": self.record["solver_input_policy"],
            "answer_formatting_policy": "verbatim-answer-format-v1", "formatter_model": "synthetic-formatter",
            "markdown_split": None, "subquestion_plan": None, "question_preparation": request(),
            "subquestion_preparation": None, "answers": [], "markdown_results": [], "raw_response": "",
            "usage": {"input_tokens": 2, "output_tokens": 3}, "api_calls": 1, "latency_seconds": 2,
            "grading": {"items": [], "finalized": False, "summary": {}}, "grade_history": []}
        self.app.exam_store.runs[self.run["id"]] = self.run
        self.item.update(run_id=self.run["id"], exam_sha256=self.run["exam_sha256"], status="failed",
                         started_at=self.run["created_at"], finished_at=self.run["created_at"])
        self.manager._record_solver_attempt(self.item, self.run)
        self.manager._save(self.record)

    def current(self):
        return self.manager._records[self.batch["id"]]["items"][0]

    def enable(self):
        return self.manager.enable_continuous_solving({"batch_id": self.batch["id"],
                                                     "solver_retry_policy": CONTINUOUS_SOLVER_RETRY_POLICY})

    def due(self):
        with patch("eth_harness.exam_batches._now", return_value=self.current()["retry_not_before"]):
            self.manager.tick()

    def child(self, *, solved=False, error=CONNECTION):
        item = self.current()
        parent = self.app.exam_store.run(item["run_id"])
        run = deepcopy(parent)
        run.update(id="run_" + format(100 + len(self.app.calls), "032x"),
                   preparation_parent_id=parent["id"], created_at=item["_phase_started_at"],
                   latency_seconds=1.5, error=error)
        field = "subquestion_preparation" if parent["markdown_split"] is not None else "question_preparation"
        run[field] = request(error)
        if solved:
            run.update(status="ok", error=None, markdown_split=parent["markdown_split"] or {"questions": []},
                subquestion_plan={"policy": "markdown-numbered-groups-v1", "questions": [{"id": "A", "depends_on": []}]},
                solver_questions={"questions": [{"question_id": "A", "question": fixtures.SECRET}]},
                markdown_question_statuses={"A": "ok"}, answers=[{"id": "A", "answer": fixtures.SECRET}],
                markdown_results=[{"question_id": "A", "status": "ok", "api_calls": 1,
                                   "usage": {"input_tokens": 4, "output_tokens": 5}}],
                api_calls=2, usage={"input_tokens": 6, "output_tokens": 8})
        self.app.exam_store.runs[run["id"]] = run
        self.app.jobs[item["job_id"]].update(status="done", run_id=run["id"])
        return run

    def test_bounded_campaign_is_unchanged_and_opt_in_is_idempotent(self):
        before = deepcopy(self.current())
        self.manager.tick()
        self.assertEqual(self.app.calls, [])
        accepted = self.enable()
        self.assertEqual(accepted, self.enable())
        item = self.current()
        self.assertEqual((item["status"], item["retry_phase"], item["retry_question_id"]),
                         ("queued", "preparation", None))
        self.assertEqual(item["attempts"], before["attempts"])
        self.assertEqual(item["solver_attempt_counts"], {})
        self.assertEqual(item["solver_retry_allowances"], {})
        self.assertEqual(accepted["reference_policy"], "solution_pdf")
        self.assertNotIn(fixtures.SECRET, json.dumps(accepted))
        self.manager.tick()
        self.assertEqual(self.app.calls, [])
        self.due()
        self.assertEqual(self.app.calls, [("preparation", {"run_id": self.run["id"],
            "exam_id": fixtures.EXAM_A, "model": "synthetic-model"})])

    def test_transient_failures_repeat_with_backoff_without_resetting_history(self):
        original = deepcopy(self.run)
        self.enable()
        self.due()
        child = self.child()
        self.manager.tick()
        item = self.current()
        self.assertEqual((item["status"], item["retry_phase"]), ("queued", "preparation"))
        self.assertEqual(item["run_id"], child["id"])
        self.assertEqual([attempt["run_id"] for attempt in item["attempts"]["solver"]], [original["id"], child["id"]])
        self.assertEqual(item["attempts"]["solver"][-1]["latency_seconds"], 1.5)
        self.assertEqual(item["solver"]["api_calls"], 2)
        self.assertEqual(item["solver"]["usage"], {"input_tokens": 4, "output_tokens": 6})
        self.assertEqual(item["solver_attempt_counts"], {})
        self.assertEqual(self.app.exam_store.runs[original["id"]], original)
        self.manager.tick()
        self.assertEqual(len(self.app.calls), 1)

    def test_initial_preparation_failure_automatically_enters_backoff(self):
        self.record["solver_retry_policy"] = CONTINUOUS_SOLVER_RETRY_POLICY
        self.item.update(status="solving", run_id=None, solver=None,
                         attempts={"solver": [], "grading": []})
        self.manager._finish(self.record, self.item, {"run_id": self.run["id"]})
        self.manager._save(self.record)
        self.assertEqual((self.item["status"], self.item["retry_phase"]), ("queued", "preparation"))
        self.assertEqual(len(self.item["attempts"]["solver"]), 1)
        self.assertEqual(self.item["solver_attempt_counts"], {})
        self.assertEqual(self.app.calls, [])

    def test_model_invalid_plan_retries_and_preserves_valid_coarse_split(self):
        self.run.update(markdown_split={"questions": [{"id": "synthetic-parent"}]},
                        subquestion_preparation=request(fixtures.SECRET, status="invalid_output"))
        self.enable()
        self.due()
        child = self.child()
        child["subquestion_preparation"] = request(fixtures.SECRET, status="invalid_output")
        self.manager.tick()
        self.assertEqual(self.current()["retry_phase"], "preparation")
        self.assertEqual(child["markdown_split"], self.run["markdown_split"])

    def test_confirmed_504_is_attention_without_retry(self):
        self.run["question_preparation"] = request(HTTP504)
        self.enable()
        self.assertEqual(self.current()["status"], "failed")
        self.assertIn("HTTP 504", self.current()["error"])
        before = deepcopy(self.current())
        self.enable()
        self.manager.tick()
        self.assertEqual(self.current(), before)
        self.assertEqual(self.app.calls, [])

    def test_invalid_diagram_inputs_are_actionable_and_never_spin(self):
        self.run.update(markdown_preflight_error=fixtures.SECRET,
                        subquestion_plan={"policy": "markdown-numbered-groups-v1", "questions": [{"id": "A"}]})
        self.enable()
        self.assertEqual(self.current()["status"], "failed")
        self.assertIn("Repair the linked image inputs", self.current()["error"])
        self.assertEqual(self.app.calls, [])
        self.assertNotIn(fixtures.SECRET, self.current()["error"])

    def test_v3_source_boundary_attention_does_not_claim_missing_images(self):
        self.run.update(markdown_preflight_error=fixtures.SECRET,
                        subquestion_plan={"policy": "markdown-numbered-groups-diagrams-v3",
                            "questions": [{"id": "A"}],
                            "source_selection": {"status": "blocked"},
                            "diagram_coverage": {"status": "blocked"}})
        self.enable()
        self.assertEqual(self.current()["status"], "failed")
        self.assertIn("Question and solution boundaries", self.current()["error"])
        self.assertNotIn("linked image", self.current()["error"])
        self.assertNotIn(fixtures.SECRET, self.current()["error"])
        before = deepcopy(self.current())
        self.enable()
        self.manager.tick()
        self.assertEqual(before, self.current())
        self.assertEqual(self.app.calls, [])

    def test_v3_unmapped_description_reports_mapping_attention(self):
        self.run.update(markdown_preflight_error=fixtures.SECRET,
                        subquestion_plan={"policy": "markdown-numbered-groups-diagrams-v3",
                            "questions": [{"id": "A"}],
                            "source_selection": {"status": "complete"},
                            "diagram_coverage": {"status": "blocked"}})
        self.enable()
        self.assertIn("Diagram mappings need review", self.current()["error"])
        self.assertEqual(self.app.calls, [])

    def test_source_review_without_a_plan_is_not_an_automatic_retry(self):
        self.run.update(markdown_preflight_error=fixtures.SECRET,
                        markdown_source_review={"code": "source_boundaries_need_review",
                            "source_selection": {"status": "blocked"}, "target_ranges": []})
        self.enable()
        self.assertEqual(self.current()["status"], "failed")
        self.assertIsNone(self.current()["retry_phase"])
        self.assertIn("Question and solution boundaries", self.current()["error"])
        self.assertEqual(self.app.calls, [])

    def test_successful_preparation_and_solving_continue_to_official_grading(self):
        self.enable()
        self.due()
        child = self.child(solved=True)
        self.manager.tick()
        item = self.current()
        self.assertEqual(item["status"], "grading")
        self.assertEqual(item["run_id"], child["id"])
        self.assertEqual(item["solver_attempt_counts"], {"A": 1})
        self.assertEqual(self.app.calls[-1], ("grader", {"run_id": child["id"],
            "model": "synthetic-grader", "solution_pdf": True}))

    def test_source_or_saved_split_change_is_rejected_before_adoption(self):
        for field, value in (("exam_sha256", "b" * 64), ("budget", 4096),
                             ("markdown_split", {"questions": [{"id": "changed"}]})):
            with self.subTest(field=field):
                self.run["markdown_split"] = {"questions": [{"id": "original"}]}
                child = deepcopy(self.run)
                child.update(id="run_" + "2" * 32, preparation_parent_id=self.run["id"])
                child[field] = value
                with self.assertRaises(HarnessError):
                    self.manager._check_preparation_child(self.run, child)

    def test_saved_solver_work_cannot_be_restarted_as_preparation(self):
        for field, value in (("answers", [{"id": "A"}]), ("markdown_results", [{"question_id": "A"}]),
                             ("answer_selection_results", {"A": {}}),
                             ("subquestion_plan", {"policy": "markdown-numbered-groups-v1", "questions": []})):
            with self.subTest(field=field):
                run = deepcopy(self.run)
                run[field] = value
                self.assertIsNone(self.manager._queue_preparation_retry(self.record, self.item, run))
                self.assertEqual(self.app.calls, [])

    def test_preparation_phase_is_persisted_and_queued_restart_is_safe(self):
        self.enable()
        before = deepcopy(self.current())
        loaded = BatchManager(self.app, autostart=False)
        self.addCleanup(loaded.close)
        self.assertEqual(loaded.get(self.batch["id"])["items"][0]["retry_phase"], "preparation")
        self.assertEqual(loaded._records[self.batch["id"]]["items"][0], before)
        self.assertEqual(self.app.calls, [])

    def recover_child(self, *, solved):
        self.enable()
        self.due()
        child = self.child(solved=solved)
        later = (datetime.fromisoformat(child["created_at"]) + timedelta(seconds=1)).isoformat()
        with patch("eth_harness.exam_batches._now", return_value=later):
            loaded = BatchManager(self.app, autostart=False)
            self.addCleanup(loaded.close)
            result = loaded.retry_unfinished_solving({"batch_id": self.batch["id"], "item_ids": [self.item["id"]]})
            self.assertEqual(result, loaded.retry_unfinished_solving({"batch_id": self.batch["id"], "item_ids": [self.item["id"]]}))
        return result["items"][0], child

    def test_finished_preparation_child_is_adopted_once_after_restart(self):
        item, child = self.recover_child(solved=False)
        self.assertEqual((item["status"], item["retry_phase"]), ("queued", "preparation"))
        self.assertEqual(item["run_id"], child["id"])
        self.assertEqual(len(item["attempts"]["solver"]), 2)
        self.assertEqual(item["solver_attempt_counts"], {})

    def test_preparation_child_with_saved_answers_recovers_without_resolving_them(self):
        item, child = self.recover_child(solved=True)
        self.assertEqual(item["status"], "queued_grading")
        self.assertEqual(item["run_id"], child["id"])
        self.assertEqual(item["solver_attempt_counts"], {"A": 1})
        self.assertEqual(len(self.app.calls), 1)

    def test_interrupted_preparation_without_returned_outcome_needs_attention(self):
        self.enable()
        self.due()
        child = self.child()
        child["status"] = "running"
        later = (datetime.fromisoformat(child["created_at"]) + timedelta(seconds=1)).isoformat()
        with patch("eth_harness.exam_batches._now", return_value=later):
            loaded = BatchManager(self.app, autostart=False)
            self.addCleanup(loaded.close)
            before = deepcopy(loaded._records[self.batch["id"]])
            with self.assertRaisesRegex(HarnessError, "not an empty saved checkpoint"):
                loaded.retry_unfinished_solving({"batch_id": self.batch["id"], "item_ids": [self.item["id"]]})
            self.assertEqual(loaded._records[self.batch["id"]], before)
        self.assertEqual(len(self.app.calls), 1)

    def pending_child(self):
        child = self.child()
        child.update(status="running", error=None, api_calls=0, latency_seconds=0,
                     usage={"input_tokens": 0, "output_tokens": 0},
                     markdown_split=None, question_preparation=None, structuring_model=None,
                     subquestion_preparation=None, subquestion_structuring_model=None,
                     preparation_image_inventory=[])
        return child

    def restart_and_recover(self, child):
        later = (datetime.fromisoformat(child["created_at"]) + timedelta(seconds=1)).isoformat()
        with patch("eth_harness.exam_batches._now", return_value=later):
            loaded = BatchManager(self.app, autostart=False)
            self.addCleanup(loaded.close)
            payload = {"batch_id": self.batch["id"], "item_ids": [self.item["id"]]}
            result = loaded.retry_unfinished_solving(payload)
            self.assertEqual(result, loaded.retry_unfinished_solving(payload))
        return loaded, result

    def test_pristine_interrupted_preparation_requeues_parent_without_new_attempts(self):
        self.run.update(markdown_split={"questions": [{"id": "original"}]},
                        subquestion_preparation=request(), preparation_image_inventory=[],
                        requested_subquestion_policy="markdown-numbered-groups-diagrams-v2")
        self.enable()
        self.due()
        before = deepcopy(self.current())
        child = self.pending_child()
        frozen = deepcopy(self.app.exam_store.runs)
        loaded, result = self.restart_and_recover(child)
        item = result["items"][0]
        self.assertEqual((item["status"], item["retry_phase"]), ("queued", "preparation"))
        self.assertEqual(item["run_id"], self.run["id"])
        for field in ("attempts", "solver_attempt_counts", "grading_attempt_counts", "solver", "solver_retry_allowances"):
            self.assertEqual(item[field], before[field])
        self.assertEqual(self.app.exam_store.runs, frozen)
        receipt = loaded._records[self.batch["id"]]["items"][0]["_solver_recovery_receipts"][-1]
        self.assertEqual(receipt["run_id"], child["id"])
        # A second interruption has a new receipt but still adds no invented calls.
        self.manager = loaded
        self.due()
        next_child = self.pending_child()
        _, again = self.restart_and_recover(next_child)
        self.assertEqual(again["items"][0]["attempts"], before["attempts"])
        self.assertEqual(again["items"][0]["run_id"], self.run["id"])
        self.assertEqual(len(self.app.calls), 2)

    def test_pending_preparation_recovery_rejects_ambiguity_and_child_active_conflict(self):
        self.enable()
        self.due()
        child = self.pending_child()
        later = (datetime.fromisoformat(child["created_at"]) + timedelta(seconds=1)).isoformat()
        with patch("eth_harness.exam_batches._now", return_value=later):
            loaded = BatchManager(self.app, autostart=False)
            self.addCleanup(loaded.close)
        payload = {"batch_id": self.batch["id"], "item_ids": [self.item["id"]]}
        before = deepcopy(loaded._records[self.batch["id"]])
        duplicate = deepcopy(child)
        duplicate["id"] = "run_" + "e" * 32
        self.app.exam_store.runs[duplicate["id"]] = duplicate
        with self.assertRaisesRegex(HarnessError, "No unique saved"):
            loaded.retry_unfinished_solving(payload)
        del self.app.exam_store.runs[duplicate["id"]]
        self.app.jobs["foreign"] = {"id": "foreign", "status": "running", "exam_id": fixtures.EXAM_B,
                                    "model": "other-model", "source_run_id": child["id"]}
        with self.assertRaisesRegex(HarnessError, "Stop the active"):
            loaded.retry_unfinished_solving(payload)
        self.assertEqual(loaded._records[self.batch["id"]], before)

    def test_pristine_deepseek_python_selection_checkpoint_recovers_without_finished_summary(self):
        from eth_harness.answer_selection import validate_selection_config
        from eth_harness.exam_batches import PYTHON_GRADER_MODEL, _check_solver_pipeline
        from eth_harness.python_exam import DEFAULT_SETTINGS
        from eth_harness.python_solver import DEEPSEEK_SOLVER_MODEL, PYTHON_SOLVER_POLICY, QWEN_SOLVER_MODEL
        selection = validate_selection_config({"policy": "three-solver-judge-v1", "candidate_count": 3})
        self.batch = self.manager.create({"name": "Invented DeepSeek preparation", "exam_ids": [fixtures.EXAM_A],
            "models": [DEEPSEEK_SOLVER_MODEL], "grader_model": PYTHON_GRADER_MODEL,
            "solver_pipeline": "deepseek_python", "python_settings": dict(DEFAULT_SETTINGS),
            "answer_selection": selection, "reference_policy": "solution_pdf"})
        self.record = self.manager._records[self.batch["id"]]
        self.item = self.record["items"][0]
        self.run = deepcopy(self.run)
        self.run.update(id="run_" + "2" * 32, model=DEEPSEEK_SOLVER_MODEL,
            formatter_model=QWEN_SOLVER_MODEL, solver_pipeline="deepseek_python",
            python_policy=PYTHON_SOLVER_POLICY, python_settings=dict(DEFAULT_SETTINGS),
            python_counts=dict.fromkeys(("model_calls", "http_attempts", "python_calls", "python_failures"), 0),
            answer_selection=selection, answer_selection_results={}, preparation_image_inventory=[],
            requested_subquestion_policy="markdown-numbered-groups-diagrams-v2",
            markdown_split={"questions": [{"id": "original"}]}, subquestion_preparation=request())
        self.app.exam_store.runs[self.run["id"]] = self.run
        self.item.update(run_id=self.run["id"], exam_sha256=self.run["exam_sha256"], status="failed",
                         started_at=self.run["created_at"], finished_at=self.run["created_at"])
        self.manager._record_solver_attempt(self.item, self.run)
        self.manager._save(self.record)
        self.enable()
        self.due()
        before = deepcopy(self.current())
        child = self.pending_child()
        frozen = deepcopy(self.app.exam_store.runs)
        # Running unprepared children remain invalid *finished* summaries. The
        # manual transition instead checks the finished parent and frozen child.
        with self.assertRaisesRegex(HarnessError, "Invalid campaign Python solver provenance"):
            _check_solver_pipeline(self.record, child)
        loaded, result = self.restart_and_recover(child)
        item = result["items"][0]
        self.assertEqual((item["status"], item["retry_phase"], item["run_id"]),
                         ("queued", "preparation", self.run["id"]))
        self.assertEqual(item["solver"], before["solver"])
        self.assertEqual(item["attempts"], before["attempts"])
        self.assertEqual(item["solver_attempt_counts"], {})
        self.assertEqual(self.app.exam_store.runs, frozen)
        self.assertEqual(result["answer_selection"], selection)
        self.assertEqual(result["solver_pipeline"], "deepseek_python")
        # Durable receipt/summary validation survives another coordinator load.
        restarted = BatchManager(self.app, autostart=False)
        self.addCleanup(restarted.close)
        before_reload, after_reload = loaded.get(self.batch["id"]), restarted.get(self.batch["id"])
        before_reload.pop("updated_at")
        after_reload.pop("updated_at")
        self.assertEqual(after_reload, before_reload)

    def test_malformed_preparation_phase_is_rejected(self):
        self.enable()
        for change in ({"retry_question_id": "A"}, {"_retry_affected": ["A"]},
                       {"score": {"status": "complete"}}, {"solver_attempt_counts": {"A": 1}}):
            with self.subTest(field=next(iter(change))):
                record = deepcopy(self.manager._records[self.batch["id"]])
                record["items"][0].update(change)
                with self.assertRaises(HarnessError):
                    self.manager._validate(record, record["id"])


if __name__ == "__main__":
    unittest.main()
