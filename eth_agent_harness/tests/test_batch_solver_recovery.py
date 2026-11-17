"""Interrupted solver recovery using invented checkpoints and offline jobs."""

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from eth_harness.exam_batches import BatchManager
from eth_harness.storage import HarnessError
from test_exam_batches import App, EXAM_A, SECRET


class SolverRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.app = App(Path(self.temporary.name).resolve())
        self.app.exam_store._history = lambda: deepcopy(list(self.app.exam_store.runs.values()))
        self.manager = BatchManager(self.app, autostart=False)
        self.addCleanup(self.manager.close)
        self.batch = self.manager.create({"name": "Invented solver recovery", "exam_ids": [EXAM_A],
                                         "models": ["synthetic-solver"], "grader_model": "synthetic-grader",
                                         "reference_policy": "solution_pdf", "grading_retry_policy": "until_graded"})
        self.item_id = self.batch["items"][0]["id"]
        self.payload = {"batch_id": self.batch["id"], "item_ids": [self.item_id]}
        self.manager.tick()

    def item(self):
        return self.manager.get(self.batch["id"])["items"][0]

    def stored(self):
        return self.manager._records[self.batch["id"]]["items"][0]

    @staticmethod
    def part(identifier, status="ok", *, blocked=None):
        return {"question_id": identifier, "status": status, "blocked_by": blocked or [],
                "api_calls": 0 if blocked else 1, "usage": {"input_tokens": 5, "output_tokens": 7},
                "latency_seconds": 1, "raw_response": SECRET,
                "answers": [{"id": identifier, "answer": SECRET}] if status == "ok" else []}

    def checkpoint(self, identifier=100, *, parent=None, statuses=None, dependencies=None, status="running"):
        statuses = {"A": "ok"} if statuses is None else statuses
        dependencies = dependencies or {}
        run = deepcopy(parent) if parent else {
            "exam_id": EXAM_A, "exam_sha256": "a" * 64, "model": "synthetic-solver",
            "exam_markdown": SECRET, "question_preparation": {"raw_response": SECRET},
            "subquestion_preparation": {"raw_response": SECRET},
            "execution_mode": "markdown_subquestions", "answer_formatting_policy": "verbatim-answer-format-v1",
            "formatter_model": "synthetic-formatter", "grading": {"finalized": False, "summary": {}},
            "solver_questions": {"questions": [{"question_id": key, "question": SECRET} for key in "ABCD"]},
            "subquestion_plan": {"policy": "markdown-numbered-groups-v1", "questions": [
                {"id": key, "depends_on": dependencies.get(key, []), "answer_labels": [""], "markdown": SECRET}
                for key in "ABCD"]},
        }
        if parent is None and "solver_input_policy" in self.manager._records[self.batch["id"]]:
            run["solver_input_policy"] = self.manager._records[self.batch["id"]]["solver_input_policy"]
        run.update(id="run_" + format(identifier, "032x"), created_at=datetime.now(timezone.utc).isoformat(),
                   status=status, markdown_results=[self.part(key, value) for key, value in statuses.items()],
                   answers=[{"id": key, "answer": SECRET} for key, value in statuses.items() if value == "ok"],
                   markdown_question_statuses={key: statuses.get(key, "pending") for key in "ABCD"},
                   usage={"input_tokens": len(statuses) * 5, "output_tokens": len(statuses) * 7},
                   api_calls=len(statuses), latency_seconds=len(statuses))
        if parent:
            run.update(parent_id=parent["id"], retried_part={"question_id": self.stored()["retry_question_id"]})
        self.app.exam_store.runs[run["id"]] = run
        return run

    def restart(self):
        self.manager.close()
        self.app.jobs.clear()
        self.manager = BatchManager(self.app, autostart=False)
        self.addCleanup(self.manager.close)

    def targeted_checkpoint(self, *, child_statuses=None):
        parent = self.checkpoint(1, statuses={"A": "failed", "B": "failed", "C": "ok", "D": "ok"},
                                 dependencies={"B": ["A"]}, status="truncated")
        parent["markdown_results"][1] = self.part("B", "failed", blocked=["A"])
        parent["api_calls"] = 3
        self.app.jobs["1"].update(status="done", run_id=parent["id"])
        self.manager.tick()
        self.assertEqual(self.app.calls[-1][0], "solver_retry")
        child = self.checkpoint(parent=parent, statuses={"C": "ok", "D": "ok"}
                                if child_statuses is None else child_statuses)
        return parent, child

    def finish_retry(self, *, fail=()):
        identifier = str(len(self.app.calls))
        job = self.app.jobs[identifier]
        self.assertEqual(job["kind"], "solver_retry")
        parent = self.app.exam_store.run(job["run_id"])
        child = deepcopy(parent)
        parts = {part["question_id"]: part for part in parent["markdown_results"]}
        for key in self.stored()["_retry_affected"]:
            parts[key] = self.part(key, "failed" if key in fail else "ok")
        statuses = {key: parts[key]["status"] for key in "ABCD" if key in parts}
        child = self.checkpoint(200 + int(identifier), parent=parent, statuses=statuses,
                                status="ok" if len(statuses) == 4 and all(value == "ok" for value in statuses.values()) else "truncated")
        self.app.jobs[identifier].update(status="done", run_id=child["id"])
        return child

    def test_initial_checkpoint_recovers_missing_only_and_keeps_saved_answers(self):
        parent = self.checkpoint(dependencies={"D": ["B"]})
        before = deepcopy(parent)
        self.restart()
        response = self.manager.retry_unfinished_solving(self.payload)
        item = response["items"][0]
        self.assertEqual(item["run_id"], parent["id"])
        self.assertEqual(item["solver_attempt_counts"], {"A": 1})
        self.assertEqual(item["retry_question_id"], "B")
        self.assertEqual(item["attempts"]["solver"][0]["status"], "interrupted")
        self.assertEqual(item["attempts"]["solver"][0]["usage"], {"input_tokens": None, "output_tokens": None})
        self.assertEqual(item["attempts"]["solver"][0]["api_calls"], 1)
        self.assertNotIn(SECRET, json.dumps(response))
        self.assertNotIn("_solver_recovery_targets", item)
        self.assertNotIn("_solver_recovery_receipts", item)
        self.manager.tick()
        self.assertEqual(self.app.calls[-1][1]["question_id"], "B")
        self.finish_retry()
        self.manager.tick()
        self.assertEqual(self.app.calls[-1][1]["question_id"], "C")
        child = self.finish_retry()
        self.manager.tick()
        self.assertEqual(self.app.calls[-1][0], "grader")
        self.assertTrue(self.app.calls[-1][1]["solution_pdf"])
        self.assertEqual(self.item()["solver_attempt_counts"], {key: 1 for key in "ABCD"})
        self.assertEqual(child["markdown_results"][0], parent["markdown_results"][0])
        self.assertEqual(self.app.exam_store.run(parent["id"]), before)

    def test_targeted_retry_adopts_child_not_parent_and_does_not_charge_missing_results(self):
        parent, child = self.targeted_checkpoint()
        before = deepcopy(self.item()["solver_attempt_counts"])
        self.restart()
        self.manager.retry_unfinished_solving(self.payload)
        self.assertEqual(self.item()["run_id"], child["id"])
        self.assertEqual(self.item()["solver_attempt_counts"], before)
        self.assertEqual(self.item()["attempts"]["solver"][-1]["question_ids"], [])
        self.assertEqual(self.item()["attempts"]["solver"][-1]["api_calls"], 0)
        self.manager.tick()
        self.assertEqual(self.app.calls[-1][1]["run_id"], child["id"])
        self.assertEqual(self.app.calls[-1][1]["question_id"], "A")
        self.finish_retry()
        self.manager.tick()
        self.assertEqual(self.item()["solver_attempt_counts"], {"A": 2, "B": 1, "C": 1, "D": 1})
        self.assertEqual(parent["markdown_results"][0]["status"], "failed")

    def test_completed_target_is_kept_and_only_missing_descendant_is_resumed(self):
        _, child = self.targeted_checkpoint(child_statuses={"A": "ok", "C": "ok", "D": "ok"})
        self.restart()
        self.manager.retry_unfinished_solving(self.payload)
        self.assertEqual(self.item()["solver_attempt_counts"], {"A": 2, "C": 1, "D": 1})
        self.assertEqual(self.item()["retry_question_id"], "B")
        self.manager.tick()
        self.assertEqual(self.app.calls[-1][1]["question_id"], "B")
        resumed = self.finish_retry()
        self.assertEqual(resumed["markdown_results"][0], child["markdown_results"][0])

    def test_copied_parent_failure_is_not_counted_as_another_completed_request(self):
        parent, child = self.targeted_checkpoint()
        child["markdown_results"] = deepcopy(parent["markdown_results"])
        child["answers"] = deepcopy(parent["answers"])
        child["markdown_question_statuses"] = deepcopy(parent["markdown_question_statuses"])
        before = deepcopy(self.item()["solver_attempt_counts"])
        self.restart()
        self.manager.retry_unfinished_solving(self.payload)
        self.assertEqual(self.item()["solver_attempt_counts"], before)
        self.assertEqual(self.item()["attempts"]["solver"][-1]["api_calls"], 0)

    def test_repeated_post_and_restart_do_not_repeat_or_reset_work(self):
        self.checkpoint()
        self.restart()
        expected = self.manager.retry_unfinished_solving(self.payload)
        self.assertEqual(self.manager.retry_unfinished_solving(self.payload), expected)
        self.restart()
        self.assertEqual(self.manager.retry_unfinished_solving(self.payload)["items"], expected["items"])
        self.manager.tick()
        before = deepcopy(self.item())
        self.manager.retry_unfinished_solving(self.payload)
        self.manager.tick()
        self.assertEqual(self.item(), before)
        self.assertEqual(len(self.app.calls), 2)

    def test_missing_unreturned_third_attempt_continues_without_resetting_two_recorded_attempts(self):
        _, _ = self.targeted_checkpoint()
        self.stored()["solver_attempt_counts"]["A"] = 2
        self.manager._save(self.manager._records[self.batch["id"]])
        self.restart()
        self.manager.retry_unfinished_solving(self.payload)
        self.assertEqual(self.item()["solver_attempt_counts"]["A"], 2)
        self.manager.tick()
        self.finish_retry(fail={"A", "B"})
        self.manager.tick()
        self.assertEqual(self.item()["solver_attempt_counts"]["A"], 3)
        self.assertEqual([payload["question_id"] for kind, payload in self.app.calls if kind == "solver_retry"], ["A", "A"])

    def test_terminal_checkpoint_saved_before_restart_goes_directly_to_grading(self):
        checkpoint = self.checkpoint(statuses={key: "ok" for key in "ABCD"}, status="ok")
        self.restart()
        self.manager.retry_unfinished_solving(self.payload)
        self.assertEqual(self.item()["run_id"], checkpoint["id"])
        self.assertEqual(self.item()["status"], "queued_grading")
        self.manager.tick()
        self.assertEqual([kind for kind, _ in self.app.calls], ["solver", "grader"])

    def test_pending_formatter_at_solver_cap_can_finish_once_without_another_solve_attempt(self):
        _, child = self.targeted_checkpoint()
        self.stored()["solver_attempt_counts"]["A"] = 2
        pending = self.part("A", "failed")
        pending.update(solver_request={"status": "ok", "finish_reason": "stop", "raw_response": SECRET,
                                       "api_calls": 1, "usage": {"input_tokens": 5, "output_tokens": 7}},
                       formatting=None, solver_reused=False)
        child["markdown_results"].insert(0, pending)
        self.manager._save(self.manager._records[self.batch["id"]])
        self.restart()
        self.manager.retry_unfinished_solving(self.payload)
        self.assertEqual(self.item()["solver_attempt_counts"]["A"], 3)
        self.assertEqual(self.item()["retry_question_id"], "A")
        self.manager.tick()
        resumed = self.finish_retry(fail={"A", "B"})
        retried = resumed["markdown_results"][0]
        retried.update(solver_request=deepcopy(pending["solver_request"]), solver_reused=True,
                       formatting={"status": "failed", "api_calls": 1,
                                   "usage": {"input_tokens": 2, "output_tokens": 3}})
        resumed["markdown_results"][1] = self.part("B", "failed", blocked=["A"])
        self.manager.tick()
        self.assertEqual(self.item()["solver_attempt_counts"]["A"], 3)
        self.assertEqual([payload["question_id"] for kind, payload in self.app.calls if kind == "solver_retry"], ["A", "A"])
        self.assertEqual(self.app.calls[-1][0], "grader")

    def test_all_successful_but_unfinalized_checkpoint_stays_visible_without_resolving_again(self):
        self.checkpoint(statuses={key: "ok" for key in "ABCD"})
        self.restart()
        with self.assertRaisesRegex(HarnessError, "No unfinished solver target"):
            self.manager.retry_unfinished_solving(self.payload)
        self.assertEqual(self.item()["status"], "interrupted")
        self.assertEqual(len(self.app.calls), 1)

    def test_no_recovery_while_solver_active(self):
        self.checkpoint()
        with self.assertRaises(HarnessError):
            self.manager.retry_unfinished_solving(self.payload)
        self.restart()
        self.app.jobs["external"] = {"status": "running", "exam_id": EXAM_A, "model": "synthetic-solver"}
        with self.assertRaisesRegex(HarnessError, "Stop the active solver"):
            self.manager.retry_unfinished_solving(self.payload)
        self.assertEqual(self.item()["solver_attempt_counts"], {})

    def test_ambiguous_matching_checkpoints_are_rejected_atomically(self):
        self.checkpoint(100)
        self.checkpoint(101)
        self.restart()
        before = deepcopy(self.item())
        with self.assertRaisesRegex(HarnessError, "unique saved solver checkpoint"):
            self.manager.retry_unfinished_solving(self.payload)
        self.assertEqual(self.item(), before)

    def test_wrong_model_exam_parent_target_or_time_is_not_adopted(self):
        parent, child = self.targeted_checkpoint()
        original = deepcopy(child)
        self.restart()
        variants = ({"model": "another-model"}, {"exam_id": "exam_" + "b" * 32},
                    {"parent_id": "run_" + "f" * 32}, {"retried_part": {"question_id": "B"}},
                    {"created_at": "2000-01-01T00:00:00+00:00"}, {"exam_sha256": "b" * 64})
        for changes in variants:
            with self.subTest(changes=changes):
                self.app.exam_store.runs[child["id"]] = {**deepcopy(original), **changes}
                with self.assertRaises(HarnessError):
                    self.manager.retry_unfinished_solving(self.payload)
        self.assertEqual(self.item()["run_id"], parent["id"])

    def test_preparation_only_or_unsupported_pipeline_requires_attention(self):
        checkpoint = self.checkpoint()
        original = deepcopy(checkpoint)
        self.restart()
        for changes in ({"subquestion_plan": None}, {"markdown_preflight_error": "Invented bad diagram"},
                        {"execution_mode": "whole_exam"}):
            with self.subTest(changes=changes):
                self.app.exam_store.runs[checkpoint["id"]] = {**deepcopy(original), **changes}
                if changes.get("execution_mode") == "whole_exam":
                    self.app.exam_store.runs[checkpoint["id"]].pop("solver_input_policy", None)
                with self.assertRaisesRegex(HarnessError, "saved Markdown subquestion plan"):
                    self.manager.retry_unfinished_solving(self.payload)
        self.assertEqual(self.item()["solver_attempt_counts"], {})

    def test_migration_loads_legacy_records_without_recovery_metadata(self):
        checkpoint = self.checkpoint()
        path = self.manager.area / (self.batch["id"] + ".json")
        saved = json.loads(path.read_text())
        saved.pop("solver_input_policy")
        checkpoint.pop("solver_input_policy")
        for item in saved["items"]:
            item.pop("_solver_recovery_targets")
            item.pop("_solver_recovery_receipts")
        path.write_text(json.dumps(saved))
        self.restart()
        self.assertEqual(self.manager.warnings, [])
        self.manager.retry_unfinished_solving(self.payload)
        self.assertEqual(self.item()["status"], "queued")

    def test_bad_selection_or_duplicate_ids_does_not_mutate_batch(self):
        self.checkpoint()
        self.restart()
        before = deepcopy(self.item())
        for payload in ({}, {**self.payload, "extra": True}, {**self.payload, "item_ids": []},
                        {**self.payload, "item_ids": [self.item_id, self.item_id]},
                        {**self.payload, "item_ids": ["unknown"]}):
            with self.subTest(payload=payload), self.assertRaises(HarnessError):
                self.manager.retry_unfinished_solving(payload)
        self.assertEqual(self.item(), before)

    def test_explicit_recovery_requeues_rejected_preworker_launch_without_reaccounting(self):
        checkpoint = self.checkpoint()
        self.restart()
        self.manager.retry_unfinished_solving(self.payload)
        attempts = deepcopy(self.item()["attempts"])
        counts = deepcopy(self.item()["solver_attempt_counts"])
        self.app.raise_start = HarnessError("Synthetic preworker rejection")
        self.manager.tick()
        self.assertEqual(self.item()["status"], "failed")
        self.assertIsNone(self.item()["job_id"])
        self.assertEqual(self.item()["run_id"], checkpoint["id"])
        self.app.raise_start = None
        self.manager.retry_unfinished_solving(self.payload)
        self.assertEqual(self.item()["status"], "queued")
        self.assertEqual(self.item()["retry_question_id"], "B")
        self.assertEqual(self.item()["attempts"], attempts)
        self.assertEqual(self.item()["solver_attempt_counts"], counts)
        self.manager.retry_unfinished_solving(self.payload)
        self.manager.tick()
        self.assertEqual(len(self.app.calls), 2)
        self.assertEqual(self.app.calls[-1][1]["run_id"], checkpoint["id"])
        self.assertEqual(self.app.calls[-1][1]["question_id"], "B")

    def test_failed_preworker_recovery_rejects_matching_active_job_but_not_another_model(self):
        self.checkpoint()
        self.restart()
        self.manager.retry_unfinished_solving(self.payload)
        self.app.raise_start = HarnessError("Synthetic preworker rejection")
        self.manager.tick()
        self.app.raise_start = None
        before = deepcopy(self.item())
        self.app.jobs["external"] = {"status": "running", "exam_id": EXAM_A, "model": "synthetic-solver"}
        with self.assertRaisesRegex(HarnessError, "matching active solver"):
            self.manager.retry_unfinished_solving(self.payload)
        self.assertEqual(self.item(), before)
        self.app.jobs["external"]["model"] = "different-solver"
        self.manager.retry_unfinished_solving(self.payload)
        self.assertEqual(self.item()["status"], "queued")

    def test_matching_active_solver_preworker_rejection_defers_instead_of_failing(self):
        self.checkpoint()
        self.restart()
        self.manager.retry_unfinished_solving(self.payload)
        self.app.jobs["external"] = {"status": "running", "exam_id": EXAM_A, "model": "synthetic-solver"}
        self.app.raise_start = HarnessError("Synthetic matching solver busy")
        self.manager.tick()
        self.assertEqual(self.item()["status"], "queued")
        self.assertIsNone(self.item()["job_id"])
        self.assertEqual(len(self.app.calls), 1)
        self.app.jobs.pop("external")
        self.app.raise_start = None
        self.manager.tick()
        self.assertEqual(self.item()["status"], "solving")
        self.assertEqual(len(self.app.calls), 2)

    def test_unrelated_failed_operation_cannot_be_requeued_as_preworker_recovery(self):
        self.checkpoint()
        self.restart()
        self.manager.retry_unfinished_solving(self.payload)
        self.app.raise_start = HarnessError("Synthetic preworker rejection")
        self.manager.tick()
        self.stored()["error"] = "Different failure after execution"
        before = deepcopy(self.item())
        self.manager.retry_unfinished_solving(self.payload)
        self.assertEqual(self.item(), before)


if __name__ == "__main__":
    unittest.main()
