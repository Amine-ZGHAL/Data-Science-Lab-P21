"""Frozen solver-input policy across synthetic UI, campaign and retry work."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from eth_harness.exam_batches import BatchManager, _check_solver_pipeline, _solver_summary
from eth_harness.solver_inputs import (COMPACT_SOLVER_INPUT_POLICY, CONCISE_SOLVER_INPUT_POLICY,
                                      DEFAULT_SOLVER_INPUT_POLICY)
from eth_harness.python_solver import LEGACY_PYTHON_SOLVER_POLICY, QWEN_SOLVER_MODEL
from eth_harness.storage import HarnessError
import test_exam_batches as batch_fixtures
from test_exam_batches import App, EXAM_A, SECRET
from test_ui import UITestCase


class CompactInputUITests(UITestCase):
    def setUp(self):
        super().setUp()
        self.app.exam_store = Mock()
        self.app.exam_store.exam.return_value = {"id": "invented-exam", "available": True}
        self.app.exam_store.run_exam.return_value = "invented-run"

    def test_new_manual_run_defaults_compact_and_legacy_dispatch_stays_explicit_none(self):
        payload = {"exam_id": "invented-exam", "model": "synthetic-solver"}
        with patch("eth_harness.__main__.make_client", return_value=Mock(model="synthetic-solver")):
            self.finish(self.app, self.app.start_exam_run(payload))
            self.assertEqual(DEFAULT_SOLVER_INPUT_POLICY,
                             self.app.exam_store.run_exam.call_args.kwargs["solver_input_policy"])
            for policy in (None, COMPACT_SOLVER_INPUT_POLICY, CONCISE_SOLVER_INPUT_POLICY):
                with self.subTest(policy=policy):
                    self.finish(self.app, self.app.start_exam_run(payload, solver_input_policy=policy))
                    self.assertEqual(policy, self.app.exam_store.run_exam.call_args.kwargs["solver_input_policy"])
        self.assertNotIn("solver_input_policy", payload)

    def test_invalid_policy_is_rejected_before_any_job_or_provider_client(self):
        payload = {"exam_id": "invented-exam", "model": "synthetic-solver"}
        with patch("eth_harness.__main__.make_client") as client, patch.object(self.app, "_start") as start:
            for policy in ("compact-v3", "", True, 1, [], {}):
                with self.subTest(policy=policy), self.assertRaises(HarnessError):
                    self.app.start_exam_run(payload, solver_input_policy=policy)
            # The policy is frozen by the application, not a public request override.
            with self.assertRaises(HarnessError):
                self.app.start_exam_run({**payload, "solver_input_policy": None})
            with self.assertRaisesRegex(HarnessError, "Compact Python"):
                self.app.start_exam_run({**payload, "model": QWEN_SOLVER_MODEL, "solver_pipeline": "qwen_python"},
                                        python_policy=LEGACY_PYTHON_SOLVER_POLICY)
        client.assert_not_called()
        start.assert_not_called()


class CompactInputBatchTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.app = App(Path(self.temporary.name).resolve())
        self.manager = BatchManager(self.app, autostart=False)
        self.addCleanup(self.manager.close)

    def create(self, *, legacy=False, policy=DEFAULT_SOLVER_INPUT_POLICY):
        batch = self.manager.create({"name": "Invented compact inputs", "exam_ids": [EXAM_A],
                                     "models": ["synthetic-solver"], "grader_model": "synthetic-grader"})
        if legacy or policy != DEFAULT_SOLVER_INPUT_POLICY:
            record = self.manager._records[batch["id"]]
            if legacy:
                del record["solver_input_policy"]
            else:
                record["solver_input_policy"] = policy
            self.manager._save(record)
        return self.manager.get(batch["id"])

    def reload(self):
        self.manager.close()
        self.manager = BatchManager(self.app, autostart=False)
        self.addCleanup(self.manager.close)
        return self.manager

    def finish_markdown(self, job_id, policy, statuses):
        run = self.app.finish_solver(job_id, execution_mode="markdown_subquestions")
        batch_fixtures.BatchTests.solver_parts(run, statuses, solver_input_policy=policy)
        return run

    def test_new_batch_freezes_and_reloads_compact_before_launch(self):
        batch = self.create()
        self.assertEqual(DEFAULT_SOLVER_INPUT_POLICY, batch["solver_input_policy"])
        manager = self.reload()
        manager.tick()
        self.assertEqual(DEFAULT_SOLVER_INPUT_POLICY, self.app.calls[0][1]["solver_input_policy"])
        self.assertEqual(DEFAULT_SOLVER_INPUT_POLICY, manager.get(batch["id"])["solver_input_policy"])
        self.assertEqual("solving", manager.get(batch["id"])["items"][0]["status"])

    def test_saved_v1_queued_batch_survives_reload_without_default_upgrade(self):
        batch = self.create(policy=COMPACT_SOLVER_INPUT_POLICY)
        manager = self.reload()
        self.assertEqual(COMPACT_SOLVER_INPUT_POLICY, manager.get(batch["id"])["solver_input_policy"])
        manager.tick()
        self.assertEqual(COMPACT_SOLVER_INPUT_POLICY, self.app.calls[0][1]["solver_input_policy"])
        run = self.finish_markdown("1", COMPACT_SOLVER_INPUT_POLICY, {"A": "ok"})
        manager.tick()
        self.assertEqual(COMPACT_SOLVER_INPUT_POLICY, run["solver_input_policy"])
        self.assertEqual(COMPACT_SOLVER_INPUT_POLICY,
                         manager.get(batch["id"])["items"][0]["solver"]["solver_input_policy"])
        self.assertEqual(["solver", "grader"], [kind for kind, _ in self.app.calls])

    def test_old_queued_batch_is_not_upgraded_by_new_manual_run_default(self):
        batch = self.create(legacy=True)
        manager = self.reload()
        self.assertNotIn("solver_input_policy", manager.get(batch["id"]))
        # App.start_exam_run defaults to compact. Only an explicit None keeps
        # this older queued batch on its original prompt after a server reload.
        manager.tick()
        self.assertNotIn("solver_input_policy", self.app.calls[0][1])
        run = self.finish_markdown("1", None, {"A": "ok"})
        manager.tick()
        self.assertNotIn("solver_input_policy", run)
        self.assertNotIn("solver_input_policy", manager.get(batch["id"])["items"][0]["solver"])
        self.assertEqual(["solver", "grader"], [kind for kind, _ in self.app.calls])

    def test_retries_inherit_each_frozen_policy_without_repeating_successful_group(self):
        for policy in (None, COMPACT_SOLVER_INPUT_POLICY, CONCISE_SOLVER_INPUT_POLICY):
            with self.subTest(policy=policy):
                # Each case gets a separate matrix and job inventory.
                with tempfile.TemporaryDirectory() as directory:
                    app = App(Path(directory).resolve())
                    with patch.object(self, "app", app):
                        manager = BatchManager(app, autostart=False)
                        try:
                            with patch.object(self, "manager", manager):
                                batch = self.create(legacy=policy is None, policy=policy)
                                manager.tick()
                                parent = self.finish_markdown("1", policy, {"A": "failed", "B": "ok"})
                                saved_parent = deepcopy(parent)
                                manager.tick()
                                self.assertEqual("solver_retry", app.calls[-1][0])
                                self.assertEqual("A", app.calls[-1][1]["question_id"])
                                self.assertNotIn("solver_input_policy", app.calls[-1][1])
                                child = self.finish_markdown("2", policy, {"A": "ok", "B": "ok"})
                                self.assertEqual(policy, child.get("solver_input_policy"))
                                self.assertEqual(parent["id"], child["parent_id"])
                                manager.tick()
                                item = manager.get(batch["id"])["items"][0]
                                self.assertEqual({"A": 2, "B": 1}, item["solver_attempt_counts"])
                                self.assertEqual(policy, item["solver"].get("solver_input_policy"))
                                self.assertEqual(saved_parent, app.exam_store.run(parent["id"]))
                                self.assertEqual(["solver", "solver_retry", "grader"],
                                                 [kind for kind, _ in app.calls])
                        finally:
                            manager.close()

    def test_completed_run_and_persisted_summary_must_match_frozen_policy(self):
        batch = self.create()
        record = self.manager._records[batch["id"]]
        self.manager.tick()
        run = self.finish_markdown("1", DEFAULT_SOLVER_INPUT_POLICY, {"A": "ok"})
        _check_solver_pipeline(record, run)
        self.assertNotEqual(COMPACT_SOLVER_INPUT_POLICY, record["solver_input_policy"])
        changed = deepcopy(run)
        changed["solver_input_policy"] = COMPACT_SOLVER_INPUT_POLICY
        with self.assertRaisesRegex(HarnessError, "input policy"):
            _check_solver_pipeline(record, changed)
        changed = deepcopy(run)
        del changed["solver_input_policy"]
        with self.assertRaisesRegex(HarnessError, "input policy"):
            _check_solver_pipeline(record, changed)
        self.manager.tick()
        saved = deepcopy(record)
        self.assertEqual(DEFAULT_SOLVER_INPUT_POLICY, saved["items"][0]["solver"]["solver_input_policy"])
        del saved["items"][0]["solver"]["solver_input_policy"]
        with self.assertRaisesRegex(HarnessError, "input policy"):
            self.manager._validate(saved, batch["id"])
        self.assertNotIn(SECRET, json.dumps(self.manager.get(batch["id"])))

    def test_legacy_batch_rejects_compact_saved_run_and_structured_run_stays_unmarked(self):
        old = self.create(legacy=True)
        old_record = self.manager._records[old["id"]]
        run = {"status": "ok", "execution_mode": "markdown_subquestions",
               "solver_input_policy": COMPACT_SOLVER_INPUT_POLICY}
        with self.assertRaisesRegex(HarnessError, "input policy"):
            _check_solver_pipeline(old_record, run)
        compact = self.create()
        compact_record = self.manager._records[compact["id"]]
        structured = {"status": "ok", "execution_mode": "structured_questions"}
        _check_solver_pipeline(compact_record, structured)
        self.assertNotIn("solver_input_policy", _solver_summary(structured))
        with self.assertRaisesRegex(HarnessError, "input policy"):
            _check_solver_pipeline(compact_record, {**structured, "solver_input_policy": COMPACT_SOLVER_INPUT_POLICY})

    def test_invalid_saved_policy_is_rejected_before_scheduling(self):
        batch = self.create()
        for policy in ("compact-v3", "", True, 1, [], {}):
            with self.subTest(policy=policy):
                record = deepcopy(self.manager._records[batch["id"]])
                record["solver_input_policy"] = policy
                with self.assertRaises(HarnessError):
                    self.manager._validate(record, batch["id"])
                with self.assertRaises(HarnessError):
                    _solver_summary({"status": "ok", "solver_input_policy": policy})
        self.assertEqual([], self.app.calls)

    def test_compact_python_campaign_rejects_legacy_execution_before_dispatch(self):
        from eth_harness.exam_batches import PYTHON_GRADER_MODEL
        batch = self.manager.create({"name": "Invented Python inputs", "exam_ids": [EXAM_A],
            "models": [QWEN_SOLVER_MODEL], "grader_model": PYTHON_GRADER_MODEL,
            "solver_pipeline": "qwen_python"})
        record = deepcopy(self.manager._records[batch["id"]])
        record["python_policy"] = LEGACY_PYTHON_SOLVER_POLICY
        with self.assertRaisesRegex(HarnessError, "Compact Python"):
            self.manager._validate(record, batch["id"])
        self.assertEqual([], self.app.calls)


if __name__ == "__main__":
    unittest.main()
