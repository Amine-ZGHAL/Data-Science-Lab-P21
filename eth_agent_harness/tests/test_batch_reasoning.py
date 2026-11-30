"""Explicit Standard batch reasoning with synthetic jobs and temporary storage."""
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest

from eth_harness.exam_batches import (
    BatchManager, PYTHON_GRADER_MODEL, _check_solver_pipeline,
    _solver_summary, creation_reference_policy,
)
from eth_harness.python_solver import QWEN_SOLVER_MODEL
from eth_harness.storage import HarnessError
import test_exam_batches as fixtures


GLM = "synthetic-provider/zai-org/GLM-5.3"
FLASH = "synthetic-provider/zai-org/GLM-5.3-Flash"


class BatchReasoningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.app = fixtures.App(Path(self.temp.name).resolve())
        self.manager = BatchManager(self.app, autostart=False)
        self.addCleanup(self.manager.close)

    def payload(self, **options):
        return {"name": "Synthetic low reasoning", "exam_ids": [fixtures.EXAM_A],
                "models": [FLASH], "grader_model": "invented-grader", **options}

    def test_standard_glm_efforts_persist_and_reload_without_schema_migration(self):
        batches = [self.manager.create(self.payload(models=[model], reasoning_effort=effort))
                   for model in (GLM, FLASH) for effort in ("low", "high", "max")]
        restored = BatchManager(self.app, autostart=False)
        self.addCleanup(restored.close)
        for batch in batches:
            with self.subTest(model=batch["models"], effort=batch["reasoning_effort"]):
                current = restored.get(batch["id"])
                self.assertEqual(batch["reasoning_effort"], current["reasoning_effort"])
                self.assertEqual(1, current["schema_version"])
                self.assertNotIn("python_settings", current)
                self.assertNotIn("solver_pipeline", current)
        self.assertEqual([], restored.warnings)

    def test_low_reaches_each_initial_solver_and_never_grader(self):
        batch = self.manager.create(self.payload(exam_ids=[fixtures.EXAM_A, fixtures.EXAM_B],
                                                 reasoning_effort="low"))
        self.manager.tick()
        self.assertEqual([
            ("solver", {"exam_id": exam, "model": FLASH, "reasoning_effort": "low",
                        "solver_input_policy": fixtures.DEFAULT_SOLVER_INPUT_POLICY})
            for exam in (fixtures.EXAM_A, fixtures.EXAM_B)], self.app.calls)
        run = self.app.finish_solver("1")
        run["reasoning_effort"] = "low"
        self.manager.tick()
        self.assertEqual("low", self.manager.get(batch["id"])["items"][0]["solver"]["reasoning_effort"])
        self.assertEqual(("grader", {"run_id": run["id"], "model": "invented-grader"}), self.app.calls[-1])
        self.assertNotIn(fixtures.SECRET, json.dumps(self.manager.get(batch["id"])))

    def test_legacy_and_explicit_default_leave_existing_payload_and_summary_shape(self):
        for options in ({}, {"reasoning_effort": None}):
            with self.subTest(options=options):
                batch = self.manager.create(self.payload(models=["invented-model"], **options))
                self.assertNotIn("reasoning_effort", batch)
                self.manager.tick()
                self.assertEqual(("solver", {"exam_id": fixtures.EXAM_A, "model": "invented-model",
                                             "solver_input_policy": fixtures.DEFAULT_SOLVER_INPUT_POLICY}),
                                 self.app.calls[-1])
                run = self.app.finish_solver(str(len(self.app.calls)))
                self.manager.tick()
                summary = self.manager.get(batch["id"])["items"][0]["solver"]
                self.assertNotIn("reasoning_effort", summary)
                self.assertNotIn("reasoning_effort", _solver_summary({**run, "reasoning_effort": None}))

    def test_invalid_effort_and_non_glm_models_rejected_before_scheduling(self):
        invalid = [self.payload(reasoning_effort=value) for value in ("medium", "", True, 2, [], {})]
        invalid += [self.payload(models=models, reasoning_effort="low") for models in (
            ["invented-model"], [QWEN_SOLVER_MODEL], [FLASH, "another-model"], [], [None],
            ["synthetic-provider/GLM-5.3-Flash-extra"],)]
        for payload in invalid:
            with self.subTest(payload=payload), self.assertRaises(HarnessError):
                self.manager.create(payload)
        self.assertEqual([], self.app.calls)
        self.assertEqual([], self.manager.list())

    def test_python_rejects_explicit_effort_but_default_remains_supported(self):
        payload = self.payload(models=[QWEN_SOLVER_MODEL], grader_model=PYTHON_GRADER_MODEL,
                               solver_pipeline="qwen_python", reference_policy="solution_pdf")
        with self.assertRaisesRegex(HarnessError, "provider-default reasoning"):
            creation_reference_policy({**payload, "reasoning_effort": "low"})
        batch = self.manager.create({**payload, "reasoning_effort": None})
        self.assertEqual("qwen_python", batch["solver_pipeline"])
        self.assertNotIn("reasoning_effort", batch)

    def test_saved_summary_must_match_explicit_campaign_effort(self):
        batch = self.manager.create(self.payload(reasoning_effort="low"))
        record = deepcopy(self.manager._records[batch["id"]])
        record["items"][0]["solver"] = _solver_summary({"status": "ok", "reasoning_effort": "low"})
        BatchManager._validate(record, batch["id"])
        for value in (None, "high", [], "medium"):
            with self.subTest(value=value):
                changed = deepcopy(record)
                changed["items"][0]["solver"]["reasoning_effort"] = value
                with self.assertRaises(HarnessError):
                    BatchManager._validate(changed, batch["id"])
        del record["items"][0]["solver"]["reasoning_effort"]
        with self.assertRaises(HarnessError):
            BatchManager._validate(record, batch["id"])

    def test_record_validation_rejects_unknown_fields_and_non_glm_effort(self):
        batch = self.manager.create(self.payload())
        record = deepcopy(self.manager._records[batch["id"]])
        for changes in ({"reasoning_effort": "medium"}, {"reasoning_effort": []},
                        {"unexpected": "low"}, {"solver_pipeline": "baseline"}):
            with self.subTest(changes=changes), self.assertRaises(HarnessError):
                BatchManager._validate({**record, **changes}, batch["id"])
        record["reasoning_effort"] = "low"
        record["models"] = ["invented-model"]
        record["items"][0]["model"] = "invented-model"
        with self.assertRaises(HarnessError):
            BatchManager._validate(record, batch["id"])

    def test_adopted_checkpoint_reasoning_must_match_even_for_legacy_batches(self):
        for campaign, run in (({}, {}), ({}, {"reasoning_effort": None}),
                              ({"reasoning_effort": "low"}, {"reasoning_effort": "low"})):
            _check_solver_pipeline(campaign, run)
        for campaign, run in (({}, {"reasoning_effort": "low"}),
                              ({"reasoning_effort": "low"}, {}),
                              ({"reasoning_effort": "low"}, {"reasoning_effort": "high"})):
            with self.subTest(campaign=campaign, run=run), self.assertRaisesRegex(HarnessError, "reasoning effort"):
                _check_solver_pipeline(campaign, run)

    def test_mismatched_solver_result_is_not_graded(self):
        batch = self.manager.create(self.payload(reasoning_effort="low"))
        self.manager.tick()
        run = self.app.finish_solver("1")
        run["reasoning_effort"] = "high"
        self.manager.tick()
        item = self.manager.get(batch["id"])["items"][0]
        self.assertEqual("failed", item["status"])
        self.assertIsNone(item["solver"])
        self.assertEqual(1, len(self.app.calls))

    def test_retry_reuses_saved_effort(self):
        batch = self.manager.create(self.payload(reasoning_effort="low"))
        self.manager.tick()
        run = self.app.finish_solver("1", status="failed", answers=False)
        run["reasoning_effort"] = "low"
        fixtures.BatchTests.solver_parts(run, {"A": "failed"})
        self.app.external = 4  # Keep the automatic targeted retry queued for inspection.
        self.manager.tick()
        item = self.manager.get(batch["id"])["items"][0]
        self.assertEqual("solver", item["retry_phase"])
        self.assertEqual("low", item["solver"]["reasoning_effort"])
        self.app.external = 0
        self.manager.tick()
        self.assertEqual("solver_retry", self.app.calls[-1][0])
        self.assertEqual(run["id"], self.app.calls[-1][1]["run_id"])
        self.assertEqual("low", self.app.exam_store.run(run["id"])["reasoning_effort"])

    def test_mismatched_retry_checkpoint_is_rejected_before_launch(self):
        batch = self.manager.create(self.payload(reasoning_effort="low"))
        self.manager.tick()
        run = self.app.finish_solver("1", status="failed", answers=False)
        run["reasoning_effort"] = "low"
        fixtures.BatchTests.solver_parts(run, {"A": "failed"})
        self.app.external = 4
        self.manager.tick()
        run["reasoning_effort"] = "high"
        self.app.external = 0
        self.manager.tick()
        self.assertEqual(1, len(self.app.calls))
        self.assertEqual("failed", self.manager.get(batch["id"])["items"][0]["status"])

    def test_recovery_filters_other_reasoning_before_deciding_checkpoint_uniqueness(self):
        batch = self.manager.create(self.payload(reasoning_effort="low"))
        self.manager.tick()
        run = self.app.finish_solver("1")
        fixtures.BatchTests.solver_parts(run, {"A": "ok", "B": "failed"})
        run.update(reasoning_effort="low", status="running",
                   created_at=datetime.now(timezone.utc).isoformat())
        other = deepcopy(run)
        other.update(id="run_" + "f" * 32, reasoning_effort="high")
        self.app.exam_store.runs[other["id"]] = other
        self.app.exam_store._history = lambda: deepcopy(list(self.app.exam_store.runs.values()))
        self.manager.close()
        self.app.jobs.clear()
        restored = BatchManager(self.app, autostart=False)
        self.addCleanup(restored.close)
        result = restored.retry_unfinished_solving({"batch_id": batch["id"],
                                                    "item_ids": [batch["items"][0]["id"]]})
        item = result["items"][0]
        self.assertEqual(run["id"], item["run_id"])
        self.assertEqual("low", item["solver"]["reasoning_effort"])
        self.assertEqual("B", item["retry_question_id"])


if __name__ == "__main__":
    unittest.main()
