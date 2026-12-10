"""Plan-and-verify launch, persistence and aggregate-only accounting."""
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from eth_harness.__main__ import parser
from eth_harness.answer_formatter import FULL_RESPONSE_POLICY
from eth_harness.client import Completion
from eth_harness.exam_batches import BatchManager, PYTHON_GRADER_MODEL, _check_solver_pipeline
from eth_harness.python_exam import expected_model, make_python_exam_client
from eth_harness.python_solver import LEGACY_PYTHON_SOLVER_POLICY, PYTHON_SOLVER_POLICY
from eth_harness.retry_models import QWEN_FP8_MODEL, validate_retry_model_override
from eth_harness.solver_retry_policy import retry_candidates
from eth_harness.plan_verify import POLICY, solve
from eth_harness.storage import HarnessError
from test_answer_selection_backend import CONFIG
from test_exam_batches import App, EXAM_A, SECRET
from test_ui import UITestCase
from test_python_exam import Tool


class PlanVerifyLaunchTests(UITestCase):
    def setUp(self):
        super().setUp()
        self.app.exam_store = Mock()
        self.app.exam_store.exam.return_value = {"available": True}
        self.payload = {"exam_id": EXAM_A, "model": "synthetic", "plan_verify": POLICY}

    def test_opt_in_uses_standard_client_and_default_is_unchanged(self):
        self.assertTrue(parser().parse_args(["exam-run", "--exam", "invented.md", "--plan-verify"]).plan_verify)
        self.assertEqual(self.app.status()["plan_verify"], POLICY)
        self.app.exam_store.run_exam.return_value = "invented-run"
        for policy in (POLICY, None):
            with patch("eth_harness.__main__.make_client", return_value=Mock(model="synthetic")) as factory:
                self.finish(self.app, self.app.start_exam_run(dict(self.payload, plan_verify=policy)))
            factory.assert_called_once_with(self.root, "solver", model="synthetic")
            options = self.app.exam_store.run_exam.call_args.kwargs
            self.assertTrue(options["markdown_numbered_groups"])
            self.assertEqual(options.get("plan_verify"), policy)
            if policy is None:
                self.assertNotIn("plan_verify", options)
            self.assertNotIn("judge_factory", options)

    def test_python_stages_use_selected_pipeline_and_settings(self):
        self.assertTrue(self.app.status()["plan_verify_python"])
        self.app.exam_store.run_exam.return_value = "synthetic-python-run"
        for pipeline in ("qwen_python", "deepseek_python"):
            settings = {"max_python_calls": 2, "max_model_calls": 4}
            payload = dict(self.payload, solver_pipeline=pipeline, python_settings=settings, model="")
            client = Mock(model=expected_model(pipeline))
            with patch.object(self.app, "_python_solver_client", return_value=client):
                self.finish(self.app, self.app.start_exam_run(payload))
            args = self.app.exam_store.run_exam.call_args
            self.assertIs(args.args[1], client)
            self.assertEqual(args.kwargs["plan_verify"], POLICY)
            self.assertEqual(args.kwargs["solver_pipeline"], pipeline)
            self.assertEqual(args.kwargs["python_settings"], settings)
            self.assertEqual(args.kwargs["python_policy"], PYTHON_SOLVER_POLICY)
            self.assertNotIn("judge_factory", args.kwargs)

    def test_incompatible_requests_are_rejected_before_dispatch(self):
        with patch.object(self.app, "_start") as start:
            for changes in ({"plan_verify": True}, {"plan_verify": {}}, {"plan_verify": "unknown"},
                            {"answer_selection": CONFIG}, {"solver_pipeline": "qwen_python", "model": "", "answer_selection": CONFIG}):
                with self.subTest(changes=changes), self.assertRaises(HarnessError):
                    self.app.start_exam_run(dict(self.payload, **changes))
            with self.assertRaises(HarnessError):
                self.app.start_exam_run(dict(self.payload, solver_pipeline="qwen_python", model=""),
                                        python_policy=LEGACY_PYTHON_SOLVER_POLICY, solver_input_policy=None)
            for exam in ({"structured_questions": {}}, {"source_mode": "pdf_pages"}):
                self.app.exam_store.exam.return_value = exam
                with self.assertRaises(HarnessError):
                    self.app.start_exam_run(self.payload)
            with self.assertRaises(HarnessError):
                self.app.retry_exam_run({"run_id": "invented-run", "question_id": "q1", "plan_verify": POLICY})
            start.assert_not_called()


class PlanVerifyBatchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.app = App(Path(temp.name).resolve())
        self.manager = BatchManager(self.app, autostart=False)
        self.addCleanup(self.manager.close)
        self.payload = {"name": "Invented", "exam_ids": [EXAM_A], "models": ["synthetic"],
                        "grader_model": "grader", "plan_verify": POLICY}

    def test_campaign_rejects_mixed_modes_and_structured_exams(self):
        for changes in ({"plan_verify": 1}, {"answer_selection": CONFIG}):
            with self.assertRaises(HarnessError):
                self.manager.create(dict(self.payload, **changes))
        with patch.object(self.app.exam_store, "catalog", return_value=[{"id": EXAM_A, "structured": True}]):
            with self.assertRaises(HarnessError):
                self.manager.create(self.payload)
        self.assertFalse(self.manager._records)

    def test_interrupted_standard_launch_excludes_python_run_on_same_model(self):
        batch = self.manager.create(dict(self.payload, models=[expected_model("qwen_python")],
                                         reference_policy="solution_pdf"))
        self.manager.tick()
        run = self.app.finish_solver("1", status="running", answers=False, execution_mode="markdown_subquestions")
        run.update(created_at=datetime.now(timezone.utc).isoformat(), plan_verify=POLICY, plan_verify_results={},
                   answer_formatting_policy=FULL_RESPONSE_POLICY, api_calls=0, markdown_results=[],
                   subquestion_plan={"policy": "markdown-numbered-groups-v1", "questions": [
                       {"id": "q1", "answer_labels": ["a"], "depends_on": []}]})
        other = dict(run, id="run_" + "2" * 32, solver_pipeline="qwen_python",
                     python_settings={"max_model_calls": 8, "max_python_calls": 6}, python_policy=PYTHON_SOLVER_POLICY)
        self.app.exam_store._history = lambda: [run, other]
        self.manager.close()
        self.app.jobs.clear()
        restored = BatchManager(self.app, autostart=False)
        self.addCleanup(restored.close)
        result = restored.retry_unfinished_solving({"batch_id": batch["id"], "item_ids": [batch["items"][0]["id"]]})
        self.assertEqual(result["items"][0]["run_id"], run["id"])
        self.assertEqual(result["items"][0]["retry_question_id"], "q1")

    def test_saved_python_campaign_requires_current_policy(self):
        pipeline = "deepseek_python"
        batch = self.manager.create(dict(self.payload, solver_pipeline=pipeline, models=[expected_model(pipeline)],
                                         grader_model=PYTHON_GRADER_MODEL))
        self.manager.tick()
        self.assertEqual(self.app.calls[0][1]["solver_pipeline"], pipeline)
        self.assertEqual(self.app.calls[0][1]["plan_verify"], POLICY)
        invalid = deepcopy(self.manager._records[batch["id"]])
        invalid.pop("solver_input_policy")
        invalid.pop("python_policy")
        with self.assertRaises(HarnessError):
            BatchManager._validate(invalid, batch["id"])
        invalid["python_policy"] = LEGACY_PYTHON_SOLVER_POLICY
        with self.assertRaises(HarnessError):
            BatchManager._validate(invalid, batch["id"])

    def test_campaign_reloads_and_charges_only_new_stages_after_retry(self):
        self.check_retry_counts()

    def test_python_campaign_charges_each_tool_and_model_call_once(self):
        self.payload.update(solver_pipeline="qwen_python", models=[expected_model("qwen_python")],
                            grader_model=PYTHON_GRADER_MODEL)
        self.check_retry_counts()

    def check_retry_counts(self):
        batch = self.manager.create(self.payload)
        python = "python_settings" in batch
        manager = BatchManager(self.app, autostart=False)
        self.addCleanup(manager.close)
        manager.tick()
        self.assertEqual(self.app.calls[0][1]["plan_verify"], POLICY)
        record = manager._records[batch["id"]]
        item = record["items"][0]
        run = self.app.finish_solver("1", status="failed", answers=False, execution_mode="markdown_subquestions")
        with self.assertRaises(HarnessError):
            _check_solver_pipeline(record, run)
        solver = Mock(model=run["model"])
        checkpoints = []
        options = {"on_checkpoint": checkpoints.append}
        if python:
            run.update({key: batch[key] for key in ("solver_pipeline", "python_settings", "python_policy")})
            run["python_counts"] = dict(model_calls=4, http_attempts=4, python_calls=1, python_failures=0)
            options["python_settings"] = batch["python_settings"]
            tool_call = "<python>print(7)</python>"
            outputs = (tool_call, SECRET, SECRET, "malformed", tool_call, "PASS")
            solver.complete_stream.side_effect = [Completion(value, 10, 4, "stop") for value in outputs]
            solver = make_python_exam_client(solver, Tool())
        else:
            outputs = (SECRET, SECRET, "malformed", "PASS")
            solver.complete.side_effect = [Completion(value, 10, 4, "stop") for value in outputs]
        initial_calls = 4 if python else 3
        failed = solve(solver, "system", "task", None, **options)
        self.assertEqual(failed["status"], "invalid_output")
        run.update(plan_verify=POLICY, plan_verify_results={"q1": checkpoints[-1]},
                   answer_formatting_policy=FULL_RESPONSE_POLICY,
                   subquestion_plan={"policy": "markdown-numbered-groups-v1", "questions": [
                       {"id": "q1", "answer_labels": ["a"], "depends_on": []}]},
                   markdown_question_statuses={"1a": "failed"}, api_calls=initial_calls,
                   usage={"input_tokens": 10 * initial_calls, "output_tokens": 4 * initial_calls},
                   markdown_results=[{"question_id": "q1", "status": "invalid_output", "api_calls": 1,
                                      "solver_request": failed}])
        _check_solver_pipeline(record, run)
        self.assertTrue(retry_candidates(run)[0]["eligible"])
        with self.assertRaises(HarnessError):
            validate_retry_model_override(run, "q1", QWEN_FP8_MODEL)
        manager._record_solver_attempt(item, run)
        chosen = solve(solver, "system", "task", None, checkpoint=checkpoints[-1], **options)
        child = dict(run, id="run_" + "2" * 32, parent_id=run["id"], status="ok",
                     plan_verify_results={"q1": checkpoints[-1]}, markdown_question_statuses={"1a": "ok"},
                     markdown_results=[{"question_id": "q1", "status": "ok", "api_calls": 1,
                                        "solver_request": chosen}])
        item.update(retry_phase="solver", retry_question_id="q1", _retry_affected=["q1"])
        manager._record_solver_attempt(item, child)
        attempt = item["attempts"]["solver"][-1]
        self.assertEqual(attempt["api_calls"], len(outputs) - initial_calls)
        self.assertEqual(item["solver"]["usage"], {"input_tokens": 10 * len(outputs), "output_tokens": 4 * len(outputs)})
        counts = dict(groups=1, passed=1, unverified=0, planner_calls=1, worker_calls=1, verifier_calls=2, fix_calls=0)
        if python:
            self.assertEqual(attempt["python_counts"], dict(model_calls=2, http_attempts=2, python_calls=1, python_failures=0))
            self.assertEqual(item["solver"]["python_counts"], dict(model_calls=6, http_attempts=6, python_calls=2, python_failures=0))
            counts.update(planner_calls=2, verifier_calls=3, planner_python_calls=1, worker_python_calls=0,
                          verifier_python_calls=1, fix_python_calls=0)
        self.assertEqual(item["solver"]["plan_verify_counts"], counts)
        self.assertNotIn(SECRET, json.dumps(item))
        BatchManager._validate(record, batch["id"])
        invalid = deepcopy(record)
        invalid["items"][0]["solver"]["plan_verify_counts"]["private_text"] = SECRET
        with self.assertRaises(HarnessError):
            BatchManager._validate(invalid, batch["id"])
