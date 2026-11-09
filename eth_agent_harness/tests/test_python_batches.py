"""Python-enabled campaigns retain the ordinary split/format/grade pipeline."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from eth_harness.exam_batches import BatchManager, PYTHON_GRADER_MODEL, _solver_summary
from eth_harness.python_solver import PYTHON_SOLVER_POLICY, QWEN_SOLVER_MODEL
from eth_harness.storage import HarnessError
from test_exam_batches import App, EXAM_A, SECRET


class PythonBatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.app = App(Path(self.temp.name).resolve())
        self.manager = BatchManager(self.app, autostart=False)
        self.addCleanup(self.manager.close)

    def create(self, **overrides):
        return self.manager.create({"name": "Synthetic Python comparison", "exam_ids": [EXAM_A],
                                    "models": [QWEN_SOLVER_MODEL], "grader_model": PYTHON_GRADER_MODEL,
                                    "solver_pipeline": "qwen_python", **overrides})

    def finish_python_solver(self, job_id, **overrides):
        run = self.app.finish_solver(job_id)
        job = self.app.jobs[job_id]
        settings = job.get("python_settings", {"max_model_calls": 8, "max_python_calls": 6})
        run.update(solver_pipeline="qwen_python", python_settings=deepcopy(settings),
                   python_policy=PYTHON_SOLVER_POLICY,
                   python_counts={"model_calls": 2, "http_attempts": 3, "python_calls": 1, "python_failures": 0},
                   execution_mode="markdown_subquestions", answer_formatting_policy="verbatim-answer-format-v1",
                   formatter_model=QWEN_SOLVER_MODEL,
                   subquestion_plan={"policy": "markdown-numbered-groups-v1", "questions": [
                       {"id": "group_1", "answer_labels": ["a"], "depends_on": []}]},
                   markdown_results=[{"question_id": "group_1", "status": "ok", "api_calls": 3,
                                      "raw_response": SECRET, "blocked_by": []}],
                   markdown_question_statuses={"1a": "ok"}, **overrides)
        return run

    def test_start_forwards_frozen_python_settings_then_uses_official_deepseek_grading(self):
        batch = self.create(python_settings={"max_model_calls": 4, "max_python_calls": 2})
        self.assertEqual("solution_pdf", batch["reference_policy"])
        self.assertEqual("until_graded", batch["grading_retry_policy"])
        self.manager.tick()
        self.assertEqual(("solver", {"exam_id": EXAM_A, "model": QWEN_SOLVER_MODEL,
                                     "solver_pipeline": "qwen_python",
                                     "python_settings": {"max_model_calls": 4, "max_python_calls": 2}}), self.app.calls[0])
        run = self.finish_python_solver("1")
        self.manager.tick()
        self.assertEqual(("grader", {"run_id": run["id"], "model": PYTHON_GRADER_MODEL,
                                     "solution_pdf": True}), self.app.calls[1])
        current = self.manager.get(batch["id"])
        summary = current["items"][0]["solver"]
        self.assertEqual(run["python_counts"], summary["python_counts"])
        self.assertEqual(QWEN_SOLVER_MODEL, summary["formatter_model"])
        self.assertNotIn(SECRET, json.dumps(current))
        self.app.finish_grader("2")
        self.manager.tick()
        self.assertEqual("complete", self.manager.get(batch["id"])["status"])

    def test_new_python_defaults_persist_and_survive_restart(self):
        batch = self.create()
        expected = {"max_model_calls": 8, "max_python_calls": 6}
        self.assertEqual(expected, batch["python_settings"])
        restarted = BatchManager(self.app, autostart=False)
        self.addCleanup(restarted.close)
        restored = restarted.get(batch["id"])
        self.assertEqual("qwen_python", restored["solver_pipeline"])
        self.assertEqual(expected, restored["python_settings"])
        restarted.tick()
        self.assertEqual(expected, self.app.calls[0][1]["python_settings"])

    def test_python_rejects_changed_roles_references_and_bad_limits_before_work(self):
        invalid = [
            {"models": ["another-model"]}, {"models": [QWEN_SOLVER_MODEL, "another-model"]},
            {"grader_model": "another-grader"}, {"grader_model": ""},
            {"reference_policy": "available_materials"}, {"solver_pipeline": "unknown"},
            {"python_settings": None}, {"python_settings": {}},
            {"python_settings": {"max_model_calls": True, "max_python_calls": 6}},
            {"python_settings": {"max_model_calls": 0, "max_python_calls": 6}},
            {"python_settings": {"max_model_calls": 8, "max_python_calls": -1}},
            {"python_settings": {"max_model_calls": 101, "max_python_calls": 6}},
            {"python_settings": {"max_model_calls": 8, "max_python_calls": 101}},
            {"python_settings": {"max_model_calls": 8, "max_python_calls": 6, "answer": SECRET}},
        ]
        for override in invalid:
            with self.subTest(override=override), self.assertRaises(HarnessError):
                self.create(**override)
        self.assertEqual([], self.app.calls)
        self.assertEqual([], self.manager.list())

    def test_baseline_schema_and_launch_are_unchanged(self):
        for extra in ({}, {"solver_pipeline": "baseline"}):
            batch = self.manager.create({"name": "Synthetic baseline", "exam_ids": [EXAM_A],
                                         "models": ["ordinary-model"], "grader_model": "ordinary-grader", **extra})
            self.assertNotIn("solver_pipeline", batch)
            self.assertNotIn("python_settings", batch)
            self.assertEqual("available_materials", batch["reference_policy"])
        self.manager.tick()
        self.assertEqual([("solver", {"exam_id": EXAM_A, "model": "ordinary-model"})] * 2, self.app.calls)
        with self.assertRaises(HarnessError):
            self.manager.create({"name": "Bad baseline", "exam_ids": [EXAM_A], "models": ["ordinary-model"],
                                 "grader_model": "ordinary-grader", "python_settings": {"max_model_calls": 8, "max_python_calls": 6}})

    def test_solver_cannot_silently_drop_python_or_formatter_provenance(self):
        for mutation in ({"solver_pipeline": "baseline"}, {"formatter_model": "wrong"},
                         {"python_settings": {"max_model_calls": 1, "max_python_calls": 0}},
                         {"subquestion_plan": None}):
            with self.subTest(mutation=mutation):
                batch = self.create()
                self.manager.tick()
                job_id = str(len(self.app.calls))
                run = self.finish_python_solver(job_id)
                run.update(mutation)
                self.manager.tick()
                item = self.manager.get(batch["id"])["items"][0]
                self.assertEqual("failed", item["status"])
                self.assertIsNone(item["solver"])
                self.assertFalse(any(kind == "grader" for kind, _ in self.app.calls))

    def test_failed_split_preparation_is_reported_without_grading_or_retrying(self):
        for stage in ("whole_problem", "numbered_questions"):
            with self.subTest(stage=stage):
                batch = self.create()
                self.manager.tick()
                job_id = str(len(self.app.calls))
                run = self.finish_python_solver(job_id)
                run.update(status="failed", subquestion_plan=None, markdown_results=[], answers=[],
                           python_counts=dict.fromkeys(run["python_counts"], 0),
                           api_calls=1 if stage == "whole_problem" else 2)
                run.pop("solver_questions")
                run.pop("markdown_question_statuses")
                self.manager.tick()
                item = self.manager.get(batch["id"])["items"][0]
                self.assertEqual("failed", item["status"])
                self.assertEqual("failed", item["solver"]["status"])
                self.assertIsNone(item["solver"]["subquestion_policy"])
                self.assertEqual(run["python_counts"], item["solver"]["python_counts"])
                self.assertEqual({}, item["solver_attempt_counts"])
                self.assertEqual(1, len(item["attempts"]["solver"]))
                self.assertFalse(any(kind != "solver" for kind, _ in self.app.calls))
                self.assertNotIn(SECRET, json.dumps(item))

    def test_missing_numbered_plan_with_any_solver_activity_is_rejected(self):
        self.create()
        self.manager.tick()
        run = self.finish_python_solver("1")
        run.update(status="failed", subquestion_plan=None, markdown_results=[], answers=[])
        run.pop("solver_questions")
        run.pop("markdown_question_statuses")
        with self.assertRaises(HarnessError):
            _solver_summary(run)

    def test_summary_rejects_private_or_invalid_python_counter_fields(self):
        self.create()
        self.manager.tick()
        run = self.finish_python_solver("1")
        for counts in ({**run["python_counts"], "stdout": SECRET}, {**run["python_counts"], "model_calls": -1},
                       {**run["python_counts"], "python_calls": SECRET}):
            with self.subTest(counts=counts), self.assertRaises(HarnessError):
                _solver_summary({**run, "python_counts": counts})

    def test_retry_keeps_frozen_config_and_recorded_attempts(self):
        batch = self.create(python_settings={"max_model_calls": 4, "max_python_calls": 2})
        self.manager.tick()
        run = self.finish_python_solver("1")
        run["status"] = "failed"
        run["markdown_results"][0]["status"] = "failed"
        run["markdown_question_statuses"]["1a"] = "failed"
        self.manager.tick()
        self.assertEqual(("solver_retry", {"run_id": run["id"], "question_id": "group_1",
                                           "exam_id": EXAM_A, "model": QWEN_SOLVER_MODEL}), self.app.calls[-1])
        record = self.manager.get(batch["id"])
        self.assertEqual({"max_model_calls": 4, "max_python_calls": 2}, record["python_settings"])
        self.assertEqual(record["python_settings"], record["items"][0]["solver"]["python_settings"])
        self.assertEqual({"group_1": 1}, record["items"][0]["solver_attempt_counts"])

    def test_counter_history_adds_only_new_python_work_and_skips_copied_or_format_only_work(self):
        batch = self.create()
        self.manager.tick()
        run = self.finish_python_solver("1")
        item = self.manager._records[batch["id"]]["items"][0]
        self.manager._record_solver_attempt(item, run)

        def part(identifier, counts):
            request = {"api_calls": counts["http_attempts"], "usage": {"input_tokens": 3, "output_tokens": 4},
                       "python_metrics": {"counts": deepcopy(counts)}}
            return {"question_id": identifier, "status": "ok", "api_calls": request["api_calls"] + 1,
                    "solver_request": request, "formatting": {"api_calls": 1, "usage": {"input_tokens": 1, "output_tokens": 1}}}

        child = deepcopy(run)
        child.update(id="run_" + "c" * 32, parent_id=run["id"])
        child["markdown_results"] = [
            part("group_1", {"model_calls": 4, "http_attempts": 5, "python_calls": 2, "python_failures": 1}),
            part("copied_group", {"model_calls": 100, "http_attempts": 100, "python_calls": 100, "python_failures": 0}),
        ]
        child["python_counts"] = {"model_calls": 104, "http_attempts": 105, "python_calls": 102, "python_failures": 1}
        item.update(retry_phase="solver", retry_question_id="group_1", _retry_affected=["group_1"])
        self.manager._record_solver_attempt(item, child)
        expected = {"model_calls": 6, "http_attempts": 8, "python_calls": 3, "python_failures": 1}
        self.assertEqual(expected, item["solver"]["python_counts"])

        self.app.exam_store.runs[child["id"]] = deepcopy(child)
        formatting_child = deepcopy(child)
        formatting_child.update(id="run_" + "d" * 32, parent_id=child["id"])
        formatting_child["markdown_results"][0]["solver_reused"] = True
        item.update(retry_phase="solver", retry_question_id="group_1", _retry_affected=["group_1"])
        self.manager._record_solver_attempt(item, formatting_child)
        self.assertEqual(expected, item["solver"]["python_counts"])
        self.assertEqual(dict.fromkeys(expected, 0), item["attempts"]["solver"][-1]["python_counts"])


if __name__ == "__main__":
    unittest.main()
