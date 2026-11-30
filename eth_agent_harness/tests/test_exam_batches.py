"""Campaign scheduling and privacy checks using invented in-memory jobs only."""
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eth_harness.exam_batches import BatchManager, _new_solver_requests, _solver_summary, _usage
from eth_harness.solver_inputs import DEFAULT_SOLVER_INPUT_POLICY
from eth_harness.storage import HarnessError


EXAM_A = "exam_" + "a" * 32
EXAM_B = "exam_" + "b" * 32
SECRET = "SYNTHETIC-PRIVATE-CONTENT-DO-NOT-REPORT"


class NumberedGroupSummaryTests(unittest.TestCase):
    def test_summary_exposes_pipeline_provenance_without_private_inputs_or_answers(self):
        run = {"status": "ok", "execution_mode": "markdown_subquestions",
               "answer_formatting_policy": "verbatim-answer-format-v1", "formatter_model": "synthetic-qwen",
               "subquestion_plan": {"policy": "markdown-numbered-groups-v1", "questions": []},
               "question_text": SECRET, "raw_response": SECRET,
               "answers": [{"id": "1a", "answer": SECRET}]}
        summary = _solver_summary(run)
        self.assertEqual("markdown_subquestions", summary["execution_mode"])
        self.assertEqual("verbatim-answer-format-v1", summary["answer_formatting_policy"])
        self.assertEqual("synthetic-qwen", summary["formatter_model"])
        self.assertEqual("markdown-numbered-groups-v1", summary["subquestion_policy"])
        self.assertNotIn(SECRET, json.dumps(summary))

    def test_summary_counts_children_while_requests_remain_grouped(self):
        run = {
            "status": "truncated", "answers": [{"id": "one"}, {"id": "two"}],
            "solver_questions": {"questions": [{"question_id": str(index)} for index in range(7)]},
            "subquestion_plan": {"policy": "markdown-numbered-groups-v1", "questions": [
                {"id": "group_1", "answer_labels": ["a", "b"]},
                {"id": "group_2", "answer_labels": ["a", "b"]},
                {"id": "group_3", "answer_labels": ["a", "b", "c"]},
            ]},
            "markdown_results": [
                {"question_id": "group_1", "status": "ok", "blocked_by": []},
                {"question_id": "group_2", "status": "failed", "blocked_by": []},
                {"question_id": "group_3", "status": "failed", "blocked_by": ["group_2"]},
            ],
            "markdown_question_statuses": {str(index): "ok" if index < 2 else "failed" for index in range(7)},
            "usage": {"input_tokens": 10, "output_tokens": 20}, "api_calls": 2,
        }
        summary = _solver_summary(run)
        self.assertEqual((summary["question_count"], summary["completed_count"], summary["failed_count"]), (7, 2, 5))
        self.assertEqual(summary["blocked_count"], 3)
        self.assertEqual(summary["answer_count"], 2)
        self.assertEqual(summary["api_calls"], 2)

    def test_missing_answer_markers_do_not_count_as_solver_coverage(self):
        run = {"status": "ok", "answers": [{"id": "a"}, {"id": "b"}],
               "solver_questions": {"questions": [{"question_id": "a"}, {"question_id": "b"}]},
               "subquestion_plan": {"policy": "markdown-numbered-groups-v1", "questions": [
                   {"id": "one", "answer_labels": ["a", "b"]}]},
               "markdown_results": [{"question_id": "one", "status": "ok", "blocked_by": [],
                                     "formatting": {"missing_answer_ids": ["b"]}}],
               "markdown_question_statuses": {"a": "ok", "b": "ok"}}
        summary = _solver_summary(run)
        self.assertEqual((summary["question_count"], summary["answer_count"],
                          summary["completed_count"], summary["failed_count"]), (2, 1, 1, 1))

    def test_format_retry_usage_excludes_reused_solver_but_includes_new_dependent_calls(self):
        request = lambda tokens: {"api_calls": 1, "usage": {"input_tokens": tokens, "output_tokens": tokens}}
        reused, formatter, dependent, next_formatter = (request(n) for n in (100, 2, 10, 3))
        requests = _new_solver_requests([
            {"solver_request": reused, "solver_reused": True, "formatting": formatter},
            {"solver_request": dependent, "solver_reused": False, "formatting": next_formatter}])
        self.assertEqual(requests, [formatter, dependent, next_formatter])
        self.assertEqual(sum(item["api_calls"] for item in requests), 3)
        self.assertEqual(_usage(requests), {"input_tokens": 15, "output_tokens": 15})


class Store:
    def __init__(self):
        self.runs = {}
        self.assessments = {}

    def catalog(self):
        return [{"id": EXAM_A, "title": "Invented A", "available": True},
                {"id": EXAM_B, "title": "Invented B", "available": True}]

    def run(self, identifier):
        if identifier not in self.runs:
            raise HarnessError("Missing invented run")
        return deepcopy(self.runs[identifier])

    def get(self, identifier):
        return deepcopy(self.assessments[identifier])

    def for_run(self, run):
        return {"assessments": [deepcopy(record) for record in self.assessments.values()
                                if record["run_id"] == run["id"]]}


class App:
    def __init__(self, root):
        self.results = root / "results"
        self.exam_store = Store()
        self.assessment_store = self.exam_store
        self.jobs = {}
        self.calls = []
        self.external = 0
        self.raise_start = None

    def status(self):
        active = [deepcopy(job) for job in self.jobs.values() if job["status"] == "running"]
        return {"active_jobs": active + [{}] * self.external, "max_active_jobs": 4}

    def job(self, identifier):
        if identifier not in self.jobs:
            raise HarnessError("Unknown invented job")
        return deepcopy(self.jobs[identifier])

    def _start(self, kind, payload):
        if self.raise_start:
            raise self.raise_start
        if len(self.status()["active_jobs"]) >= 4:
            raise HarnessError("Full")
        self.calls.append((kind, deepcopy(payload)))
        identifier = str(len(self.calls))
        self.jobs[identifier] = {"status": "running", "kind": kind, **deepcopy(payload)}
        return {"job_id": identifier}

    def start_exam_run(self, payload, *, python_policy=None,
                       solver_input_policy=DEFAULT_SOLVER_INPUT_POLICY):
        return self._start("solver", {**payload,
            **({"python_policy": python_policy} if python_policy is not None else {}),
            **({"solver_input_policy": solver_input_policy} if solver_input_policy is not None else {})})

    def start_exam_assessment(self, payload):
        return self._start("grader", payload)

    def retry_exam_run(self, payload):
        parent = self.exam_store.run(payload["run_id"])
        return self._start("solver_retry", {**payload, "exam_id": parent["exam_id"], "model": parent["model"]})

    def retry_exam_assessment(self, payload):
        parent = self.assessment_store.get(payload["assessment_id"])
        return self._start("grader_retry", {**payload, "run_id": parent["run_id"], "model": parent["model"]})

    def finish_solver(self, identifier, *, status="ok", answers=True, execution_mode=None):
        job = self.jobs[identifier]
        run_id = "run_" + format(int(identifier), "032x")
        run = {"id": run_id, "exam_id": job["exam_id"], "model": job["model"],
               "exam_sha256": "a" * 64,
               "status": status, "raw_response": SECRET, "exam_markdown": SECRET,
               "answers": [{"id": "1a", "answer": SECRET}] if answers else [],
               "solver_questions": {"questions": [{"question": SECRET}]},
               "markdown_results": [{"status": "ok" if answers else "failed", "raw_response": SECRET}],
               "usage": {"input_tokens": 10, "output_tokens": 20}, "api_calls": 1, "latency_seconds": 2,
               "grading": {"finalized": False, "summary": {"points": 0, "max_points": 2, "percent": None}}}
        if execution_mode is not None:
            run["execution_mode"] = execution_mode
            if execution_mode == "markdown_subquestions" and "solver_input_policy" in job:
                run["solver_input_policy"] = job["solver_input_policy"]
        if job["kind"] == "solver_retry":
            parent = self.exam_store.run(job["run_id"])
            run.update(parent_id=parent["id"], execution_mode=parent.get("execution_mode"),
                       subquestion_plan=deepcopy(parent.get("subquestion_plan")),
                       latency_seconds=parent["latency_seconds"] + 2)
            if "solver_input_policy" in parent:
                run["solver_input_policy"] = parent["solver_input_policy"]
        self.exam_store.runs[run_id] = run
        job.update(status="done", run_id=run_id)
        return run

    def finish_grader(self, identifier, *, score_status="complete", direct_id=True):
        job = self.jobs[identifier]
        assessment_id = "assessment_" + format(int(identifier), "032x")
        record = {"id": assessment_id, "run_id": job["run_id"], "model": job["model"],
                  "created_at": datetime.now(timezone.utc).isoformat(),
                  "status": "complete", "prompt_version": "synthetic-majority-3", "kind": "grading",
                  "summary": {"completed": 1, "failed": 0, "total": 1, "points": 1, "max_points": 2},
                  "materials": [{"question": SECRET, "reference_solution": SECRET}],
                  "cases": [{"question": SECRET, "reference_solution": SECRET, "rubric": [{"description": SECRET}]}],
                  "results": [{"mode": "rubric", "reason": SECRET, "usage": {"input_tokens": 30, "output_tokens": 40},
                               "latency_seconds": 3, "api_calls": 3}],
                  "exam_score": {"status": score_status, "points": 1, "max_points": 2,
                                 "percent": 50 if score_status == "complete" else None,
                                 "label": "Provisional exam score", "policy": "provided_points", "total": 1,
                                 "items": [{"problem": SECRET}], "warnings": []}}
        if job["kind"] == "grader_retry":
            record["parent_id"] = job["assessment_id"]
        self.assessment_store.assessments[assessment_id] = record
        job.update(status="done")
        if direct_id:
            job["assessment_id"] = assessment_id
        return record


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.app = App(Path(self.temp.name).resolve())
        self.manager = BatchManager(self.app, autostart=False)
        self.addCleanup(self.manager.close)

    def create(self, *, exams=(EXAM_A,), models=("invented-model",), **options):
        return self.manager.create({"name": "Invented comparison", "exam_ids": list(exams),
                                    "models": list(models), "grader_model": "invented-grader",
                                    "grading_retry_policy": "bounded", **options})

    def test_creation_defaults_to_available_materials(self):
        for options in ({}, {"reference_policy": "available_materials"}):
            with self.subTest(options=options):
                batch = self.create(**options)
                self.assertEqual("available_materials", batch["reference_policy"])
                self.assertTrue(all(item["grading_reference_policy"] == "available_materials"
                                    for item in batch["items"]))

    def test_new_campaign_defaults_to_continuous_grading_retries(self):
        batch = self.manager.create({"name": "New comparison", "exam_ids": [EXAM_A],
                                     "models": ["solver"], "grader_model": "grader"})
        self.assertEqual(batch["grading_retry_policy"], "until_graded")
        self.assertIsNone(batch["items"][0]["retry_not_before"])
        for value in (None, True, [], "unlimited", ""):
            with self.subTest(value=value), self.assertRaises(HarnessError):
                self.create(grading_retry_policy=value)

    def test_continuous_grading_retries_do_not_starve_new_solver_work(self):
        batch = self.create(models=("m1", "m2"), grading_retry_policy="until_graded")
        self.app.external = 3
        self.manager.tick()
        self.app.finish_solver("1")
        self.manager.tick()
        assessment = self.app.finish_grader("2")
        self.grading_results(assessment, {"A": "failed"})
        self.manager.tick()
        current = self.manager.get(batch["id"])
        self.assertEqual("queued_grading", current["items"][0]["status"])
        self.assertEqual("solving", current["items"][1]["status"])
        self.assertEqual(("solver", {"exam_id": EXAM_A, "model": "m2",
                                     "solver_input_policy": DEFAULT_SOLVER_INPUT_POLICY}), self.app.calls[-1])

    def test_continuous_grading_never_removes_solver_attempt_limit(self):
        batch = self.create(grading_retry_policy="until_graded")
        self.manager.tick()
        for number in (1, 2, 3):
            run = self.app.finish_solver(str(number))
            self.solver_parts(run, {"A": "failed"})
            self.manager.tick()
        item = self.manager.get(batch["id"])["items"][0]
        self.assertEqual({"A": 3}, item["solver_attempt_counts"])
        self.assertEqual("failed", item["status"])
        self.assertEqual(len(self.app.calls), 3)

    def test_creation_with_official_solutions_grades_first_assessment_with_references(self):
        batch = self.create(reference_policy="solution_pdf")
        self.assertEqual("solution_pdf", batch["reference_policy"])
        self.assertEqual("solution_pdf", batch["items"][0]["grading_reference_policy"])
        self.assertEqual([], batch["items"][0]["grading_history"])
        self.manager.tick()
        self.assertEqual(("solver", {"exam_id": EXAM_A, "model": "invented-model",
                                     "solver_input_policy": DEFAULT_SOLVER_INPUT_POLICY}), self.app.calls[-1])
        self.app.finish_solver("1")
        self.manager.tick()
        self.assertEqual(("grader", {"run_id": "run_" + "0" * 31 + "1",
                                    "model": "invented-grader", "solution_pdf": True}), self.app.calls[-1])
        self.app.finish_grader("2")
        self.manager.tick()
        current = self.manager.get(batch["id"])
        self.assertEqual("complete", current["status"])
        self.assertEqual([], current["items"][0]["grading_history"])
        self.assertNotIn(SECRET, json.dumps(current))

    def test_creation_reference_policy_survives_restart_before_first_solve(self):
        batch = self.create(reference_policy="solution_pdf")
        restarted = BatchManager(self.app, autostart=False)
        self.addCleanup(restarted.close)
        current = restarted.get(batch["id"])
        self.assertEqual("solution_pdf", current["reference_policy"])
        self.assertEqual("solution_pdf", current["items"][0]["grading_reference_policy"])
        restarted.tick()
        self.app.finish_solver("1")
        restarted.tick()
        self.assertTrue(self.app.calls[-1][1]["solution_pdf"])

    def test_creation_rejects_invalid_reference_policy_without_saving_or_starting(self):
        for value in (None, True, 1, [], {}, "", "solution", "closed_api"):
            with self.subTest(value=value):
                with self.assertRaises(HarnessError):
                    self.create(reference_policy=value)
        with self.assertRaises(HarnessError):
            self.create(reference_policy="solution_pdf", solutions=SECRET)
        self.assertEqual([], self.manager.list())
        self.assertEqual([], self.app.calls)

    def test_official_solution_preparation_failure_never_falls_back_to_reference_free(self):
        batch = self.create(reference_policy="solution_pdf")
        self.manager.tick()
        self.app.finish_solver("1")
        self.app.raise_start = HarnessError("Missing invented solution PDF")
        self.manager.tick()
        self.manager.tick()
        item = self.manager.get(batch["id"])["items"][0]
        self.assertEqual("failed", item["status"])
        self.assertEqual("solution_pdf", item["grading_reference_policy"])
        self.assertIsNone(item["assessment_id"])
        self.assertEqual(["solver"], [kind for kind, _ in self.app.calls])

    @staticmethod
    def solver_parts(run, statuses, *, dependencies=None,
                     solver_input_policy=DEFAULT_SOLVER_INPUT_POLICY):
        dependencies = dependencies or {}
        run["execution_mode"] = "markdown_subquestions"
        if solver_input_policy is not None:
            run["solver_input_policy"] = solver_input_policy
        run["subquestion_plan"] = {"questions": [{"id": key, "depends_on": dependencies.get(key, [])}
                                                 for key in statuses]}
        run["markdown_results"] = []
        for identifier, status in statuses.items():
            blocked = status == "blocked"
            run["markdown_results"].append({"question_id": identifier,
                                            "status": "failed" if blocked else status,
                                            "blocked_by": dependencies.get(identifier, []) if blocked else [],
                                            "usage": {"input_tokens": 0 if blocked else 10, "output_tokens": 0 if blocked else 20},
                                            "api_calls": 0 if blocked else 1, "latency_seconds": 0 if blocked else 1})
        run["answers"] = [{"id": key, "answer": SECRET} for key, status in statuses.items() if status == "ok"]
        run["status"] = "ok" if all(status == "ok" for status in statuses.values()) else "truncated" if run["answers"] else "failed"
        count = sum(item["api_calls"] for item in run["markdown_results"])
        run["api_calls"] = count
        run["usage"] = {"input_tokens": count * 10, "output_tokens": count * 20}

    @staticmethod
    def grading_results(record, statuses, *, marking=False):
        record["results"] = [{"question_id": identifier, "status": status, "verdict": "incorrect" if status == "graded" else "unassessable",
                              "mode": "rubric", "usage": {"input_tokens": 10, "output_tokens": 20},
                              "api_calls": 3, "latency_seconds": 1} for identifier, status in statuses.items()]
        record["status"] = "partial" if "failed" in statuses.values() else "complete"
        record["exam_score"]["status"] = "incomplete" if "failed" in statuses.values() else "complete"
        record["exam_score"]["percent"] = None if "failed" in statuses.values() else 0
        if marking:
            record["printed_marking"] = {"batches": [{"usage": {"input_tokens": 100, "output_tokens": 200}, "api_calls": 1, "latency_seconds": 5}]}

    def test_full_matrix_uses_shared_capacity_and_different_exams_first(self):
        batch = self.create(exams=(EXAM_A, EXAM_B), models=("m1", "m2", "m3"))
        self.app.external = 2
        self.manager.tick()
        self.assertEqual(2, len(self.app.calls))
        self.assertEqual([EXAM_A, EXAM_B], [payload["exam_id"] for _, payload in self.app.calls])
        self.manager.tick()
        self.assertEqual(2, len(self.app.calls))
        current = self.manager.get(batch["id"])
        self.assertEqual(6, current["summary"]["total"])
        self.assertEqual(4, current["summary"]["pending"])
        self.assertEqual(2, current["summary"]["active"])

    def test_finished_solver_is_graded_before_more_solves(self):
        self.create(exams=(EXAM_A, EXAM_B), models=("m1", "m2", "m3"))
        self.manager.tick()
        self.app.finish_solver("1")
        self.manager.tick()
        self.assertEqual("grader", self.app.calls[-1][0])
        self.assertEqual({"run_id": "run_" + "0" * 31 + "1", "model": "invented-grader"}, self.app.calls[-1][1])

    def test_complete_pipeline_returns_only_aggregate_metadata(self):
        batch = self.create()
        self.manager.tick()
        self.app.finish_solver("1")
        self.manager.tick()
        self.app.finish_grader("2")
        self.manager.tick()
        current = self.manager.get(batch["id"])
        self.assertEqual("complete", current["status"])
        item = current["items"][0]
        self.assertEqual(50, item["score"]["percent"])
        self.assertNotIn("items", item["score"])
        self.assertFalse(item["human_score"]["finalized"])
        self.assertEqual(1, item["grading"]["reference_count"])
        self.assertEqual("a" * 64, item["exam_sha256"])
        self.assertNotIn(SECRET, json.dumps(current))
        self.assertNotIn(SECRET, next(self.manager.area.glob("*.json")).read_text())
        self.assertNotIn("_known_assessments", item)
        self.assertEqual(40, item["grading"]["usage"]["output_tokens"])

    def test_no_token_budgets_added_to_either_request(self):
        self.create()
        self.manager.tick()
        self.app.finish_solver("1")
        self.manager.tick()
        for _, payload in self.app.calls:
            self.assertNotIn("budget", payload)
            self.assertNotIn("max_tokens", payload)

    def test_partial_solver_with_usable_answer_is_still_graded(self):
        batch = self.create()
        self.manager.tick()
        self.app.finish_solver("1", status="partial")
        self.manager.tick()
        self.assertEqual("grader", self.app.calls[-1][0])
        self.app.finish_grader("2", score_status="incomplete")
        self.manager.tick()
        item = self.manager.get(batch["id"])["items"][0]
        self.assertEqual("partial", item["status"])
        self.assertIsNone(item["score"]["percent"])
        self.assertEqual(1, item["score"]["points"])

    def test_no_answers_is_visible_failed_without_grading_or_retry(self):
        batch = self.create()
        self.manager.tick()
        self.app.finish_solver("1", status="failed", answers=False)
        self.manager.tick()
        self.manager.tick()
        item = self.manager.get(batch["id"])["items"][0]
        self.assertEqual("failed", item["status"])
        self.assertIsNone(item["score"])
        self.assertEqual(1, len(self.app.calls))

    def test_grading_failure_does_not_use_old_assessment(self):
        batch = self.create()
        self.manager.tick()
        run = self.app.finish_solver("1")
        old = {"id": "assessment_" + "f" * 32, "run_id": run["id"], "model": "invented-grader",
               "created_at": "2000-01-01T00:00:00+00:00", "status": "complete"}
        self.app.assessment_store.assessments[old["id"]] = old
        self.manager.tick()
        self.app.jobs["2"].update(status="failed", error=SECRET)
        self.manager.tick()
        item = self.manager.get(batch["id"])["items"][0]
        self.assertEqual("failed", item["status"])
        self.assertIsNone(item["assessment_id"])
        self.assertNotIn(SECRET, json.dumps(item))

    def test_assessment_fallback_matches_exactly_one_new_record(self):
        batch = self.create()
        self.manager.tick()
        self.app.finish_solver("1")
        self.manager.tick()
        assessment = self.app.finish_grader("2", direct_id=False)
        self.manager.tick()
        self.assertEqual(assessment["id"], self.manager.get(batch["id"])["items"][0]["assessment_id"])

    def test_restart_keeps_uncertain_operations_interrupted_and_pending_resumable(self):
        batch = self.create(exams=(EXAM_A, EXAM_B))
        self.app.external = 3
        self.manager.tick()
        replacement = BatchManager(self.app, autostart=False)
        self.addCleanup(replacement.close)
        self.app.jobs.clear()
        replacement.tick()
        current = replacement.get(batch["id"])
        self.assertEqual("interrupted", current["items"][0]["status"])
        self.assertEqual("solving", current["items"][1]["status"])
        self.assertEqual([EXAM_A, EXAM_B], [payload["exam_id"] for _, payload in self.app.calls])

    def test_missing_job_never_relaunches(self):
        batch = self.create()
        self.manager.tick()
        self.app.jobs.clear()
        self.manager.tick()
        self.manager.tick()
        self.assertEqual("interrupted", self.manager.get(batch["id"])["items"][0]["status"])
        self.assertEqual(1, len(self.app.calls))

    def test_unknown_launch_exception_preserves_durable_intent_and_is_not_retried(self):
        batch = self.create()
        self.app.raise_start = RuntimeError(SECRET)
        self.manager.tick()
        self.app.raise_start = None
        self.manager.tick()
        self.assertEqual("interrupted", self.manager.get(batch["id"])["items"][0]["status"])
        self.assertEqual([], self.app.calls)
        self.assertNotIn(SECRET, json.dumps(self.manager.list()))

    def test_capacity_race_requeues_safely(self):
        batch = self.create()
        original = self.app.start_exam_run
        def fill_then_start(payload, **options):
            self.app.external = 4
            return original(payload, **options)
        self.app.start_exam_run = fill_then_start
        self.manager.tick()
        self.assertEqual("queued", self.manager.get(batch["id"])["items"][0]["status"])
        self.app.start_exam_run = original
        self.app.external = 0
        self.manager.tick()
        self.assertEqual(1, len(self.app.calls))

    def test_invalid_selection_is_rejected_before_any_live_action(self):
        for override in ({"exam_ids": []}, {"models": ["same", "same"]}, {"models": ["bad\nmodel"]},
                         {"models": ["m" * 513]}, {"grader_model": "g" * 513},
                         {"exam_ids": ["../escape"]}, {"exam_ids": ["exam_" + "c" * 32]}, {"extra": True}):
            payload = {"name": "Synthetic", "exam_ids": [EXAM_A], "models": ["m1"], "grader_model": "g"}
            payload.update(override)
            with self.subTest(override=override), self.assertRaises(HarnessError):
                self.manager.create(payload)
        self.assertEqual([], self.app.calls)

    def test_persistence_is_atomic_private_and_survives_restart(self):
        batch = self.create()
        path = self.manager.area / (batch["id"] + ".json")
        self.assertEqual(0o600, path.stat().st_mode & 0o777)
        self.assertEqual([], list(self.manager.area.glob("*.tmp")))
        replacement = BatchManager(self.app, autostart=False)
        self.addCleanup(replacement.close)
        self.assertEqual(batch["id"], replacement.list()[0]["id"])
        with self.assertRaises(HarnessError):
            replacement.get("../../anything")

    def test_damaged_or_content_bearing_record_does_not_enter_report(self):
        batch = self.create()
        path = self.manager.area / (batch["id"] + ".json")
        record = json.loads(path.read_text())
        record["items"][0]["solver"] = {"answer": SECRET}
        path.write_text(json.dumps(record))
        replacement = BatchManager(self.app, autostart=False)
        self.addCleanup(replacement.close)
        self.assertEqual([], replacement.list())
        self.assertTrue(replacement.warnings)
        self.assertIn(SECRET, path.read_text())  # Preserved locally, never exposed.

    def test_metadata_is_detached(self):
        batch = self.create()
        batch["items"][0]["status"] = "complete"
        self.assertEqual("queued", self.manager.get(batch["id"])["items"][0]["status"])

    def test_demo_campaign_is_rejected(self):
        self.app.demo_only = True
        with self.assertRaises(HarnessError):
            self.create()
        self.assertEqual([], self.app.calls)

    def test_durable_launch_intent_precedes_live_work(self):
        batch = self.create()
        original = self.app.start_exam_run
        def inspect_intent(payload, **options):
            saved = json.loads((self.manager.area / (batch["id"] + ".json")).read_text())
            self.assertEqual("starting_solver", saved["items"][0]["status"])
            self.assertIsNone(saved["items"][0]["job_id"])
            return original(payload, **options)
        self.app.start_exam_run = inspect_intent
        self.manager.tick()
        self.assertEqual("solving", self.manager.get(batch["id"])["items"][0]["status"])

    def test_failed_intent_write_prevents_live_work(self):
        self.create()
        with patch.object(self.manager, "_save", side_effect=HarnessError("Synthetic storage failure")):
            with self.assertRaises(HarnessError):
                self.manager.tick()
        self.assertEqual([], self.app.calls)

    def test_ambiguous_new_assessments_never_choose_highest_score(self):
        batch = self.create()
        self.manager.tick()
        self.app.finish_solver("1")
        self.manager.tick()
        record = self.app.finish_grader("2", direct_id=False)
        duplicate = deepcopy(record)
        duplicate["id"] = "assessment_" + "f" * 32
        duplicate["exam_score"]["percent"] = 100
        self.app.assessment_store.assessments[duplicate["id"]] = duplicate
        self.manager.tick()
        item = self.manager.get(batch["id"])["items"][0]
        self.assertEqual("failed", item["status"])
        self.assertIsNone(item["score"])

    def test_partial_grading_counts_never_supply_complete_exam_percentage(self):
        batch = self.create()
        self.manager.tick()
        self.app.finish_solver("1")
        self.manager.tick()
        record = self.app.finish_grader("2", score_status="incomplete")
        record["summary"].update(points=99, max_points=100)
        self.manager.tick()
        item = self.manager.get(batch["id"])["items"][0]
        self.assertEqual(1, item["score"]["points"])
        self.assertIsNone(item["score"]["percent"])

    def test_failed_solver_question_gets_at_most_two_retries(self):
        batch = self.create()
        self.manager.tick()
        for job_id in ("1", "2", "3"):
            run = self.app.finish_solver(job_id)
            self.solver_parts(run, {"A": "failed"})
            self.manager.tick()
        self.manager.tick()
        item = self.manager.get(batch["id"])["items"][0]
        self.assertEqual(["solver", "solver_retry", "solver_retry"], [kind for kind, _ in self.app.calls])
        self.assertEqual({"A": 3}, item["solver_attempt_counts"])
        self.assertEqual(3, len(item["attempts"]["solver"]))
        self.assertEqual("failed", item["status"])
        self.assertEqual(30, item["solver"]["usage"]["input_tokens"])

    def test_blocked_descendant_retains_two_retries_after_prerequisite_recovers(self):
        batch = self.create()
        self.manager.tick()
        variants = [
            {"A": "failed", "B": "blocked", "C": "ok"},
            {"A": "failed", "B": "blocked", "C": "ok"},
            {"A": "ok", "B": "failed", "C": "ok"},
            {"A": "ok", "B": "failed", "C": "ok"},
            {"A": "ok", "B": "ok", "C": "ok"},
        ]
        for number, statuses in enumerate(variants, 1):
            run = self.app.finish_solver(str(number))
            self.solver_parts(run, statuses, dependencies={"B": ["A"]})
            self.manager.tick()
        item = self.manager.get(batch["id"])["items"][0]
        self.assertEqual({"A": 3, "B": 3, "C": 1}, item["solver_attempt_counts"])
        self.assertEqual(["A", "A", "B", "B"], [payload["question_id"] for kind, payload in self.app.calls if kind == "solver_retry"])
        self.assertEqual("grader", self.app.calls[-1][0])
        self.assertEqual(7, item["solver"]["api_calls"])
        self.assertEqual(70, item["solver"]["usage"]["input_tokens"])
        self.assertEqual(10, item["solver"]["latency_seconds"])
        self.assertEqual(5, len({entry["run_id"] for entry in item["attempts"]["solver"]}))

    def test_independent_failed_prerequisites_do_not_spend_blocked_attempts(self):
        batch = self.create()
        self.manager.tick()
        variants = [{"A": "failed", "B": "failed", "C": "blocked"},
                    {"A": "ok", "B": "failed", "C": "blocked"},
                    {"A": "ok", "B": "ok", "C": "ok"}]
        for number, statuses in enumerate(variants, 1):
            run = self.app.finish_solver(str(number))
            self.solver_parts(run, statuses, dependencies={"C": ["A", "B"]})
            self.manager.tick()
        item = self.manager.get(batch["id"])["items"][0]
        self.assertEqual({"A": 2, "B": 2, "C": 1}, item["solver_attempt_counts"])
        self.assertEqual(["A", "B"], [payload["question_id"] for kind, payload in self.app.calls if kind == "solver_retry"])

    def test_valid_solver_answer_is_not_retried(self):
        self.create()
        self.manager.tick()
        run = self.app.finish_solver("1")
        self.solver_parts(run, {"A": "ok"})
        self.manager.tick()
        self.assertEqual(["solver", "grader"], [kind for kind, _ in self.app.calls])

    def test_failed_preparation_is_not_retried_as_a_whole_exam(self):
        batch = self.create()
        self.manager.tick()
        run = self.app.finish_solver("1", status="failed", answers=False)
        run.update(execution_mode="markdown_subquestions", subquestion_plan=None, markdown_results=[],
                   solver_input_policy=DEFAULT_SOLVER_INPUT_POLICY)
        self.manager.tick()
        self.assertEqual(1, len(self.app.calls))
        self.assertEqual("failed", self.manager.get(batch["id"])["items"][0]["status"])

    def test_grader_retries_only_failed_answer_and_counts_actual_new_work(self):
        batch = self.create()
        self.manager.tick()
        self.app.finish_solver("1")
        self.manager.tick()
        for number, status in ((2, "failed"), (3, "failed"), (4, "graded")):
            record = self.app.finish_grader(str(number))
            self.grading_results(record, {"A": status, "B": "graded"}, marking=True)
            self.manager.tick()
        item = self.manager.get(batch["id"])["items"][0]
        self.assertEqual(["A", "A"], [payload["question_id"] for kind, payload in self.app.calls if kind == "grader_retry"])
        self.assertEqual({"A": 3, "B": 1}, item["grading_attempt_counts"])
        self.assertEqual(140, item["grading"]["usage"]["input_tokens"])
        self.assertEqual(13, item["grading"]["api_calls"])
        self.assertEqual(9, item["grading"]["latency_seconds"])
        self.assertEqual(3, len(item["attempts"]["grading"]))
        self.assertEqual(0, item["score"]["percent"])
        self.assertEqual("complete", item["status"])

    def test_failed_grader_answer_stops_after_two_retries(self):
        batch = self.create()
        self.manager.tick()
        self.app.finish_solver("1")
        self.manager.tick()
        for number in (2, 3, 4):
            record = self.app.finish_grader(str(number))
            self.grading_results(record, {"A": "failed"})
            record["results"][0]["api_calls"] = 0  # Local failure still cannot retry forever.
            self.manager.tick()
        self.manager.tick()
        item = self.manager.get(batch["id"])["items"][0]
        self.assertEqual({"A": 3}, item["grading_attempt_counts"])
        self.assertEqual(2, len([kind for kind, _ in self.app.calls if kind == "grader_retry"]))
        self.assertEqual("partial", item["status"])

    def test_needs_review_or_incorrect_grade_is_never_resampled(self):
        batch = self.create()
        self.manager.tick()
        self.app.finish_solver("1")
        self.manager.tick()
        record = self.app.finish_grader("2")
        self.grading_results(record, {"A": "needs_review", "B": "graded"})
        self.manager.tick()
        self.assertEqual(["solver", "grader"], [kind for kind, _ in self.app.calls])
        self.assertEqual(1, len(self.manager.get(batch["id"])["items"][0]["attempts"]["grading"]))

    def complete_campaign(self):
        batch = self.create()
        self.manager.tick()
        run = self.app.finish_solver("1")
        self.solver_parts(run, {"A": "ok", "B": "ok"})
        self.manager.tick()
        assessment = self.app.finish_grader("2")
        self.grading_results(assessment, {"A": "graded", "B": "graded"})
        self.manager.tick()
        return self.manager.get(batch["id"])

    def test_reference_upgrade_regrades_same_saved_answers_and_archives_old_score(self):
        batch = self.complete_campaign()
        original = deepcopy(batch["items"][0])
        saved_run = deepcopy(self.app.exam_store.runs[original["run_id"]])
        saved_assessment = deepcopy(self.app.exam_store.assessments[original["assessment_id"]])
        upgraded = self.manager.use_solution_pdfs(batch["id"])
        self.assertEqual("solution_pdf", upgraded["reference_policy"])
        item = upgraded["items"][0]
        self.assertEqual("solution_pdf", item["grading_reference_policy"])
        self.assertEqual("queued_grading", item["status"])
        self.assertIsNone(item["score"])
        self.assertIsNone(item["assessment_id"])
        self.assertEqual(original["run_id"], item["run_id"])
        self.assertEqual(original["solver_attempt_counts"], item["solver_attempt_counts"])
        self.assertEqual(original["attempts"]["solver"], item["attempts"]["solver"])
        self.assertEqual({}, item["grading_attempt_counts"])
        self.assertEqual([], item["attempts"]["grading"])
        old = item["grading_history"][0]
        self.assertEqual("available_materials", old["reference_policy"])
        self.assertEqual(original["assessment_id"], old["assessment_id"])
        self.assertEqual(original["score"], old["score"])
        self.assertEqual(original["grading_attempt_counts"], old["attempt_counts"])
        self.assertEqual(saved_run, self.app.exam_store.runs[original["run_id"]])
        self.assertEqual(saved_assessment, self.app.exam_store.assessments[original["assessment_id"]])
        self.assertNotIn(SECRET, json.dumps(upgraded))
        self.manager.tick()
        self.assertEqual(("grader", {"run_id": original["run_id"], "model": "invented-grader",
                                    "solution_pdf": True}), self.app.calls[-1])
        self.assertEqual(1, sum(kind.startswith("solver") for kind, _ in self.app.calls))

    def test_reference_upgrade_is_idempotent_even_while_regrading(self):
        batch = self.complete_campaign()
        self.manager.use_solution_pdfs(batch["id"])
        self.manager.tick()
        repeated = self.manager.use_solution_pdfs(batch["id"])
        self.assertEqual("grading", repeated["items"][0]["status"])
        self.assertEqual(1, len(repeated["items"][0]["grading_history"]))
        self.manager.tick()
        self.assertEqual(3, len(self.app.calls))

    def test_reference_upgrade_never_interrupts_current_campaign(self):
        batch = self.create()
        with self.assertRaises(HarnessError):
            self.manager.use_solution_pdfs(batch["id"])
        self.manager.tick()
        with self.assertRaises(HarnessError):
            self.manager.use_solution_pdfs(batch["id"])
        self.assertEqual("available_materials", self.manager.get(batch["id"])["reference_policy"])
        self.assertEqual(1, len(self.app.calls))

    def test_reference_upgrade_has_independent_two_retry_budget(self):
        batch = self.create()
        self.manager.tick()
        run = self.app.finish_solver("1")
        self.solver_parts(run, {"A": "ok"})
        self.manager.tick()
        for number in (2, 3, 4):
            assessment = self.app.finish_grader(str(number))
            self.grading_results(assessment, {"A": "failed"})
            self.manager.tick()
        original = self.manager.get(batch["id"])["items"][0]
        self.assertEqual({"A": 3}, original["grading_attempt_counts"])
        self.manager.use_solution_pdfs(batch["id"])
        self.manager.tick()
        self.assertEqual("grader", self.app.calls[-1][0])
        for number in (5, 6, 7):
            assessment = self.app.finish_grader(str(number))
            self.grading_results(assessment, {"A": "failed"})
            self.manager.tick()
        item = self.manager.get(batch["id"])["items"][0]
        self.assertEqual({"A": 3}, item["grading_attempt_counts"])
        self.assertEqual({"A": 3}, item["grading_history"][0]["attempt_counts"])
        self.assertEqual(original["solver_attempt_counts"], item["solver_attempt_counts"])
        self.assertEqual("partial", item["status"])
        self.assertEqual(3, len(item["attempts"]["grading"]))
        self.assertEqual(3, len(item["grading_history"][0]["attempts"]))

    def test_reference_upgrade_does_not_repeat_failed_solver_without_answers(self):
        batch = self.create()
        self.manager.tick()
        self.app.finish_solver("1", status="failed", answers=False)
        self.manager.tick()
        self.manager.use_solution_pdfs(batch["id"])
        self.manager.tick()
        item = self.manager.get(batch["id"])["items"][0]
        self.assertEqual("failed", item["status"])
        self.assertEqual([], item["grading_history"])
        self.assertEqual(1, len(self.app.calls))

    def test_reference_upgrade_survives_restart_and_loads_legacy_campaign(self):
        batch = self.complete_campaign()
        path = self.manager.area / (batch["id"] + ".json")
        legacy = json.loads(path.read_text())
        legacy.pop("reference_policy")
        for item in legacy["items"]:
            item.pop("grading_reference_policy")
            item.pop("grading_history")
        path.write_text(json.dumps(legacy))
        replacement = BatchManager(self.app, autostart=False)
        self.addCleanup(replacement.close)
        self.assertEqual("available_materials", replacement.get(batch["id"])["reference_policy"])
        upgraded = replacement.use_solution_pdfs(batch["id"])
        restarted = BatchManager(self.app, autostart=False)
        self.addCleanup(restarted.close)
        restored = restarted.get(batch["id"])
        self.assertEqual(upgraded["items"], restored["items"])
        restarted.tick()
        self.assertTrue(self.app.calls[-1][1]["solution_pdf"])

    def test_legacy_solver_summary_loads_with_unknown_provenance(self):
        batch = self.complete_campaign()
        path = self.manager.area / (batch["id"] + ".json")
        legacy = json.loads(path.read_text())
        fields = ("execution_mode", "answer_formatting_policy", "formatter_model", "subquestion_policy")
        legacy.pop("solver_input_policy")
        legacy["items"][0]["solver"].pop("solver_input_policy", None)
        for key in fields:
            legacy["items"][0]["solver"].pop(key)
        path.write_text(json.dumps(legacy))
        restarted = BatchManager(self.app, autostart=False)
        self.addCleanup(restarted.close)
        restored = restarted.get(batch["id"])
        self.assertTrue(all(restored["items"][0]["solver"][key] is None for key in fields))
        self.assertEqual([], restarted.warnings)

    def test_reference_upgrade_archive_rejects_private_content(self):
        batch = self.complete_campaign()
        self.manager.use_solution_pdfs(batch["id"])
        path = self.manager.area / (batch["id"] + ".json")
        bad = json.loads(path.read_text())
        bad["items"][0]["grading_history"][0]["grading"]["answer"] = SECRET
        path.write_text(json.dumps(bad))
        replacement = BatchManager(self.app, autostart=False)
        self.addCleanup(replacement.close)
        self.assertEqual([], replacement.list())
        self.assertTrue(replacement.warnings)


if __name__ == "__main__":
    unittest.main()
