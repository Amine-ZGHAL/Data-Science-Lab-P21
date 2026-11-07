"""Incremental grading uses only invented snapshots and offline clients."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eth_harness.assessment_store import AssessmentStore
from eth_harness.grading_pipeline import MAJORITY_PROMPT_VERSION
from eth_harness.pdf_pages import PdfLibrary
from eth_harness.solution_pdf_preparation import (apply_run_solution_pdf, continue_run_solution_pdf,
                                                 prepare_run_solution_pdf)
from eth_harness.storage import HarnessError
from eth_harness.structured_exams import prepare_grading
from eth_harness.ui_server import UIApp
from test_assessment_store import FakePipeline
from test_pdf_pages import invented_pdf
from test_question_solver import FakeClient, completed, questions
from test_solution_pdf_preparation import colored_pages, split


class ContinuationPipeline(FakePipeline):
    prompt_version = MAJORITY_PROMPT_VERSION
    budget = None


class AssessmentContinuationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        pdfs = self.root / "invented-pdfs"
        pdfs.mkdir()
        self.pdf = pdfs / "Exam_246_sol.pdf"
        invented_pdf(self.pdf, count=1)
        self.library = PdfLibrary(pdfs, renderer=colored_pages)
        document = questions()
        document["questions"].append({**deepcopy(document["questions"][0]),
                                      "question_id": "2a", "problem": "2", "max_points": 4})
        answers = [{"id": item["question_id"], "problem": item["problem"], "subproblem": item["subproblem"],
                    "answer": "Invented response " + item["question_id"], "selected_option": None}
                   for item in document["questions"]]
        self.source = {"id": "run_" + "1" * 32, "exam_id": "exam_" + "a" * 32,
                       "exam_sha256": "b" * 64, "exam_filename": "Exam_246.md", "status": "truncated",
                       "model": "invented-solver", "source_mode": "extracted", "execution_mode": "markdown_subquestions",
                       "solver_questions": document, "answers": answers[:2],
                       "markdown_question_statuses": {"1a": "ok", "1b": "failed", "2a": "failed"},
                       "markdown_results": [{"status": "ok", "answers": answers[:1]},
                                            {"status": "failed", "answers": answers[1:2]}]}
        self.run = {**deepcopy(self.source), "id": "run_" + "2" * 32, "parent_id": self.source["id"],
                    "status": "ok", "answers": deepcopy(answers),
                    "markdown_question_statuses": {"1a": "ok", "1b": "failed", "2a": "ok"}}
        prepare_run_solution_pdf(self.root, self.source, self.library, lambda: FakeClient(completed(split())))
        plan = prepare_grading(self.source, {"questions": document})
        cases = apply_run_solution_pdf(self.root, self.source, plan["cases"])
        self.store = AssessmentStore(self.root)
        self.parent = self.store.assess(self.source, plan["materials"], ContinuationPipeline(failed={"1b"}),
                                        cases=cases, inventory=plan["inventory"], concurrency=1)
        self.runs = {self.source["id"]: self.source, self.run["id"]: self.run}
        self.app = object.__new__(UIApp)
        self.app.root = self.root
        self.app.demo_only = False
        self.app.assessment_store = self.store
        self.app.exam_store = type("FrozenRuns", (), {"run": lambda _, identifier: deepcopy(self.runs[identifier])})()
        self.app._stage = lambda *_: None
        self.app._limited_client = lambda client, _: client
        self.jobs = []

        def start(worker, **metadata):
            self.jobs.append(metadata)
            return worker("synthetic-job")

        self.app._start = start

    def continue_assessment(self, pipeline=None):
        pipeline = pipeline or ContinuationPipeline()
        with patch("eth_harness.__main__.make_client", return_value=pipeline.client) as make, \
                patch("eth_harness.ui_server.MajorityGradingPipeline", return_value=pipeline):
            job = self.app.continue_exam_assessment({"run_id": self.run["id"], "assessment_id": self.parent["id"]})
        make.assert_called_once_with(self.root, "grader", model=self.parent["model"])
        return self.store.get(job["assessment_id"]), pipeline

    def test_only_new_answers_are_graded_and_unresolved_old_grades_are_retained(self):
        original_runs = deepcopy(self.runs)
        self.pdf.unlink()  # The original PDF is not consulted after its snapshot was frozen.
        with patch.object(self.library, "catalog", side_effect=AssertionError("no mutable catalog")):
            result, pipeline = self.continue_assessment()
        self.assertEqual([case["question_id"] for case in pipeline.calls], ["2a"])
        self.assertEqual(result["new_result_ids"], ["2a"])
        self.assertEqual(result["parent_id"], self.parent["id"])
        self.assertEqual(result["run_id"], self.run["id"])
        self.assertEqual(result["results"][:2], self.parent["results"])
        self.assertEqual(result["cases"][:2], self.parent["cases"])
        self.assertEqual(result["materials"][:2], self.parent["materials"])
        self.assertEqual(result["status"], "partial")
        self.assertNotEqual(result["cases"][0]["reference_images"], result["cases"][2]["reference_images"])
        self.assertEqual(self.store.get(self.parent["id"]), self.parent)
        self.assertEqual(self.runs, original_runs)

    def test_targeted_grade_retry_overwrites_continuation_attempt_metadata(self):
        result, _ = self.continue_assessment()
        pipeline = ContinuationPipeline()
        retry = self.store.retry(result["id"], pipeline, question_id="1b")
        self.assertEqual(retry["new_result_ids"], ["1b"])
        self.assertEqual([case["question_id"] for case in pipeline.calls], ["1b"])
        self.assertEqual(retry["results"][2], result["results"][2])

    def test_interrupted_continuation_keeps_old_checkpoints_and_resumes_only_selected_grade(self):
        class Interrupted(ContinuationPipeline):
            def grade(self, case):
                raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.continue_assessment(Interrupted())
        saved = self.store.for_run(self.run)["assessments"][0]
        self.assertEqual(saved["status"], "running")
        self.assertEqual(saved["new_result_ids"], ["2a"])
        self.assertEqual(saved["results"], self.parent["results"])
        pipeline = ContinuationPipeline()
        resumed = self.store.retry(saved["id"], pipeline, question_id="2a")
        self.assertEqual([case["question_id"] for case in pipeline.calls], ["2a"])
        self.assertEqual(resumed["results"][:2], self.parent["results"])
        self.assertEqual(resumed["new_result_ids"], ["2a"])

    def test_failed_solver_retry_can_continue_without_new_grading_calls(self):
        self.run["answers"] = deepcopy(self.source["answers"])
        self.run["markdown_question_statuses"] = deepcopy(self.source["markdown_question_statuses"])
        result, pipeline = self.continue_assessment()
        self.assertEqual(pipeline.calls, [])
        self.assertEqual(result["new_result_ids"], [])
        self.assertEqual(result["results"], self.parent["results"])
        self.assertEqual(result["exam_score"], self.parent["exam_score"])

    def test_changed_previously_failed_answer_gets_new_grade_without_changing_other_results(self):
        self.run["answers"][1]["answer"] = "A recovered invented response"
        result, pipeline = self.continue_assessment()
        self.assertEqual({case["question_id"] for case in pipeline.calls}, {"1b", "2a"})
        self.assertEqual(result["results"][0], self.parent["results"][0])
        self.assertEqual(result["cases"][1]["reference_images"], self.parent["cases"][1]["reference_images"])

    def test_changed_successful_solver_answer_is_rejected_before_job_or_credentials(self):
        self.run["answers"][0]["answer"] = "Unexpected replacement"
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("no credentials")), \
                self.assertRaisesRegex(HarnessError, "successful answers"):
            self.app.continue_exam_assessment({"run_id": self.run["id"], "assessment_id": self.parent["id"]})
        self.assertFalse(self.jobs)

    def test_changed_frozen_plan_or_solver_model_is_rejected_before_job(self):
        original = deepcopy(self.run)
        for change in ({"model": "other-solver"}, {"exam_sha256": "c" * 64},
                       {"subquestion_plan": {"different": True}}, {"parent_id": self.run["id"]}):
            self.runs[self.run["id"]] = {**deepcopy(original), **change}
            with self.subTest(change=change), self.assertRaisesRegex(HarnessError, "matching descendant"):
                self.app.continue_exam_assessment({"run_id": self.run["id"], "assessment_id": self.parent["id"]})
        self.assertFalse(self.jobs)

    def test_multistep_descendant_is_accepted_and_old_frozen_allocations_survive(self):
        middle = {**deepcopy(self.source), "id": "run_" + "3" * 32, "parent_id": self.source["id"]}
        self.runs[middle["id"]] = middle
        self.run["parent_id"] = middle["id"]
        inventory = self.parent["grading_context"]["inventory"]
        for item in inventory:
            item["point_group"] = {"id": "problem_" + item["problem"], "max_points": 12, "supported": True}
        self.store._write(self.parent)
        result, _ = self.continue_assessment()
        for before, after in zip(inventory, result["grading_context"]["inventory"]):
            self.assertEqual({key: value for key, value in before.items() if key not in {"answer_id", "solver_status"}},
                             {key: value for key, value in after.items() if key not in {"answer_id", "solver_status"}})

    def test_saved_printed_rubric_for_missing_answer_is_reused_without_reading_marks(self):
        self.parent["printed_marking"] = {"policy": "printed-points-v2", "warnings": [], "batches": [{
            "batch_id": "problem_2", "source_kinds": ["solution_images"], "status": "read", "api_calls": 1,
            "latency_seconds": 0.1, "usage": {"input_tokens": 20, "output_tokens": 10},
            "questions": [{"question_id": "2a", "max_points": 4, "evidence": "Synthetic printed 4 points", "marking_instructions": ""}],
            "problem_max_points": 4, "problem_evidence": "Synthetic 4 points", "marking_instructions": "",
            "supported": True, "reason": ""}]}
        self.store._write(self.parent)
        with patch("eth_harness.ui_server.prepare_marking", side_effect=AssertionError("no repeated point reading")):
            result, pipeline = self.continue_assessment()
        self.assertEqual(result["printed_marking"], self.parent["printed_marking"])
        self.assertEqual(pipeline.calls[0]["rubric"][0]["max_points"], 4)
        self.assertEqual(result["results"][-1]["points"], 4)

    def test_missing_original_solution_binding_fails_without_grader_calls(self):
        (self.root / "results" / "solution_pdf_runs" / (self.source["id"] + ".json")).unlink()
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("no credentials")), \
                self.assertRaises(HarnessError):
            self.app.continue_exam_assessment({"run_id": self.run["id"], "assessment_id": self.parent["id"]})

    def test_solution_continuation_rejects_changed_inventory_and_preserves_existing_binding(self):
        plan = prepare_grading(self.run, {"questions": self.run["solver_questions"]})
        first = continue_run_solution_pdf(self.root, self.source, self.run, plan["cases"])
        self.assertEqual(continue_run_solution_pdf(self.root, self.source, self.run, plan["cases"]), first)
        changed = deepcopy(self.run)
        changed["solver_questions"]["questions"][-1]["problem"] = "3"
        with self.assertRaisesRegex(HarnessError, "original frozen"):
            continue_run_solution_pdf(self.root, self.source, changed, plan["cases"])


if __name__ == "__main__":
    unittest.main()
