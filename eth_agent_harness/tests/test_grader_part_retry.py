"""Individual grading retries use invented inputs and temporary files only."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from eth_harness.assessment_store import AssessmentStore
from eth_harness.client import ClientError, Completion
from eth_harness.grading_pipeline import MajorityGradingPipeline
from eth_harness.storage import HarnessError
from test_parallel_assessments import (ControlledPipeline, answer_materials,
                                       run_with_answers)


class GraderPartRetryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = AssessmentStore(Path(temporary.name).resolve())

    def failed_parent(self, count=4, failed=("2", "3")):
        return self.store.assess(run_with_answers(count), answer_materials(count),
                                 ControlledPipeline(count, failed=failed), concurrency=1)

    def test_selected_retry_preserves_successful_and_other_failed_results(self):
        parent = self.failed_parent()
        frozen = deepcopy(parent)
        pipeline = ControlledPipeline(4)
        self.assertEqual(self.store.retryable(parent["id"], question_id="2"), parent)
        child = self.store.retry(parent["id"], pipeline, question_id="2")
        self.assertEqual([call["case"]["question_id"] for call in pipeline.calls], ["2"])
        self.assertEqual(child["parent_id"], parent["id"])
        self.assertNotEqual(child["id"], parent["id"])
        self.assertEqual(child["answer_concurrency"], 1)
        self.assertEqual(child["status"], "partial")
        self.assertEqual(child["summary"]["failed"], 1)
        self.assertEqual(child["summary"]["points"], 3)
        for index in (0, 2, 3):
            self.assertEqual(child["results"][index], parent["results"][index])
        for field in ("cases", "materials", "answer_labels", "input_sha256"):
            self.assertEqual(child[field], parent[field])
        self.assertEqual(self.store.get(parent["id"]), frozen)
        self.assertEqual(self.store.get(child["id"]), child)

    def test_default_retry_still_collects_every_failed_answer(self):
        parent = self.failed_parent()
        pipeline = ControlledPipeline(4)
        child = self.store.retry(parent["id"], pipeline)
        self.assertCountEqual([call["case"]["question_id"] for call in pipeline.calls], ["2", "3"])
        self.assertEqual(child["status"], "complete")

    def test_completed_answer_can_be_regraded_and_recalculates_exam_score(self):
        inventory = [{"question_id": str(index), "answer_id": str(index),
                      "problem": str(index), "subproblem": "", "max_points": 1,
                      "rubric_max_points": 1} for index in (1, 2, 3)]
        parent = self.store.assess(run_with_answers(3), answer_materials(3),
                                   ControlledPipeline(3), inventory=inventory)
        frozen = deepcopy(parent)

        class RevisedPipeline(ControlledPipeline):
            def grade(self, case, **options):
                result = super().grade(case, **options)
                result.update(points=0, verdict="incorrect", reason="The invented result is wrong.")
                result["scores"][0]["points"] = 0
                return result

        pipeline = RevisedPipeline(3)
        self.assertEqual(self.store.retryable(parent["id"], question_id="2"), parent)
        child = self.store.retry(parent["id"], pipeline, question_id="2")
        self.assertEqual([call["case"]["question_id"] for call in pipeline.calls], ["2"])
        self.assertEqual(child["parent_id"], parent["id"])
        self.assertNotEqual(child["id"], parent["id"])
        self.assertEqual(child["status"], "complete")
        self.assertEqual(child["summary"]["points"], 2)
        self.assertEqual(parent["exam_score"]["percent"], 100)
        self.assertAlmostEqual(child["exam_score"]["percent"], 200 / 3)
        for index in (0, 2):
            self.assertEqual(child["results"][index], parent["results"][index])
        for field in ("cases", "materials", "answer_labels", "input_sha256", "grading_context"):
            self.assertEqual(child[field], parent[field])
        self.assertEqual(self.store.get(parent["id"]), frozen)
        self.assertEqual(self.store.get(child["id"]), child)

    def test_successful_selection_in_partial_assessment_does_not_retry_failed_answers(self):
        parent = self.failed_parent()
        pipeline = ControlledPipeline(4)
        child = self.store.retry(parent["id"], pipeline, question_id="1")
        self.assertEqual([call["case"]["question_id"] for call in pipeline.calls], ["1"])
        self.assertEqual(child["status"], "partial")
        self.assertEqual(child["summary"]["failed"], 2)
        self.assertEqual(child["results"][1:], parent["results"][1:])
        self.assertEqual(self.store.get(parent["id"]), parent)

    def test_default_retry_rejects_completed_assessment_without_calls_or_new_history(self):
        parent = self.failed_parent(failed=())
        pipeline = ControlledPipeline(4)
        with self.assertRaisesRegex(HarnessError, "no failed or unfinished"):
            self.store.retryable(parent["id"])
        with self.assertRaisesRegex(HarnessError, "no failed or unfinished"):
            self.store.retry(parent["id"], pipeline)
        self.assertEqual(pipeline.calls, [])
        self.assertEqual(self.store.for_run(run_with_answers(4))["assessments"], [parent])

    def test_selected_completed_answer_failure_replaces_only_its_previous_grade(self):
        parent = self.failed_parent(failed=())
        pipeline = ControlledPipeline(4, failed={"2"})
        child = self.store.retry(parent["id"], pipeline, question_id="2")
        self.assertEqual([call["case"]["question_id"] for call in pipeline.calls], ["2"])
        self.assertEqual(child["status"], "partial")
        self.assertEqual(child["results"][1]["status"], "failed")
        self.assertIsNone(child["results"][1]["points"])
        self.assertEqual(child["summary"]["points"], 3)
        for index in (0, 2, 3):
            self.assertEqual(child["results"][index], parent["results"][index])
        self.assertEqual(self.store.get(parent["id"]), parent)

    def test_a_selected_retry_can_fail_without_retrying_any_other_answer(self):
        parent = self.failed_parent()
        pipeline = ControlledPipeline(4, failed={"2"})
        child = self.store.retry(parent["id"], pipeline, question_id="2")
        self.assertEqual([call["case"]["question_id"] for call in pipeline.calls], ["2"])
        self.assertEqual(child["status"], "partial")
        self.assertEqual(child["summary"]["failed"], 2)
        self.assertEqual(child["results"][2], parent["results"][2])
        self.assertEqual(self.store.get(parent["id"]), parent)

    def test_other_unfinished_answers_remain_ungraded_without_requests(self):
        parent = self.failed_parent()
        parent["status"] = "running"
        parent["results"] = parent["results"][:1]
        parent["summary"] = {"completed": 1, "failed": 0, "total": 4,
                             "scored_count": 1, "points": 1, "max_points": 1}
        self.store._write(parent)
        pipeline = ControlledPipeline(4)
        child = self.store.retry(parent["id"], pipeline, question_id="3")
        self.assertEqual([call["case"]["question_id"] for call in pipeline.calls], ["3"])
        self.assertEqual(child["results"][0], parent["results"][0])
        self.assertEqual([item["status"] for item in child["results"]],
                         ["graded", "failed", "graded", "failed"])
        for index in (1, 3):
            self.assertIsNone(child["results"][index]["points"])
            self.assertEqual(child["results"][index]["api_calls"], 0)
        self.assertEqual(child["status"], "partial")
        self.assertEqual(self.store.get(child["id"]), child)
        self.assertEqual(self.store.get(parent["id"]), parent)

    def test_unknown_and_malformed_selections_are_rejected_before_calls(self):
        parent = self.failed_parent()
        count = len(self.store.for_run(run_with_answers(4))["assessments"])
        for identifier in ("unknown", "../2", "", True, 2, [], {"id": "2"}):
            with self.subTest(question_id=identifier):
                pipeline = ControlledPipeline(4)
                with self.assertRaises(HarnessError):
                    self.store.retryable(parent["id"], question_id=identifier)
                with self.assertRaises(HarnessError):
                    self.store.retry(parent["id"], pipeline, question_id=identifier)
                self.assertEqual(pipeline.calls, [])
        self.assertEqual(len(self.store.for_run(run_with_answers(4))["assessments"]), count)

    def test_frozen_inventory_and_printed_marks_are_not_read_again(self):
        run, materials = run_with_answers(3), answer_materials(3)
        inventory = [{"question_id": str(index), "answer_id": str(index),
                      "problem": str(index), "subproblem": "", "max_points": 1,
                      "rubric_max_points": 1} for index in (1, 2, 3)]
        marking = {"policy": "pdf-printed-points-v1", "warnings": [], "batches": [{
            "batch_id": "problem-1", "status": "read", "api_calls": 1,
            "usage": {"input_tokens": 20, "output_tokens": 10}, "latency_seconds": 0.1,
            "questions": [{"question_id": str(index), "max_points": 1,
                           "evidence": f"Question {index}: 1 point", "marking_instructions": ""}
                          for index in (1, 2, 3)],
            "problem_max_points": 3, "problem_evidence": "Total: 3 points",
            "marking_instructions": "", "supported": True, "reason": "",
        }]}
        parent = self.store.assess(run, materials, ControlledPipeline(3, failed={"2", "3"}),
                                   inventory=inventory, printed_marking=marking)
        pipeline = ControlledPipeline(3)
        child = self.store.retry(parent["id"], pipeline, question_id="2")
        self.assertEqual([call["case"]["question_id"] for call in pipeline.calls], ["2"])
        for field in ("printed_marking", "grading_context", "cases", "materials"):
            self.assertEqual(child[field], parent[field])
        self.assertEqual(child["exam_score"]["failed_count"], 1)
        self.assertIsNone(child["exam_score"]["percent"])
        self.assertEqual(self.store.get(parent["id"]), parent)

    def test_three_fresh_votes_reuse_only_selected_answers_saved_reference(self):
        class Client:
            model = "invented-grader"

            def __init__(self, replies):
                self.replies, self.calls = list(replies), []

            def complete(self, messages, max_tokens=None):
                self.calls.append((deepcopy(messages), max_tokens))
                reply = self.replies.pop(0)
                if isinstance(reply, Exception):
                    raise reply
                return Completion(json.dumps(reply), 20, 10, "stop")

        def reference(identifier):
            return {"reference_solution": f"Independent reference for {identifier}.",
                    "assessable": True, "reason": "All required facts are present."}

        def failed():
            return ClientError("PRIVATE_SYNTHETIC_PROVIDER_DETAIL", code="timeout")

        reply = {"verdict": "correct", "reason": "The answer is correct.",
                 "review_required": False, "review_reason": ""}
        revised = {**reply, "verdict": "incorrect", "reason": "The invented result is wrong."}
        inventory = [{"question_id": str(index), "answer_id": str(index),
                      "problem": str(index), "subproblem": "", "max_points": None,
                      "rubric_max_points": None} for index in (1, 2)]
        for failed_comparison in (True, False):
            with self.subTest(failed_comparison=failed_comparison):
                votes = [failed() for _ in range(3)] if failed_comparison else [reply] * 3
                initial = Client([reference("1"), *votes, reference("2"), *votes])
                parent = self.store.assess(
                    run_with_answers(2), answer_materials(2, mode="reference_free"),
                    MajorityGradingPipeline(initial, vote_concurrency=1),
                    inventory=inventory, concurrency=1)
                self.assertEqual(parent["status"], "failed" if failed_comparison else "complete")
                self.assertEqual(parent["results"][1]["status"],
                                 "failed" if failed_comparison else "needs_review")
                client = Client([revised, revised, revised])
                child = self.store.retry(parent["id"], MajorityGradingPipeline(client, vote_concurrency=1),
                                         question_id="2")
                self.assertEqual(len(client.calls), 3)
                for messages, budget in client.calls:
                    self.assertIn("Independent reference for 2.", json.dumps(messages))
                    self.assertNotIn("Independent reference for 1.", json.dumps(messages))
                    self.assertIsNone(budget)
                self.assertEqual(child["results"][0], parent["results"][0])
                self.assertTrue(child["results"][1]["reference_reused"])
                self.assertEqual(child["results"][1]["api_calls"], 3)
                self.assertEqual(child["results"][1]["reference_solution"], parent["results"][1]["reference_solution"])
                self.assertEqual(child["results"][1]["verdict"], "incorrect")
                self.assertEqual(len(child["results"][1]["voting"]["ballots"]), 3)
                if not failed_comparison:
                    self.assertEqual(parent["exam_score"]["percent"], 100)
                    self.assertEqual(child["exam_score"]["percent"], 50)
                    self.assertEqual(child["results"][1]["status"], "needs_review")
                self.assertEqual(self.store.get(parent["id"]), parent)
                self.assertEqual(self.store.get(child["id"]), child)


if __name__ == "__main__":
    unittest.main()
