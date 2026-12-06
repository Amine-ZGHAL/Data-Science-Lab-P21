"""Offline assessment scheduling with invented shared answers and ballots."""
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eth_harness.answer_formatter import FULL_RESPONSE_POLICY
from eth_harness.assessment_store import AssessmentStore
from eth_harness.grading_adapters import build_cases
from eth_harness.storage import HarnessError
from test_assessment_store import invented_run
from test_majority_grading import FakeClient, completion, reference, scripted_majority


def replies(ids, uncertain=()):
    vote = {"results": [
        {"question_id": key, "verdict": "unassessable" if key in uncertain else "correct",
         "reason": "Invented arithmetic.", "review_required": key in uncertain,
         "review_reason": "Missing evidence." if key in uncertain else ""}
        for key in ids]}
    return [completion(vote) for _ in range(3)]


def pipeline(*votes):
    client = FakeClient(*votes)
    client.model = "invented-grader"
    return scripted_majority(client)


class FullResponseAssessmentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = AssessmentStore(Path(tmp.name).resolve())
        self.run = invented_run()
        self.run["answer_formatting_policy"] = FULL_RESPONSE_POLICY
        answers = [{"id": key, "problem": "1", "subproblem": key, "selected_option": None,
                    "answer": "  Full working.\nFour. Six.\n"} for key in "abcd"]
        self.run["answers"] = answers
        self.run["markdown_results"] = [{"question_id": "first", "answers": answers[:3]},
                                        {"question_id": "second", "answers": answers[3:]}]
        self.materials = [{"answer_id": key, "rubric": [], "question": "Assess " + key,
                           "reference_solution": "Invented solution " + key} for key in "adbc"]
        self.inventory = [{"answer_id": key, "question_id": key, "problem": "1", "subproblem": key,
                           "max_points": None, "rubric_max_points": None, "solver_status": "ok"}
                          for key in "abcd"]

    def test_checkpoint_and_retry_use_request_id_even_with_identical_text(self):
        grader = pipeline(*replies("abc", "bc"), *replies("d"))
        saved = []
        def checkpoint(_):
            record, = self.store.for_run(self.run)["assessments"]
            saved.append([row["question_id"] for row in record["results"]])
        with patch("eth_harness.assessment_store.question_scope", return_value=nullcontext()) as scope:
            parent = self.store.assess(self.run, self.materials, grader, checkpoint, concurrency=1)
        self.assertEqual([call.args for call in scope.call_args_list], [("first", "grading"), ("second", "grading")])
        self.assertEqual(saved, [[], list("abc"), list("adbc")])
        self.assertEqual(sum(result["api_calls"] for result in parent["results"]), 6)
        self.assertEqual(sum(result["usage"]["input_tokens"] for result in parent["results"]), 120)
        self.assertEqual(len(grader.client.calls), 6)
        first = json.loads(grader.client.calls[0][0][-1]["content"])
        self.assertEqual(first["candidate_answer"]["text"], self.run["answers"][0]["answer"])

        retry = pipeline(*replies("bc"))
        child = self.store.retry(parent["id"], retry)
        self.assertEqual(len(retry.client.calls), 3)
        self.assertEqual(child["results"][:2], parent["results"][:2])
        self.assertEqual([row["verdict"] for row in child["results"]], ["correct"] * 4)
        targeted = self.store.retry(child["id"], pipeline(*replies("a")), question_id="a")
        self.assertEqual(targeted["results"][1:], child["results"][1:])
        self.assertEqual(targeted["results"][0]["voting"]["group_question_ids"], ["a"])
        self.assertEqual(self.store.get(parent["id"]), parent)
        damaged = deepcopy(parent)
        damaged["response_sources"]["b"] = "second"
        with self.assertRaises(HarnessError):
            self.store._write(damaged)

    def test_continuation_groups_only_new_targets(self):
        parent = self.store.assess(self.run, self.materials[:2], pipeline(*replies("a"), *replies("d")),
                                   concurrency=1)
        descendant = {**self.run, "id": "run_" + "e" * 32}
        grader = pipeline(*replies("bc"))
        child = self.store.continue_run(parent["id"], descendant, self.materials,
                                        build_cases(descendant, self.materials), self.inventory, grader)
        self.assertEqual(child["new_result_ids"], ["b", "c"])
        self.assertEqual(child["results"][:2], parent["results"])
        self.assertEqual(len(grader.client.calls), 3)
        self.assertEqual(child["status"], "complete")

    def test_retry_reuses_each_targets_accepted_blind_reference(self):
        materials = [{**item, "reference_solution": ""} for item in self.materials[2:]]
        grader = pipeline(reference(text="Independent B."), reference(text="Independent C."),
                          *[RuntimeError("Synthetic provider error") for _ in range(3)])
        parent = self.store.assess(self.run, materials, grader)
        self.assertEqual(parent["status"], "failed")
        self.assertEqual(sum(row["api_calls"] for row in parent["results"]), 5)
        retry = pipeline(*replies("bc"))
        child = self.store.retry(parent["id"], retry)
        self.assertEqual(child["status"], "complete")
        self.assertEqual(len(retry.client.calls), 3)
        self.assertEqual([row["reference_solution"] for row in child["results"]],
                         ["Independent B.", "Independent C."])
        self.assertTrue(all(row["reference_reused"] for row in child["results"]))

    def test_point_resolution_embeds_one_copy_per_original_solver_response(self):
        for item in self.inventory:
            item["point_group"] = {"id": "problem_1", "max_points": 4, "supported": True}
        parent = self.store.assess(self.run, self.materials, pipeline(*replies("abc"), *replies("d")),
                                   concurrency=1, inventory=self.inventory)
        allocation = completion({"supported": True, "total": 4, "allocations": [
            {"question_id": key, "max_points": 1} for key in "abcd"]})
        score = completion({"scores": [{"criterion_id": "part_" + str(i), "points": 1,
                                        "reason": "Correct arithmetic."} for i in range(1, 5)],
                            "review_required": False, "review_reason": ""})
        child = self.store.resolve_points(parent["id"], self.run, pipeline(allocation, score, score, score))
        self.assertEqual(child["status"], "complete")
        composite, = child["cases"]
        rows = json.loads(composite["answer"]["text"])
        self.assertEqual([row["question_ids"] for row in rows], [list("abc"), ["d"]])
        self.assertTrue(all(row["answer"]["text"] == self.run["answers"][0]["answer"] for row in rows))
        self.assertEqual(self.store.get(child["id"]), child)
        self.assertEqual(self.store.get(parent["id"]), parent)
