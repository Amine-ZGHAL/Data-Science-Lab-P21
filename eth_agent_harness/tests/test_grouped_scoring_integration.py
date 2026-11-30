"""Offline parent-point upgrades over invented saved assessment records."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eth_harness.assessment_store import AssessmentStore
from eth_harness.grading_adapters import build_cases
from eth_harness.grading_pipeline import MajorityGradingPipeline
from eth_harness.grading_preparation import POLICY as MARKING_POLICY
from eth_harness.storage import HarnessError
from test_majority_grading import FakeClient, completion, verdict
from test_multimodal_grading import image_snapshot


def rubric_response(*scores):
    return completion({
        "scores": [{"criterion_id": identifier, "points": points,
                    "reason": "Invented evidence for this criterion."}
                   for identifier, points in scores],
        "review_required": False, "review_reason": "",
    })


def allocation_response():
    return completion({"supported": True, "total": 10, "allocations": [
        {"question_id": "question_a", "max_points": 3},
        {"question_id": "question_b", "max_points": 7},
    ]})


class RecordingPipeline(MajorityGradingPipeline):
    def __init__(self, *responses):
        client = FakeClient(*responses)
        client.model = "invented-grader"
        super().__init__(client, vote_concurrency=1)
        self.cases = []

    def grade(self, case, **options):
        self.cases.append(deepcopy(case))
        return super().grade(case, **options)


class GroupedScoringIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.store = AssessmentStore(self.root)
        self.run = {
            "id": "run_" + "a" * 32, "exam_id": "exam_" + "b" * 32,
            "exam_sha256": "c" * 64, "status": "ok",
            "exam_markdown": "Invented arithmetic: problem 1 has two parts, problem 2 is independent.",
            "answers": [
                {"id": "answer_a", "problem": "1", "subproblem": "a",
                 "answer": "SAVED_ANSWER_A: two plus two is four.", "selected_option": None},
                {"id": "answer_b", "problem": "1", "subproblem": "b",
                 "answer": "SAVED_ANSWER_B: three plus three is six.", "selected_option": "B"},
                {"id": "answer_c", "problem": "2", "subproblem": "",
                 "answer": "SAVED_ANSWER_C: four plus four is eight.", "selected_option": None},
            ],
        }
        self.materials = [
            {"answer_id": "answer_" + suffix, "question": "Invented question " + suffix,
             "reference_solution": "Frozen official reference " + suffix,
             "rubric": ([{"id": "fixed_points", "description": "Correct independent arithmetic.",
                          "max_points": 5}] if suffix == "c" else [])}
            for suffix in ("a", "b", "c")
        ]
        self.cases = build_cases(self.run, self.materials)
        for index, case in enumerate(self.cases, 1):
            case["images"] = [image_snapshot("question/figure-" + str(index) + ".png")]
            case["reference_images"] = [image_snapshot("official/page-" + str(index) + ".png",
                                                       color=(index, index, index))]
        self.inventory = [
            {"question_id": "question_" + suffix, "answer_id": "answer_" + suffix,
             "problem": "2" if suffix == "c" else "1", "subproblem": "" if suffix == "c" else suffix,
             "max_points": 5 if suffix == "c" else None,
             "rubric_max_points": 5 if suffix == "c" else None, "solver_status": "ok",
             **({"point_group": {"id": "problem_1", "max_points": 10, "supported": True}}
                if suffix != "c" else {})}
            for suffix in ("a", "b", "c")
        ]
        self.marking = {
            "policy": MARKING_POLICY, "warnings": [], "batches": [{
                "batch_id": "problem_1", "source_kinds": ["question_text", "solution_text"],
                "status": "needs_review", "questions": [
                    {"question_id": "question_" + suffix, "max_points": None,
                     "evidence": "", "marking_instructions": "Show the arithmetic."}
                    for suffix in ("a", "b")],
                "problem_max_points": 10, "problem_evidence": "Problem 1 [10 points]",
                "marking_instructions": "Partial credit for demonstrated work.",
                "supported": True, "reason": "Child maxima are not printed.",
                "usage": {"input_tokens": 20, "output_tokens": 10},
                "api_calls": 1, "latency_seconds": 0.1,
            }],
        }
        pipeline = RecordingPipeline(
            *(verdict("correct") for _ in range(6)),
            *(rubric_response(("fixed_points", 5)) for _ in range(3)),
        )
        self.parent = self.store.assess(
            self.run, self.materials, pipeline, cases=self.cases, inventory=self.inventory,
            printed_marking=self.marking, concurrency=1,
        )
        self.assertEqual(self.parent["status"], "complete")
        self.assertEqual(self.parent["exam_score"]["status"], "incomplete")
        self.parent_bytes = self.store._path(self.parent["id"]).read_bytes()

    def resolve(self, *, failures=False):
        grades = ([RuntimeError("Invented vote transport failure.") for _ in range(3)] if failures else
                  [rubric_response(("part_1", 3), ("part_2", 3.5)) for _ in range(3)])
        pipeline = RecordingPipeline(allocation_response(), *grades)
        child = self.store.resolve_points(self.parent["id"], self.run, pipeline, concurrency=1)
        return child, pipeline

    def test_only_group_is_regraded_with_three_votes_and_originals_remain_frozen(self):
        original_run = deepcopy(self.run)
        child, pipeline = self.resolve()
        self.assertEqual(self.run, original_run)
        self.assertEqual(self.store._path(self.parent["id"]).read_bytes(), self.parent_bytes)
        self.assertEqual(self.store.get(self.parent["id"]), self.parent)
        self.assertEqual(child["run_id"], self.parent["run_id"])
        self.assertEqual(child["parent_id"], self.parent["id"])
        self.assertEqual(child["new_result_ids"], ["answer_a"])
        self.assertEqual([case["question_id"] for case in pipeline.cases], ["answer_a"])
        self.assertEqual(len(pipeline.client.calls), 4)  # One blind allocation and exactly three ballots.
        self.assertEqual(child["results"][0]["voting"]["total"], 3)
        self.assertEqual(child["results"][0]["api_calls"], 3)
        self.assertEqual(child["results"][1], self.parent["results"][2])
        self.assertEqual(child["cases"][1], self.parent["cases"][2])
        self.assertEqual(child["printed_marking"], self.marking)

        metadata = child["grouped_scoring"]
        self.assertEqual(metadata["original_cases"], self.parent["cases"])
        self.assertEqual(metadata["original_materials"], self.parent["materials"])
        self.assertEqual(metadata["original_inventory"], self.inventory)
        self.assertEqual(metadata["original_marking"], self.marking)
        self.assertEqual([item["max_points"] for item in metadata["groups"][0]["allocations"]], [3, 7])
        self.assertEqual(metadata["groups"][0]["total_basis"], "printed")
        self.assertEqual(metadata["groups"][0]["api_calls"], 1)
        composite = child["cases"][0]
        self.assertEqual(json.loads(composite["answer"]["text"]), [
            {"question_id": "question_" + suffix, "answer": self.cases[index]["answer"]}
            for index, suffix in enumerate(("a", "b"))])
        for case in self.cases[:2]:
            self.assertIn(case["question"], composite["question"])
            self.assertIn(case["context"], composite["context"])
            self.assertIn(case["reference_solution"], composite["reference_solution"])
            for field in ("images", "reference_images"):
                for snapshot in case[field]:
                    self.assertIn(snapshot, composite[field])

        blind_request = json.dumps(pipeline.client.calls[0][0])
        for answer in self.run["answers"]:
            self.assertNotIn(answer["answer"], blind_request)
        self.assertNotIn("Invented evidence for this criterion.", blind_request)
        for case in self.cases[:2]:
            self.assertIn(case["reference_solution"], blind_request)
            self.assertIn(case["reference_images"][0]["data_url"], blind_request)

    def test_grouped_score_counts_known_parent_once_and_labels_estimation(self):
        child, _ = self.resolve()
        score = child["exam_score"]
        self.assertEqual((score["points"], score["max_points"]), (11.5, 15))
        self.assertAlmostEqual(score["percent"], 100 * 11.5 / 15)
        self.assertEqual(score["status"], "complete")
        self.assertEqual(score["scoring_basis"], "grader_estimated")
        self.assertIn("estimated", score["label"].lower())
        self.assertIn("provisional", score["label"].lower())
        self.assertEqual(score["original_question_count"], 3)
        self.assertEqual(score["grouped_parent_count"], 1)
        self.assertEqual(score["total"], 2)
        self.assertEqual(child["summary"]["total"], 2)
        self.assertEqual(score["estimated_total_count"], 0)

    def test_recovered_printed_rubric_keeps_legacy_inventory_and_existing_grade(self):
        # Continuations can add a printed rubric for a recovered answer while
        # retaining the original inventory's absent rubric-total summary.
        self.parent["grading_context"]["inventory"][2]["rubric_max_points"] = None
        self.store._write(self.parent)
        frozen = self.store._path(self.parent["id"]).read_bytes()
        child, pipeline = self.resolve()
        self.assertEqual(self.store._path(self.parent["id"]).read_bytes(), frozen)
        self.assertIsNone(child["grouped_scoring"]["original_inventory"][2]["rubric_max_points"])
        self.assertEqual(child["results"][1], self.parent["results"][2])
        self.assertEqual(child["cases"][1], self.parent["cases"][2])
        self.assertEqual(child["exam_score"]["max_points"], 15)
        self.assertEqual(len(pipeline.client.calls), 4)
        self.assertEqual(self.store.get(child["id"]), child)

    def test_saved_child_reloads_independently_and_tampering_is_rejected(self):
        child, _ = self.resolve()
        self.assertEqual(AssessmentStore(self.root).get(child["id"]), child)
        self.store._path(self.parent["id"]).unlink()  # Saved children retain all required original evidence.
        self.assertEqual(AssessmentStore(self.root).get(child["id"]), child)
        mutations = {
            "changed_allocation": lambda record: record["grouped_scoring"]["groups"][0]["allocations"][0].update(max_points=4),
            "changed_blind_source": lambda record: record["grouped_scoring"]["groups"][0]["source"].update(known_parent_total=12),
            "changed_composite_answer": lambda record: record["cases"][0]["answer"].update(text="Changed answer."),
            "changed_frozen_reference": lambda record: record["grouped_scoring"]["original_cases"][0].update(reference_solution="Changed reference."),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                damaged = deepcopy(child)
                mutate(damaged)
                damaged["input_sha256"] = self.store._input_hash(damaged["cases"])
                self.store._path(child["id"]).write_text(json.dumps(damaged), encoding="utf-8")
                with self.assertRaises(HarnessError):
                    AssessmentStore(self.root).get(child["id"])
        self.store._path(child["id"]).write_text(json.dumps(child), encoding="utf-8")

    def test_repeat_resolution_of_parent_or_child_makes_no_requests(self):
        child, _ = self.resolve()
        for identifier in (self.parent["id"], child["id"]):
            with self.subTest(identifier=identifier):
                pipeline = RecordingPipeline()
                with self.assertRaises(HarnessError):
                    self.store.resolve_points(identifier, self.run, pipeline, concurrency=1)
                self.assertEqual(pipeline.client.calls, [])
                self.assertEqual(pipeline.cases, [])
        self.assertEqual(len(self.store.for_run(self.run)["assessments"]), 2)

    def test_group_retry_reuses_frozen_allocation_and_keeps_unrelated_grade(self):
        child, _ = self.resolve(failures=True)
        self.assertEqual(child["results"][0]["verdict"], "unassessable")
        child_bytes = self.store._path(child["id"]).read_bytes()
        pipeline = RecordingPipeline(*(rubric_response(("part_1", 3), ("part_2", 7)) for _ in range(3)))
        with patch("eth_harness.estimated_points.prepare_grouped_scoring", side_effect=AssertionError("Do not allocate again.")):
            retry = self.store.retry(child["id"], pipeline, concurrency=1)
        self.assertEqual(len(pipeline.client.calls), 3)
        self.assertEqual([case["question_id"] for case in pipeline.cases], ["answer_a"])
        self.assertEqual(retry["new_result_ids"], ["answer_a"])
        self.assertEqual(retry["grouped_scoring"], child["grouped_scoring"])
        self.assertEqual(retry["cases"], child["cases"])
        self.assertEqual(retry["materials"], child["materials"])
        self.assertEqual(retry["printed_marking"], child["printed_marking"])
        self.assertEqual(retry["results"][1], child["results"][1])
        self.assertEqual(retry["exam_score"]["points"], 15)
        self.assertEqual(retry["exam_score"]["max_points"], 15)
        self.assertEqual(self.store._path(child["id"]).read_bytes(), child_bytes)
        self.assertEqual(AssessmentStore(self.root).get(retry["id"]), retry)


if __name__ == "__main__":
    unittest.main()
