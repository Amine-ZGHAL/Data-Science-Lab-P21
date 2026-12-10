"""Assessment persistence tests use invented in-memory data and temporary files."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eth_harness.assessment_store import AssessmentStore
from eth_harness.grading_adapters import build_cases
from eth_harness.grading_contracts import grading_mode
from eth_harness.storage import HarnessError
from test_majority_grading import FakeClient as MajorityClient, reference, scripted_majority, verdict


def invented_run():
    return {"id": "run_" + "a" * 32, "exam_id": "exam_" + "b" * 32,
            "exam_sha256": "c" * 64, "exam_markdown": "Invented exam: 1. Two plus two? 2. Three plus three?",
            "status": "ok", "answers": [
                {"id": "1", "problem": "1", "subproblem": "", "answer": "Four.", "selected_option": None},
                {"id": "2", "problem": "2", "subproblem": "", "answer": "Six.", "selected_option": "B"}],
            "grading": {"revision": 7, "notes": "MANUAL_PRIVATE_SENTINEL"}}


def materials():
    return [{"answer_id": str(index), "question": "", "reference_solution": "",
             "rubric": [{"id": "correct", "description": "Correct result", "max_points": index}]}
            for index in (1, 2)]


class FakePipeline:
    class Client:
        model = "invented-grader"

    client = Client()
    budget = 4096

    def __init__(self, failed=(), callback=None):
        self.failed = failed
        self.calls = []
        self.callback = callback

    def grade(self, case):
        self.calls.append(copy.deepcopy(case))
        if self.callback:
            self.callback(case)
        if case["question_id"] in self.failed:
            raise RuntimeError("PRIVATE_PROVIDER_EXCEPTION")
        rubric = case["rubric"]
        return {"question_id": case["question_id"], "mode": grading_mode(case), "status": "graded",
                "points": sum(item["max_points"] for item in rubric) if rubric else None,
                "max_points": sum(item["max_points"] for item in rubric) if rubric else None,
                "scores": [{"criterion_id": item["id"], "points": item["max_points"], "reason": "Correct arithmetic."}
                           for item in rubric], "verdict": "correct", "reason": "Correct arithmetic.",
                "review_required": True, "review_reason": "Human review required.",
                "reference_solution": case["reference_solution"], "usage": {"input_tokens": 30, "output_tokens": 20},
                "reference_reused": False,
                "api_calls": 1, "latency_seconds": 0.1}


class AssessmentStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.store = AssessmentStore(self.root)
        self.run = invented_run()

    def test_constructor_and_empty_history_do_not_create_or_load_files(self):
        self.assertFalse(self.store.area.exists())
        with patch("eth_harness.storage.load_env", side_effect=AssertionError("key access")):
            self.assertEqual(self.store.for_run(self.run), {"assessments": [], "materials": [], "warnings": []})
        self.assertFalse(self.store.area.exists())

    def test_saved_input_checkpoint_reload_and_separate_manual_data(self):
        original = copy.deepcopy(self.run)
        checks = []

        def checkpoint(case):
            record = self.store.for_run(self.run)["assessments"][0]
            checks.append((record["status"], len(record["results"])))
            self.assertEqual(record["cases"], build_cases(self.run, materials()))

        pipeline = FakePipeline(callback=checkpoint)
        record = self.store.assess(self.run, materials(), pipeline, concurrency=1)
        self.assertEqual(checks, [("running", 0), ("running", 1)])
        self.assertEqual(record["status"], "complete")
        self.assertEqual(record["summary"], {"completed": 2, "failed": 0, "total": 2,
                                            "scored_count": 2, "points": 3, "max_points": 3})
        self.assertEqual(AssessmentStore(self.root).get(record["id"]), record)
        self.assertEqual(self.run, original)
        self.assertNotIn("MANUAL_PRIVATE_SENTINEL", json.dumps(record))
        self.assertEqual(os.stat(self.store._path(record["id"])).st_mode & 0o777, 0o600)
        self.assertEqual(os.stat(self.store.area).st_mode & 0o777, 0o700)

    def test_failed_parts_are_not_zero_and_retry_preserves_parent(self):
        first = self.store.assess(self.run, materials(), FakePipeline(failed={"2"}))
        self.assertEqual(first["status"], "partial")
        self.assertEqual(first["summary"]["failed"], 1)
        self.assertEqual(first["summary"]["max_points"], 1)
        self.assertIsNone(first["results"][1]["points"])
        self.assertNotIn("PRIVATE_PROVIDER_EXCEPTION", json.dumps(first))
        retry = FakePipeline()
        second = self.store.retry(first["id"], retry)
        self.assertEqual([case["question_id"] for case in retry.calls], ["2"])
        self.assertEqual(second["parent_id"], first["id"])
        self.assertEqual(second["results"][0], first["results"][0])
        self.assertEqual(second["status"], "complete")
        self.assertNotEqual(second["id"], first["id"])
        self.assertEqual(self.store.get(first["id"]), first)

    def test_all_failures_have_no_score(self):
        result = self.store.assess(self.run, materials(), FakePipeline(failed={"1", "2"}))
        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["summary"]["points"])
        self.assertIsNone(result["summary"]["max_points"])

    def test_parent_point_coverage_survives_storage_and_targeted_retry(self):
        inventory = [{"question_id": str(index), "answer_id": str(index), "problem": "1",
                      "subproblem": str(index), "max_points": index, "rubric_max_points": index,
                      "point_group": {"id": "problem-1", "max_points": 5, "supported": True}}
                     for index in (1, 2)]
        first = self.store.assess(self.run, materials(), FakePipeline(failed={"2"}), inventory=inventory)
        second = self.store.retry(first["id"], FakePipeline(), question_id="2")
        self.assertEqual(second["grading_context"]["inventory"], inventory)
        self.assertEqual(second["status"], "complete")  # Both grading requests completed.
        self.assertEqual(second["exam_score"]["status"], "incomplete")  # Printed coverage did not.
        self.assertEqual((second["exam_score"]["points"], second["exam_score"]["max_points"]), (3, 5))
        self.assertIsNone(second["exam_score"]["percent"])
        self.assertEqual(AssessmentStore(self.root).get(second["id"]), second)
        unnecessary = FakePipeline()
        with self.assertRaises(HarnessError):
            self.store.retry(second["id"], unnecessary)
        self.assertFalse(unnecessary.calls)  # A point-allocation gap is not an unresolved grade.

    def unassessable_majority_parent(self):
        references = [{"answer_id": str(index), "question": "", "reference_solution": text, "rubric": []}
                      for index, text in ((1, "Two plus two is four."), (2, "Three plus three is six."))]
        client = MajorityClient(verdict("correct"), verdict("correct"), RuntimeError("Invented failed ballot"),
                                verdict("correct"), verdict("partially_correct"), verdict("incorrect"))
        client.model = "invented-grader"
        parent = self.store.assess(self.run, references, scripted_majority(client), concurrency=1)
        self.assertEqual(parent["status"], "complete")  # All requests returned valid responses.
        self.assertEqual(parent["results"][0]["verdict"], "correct")
        self.assertEqual(parent["results"][0]["status"], "needs_review")
        self.assertEqual(parent["results"][1]["verdict"], "unassessable")
        self.assertIsNone(parent["results"][1]["voting"]["winner"])
        return parent

    def test_bulk_retry_includes_unassessable_majority_but_preserves_substantive_review_grade(self):
        parent = self.unassessable_majority_parent()
        self.assertEqual(self.store.retryable(parent["id"]), parent)
        client = MajorityClient(verdict("correct"), verdict("correct"), verdict("correct"))
        client.model = "invented-grader"
        child = self.store.retry(parent["id"], scripted_majority(client))
        self.assertEqual(len(client.calls), 3)
        self.assertEqual(child["results"][0], parent["results"][0])
        self.assertEqual(child["results"][1]["verdict"], "correct")
        self.assertEqual(child["cases"], parent["cases"])
        self.assertEqual(child["materials"], parent["materials"])
        self.assertEqual(child["parent_id"], parent["id"])
        self.assertEqual(self.store.get(parent["id"]), parent)
        self.assertEqual(self.store.get(child["id"]), child)

    def test_targeted_retry_accepts_unassessable_majority_with_fresh_votes(self):
        parent = self.unassessable_majority_parent()
        client = MajorityClient(verdict("correct"), verdict("correct"), verdict("correct"))
        client.model = "invented-grader"
        child = self.store.retry(parent["id"], scripted_majority(client), question_id="2")
        self.assertEqual(len(client.calls), 3)
        self.assertEqual(child["results"][0], parent["results"][0])
        self.assertEqual(child["results"][1]["verdict"], "correct")
        self.assertEqual(child["results"][1]["reference_solution"], parent["results"][1]["reference_solution"])

    def test_bulk_retry_collects_failed_and_unassessable_without_changing_summary_schema(self):
        class MixedPipeline(FakePipeline):
            def grade(self, case):
                result = super().grade(case)
                result.update(status="needs_review", verdict="unassessable")
                return result

        parent = self.store.assess(self.run, materials(), MixedPipeline(failed={"1"}))
        self.assertEqual(parent["status"], "partial")
        retry = FakePipeline()
        child = self.store.retry(parent["id"], retry)
        self.assertEqual({case["question_id"] for case in retry.calls}, {"1", "2"})
        self.assertEqual(child["status"], "complete")
        self.assertEqual(set(child["summary"]), set(parent["summary"]))
        self.assertEqual(self.store.get(parent["id"]), parent)

    def test_unassessable_reference_is_regenerated_but_valid_reference_survives_vote_disagreement(self):
        no_reference = [{"answer_id": "1", "question": "Two plus two?", "reference_solution": "", "rubric": []}]
        for assessable in (False, True):
            with self.subTest(reference_assessable=assessable):
                initial = [reference(assessable=assessable,
                                     text="Two plus two is four." if assessable else "An unreliable guess.")]
                if assessable:
                    initial.extend([verdict("correct"), verdict("partially_correct"), verdict("incorrect")])
                first_client = MajorityClient(*initial)
                first_client.model = "invented-grader"
                parent = self.store.assess(self.run, no_reference, scripted_majority(first_client))
                self.assertEqual(parent["results"][0]["verdict"], "unassessable")
                replies = [verdict("correct"), verdict("correct"), verdict("correct")]
                if not assessable:
                    replies.insert(0, reference(text="Two plus two is four."))
                next_client = MajorityClient(*replies)
                next_client.model = "invented-grader"
                child = self.store.retry(parent["id"], scripted_majority(next_client))
                result = child["results"][0]
                self.assertEqual(len(next_client.calls), 3 if assessable else 4)
                self.assertEqual(result["verdict"], "correct")
                self.assertEqual(result["reference_reused"], assessable)
                self.assertEqual(result["reference_solution"], "Two plus two is four.")
                self.assertEqual(result["voting"]["reference_generation"]["status"],
                                 "reused" if assessable else "generated")
                self.assertEqual(self.store.get(parent["id"]), parent)

    def test_interrupted_run_retries_only_missing_parts(self):
        class Interrupted(FakePipeline):
            def grade(self, case):
                if case["question_id"] == "2":
                    raise KeyboardInterrupt
                return super().grade(case)

        with self.assertRaises(KeyboardInterrupt):
            self.store.assess(self.run, materials(), Interrupted(), concurrency=1)
        parent = self.store.for_run(self.run)["assessments"][0]
        self.assertEqual(parent["status"], "running")
        pipeline = FakePipeline()
        retried = self.store.retry(parent["id"], pipeline)
        self.assertEqual([case["question_id"] for case in pipeline.calls], ["2"])
        self.assertEqual(retried["status"], "complete")

    def test_retry_rejects_completed_or_changed_configuration(self):
        complete = self.store.assess(self.run, materials(), FakePipeline())
        with self.assertRaises(HarnessError):
            self.store.retry(complete["id"], FakePipeline())
        failed = self.store.assess(self.run, materials(), FakePipeline(failed={"1", "2"}))
        changed = FakePipeline()
        changed.budget = 512
        with self.assertRaises(HarnessError):
            self.store.retry(failed["id"], changed)
        self.assertFalse(changed.calls)
        with patch("eth_harness.assessment_store.PROMPT_VERSION", "changed-version"):
            with self.assertRaises(HarnessError):
                self.store.retry(failed["id"], FakePipeline())

    def test_material_reuse_requires_same_exam_hash_and_known_answer_ids(self):
        self.store.assess(self.run, materials(), FakePipeline())
        another = copy.deepcopy(self.run)
        another["id"] = "run_" + "d" * 32
        another["answers"] = another["answers"][:1]
        detail = self.store.for_run(another)
        self.assertEqual(detail["assessments"], [])
        self.assertEqual(detail["materials"], materials()[:1])
        another["exam_sha256"] = "e" * 64
        self.assertEqual(self.store.for_run(another)["materials"], [])

    def test_unknown_or_duplicate_materials_rejected_before_pipeline(self):
        for items in ([{**materials()[0], "answer_id": "missing"}], materials()[:1] * 2):
            pipeline = FakePipeline()
            with self.assertRaises(HarnessError):
                self.store.assess(self.run, items, pipeline)
            self.assertFalse(pipeline.calls)
        self.assertFalse(self.store.area.exists())

    def test_latest_history_validates_only_the_latest_needed_records(self):
        older = self.store.assess(self.run, materials(), FakePipeline())
        latest = self.store.assess(self.run, materials(), FakePipeline())
        unrelated = {**self.run, "id": "run_" + "d" * 32, "exam_id": "exam_" + "e" * 32}
        self.store.assess(unrelated, materials(), FakePipeline())
        with patch.object(self.store, "get", wraps=self.store.get) as load:
            detail = self.store.for_run(self.run, latest_only=True)
            load.assert_called_once_with(latest["id"])
        self.assertEqual(detail, {"assessments": [latest], "materials": materials(), "warnings": []})
        self.assertEqual(self.store.for_run(self.run)["assessments"], [latest, older])

    def test_latest_history_reuses_missing_materials_and_skips_custom_tests(self):
        self.store.assess(self.run, materials(), FakePipeline())
        latest = self.store.assess(self.run, materials()[:1], FakePipeline())
        self.store.assess(self.run, materials(), FakePipeline(), kind="test")
        # A valid legacy export may have the metadata fields in another order.
        path = self.store._path(latest["id"])
        path.write_text(json.dumps(latest, sort_keys=True))
        detail = self.store.for_run(self.run, latest_only=True)
        self.assertEqual(detail, {"assessments": [latest], "materials": materials(), "warnings": []})

    def test_corrupt_record_preserved_but_never_retried(self):
        record = self.store.assess(self.run, materials(), FakePipeline())
        corrupt = copy.deepcopy(record)
        corrupt["cases"][0]["answer"]["text"] = "tampered"
        path = self.store._path(record["id"])
        path.write_text(json.dumps(corrupt))
        with self.assertRaises(HarnessError):
            self.store.get(record["id"])
        detail = self.store.for_run(self.run)
        self.assertEqual(detail["assessments"], [])
        self.assertTrue(detail["warnings"])
        self.assertEqual(json.loads(path.read_text()), corrupt)

    def test_path_traversal_and_symlink_rejected(self):
        for identifier in ("../other", "assessment_" + "a" * 32 + "/../other", None):
            with self.assertRaises(HarnessError):
                self.store.get(identifier)
        outside = self.root / "outside"
        outside.mkdir()
        self.store.area.parent.mkdir()
        self.store.area.symlink_to(outside, target_is_directory=True)
        pipeline = FakePipeline()
        with self.assertRaises(HarnessError):
            self.store.assess(self.run, materials(), pipeline)
        self.assertFalse(pipeline.calls)
        self.assertFalse(list(outside.iterdir()))

    def test_saved_assessment_has_no_application_byte_ceiling(self):
        pipeline = FakePipeline()
        record = self.store.assess(self.run, materials(), pipeline)
        self.assertEqual(len(pipeline.calls), 2)
        with patch("eth_harness.exams.os.fstat", return_value=type("LargeRegularFile", (), {
                "st_mode": 0o100600, "st_size": 129 * 1024 * 1024})()):
            self.assertEqual(self.store.get(record["id"]), record)


if __name__ == "__main__":
    unittest.main()
