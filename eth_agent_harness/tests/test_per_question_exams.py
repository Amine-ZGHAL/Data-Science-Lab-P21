"""Per-question checkpoints in invented temporary directories only."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eth_harness.client import Completion, EmptyAnswerError
from eth_harness.exams import ExamStore
from eth_harness.structured_exams import prepare_grading
from eth_harness.storage import HarnessError

from test_question_solver import FakeClient, completed, prepared_response, questions


class PerQuestionExamTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name).resolve()
        self.root = self.base / "app"
        self.root.mkdir()
        self.output = self.base / "invented-extractions"
        self.output.mkdir()
        self.store = ExamStore(self.root, self.output)

    def structured(self):
        directory = self.output / "invented-bundle"
        directory.mkdir()
        (directory / "questions.json").write_text(json.dumps(questions()))
        # Synthetic references are deliberately invalid to catch accidental reads.
        (directory / "solutions.json").write_text("DO_NOT_READ_SOLUTIONS_FOR_SOLVING")
        (directory / "rubric.json").write_text("DO_NOT_READ_RUBRIC_FOR_SOLVING")
        return self.store.catalog()[0]["id"]

    def markdown(self):
        source = self.output / "invented.paddle.md"
        source.write_text("# Invented exam\nFIRST_QUESTION: 2+3.\nSECOND_QUESTION: 3+4.\nPRINTED_SOLUTION_ONLY: five and seven.\n")
        return self.store.catalog()[0]["id"], source

    def test_structured_inventory_solves_each_question_without_loading_references(self):
        exam_id = self.structured()
        client = FakeClient(completed(), completed({"answer": "Seven.", "selected_option": None}))
        progress = []
        from eth_harness.exams import _read_text

        def read_source(path, limit):
            self.assertNotIn(path.name, {"solutions.json", "rubric.json"})
            return _read_text(path, limit)

        with patch("eth_harness.exams._read_text", side_effect=read_source), patch("socket.socket", side_effect=AssertionError("network")):
            run_id = self.store.run_exam(exam_id, client, per_question=True, progress=progress.append)
            run = self.store.run(run_id)
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(run["status"], "ok")
        self.assertEqual(run["execution_mode"], "per_question")
        self.assertEqual(run["question_preparation"]["source"], "structured")
        self.assertEqual(run["api_calls"], 2)
        self.assertEqual(run["structured_questions"], questions())
        self.assertNotIn("solver_questions", run)
        self.assertEqual([answer["id"] for answer in run["answers"]], ["1a", "1b"])
        self.assertEqual([item["points"] for item in run["grading"]["items"]], [None, None])
        self.assertIn("Solving question 1 of 2", progress)
        self.assertIn("Solving question 2 of 2", progress)
        summary = self.store.exam(exam_id)["runs"][0]
        self.assertEqual((summary["execution_mode"], summary["question_count"], summary["completed_count"]),
                         ("per_question", 2, 2))

    def test_markdown_preparation_freezes_inventory_but_preserves_original_source_hash(self):
        exam_id, source = self.markdown()
        original = source.read_text()
        client = FakeClient(completed(prepared_response()), completed(), completed({"answer": "Seven.", "selected_option": None}))
        run_id = self.store.run_exam(exam_id, client, per_question=True)
        run = self.store.run(run_id)
        self.assertEqual(run["exam_markdown"], original)
        self.assertEqual(run["exam_sha256"], hashlib.sha256(original.encode()).hexdigest())
        self.assertEqual(run["solver_questions"]["exam_id"], exam_id)
        self.assertEqual(run["api_calls"], 3)
        self.assertEqual(run["question_preparation"]["source"], "model")
        self.assertIn("PRINTED_SOLUTION_ONLY", client.calls[0][0][1]["content"])
        for messages, _ in client.calls[1:]:
            self.assertNotIn("PRINTED_SOLUTION_ONLY", messages[1]["content"])
        source.unlink()
        bundle = self.store.structured_bundle_for_run(run)
        self.assertEqual(bundle, {"questions": run["solver_questions"], "solutions": None, "rubric": None})
        reloaded = ExamStore(self.root, self.output).run(run_id)
        self.assertEqual(reloaded["solver_questions"], run["solver_questions"])
        plan = prepare_grading(reloaded, bundle)
        self.assertEqual(len(plan["inventory"]), 2)
        self.assertNotIn("SECOND_QUESTION", plan["cases"][0]["context"])

    def test_later_matching_reference_bundle_can_grade_saved_markdown_answers(self):
        exam_id, _ = self.markdown()
        client = FakeClient(completed(prepared_response()), completed(), RuntimeError("failed second question"))
        run = self.store.run(self.store.run_exam(exam_id, client, per_question=True))
        directory = self.output / "later-bundle"
        directory.mkdir()
        linked = questions()
        linked["questions"][0]["question_id"] = "linked_first"
        linked["questions"][1]["question_id"] = "linked_second"
        question_path = directory / "questions.json"
        question_path.write_text(json.dumps(linked))
        (directory / "manifest.json").write_text(json.dumps({"structuring": {"source_sha256": {"exam": run["exam_sha256"]}}}))
        solutions = {"schema_version": 1, "exam_id": linked["exam_id"], "review_required": True, "warnings": [],
                     "solutions": [{"question_id": "linked_first", "solution": "OFFICIAL_SOLUTION: five.",
                                    "selected_option": "B", "source_pages": [1]}]}
        (directory / "solutions.json").write_text(json.dumps(solutions))
        bundle = self.store.structured_bundle_for_run(run)
        self.assertEqual(bundle["solutions"], solutions)
        plan = prepare_grading(run, bundle)
        self.assertIn("OFFICIAL_SOLUTION", plan["materials"][0]["reference_solution"])
        self.assertEqual(len(plan["inventory"]), 2)
        self.assertEqual(plan["inventory"][1]["solver_status"], "failed")
        self.assertEqual(len(client.calls), 3)
        self.assertEqual(self.store.run(run["id"])["solver_questions"], run["solver_questions"])
        # Dropping the failed question must not shrink the denominator.
        linked["questions"].pop()
        question_path.write_text(json.dumps(linked))
        with self.assertRaises(HarnessError):
            self.store.structured_bundle_for_run(run)

    def test_later_bundle_cannot_conflict_with_saved_question_labels(self):
        exam_id, _ = self.markdown()
        client = FakeClient(completed(prepared_response()), completed(), completed({"answer": "Seven.", "selected_option": None}))
        run = self.store.run(self.store.run_exam(exam_id, client, per_question=True))
        directory = self.output / "conflicting-bundle"
        directory.mkdir()
        linked = questions()
        linked["questions"][0]["subproblem"] = "other"
        (directory / "questions.json").write_text(json.dumps(linked))
        (directory / "manifest.json").write_text(json.dumps({"structuring": {"source_sha256": {"exam": run["exam_sha256"]}}}))
        with self.assertRaises(HarnessError):
            self.store.structured_bundle_for_run(run)

    def test_checkpoints_preserve_first_answer_before_second_request_and_later_failure(self):
        exam_id = self.structured()
        client = FakeClient(completed(), RuntimeError("PRIVATE_PROVIDER_BODY"))
        checkpoints = []
        original_write = self.store._write

        def checkpoint(record):
            original_write(record)
            checkpoints.append(self.store.run(record["id"]))

        with patch.object(self.store, "_write", side_effect=checkpoint):
            run = self.store.run(self.store.run_exam(exam_id, client, per_question=True))
        self.assertEqual(run["status"], "truncated")
        self.assertEqual([answer["id"] for answer in run["answers"]], ["1a"])
        self.assertEqual(run["question_results"][1]["status"], "failed")
        self.assertIsNone(run["question_results"][1]["answer"])
        self.assertEqual(len(run["grading"]["items"]), 1)
        self.assertIsNone(run["grading"]["items"][0]["points"])
        self.assertNotIn("PRIVATE_PROVIDER_BODY", json.dumps(run))
        self.assertTrue(any(item["status"] == "running" and len(item["question_results"]) == 1
                            and item["answers"][0]["id"] == "1a" for item in checkpoints))
        self.assertEqual(len(checkpoints[-1]["question_results"]), 2)

    def test_failed_first_request_does_not_cancel_remaining_question(self):
        exam_id = self.structured()
        client = FakeClient(RuntimeError("failure"), completed({"answer": "Seven.", "selected_option": None}))
        run = self.store.run(self.store.run_exam(exam_id, client, per_question=True))
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(run["status"], "truncated")
        self.assertEqual([answer["id"] for answer in run["answers"]], ["1b"])
        self.assertEqual(run["usage"], {"input_tokens": None, "output_tokens": None})
        bundle = {"questions": run["structured_questions"], "solutions": None, "rubric": None}
        inventory = prepare_grading(run, bundle)["inventory"]
        self.assertEqual(inventory[0]["solver_status"], "failed")
        self.assertIsNone(inventory[0]["answer_id"])

    def test_preparation_failure_never_falls_back_to_sending_the_exam_to_a_solver(self):
        for response in (completed({"invalid": "inventory"}), completed(prepared_response(), finish="length"),
                         RuntimeError("SECRET_PREPARATION_ERROR")):
            with self.subTest(response=type(response).__name__):
                exam_id, _ = self.markdown() if not list(self.output.iterdir()) else (self.store.catalog()[0]["id"], None)
                client = FakeClient(response)
                run = self.store.run(self.store.run_exam(exam_id, client, per_question=True))
                self.assertEqual(len(client.calls), 1)
                self.assertEqual(run["status"], "failed")
                self.assertEqual(run["answers"], [])
                self.assertEqual(run["question_results"], [])
                self.assertNotIn("solver_questions", run)
                self.assertNotIn("SECRET_PREPARATION_ERROR", json.dumps(run))

    def test_empty_and_parseable_truncated_question_responses_are_distinct(self):
        exam_id = self.structured()
        empty = EmptyAnswerError(finish_reason="length", input_tokens=12, output_tokens=30,
                                 reasoning_present=True, reasoning_tokens=30)
        client = FakeClient(empty, completed({"answer": "Seven.", "selected_option": None}, finish="length"))
        run = self.store.run(self.store.run_exam(exam_id, client, per_question=True))
        self.assertEqual(run["status"], "truncated")
        self.assertEqual([answer["id"] for answer in run["answers"]], ["1b"])
        self.assertEqual([item["status"] for item in run["question_results"]], ["truncated", "truncated"])
        self.assertFalse(run["question_results"][0]["response_diagnostics"]["final_answer_present"])
        self.assertEqual(run["usage"], {"input_tokens": 32, "output_tokens": 40})

    def test_all_question_failures_remain_failed_with_no_synthetic_answers_or_marks(self):
        exam_id = self.structured()
        client = FakeClient(RuntimeError("failure"), Completion("invalid answer", 10, 5, "stop"))
        run = self.store.run(self.store.run_exam(exam_id, client, per_question=True))
        self.assertEqual(run["status"], "failed")
        self.assertEqual(run["answers"], [])
        self.assertEqual(run["grading"]["items"], [])
        self.assertEqual(len(run["question_results"]), 2)
        self.assertEqual(run["question_results"][1]["raw_response"], "invalid answer")

    def test_record_validation_rejects_changed_question_identity_and_aggregate(self):
        exam_id = self.structured()
        client = FakeClient(completed(), completed({"answer": "Seven.", "selected_option": None}))
        run = self.store.run(self.store.run_exam(exam_id, client, per_question=True))
        mutations = [lambda data: data["question_results"][0].update(question_id="1b"),
                     lambda data: data["question_results"][0]["answer"].update(problem="wrong"),
                     lambda data: data["answers"].pop(),
                     lambda data: data.update(api_calls=1),
                     lambda data: data["usage"].update(input_tokens=10000),
                     lambda data: data.update(execution_mode="unknown"),
                     lambda data: data["question_results"].reverse()]
        for index, mutate in enumerate(mutations):
            damaged = deepcopy(run)
            mutate(damaged)
            self.store._write(damaged)
            with self.subTest(index=index), self.assertRaises(HarnessError):
                self.store.run(run["id"])
        self.store._write(run)
        self.assertEqual(self.store.run(run["id"]), run)


if __name__ == "__main__":
    unittest.main()
