"""Long invented model output stays usable without loading data or calling APIs."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eth_harness.assessment_store import AssessmentStore
from eth_harness.client import Completion
from eth_harness.exams import ExamStore, _read_text, parse_exam_answers
from eth_harness.question_solver import (QUESTION_RESULT_FIELDS, solve_question,
                                         validate_request_record)
from eth_harness.storage import HarnessError, read_record

from test_assessment_store import FakePipeline, invented_run, materials
from test_question_solver import FakeClient, questions


class UnlimitedOutputTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()

    def test_question_output_above_previous_response_and_answer_limits_is_usable(self):
        answer = "Synthetic worked solution. " * (8 * 1024 * 1024 // 26 + 1)
        response = json.dumps({"answer": answer, "selected_option": None})
        self.assertGreater(len(response.encode()), 8 * 1024 * 1024)
        client = FakeClient(Completion(response, 12, 10, "stop"))
        solved = solve_question(client, questions()["questions"][0])
        self.assertEqual(solved["status"], "ok")
        self.assertEqual(solved["answer"]["answer"], answer)
        self.assertEqual(solved["raw_response"], response)
        self.assertIsNone(client.calls[0][1])
        validate_request_record(solved, fields=QUESTION_RESULT_FIELDS)

    def test_long_exam_answer_is_saved_and_reloaded_without_an_output_ceiling(self):
        output = self.root / "invented_sources"
        output.mkdir()
        (output / "arithmetic.md").write_text("1. What is two plus two?", encoding="utf-8")
        store = ExamStore(self.root / "app", output)
        answer = "Synthetic arithmetic reasoning. " * 4_000
        answers = [{"id": "1", "problem": "1", "subproblem": "",
                    "answer": answer, "selected_option": None}]
        response = json.dumps({"answers": answers})
        self.assertGreater(len(answer), 100_000)
        self.assertEqual(parse_exam_answers(response), answers)
        client = FakeClient(Completion(response, 12, 10, "stop"))
        run_id = store.run_exam(store.catalog()[0]["id"], client)
        # A saved result's reported size is not an inference or storage policy.
        with patch("eth_harness.exams.os.fstat", return_value=type("LargeRegularFile", (), {
                "st_mode": 0o100600, "st_size": 129 * 1024 * 1024})()):
            saved = store.run(run_id)
        self.assertEqual(saved["status"], "ok")
        self.assertEqual(saved["answers"], answers)
        self.assertEqual(saved["raw_response"], response)

    def test_long_solver_answer_can_continue_through_assessment_storage(self):
        run = invented_run()
        run["answers"][0]["answer"] = "Synthetic candidate working. " * 4_000
        store = AssessmentStore(self.root)
        record = store.assess(run, materials()[:1], FakePipeline())
        self.assertEqual(record["status"], "complete")
        self.assertEqual(record["cases"][0]["answer"]["text"], run["answers"][0]["answer"])
        self.assertEqual(store.get(record["id"]), record)

    def test_legacy_result_reading_does_not_reject_the_reported_file_size(self):
        path = self.root / "invented_record.json"
        record = {"answer": "Synthetic recorded output. " * 4_000}
        path.write_text(json.dumps(record), encoding="utf-8")
        with patch.object(Path, "stat", side_effect=AssertionError("No result size ceiling")):
            self.assertEqual(read_record(path), record)

    def test_source_document_limits_and_result_path_safety_remain_separate(self):
        path = self.root / "invented.txt"
        path.write_text("Invented content longer than eight bytes.", encoding="utf-8")
        with self.assertRaises(HarnessError):
            _read_text(path, 8)
        self.assertEqual(_read_text(path, None), path.read_text(encoding="utf-8"))
        linked = self.root / "linked.txt"
        linked.symlink_to(path)
        with self.assertRaises(HarnessError):
            _read_text(linked, None)


if __name__ == "__main__":
    unittest.main()
