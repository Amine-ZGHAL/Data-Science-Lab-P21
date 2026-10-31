"""Invented text crosses former input ceilings without credentials or API access."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eth_harness.question_solver import prepare_questions
from eth_harness.storage import HarnessError, load_questions, read_jsonl

from test_question_solver import FakeClient, completed, prepared_response
from test_ui import RecordingClient, UITestCase


class UnlimitedFileInputTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()

    def test_jsonl_dataset_can_exceed_former_thirty_two_mb_text_ceiling(self):
        path = self.root / "invented-dataset.jsonl"
        record = {"id": "q1", "question": "q" * 32_000_001}
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        self.assertEqual(read_jsonl(path), [record])

    def test_question_above_former_character_ceiling_loads_and_preserves_solver_content(self):
        path = self.root / "invented-questions.jsonl"
        question = "Synthetic question. " * 5_001
        path.write_text(json.dumps({"id": "q1", "question": question}) + "\n", encoding="utf-8")
        loaded = load_questions(path, self.root)
        self.assertGreater(len(question), 100_000)
        self.assertEqual(loaded[0]["question"], question)
        self.assertEqual(loaded[0]["_content"], [{"type": "text", "text": question}])

    def test_long_questions_still_reject_grading_materials_and_empty_text(self):
        path = self.root / "invented-invalid.jsonl"
        for row in ({"id": "q1", "question": " "},
                    {"id": "q1", "question": "q" * 100_001, "rubric": "Never send to solver"}):
            with self.subTest(fields=set(row)):
                path.write_text(json.dumps(row) + "\n", encoding="utf-8")
                with self.assertRaises(HarnessError):
                    load_questions(path, self.root)

    def test_question_preparation_accepts_markdown_above_former_four_mib_ceiling(self):
        markdown = "<!-- PDF page 1 -->\n" + "é" * (3 * 1024 * 1024)
        client = FakeClient(completed(prepared_response()))
        document, result = prepare_questions(client, markdown, exam_id="invented")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(document["exam_id"], "invented")
        self.assertEqual(client.calls[0][0][1]["content"], markdown)
        self.assertIsNone(client.calls[0][1])


class UnlimitedUIInputTests(UITestCase):
    def test_long_adhoc_question_completes_and_remains_visible_in_saved_run(self):
        question = "Synthetic question. " * 5_001
        client = RecordingClient()
        with patch("eth_harness.__main__.make_client", return_value=client):
            job = self.finish(self.app, self.app.start_run(self.payload(question=question)))
        detail = self.app.detail(job["run_id"])
        self.assertEqual(detail["question"], question)
        self.assertEqual(client.calls[0][1]["content"], [{"type": "text", "text": question}])


if __name__ == "__main__":
    unittest.main()
