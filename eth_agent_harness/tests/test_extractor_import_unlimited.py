"""Uncapped extractor imports, using only invented text and temporary files."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eth_harness.client import Completion
from eth_harness.exams import ExamStore
from eth_harness.structured_exams import prepare_grading
import eth_harness.exams as exams


# Import this exact source file without searching data directories or installing
# another environment. The app itself remains independent of the extractor.
_source = Path(__file__).resolve().parents[2] / "pdf_text_extractor" / "structuring.py"
_spec = importlib.util.spec_from_file_location("invented_extractor_structuring", _source)
structuring = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(structuring)


class StructuringClient:
    model = "invented-structuring-model"

    def __init__(self, questions, references):
        self.responses = [questions, references]
        self.calls = []

    def complete(self, messages, max_tokens=None):
        self.calls.append((messages, max_tokens))
        return Completion(json.dumps(self.responses.pop(0)), 10, 20, "stop")


class SolverClient:
    model = "invented-solver-model"

    def __init__(self):
        self.calls = []
        self.answer = "INVENTED-ANSWER-BEGIN:" + "a" * 100_001 + ":INVENTED-ANSWER-END"

    def complete(self, messages, max_tokens=None):
        self.calls.append((messages, max_tokens))
        return Completion(json.dumps({"answer": self.answer, "selected_option": "A"}), 30, 40, "stop")


class UnlimitedExtractorImportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.root = base / "invented-app"
        self.root.mkdir()
        self.output = base / "invented-extractor-data"
        self.bundle_path = self.output / "invented-bundle"
        self.bundle_path.mkdir(parents=True)

    def extract(self, *, context="Invented shared instructions.", reference_size=100_001):
        question = "INVENTED-QUESTION-BEGIN:" + "q" * 100_001 + ":INVENTED-QUESTION-END"
        choice = "INVENTED-CHOICE-BEGIN:" + "c" * 10_001 + ":INVENTED-CHOICE-END"
        warning = "INVENTED-WARNING-BEGIN:" + "w" * 2_001 + ":INVENTED-WARNING-END"
        reference = "REFERENCE-ONLY-BEGIN:" + "s" * reference_size + ":REFERENCE-ONLY-END"
        criterion = "RUBRIC-ONLY-BEGIN:" + "r" * 10_001 + ":RUBRIC-ONLY-END"
        questions = {"context": context, "questions": [{
            "question_id": "1a", "problem": "1", "subproblem": "a",
            "question": question, "context": "Invented question context.",
            "choices": [{"label": "A", "text": choice}], "source_pages": [1], "max_points": 2,
        }], "warnings": [warning]}
        references = {"solutions": [{"question_id": "1a", "solution": reference,
            "selected_option": "A", "source_pages": [1]}],
            "rubrics": [{"question_id": "1a", "source": "solutions", "source_pages": [1],
                "criteria": [{"id": "method", "description": criterion, "max_points": 2}]}],
            "warnings": [warning]}
        client = StructuringClient(questions, references)
        bundle = structuring.structure_documents(client,
            "<!-- PDF page 1 -->\nInvented question and option transcription.",
            exam_id="invented-unlimited", solutions_markdown=
            "<!-- PDF page 1 -->\nREFERENCE-ONLY: invented solution with explicit two-point criterion.")
        self.assertEqual(len(client.calls), 2)
        self.assertTrue(all(budget is None for _, budget in client.calls))
        self.assertNotIn("REFERENCE-ONLY", client.calls[0][0][1]["content"])
        for name in ("questions", "solutions", "rubric"):
            (self.bundle_path / (name + ".json")).write_text(json.dumps(bundle[name]), encoding="utf-8")
        return bundle

    def solve_and_prepare(self, bundle):
        store = ExamStore(self.root, self.output)
        reader = exams._read_text

        def questions_only(path, limit):
            if path.name in {"solutions.json", "rubric.json"}:
                raise AssertionError("Solver must not read reference documents")
            return reader(path, limit)

        solver = SolverClient()
        with patch.object(exams, "_read_text", side_effect=questions_only), patch(
                "eth_harness.storage.load_env", side_effect=AssertionError("No credentials in tests")):
            catalog = store.catalog()
            self.assertEqual(len(catalog), 1)
            self.assertTrue(catalog[0]["structured"])
            exam = store.exam(catalog[0]["id"])
            self.assertEqual(exam["structured_questions"], bundle["questions"])
            run_id = store.run_exam(catalog[0]["id"], solver, per_question=True)
        self.assertEqual(len(solver.calls), 1)
        messages, budget = solver.calls[0]
        self.assertIsNone(budget)
        payload = json.loads(messages[1]["content"])
        question = bundle["questions"]["questions"][0]
        self.assertEqual(payload["question"], question["question"])
        self.assertEqual(payload["choices"], question["choices"])
        self.assertEqual(payload["context"], question["context"])
        self.assertEqual(payload["shared_context"], bundle["questions"]["context"])
        for marker in ("REFERENCE-ONLY", "RUBRIC-ONLY", "INVENTED-WARNING"):
            self.assertNotIn(marker, messages[1]["content"])

        restarted = ExamStore(self.root, self.output)
        run = restarted.run(run_id)
        self.assertEqual(run["status"], "ok")
        self.assertEqual(run["structured_questions"], bundle["questions"])
        self.assertEqual(run["answers"][0]["answer"], solver.answer)
        self.assertEqual(restarted.catalog()[0]["run_count"], 1)
        imported = restarted.structured_bundle_for_run(run)
        self.assertEqual(imported["solutions"], bundle["solutions"])
        self.assertEqual(imported["rubric"], bundle["rubric"])
        plan = prepare_grading(run, imported)
        self.assertEqual(len(plan["cases"]), 1)
        case = plan["cases"][0]
        self.assertEqual(case["question"], question["question"] + "\n\nChoices:\nA. " + question["choices"][0]["text"])
        self.assertEqual(case["answer"]["text"], solver.answer)
        self.assertEqual(case["context"], bundle["questions"]["context"] + "\n\n" + question["context"])
        self.assertEqual(case["reference_solution"], bundle["solutions"]["solutions"][0]["solution"] + "\n\nSelected option: A")
        self.assertEqual(case["rubric"], bundle["rubric"]["rubrics"][0]["criteria"])
        self.assertEqual(plan["warnings"], bundle["questions"]["warnings"])
        return plan

    def test_extractor_text_beyond_former_field_caps_round_trips_without_reference_leak(self):
        self.solve_and_prepare(self.extract())

    def test_large_structured_file_context_and_combined_grading_materials_round_trip(self):
        context = "INVENTED-LARGE-CONTEXT-BEGIN:" + "x" * (8 * 1024 * 1024 + 1) + ":INVENTED-LARGE-CONTEXT-END"
        bundle = self.extract(context=context, reference_size=4 * 1024 * 1024 - 50_000)
        self.assertGreater((self.bundle_path / "questions.json").stat().st_size, 8 * 1024 * 1024)
        plan = self.solve_and_prepare(bundle)
        self.assertGreater(len(plan["cases"][0]["context"].encode("utf-8")), 4 * 1024 * 1024)
        self.assertGreater(len(json.dumps(plan["materials"]).encode("utf-8")), 4 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
