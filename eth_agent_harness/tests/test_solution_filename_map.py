"""Explicit solution filename metadata and invented PDF bindings only."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eth_harness.solution_pdf_preparation import (
    MAX_SOLUTION_FILENAME_MAP_BYTES, apply_run_solution_pdf, continue_run_solution_pdf,
    expected_solution_filename, load_solution_filename_map, prepare_run_solution_pdf,
)
from eth_harness.storage import HarnessError
import test_solution_pdf_preparation as fixtures
from test_question_solver import FakeClient, completed


class SolutionFilenameMapTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.path = self.root / "solution-filenames.json"
        self.mapping = {"Invented Fluid Dynamics 2025.llm.md": "Fluid Dynamics 2025_sol.pdf",
                        "Fictional Subject 2024.llm.md": "2024_Fictional_Subject_(Solution).pdf"}

    def test_load_and_exact_programmatic_lookup_preserve_names(self):
        self.path.write_text(json.dumps(self.mapping), encoding="utf-8")
        loaded = load_solution_filename_map(self.path)
        self.assertEqual(self.mapping, loaded)
        for source, target in self.mapping.items():
            self.assertEqual(target, expected_solution_filename({"exam_filename": source}, loaded))
        self.assertEqual(self.mapping, loaded)
        with self.assertRaises(HarnessError):
            expected_solution_filename({"exam_filename": "fictional subject 2024.llm.md"}, loaded)

    def test_legacy_derivation_is_unchanged_when_no_exact_override_exists(self):
        for name in ("Exam_246.md", "EXAM_246.PADDLE.MD", "Exam_246.json", "Exam_246.pdf"):
            self.assertEqual("Exam_246_sol.pdf", expected_solution_filename({"exam_filename": name}, self.mapping))
        self.assertEqual("Explicit.pdf", expected_solution_filename(
            {"exam_filename": "Exam_246.md"}, {"Exam_246.md": "Explicit.pdf"}))

    def test_paths_invalid_types_and_ambiguous_pairs_are_rejected_programmatically(self):
        invalid = [[], "not a map", {"../source.md": "Solution.pdf"},
                   {"source.md": "../Solution.pdf"}, {"source.md": "/Solution.pdf"},
                   {"source.md": "folder\\Solution.pdf"}, {"folder/source.md": "Solution.pdf"},
                   {"source.txt": "Solution.pdf"}, {"source.md": "Solution.txt"},
                   {".source.md": "Solution.pdf"}, {"source.md": "bad\n.pdf"},
                   {" source.md": "Solution.pdf"}, {1: "Solution.pdf"}, {"source.md": None},
                   {"source.md": "One.pdf", "SOURCE.MD": "Two.pdf"},
                   {"one.md": "Same.pdf", "two.md": "SAME.PDF"}]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(HarnessError):
                expected_solution_filename({"exam_filename": "Exam_246.md"}, value)

    def test_strict_json_rejects_duplicate_keys_and_oversized_files(self):
        for value in ('{"x.md":"One.pdf","x.md":"Two.pdf"}', '{"x.md":NaN}', "[]", "{"):
            self.path.write_text(value, encoding="utf-8")
            with self.subTest(value=value), self.assertRaises(HarnessError):
                load_solution_filename_map(self.path)
        self.path.write_bytes(b" " * (MAX_SOLUTION_FILENAME_MAP_BYTES + 1))
        with self.assertRaises(HarnessError):
            load_solution_filename_map(self.path)

    def test_file_and_parent_symlinks_are_rejected(self):
        self.path.write_text(json.dumps(self.mapping), encoding="utf-8")
        link = self.root / "alias.json"
        link.symlink_to(self.path)
        with self.assertRaises(HarnessError):
            load_solution_filename_map(link)
        directory = self.root / "alias-folder"
        directory.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(HarnessError):
            load_solution_filename_map(directory / self.path.name)
        with self.assertRaises(HarnessError):
            load_solution_filename_map(self.root)


class MappedSolutionPreparationTests(unittest.TestCase):
    cases = fixtures.SolutionPdfPreparationTests.cases

    def setUp(self):
        fixtures.SolutionPdfPreparationTests.setUp(self)
        self.run["exam_filename"] = "Invented Fluid Dynamics 2025.llm.md"
        self.target = "2025_Fluid_Dynamics_(Solution).pdf"
        self.pdf.rename(self.pdfs / self.target)
        self.mapping = {self.run["exam_filename"]: self.target}

    def prepare(self, *, run=None, client=None, filename_map=None):
        return prepare_run_solution_pdf(self.root, run or self.run, self.library,
                                        lambda: client or self.client,
                                        filename_map=self.mapping if filename_map is None else filename_map)

    def test_explicit_pdf_is_hashed_cropped_and_frozen_for_retry_descendants(self):
        original = deepcopy(self.run)
        metadata = self.prepare()
        document = next(item for item in self.library.catalog() if item["filename"] == self.target)
        self.assertEqual(self.library.document(document["id"])["sha256"], metadata["sha256"])
        self.assertEqual(self.target, metadata["filename"])
        self.assertEqual(original, self.run)
        selected = apply_run_solution_pdf(self.root, self.run, self.cases())
        child = {**deepcopy(self.run), "id": "run_" + "2" * 32}
        (self.pdfs / self.target).unlink()
        with patch.object(self.library, "catalog", side_effect=AssertionError("Do not reselect frozen references")):
            continued = continue_run_solution_pdf(self.root, self.run, child, self.cases(child))
        self.assertEqual(selected, continued)
        self.assertTrue(all(case["reference_images"] and not case["reference_solution"] for case in continued))

    def test_missing_or_casefold_ambiguous_target_fails_before_model(self):
        with self.assertRaisesRegex(HarnessError, "missing or ambiguous"):
            self.prepare(filename_map={self.run["exam_filename"]: "Wrong.pdf"})
        catalog = self.library.catalog()
        with patch.object(self.library, "catalog", return_value=catalog + deepcopy(catalog)), self.assertRaises(HarnessError):
            self.prepare()
        self.assertEqual([], self.client.calls)

    def test_document_filename_changed_after_catalog_is_rejected(self):
        document = self.library.document(self.library.catalog()[0]["id"])
        document["filename"] = "Different.pdf"
        with patch.object(self.library, "document", return_value=document), self.assertRaises(HarnessError):
            self.prepare()
        self.assertEqual([], self.client.calls)

    def test_invalid_mapping_never_reads_pdf_or_calls_model(self):
        with patch.object(self.library, "catalog", side_effect=AssertionError("Invalid map must fail first")):
            with self.assertRaises(HarnessError):
                self.prepare(filename_map={self.run["exam_filename"]: "../outside.pdf"})
        self.assertEqual([], self.client.calls)

    def test_explicit_binding_cannot_be_redirected_by_a_changed_map_or_pdf(self):
        self.prepare()
        before = apply_run_solution_pdf(self.root, self.run, self.cases())
        replacement = self.pdfs / "Replacement.pdf"
        fixtures.invented_pdf(replacement, count=4)
        client = FakeClient()
        with self.assertRaisesRegex(HarnessError, "already bound"):
            self.prepare(client=client, filename_map={self.run["exam_filename"]: replacement.name})
        fixtures.invented_pdf(self.pdfs / self.target, count=5)
        with self.assertRaisesRegex(HarnessError, "already bound"):
            self.prepare(client=client)
        self.assertEqual([], client.calls)
        self.assertEqual(before, apply_run_solution_pdf(self.root, self.run, self.cases()))

    def test_unchanged_explicit_selection_reuses_its_frozen_map(self):
        self.prepare()
        with patch.object(self.library, "render", side_effect=AssertionError("Use cached crops")):
            metadata = self.prepare(client=FakeClient())
        self.assertTrue(metadata["reused"])
        self.assertEqual(0, metadata["api_calls"])


if __name__ == "__main__":
    unittest.main()
