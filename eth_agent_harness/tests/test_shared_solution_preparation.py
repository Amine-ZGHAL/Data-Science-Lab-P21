"""Official solution reuse across independent batches, using only invented exams."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import shutil
from threading import Barrier
import unittest
from unittest.mock import patch

from eth_harness.pdf_pages import PdfLibrary
from eth_harness.solution_pdf_preparation import (
    SolutionPdfMapStore, apply_run_solution_pdf, prepare_run_solution_pdf, read_joint_marking,
)
from eth_harness.storage import HarnessError
from test_joint_solution_cache import extract
import test_solution_pdf_preparation as fixture


class SharedSolutionPreparationTests(unittest.TestCase):
    cases = fixture.SolutionPdfPreparationTests.cases

    def setUp(self):
        fixture.SolutionPdfPreparationTests.setUp(self)
        self.shared = self.base / "shared-maps"
        self.other = self.base / "other-app"

    def prepare(self, root, run, library=None):
        return prepare_run_solution_pdf(root, run, library or self.library, lambda: self.client,
                                        combined=True, shared_cache=self.shared)

    def test_simultaneous_batches_share_one_call_with_different_solvers_and_answer_subsets(self):
        partial = dict(self.run, model="first-solver", answers=self.run["answers"][:1])
        full = dict(self.run, model="another-solver", id="run_" + "2" * 32)
        ready = Barrier(2)

        def prepare(root, run):
            ready.wait(timeout=10)
            return self.prepare(root, run)

        with patch("eth_harness.joint_solution_preparation.extract_joint", side_effect=extract) as model:
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = [pool.submit(prepare, self.root, partial), pool.submit(prepare, self.other, full)]
                first, second = [job.result(timeout=15) for job in results]
            self.assertEqual(model.call_count, 1)
        self.assertEqual(sorted(r["api_calls"] for r in [first, second]), [0, 1])
        self.assertEqual((first["assigned_answers"], second["assigned_answers"]), (1, 3))
        for root, run, result in [(self.root, partial, first), (self.other, full, second)]:
            self.assertEqual(result["reused"], result["api_calls"] == 0)
            directory = root / result["split_directory"]
            self.assertTrue((directory / "problem_1" / "solution.pdf").is_file())
            self.assertTrue((directory / "problem_1" / "region_0001.png").is_file())
            self.assertEqual(len(apply_run_solution_pdf(root, run, self.cases(run))), len(run["answers"]))
        self.assertEqual(read_joint_marking(self.root, partial), read_joint_marking(self.other, full))

    def test_same_pdf_copied_to_another_catalog_reuses_map_with_current_document_id(self):
        copied = self.base / "copied-pdfs"
        copied.mkdir()
        shutil.copyfile(self.pdf, copied / self.pdf.name)
        catalog = PdfLibrary(copied, renderer=fixture.colored_pages)
        changed_catalog_run = dict(self.run, id="run_" + "2" * 32)
        with patch("eth_harness.joint_solution_preparation.extract_joint", side_effect=extract) as model:
            first = self.prepare(self.root, self.run)
            with patch.object(catalog, "render", side_effect=AssertionError("unexpected PDF render")):
                second = self.prepare(self.other, self.run, catalog)
            with patch.object(self.library, "render", side_effect=AssertionError("unexpected PDF render")):
                third = self.prepare(self.other, changed_catalog_run, self.library)
            self.assertEqual(model.call_count, 1)
        self.assertNotEqual(first["document_id"], second["document_id"])
        self.assertEqual(second["document_id"], catalog.catalog()[0]["id"])
        self.assertEqual((second["reused"], second["api_calls"]), (True, 0))
        self.assertEqual((third["document_id"], third["api_calls"]), (first["document_id"], 0))
        original = read_joint_marking(self.root, self.run)
        self.assertEqual(read_joint_marking(self.other, self.run), original)
        self.assertEqual(read_joint_marking(self.other, changed_catalog_run), original)

    def test_changed_question_and_replaced_pdf_each_need_a_new_preparation(self):
        changed = deepcopy(self.run)
        changed["solver_questions"]["questions"][0]["question"] += " Show the units."
        with patch("eth_harness.joint_solution_preparation.extract_joint", side_effect=extract) as model:
            original = self.prepare(self.root, self.run)
            revised = self.prepare(self.other, changed)
            fixture.invented_pdf(self.pdf, count=4)
            replaced = self.prepare(self.base / "third-app", self.run)
            self.assertEqual(model.call_count, 3)
        self.assertEqual(len({r["split_directory"] for r in (original, revised, replaced)}), 3)

    def test_unsuccessful_extraction_does_not_poison_another_batch(self):
        with patch("eth_harness.joint_solution_preparation.extract_joint",
                   side_effect=HarnessError("invented failure")):
            with self.assertRaisesRegex(HarnessError, "invented failure"):
                self.prepare(self.root, self.run)
        with patch("eth_harness.joint_solution_preparation.extract_joint", side_effect=extract) as model:
            self.assertEqual(self.prepare(self.other, self.run)["api_calls"], 1)
            self.assertEqual(self.prepare(self.root, self.run)["api_calls"], 0)
            self.assertEqual(model.call_count, 1)

    def test_existing_bound_snapshot_wins_over_a_different_valid_shared_snapshot(self):
        with patch("eth_harness.joint_solution_preparation.extract_joint", side_effect=extract):
            prepare_run_solution_pdf(self.root, self.run, self.library, lambda: self.client, combined=True)
        original = read_joint_marking(self.root, self.run)

        def alternative(*args):
            assignments, marking = extract(*args)
            marking["batches"][0]["questions"][0].update(max_points=3, evidence="3 marks")
            return assignments, marking

        with patch("eth_harness.joint_solution_preparation.extract_joint", side_effect=alternative) as model:
            self.prepare(self.other, self.run)
            self.assertNotEqual(original, read_joint_marking(self.other, self.run))
            self.assertEqual(self.prepare(self.root, self.run)["api_calls"], 0)
            self.assertEqual(model.call_count, 1)
        self.assertEqual(original, read_joint_marking(self.root, self.run))

    def test_previous_local_map_can_seed_a_new_batch_but_missing_bound_map_is_not_replaced(self):
        with patch("eth_harness.joint_solution_preparation.extract_joint", side_effect=extract) as model:
            prepare_run_solution_pdf(self.root, self.run, self.library, lambda: self.client, combined=True)
            self.assertEqual(self.prepare(self.root, self.run)["api_calls"], 0)
            self.assertEqual(self.prepare(self.other, self.run)["api_calls"], 0)
            next(SolutionPdfMapStore(self.root).area.glob("*.json")).unlink()
            with self.assertRaisesRegex(HarnessError, "unavailable"):
                self.prepare(self.root, self.run)
            self.assertEqual(model.call_count, 1)
