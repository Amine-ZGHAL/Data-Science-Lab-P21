"""Official solution splitting with invented colored PDFs and offline models."""

import base64
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import io
import json
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
from pypdf import PdfReader

from eth_harness.client import ClientError, Completion
from eth_harness.pdf_pages import PdfLibrary
from eth_harness.solution_pdf_preparation import (SolutionPdfMapStore, apply_run_solution_pdf,
                                                 expected_solution_filename, prepare_run_solution_pdf)
from eth_harness.storage import HarnessError
from test_pdf_pages import invented_pdf
from test_question_solver import FakeClient, completed, questions


def region(page=1, bbox=None):
    return {"page": page, "bbox": bbox or [0, 0, 1, 1]}


def mapping(*items):
    return {"assignments": [{"problem_id": identifier, "regions": regions} for identifier, regions in items]}


def split():
    return mapping(("problem_1", [region(1, [0, 0, 1, 0.5])]),
                   ("problem_2", [region(1, [0, 0.5, 1, 1])]))


def colored_pages(raw, pages, dpi):
    with Image.new("RGB", (80, 100), "red") as image:
        image.paste("blue", (0, 50, 80, 100))
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        return [stream.getvalue() for _ in pages]


class SolutionPdfPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.root = self.base / "app"
        self.root.mkdir()
        self.pdfs = self.base / "invented-pdfs"
        self.pdfs.mkdir()
        self.pdf = self.pdfs / "Exam_246_sol.pdf"
        invented_pdf(self.pdf, count=3)
        self.library = PdfLibrary(self.pdfs, renderer=colored_pages)
        document = questions()
        document["questions"].append({**deepcopy(document["questions"][0]),
                                      "question_id": "2a", "problem": "2"})
        self.run = {"id": "run_" + "1" * 32, "exam_sha256": "a" * 64,
                    "exam_filename": "Exam_246.paddle.md", "status": "ok",
                    "solver_questions": document,
                    "answers": [{"id": item["question_id"], "problem": item["problem"],
                                 "subproblem": item["subproblem"], "answer": "PRIVATE_CANDIDATE_SENTINEL",
                                 "selected_option": None} for item in document["questions"]]}
        self.client = FakeClient(completed(split()))

    def prepare(self, *, run=None, client=None, progress=None):
        return prepare_run_solution_pdf(self.root, run or self.run, self.library,
                                        lambda: client or self.client, progress=progress)

    def cases(self, run=None):
        return [{"question_id": item["id"], "question": "Invented question", "context": "",
                 "answer": {"text": item["answer"], "selected_option": None},
                 "rubric": [], "reference_solution": "OLD_REFERENCE_TO_CLEAR"}
                for item in (run or self.run)["answers"]]

    def cache(self):
        path = next(SolutionPdfMapStore(self.root).area.glob("*.json"))
        return path, json.loads(path.read_text())

    def test_exact_filename_derivation(self):
        for name in ("Exam_246.paddle.md", "Exam_246.md", "Exam_246.json", "Exam_246.pdf", "EXAM_246.PADDLE.MD"):
            self.assertEqual(expected_solution_filename({"exam_filename": name}), "Exam_246_sol.pdf")
        for name in (None, "../Exam_246.md", "Exam_246_sol.md", "Exam_246junk.md", "other_246.md", "Exam_.md"):
            with self.subTest(name=name), self.assertRaises(HarnessError):
                expected_solution_filename({"exam_filename": name})

    def test_only_target_problem_pixels_reach_grading_and_run_is_unchanged(self):
        original = deepcopy(self.run)
        progress = []
        with patch.object(self.library, "render", wraps=self.library.render) as render:
            provenance = self.prepare(progress=progress.append)
        self.assertEqual(self.run, original)
        self.assertEqual(render.call_count, 1)
        self.assertEqual((provenance["assigned_answers"], provenance["question_count"], provenance["problem_count"]), (3, 3, 2))
        self.assertEqual(provenance["region_count"], 2)
        self.assertEqual(provenance["api_calls"], 1)
        self.assertFalse(provenance["reused"])
        self.assertTrue(progress)
        messages, budget = self.client.calls[0]
        self.assertIsNone(budget)
        data = json.loads(messages[1]["content"][0]["text"])
        self.assertEqual(data["problems"][0], {"problem_id": "problem_1", "problem": "1",
                                               "question_ids": ["1a", "1b"], "subproblems": ["a", "b"]})
        self.assertEqual(data["pdf_pages"], [1, 2, 3])
        self.assertNotIn("PRIVATE_CANDIDATE_SENTINEL", repr(messages))
        self.assertNotIn("FIRST_QUESTION", repr(messages))
        cases = self.cases()
        before = deepcopy(cases)
        applied = apply_run_solution_pdf(self.root, self.run, cases)
        self.assertEqual(cases, before)
        self.assertEqual(applied[0]["reference_images"], applied[1]["reference_images"])
        self.assertNotEqual(applied[0]["reference_images"], applied[2]["reference_images"])
        for case, color in zip(applied, [(255, 0, 0), (255, 0, 0), (0, 0, 255)]):
            self.assertEqual(case["reference_solution"], "")
            images = case["reference_images"]
            self.assertEqual(len(images), 1)
            with Image.open(io.BytesIO(base64.b64decode(images[0]["data_url"].split(",")[1]))) as image:
                self.assertEqual(image.size, (80, 50))
                self.assertEqual(image.getpixel((40, 25)), color)

    def test_problem_artifacts_contain_cropped_pixels_only_and_private_permissions(self):
        provenance = self.prepare()
        path, entry = self.cache()
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode), 0o700)
        for problem in entry["problems"]:
            pdf = self.root / "results" / problem["pdf_path"]
            png = self.root / "results" / problem["images"][0]["path"]
            self.assertEqual(pdf.parent.parent, self.root / provenance["split_directory"])
            self.assertTrue(pdf.exists())
            self.assertEqual(stat.S_IMODE(pdf.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(png.stat().st_mode), 0o600)
            reader = PdfReader(pdf)
            self.assertEqual(len(reader.pages), 1)
            self.assertEqual(reader.pages[0].extract_text(), "")
            page = reader.pages[0]
            self.assertEqual(float(page.mediabox.height), 25)
            self.assertEqual(float(page.mediabox.width), 40)
        self.assertNotIn("page_images", entry)

    def test_cache_reused_across_models_and_missing_answer_subsets(self):
        partial = {**self.run, "answers": self.run["answers"][:1]}
        first = self.prepare(run=partial)
        second_run = {**self.run, "id": "run_" + "2" * 32, "model": "different-solver"}
        with patch.object(self.library, "render", side_effect=AssertionError("reuse frozen crops")):
            second = self.prepare(run=second_run, client=FakeClient())
        self.assertEqual(first["question_count"], 3)
        self.assertEqual(first["assigned_answers"], 1)
        self.assertEqual(second["assigned_answers"], 3)
        self.assertEqual(second["api_calls"], 0)
        self.assertTrue(second["reused"])
        self.assertEqual(len(self.client.calls), 1)
        self.assertEqual(len(apply_run_solution_pdf(self.root, second_run, self.cases(second_run))), 3)

    def test_concurrent_models_share_one_split(self):
        runs = [self.run, {**self.run, "id": "run_" + "2" * 32}]
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda run: self.prepare(run=run), runs))
        self.assertEqual(sorted(result["api_calls"] for result in results), [0, 1])
        self.assertEqual(len(self.client.calls), 1)

    def test_long_pdf_uses_eight_page_chunks_and_combines_continuations(self):
        invented_pdf(self.pdf, count=10)
        client = FakeClient(completed(mapping(("problem_1", [region(1)]), ("problem_2", [region(8)]))),
                            completed(mapping(("problem_2", [region(9), region(10)]))))
        result = self.prepare(client=client)
        self.assertEqual(result["api_calls"], 2)
        chunks = [json.loads(messages[1]["content"][0]["text"])["pdf_pages"] for messages, _ in client.calls]
        self.assertEqual(chunks, [list(range(1, 9)), [9, 10]])
        _, cache = self.cache()
        self.assertEqual([item["page"] for item in cache["problems"][1]["regions"]], [8, 9, 10])

    def test_empty_chunk_is_accepted_but_all_empty_is_not(self):
        invented_pdf(self.pdf, count=9)
        client = FakeClient(completed({"assignments": []}),
                            completed(mapping(("problem_1", [region(9, [0, 0, 1, .5])]),
                                              ("problem_2", [region(9, [0, .5, 1, 1])]))))
        self.assertEqual(self.prepare(client=client)["api_calls"], 2)

    def test_changed_pdf_or_inventory_does_not_reuse_old_split(self):
        self.prepare()
        invented_pdf(self.pdf, count=4)
        with self.assertRaisesRegex(HarnessError, "already bound"):
            self.prepare()
        changed = {**deepcopy(self.run), "id": "run_" + "2" * 32}
        self.assertFalse(self.prepare(run=changed, client=FakeClient(completed(split())))["reused"])
        changed["id"] = "run_" + "3" * 32
        changed["solver_questions"]["questions"][1]["question_id"] = "new-id"
        changed["answers"][1]["id"] = "new-id"
        self.assertFalse(self.prepare(run=changed, client=FakeClient(completed(split())))["reused"])

    def test_partial_split_fails_even_if_only_mapped_problem_has_answers(self):
        partial = {**self.run, "answers": self.run["answers"][:1]}
        for payload in (mapping(("problem_1", [region()])), {"assignments": []}):
            with self.assertRaisesRegex(HarnessError, "every problem"):
                self.prepare(run=partial, client=FakeClient(completed(payload)))
        self.assertFalse((self.root / "results" / "solution_pdf_runs").exists())
        self.assertEqual(list(SolutionPdfMapStore(self.root).area.glob("*.json")), [])

    def test_missing_and_ambiguous_files_fail_before_model(self):
        self.pdf.rename(self.pdfs / "Exam_1246_sol.pdf")
        with self.assertRaisesRegex(HarnessError, "missing or ambiguous"):
            self.prepare()
        self.assertEqual(self.client.calls, [])
        self.pdf.write_bytes(b"%PDF-synthetic")
        catalog = self.library.catalog()
        exact = next(item for item in catalog if item["filename"] == "Exam_246_sol.pdf")
        with patch.object(self.library, "catalog", return_value=catalog + [exact]), self.assertRaises(HarnessError):
            self.prepare()

    def test_invalid_maps_overlap_and_incomplete_requests_never_attach(self):
        payloads = [
            mapping(("problem_1", [region()]), ("unknown", [region(2)])),
            mapping(("problem_1", [region(4)]), ("problem_2", [region(2)])),
            mapping(("problem_1", [region(True)]), ("problem_2", [region(2)])),
            mapping(("problem_1", [region(1)]), ("problem_1", [region(2)])),
            mapping(("problem_1", [region(1)]), ("problem_2", [region(1)])),
            mapping(("problem_1", [region(1, [0, 0, 0, 1])]), ("problem_2", [region(2)])),
            mapping(("problem_1", [region(1, [-1, 0, 1, 1])]), ("problem_2", [region(2)])),
            mapping(("problem_1", [region(1, [False, 0, 1, 1])]), ("problem_2", [region(2)])),
            {"assignments": [], "solution": "DO_NOT_COPY"}]
        replies = [completed(payload) for payload in payloads]
        replies += [completed(split(), finish="length"), Completion("not json", 10, 2, "stop"),
                    ClientError("synthetic network failure")]
        for reply in replies:
            with self.subTest(reply=type(reply).__name__), self.assertRaises(HarnessError):
                self.prepare(client=FakeClient(reply))
            self.assertFalse((self.root / "results" / "solution_pdf_runs").exists())

    def test_more_than_eight_regions_for_one_problem_is_rejected(self):
        invented_pdf(self.pdf, count=9)
        client = FakeClient(completed(mapping(("problem_1", [region(page) for page in range(1, 9)]))),
                            completed(mapping(("problem_1", [region(9, [0, 0, 1, .5])]),
                                              ("problem_2", [region(9, [0, .5, 1, 1])]))))
        with self.assertRaisesRegex(HarnessError, "one to eight"):
            self.prepare(client=client)

    def test_canonical_labels_can_match_different_answer_ids(self):
        self.run["answers"][0]["id"] = "solver-local-id"
        self.prepare()
        applied = apply_run_solution_pdf(self.root, self.run, self.cases())
        self.assertEqual(applied[0]["reference_images"], applied[1]["reference_images"])

    def test_invalid_answer_identity_fails_before_source_access(self):
        self.run["answers"][0]["subproblem"] = "z"
        with patch.object(self.library, "catalog", side_effect=AssertionError("must not read sources")), \
                self.assertRaisesRegex(HarnessError, "matched uniquely"):
            self.prepare()

    def test_missing_or_corrupt_binding_and_cache_fail_closed(self):
        with self.assertRaises(HarnessError):
            apply_run_solution_pdf(self.root, self.run, self.cases())
        self.prepare()
        path, value = self.cache()
        value["problems"][0]["images"][0]["sha256"] = "f" * 64
        path.write_text(json.dumps(value))
        with self.assertRaises(HarnessError):
            apply_run_solution_pdf(self.root, self.run, self.cases())
        with self.assertRaises(HarnessError):
            self.prepare(client=FakeClient())

    def test_source_mutation_during_render_does_not_persist_split(self):
        render = self.library.render

        def change(identifier, pages, **kwargs):
            invented_pdf(self.pdf, count=4)
            return render(identifier, pages, **kwargs)

        with patch.object(self.library, "render", side_effect=change), self.assertRaises(HarnessError):
            self.prepare()
        self.assertEqual(self.client.calls, [])
        self.assertFalse((self.root / "results" / "solution_pdf_runs").exists())

    def test_apply_works_after_source_removal_with_no_model(self):
        self.prepare()
        self.pdf.unlink()
        self.assertEqual(len(apply_run_solution_pdf(self.root, self.run, self.cases())), 3)

    def test_continuation_regions_are_in_pdf_order(self):
        response = mapping(("problem_1", [region(3), region(2)]), ("problem_2", [region(1)]))
        self.prepare(client=FakeClient(completed(response)))
        _, entry = self.cache()
        self.assertEqual([item["page"] for item in entry["problems"][0]["regions"]], [2, 3])

    def test_apply_preserves_question_images_and_only_replaces_reference_material(self):
        self.prepare()
        question_image = self.library.render(self.library.catalog()[0]["id"], [1])[0]
        case = self.cases()[0]
        case["images"] = [question_image]
        case["reference_images"] = [question_image]
        before = deepcopy(case)
        selected = apply_run_solution_pdf(self.root, self.run, [case])[0]
        self.assertEqual(case, before)
        self.assertEqual(selected["images"], before["images"])
        self.assertEqual(selected["rubric"], before["rubric"])
        self.assertNotEqual(selected["reference_images"], before["reference_images"])
        self.assertEqual(selected["reference_solution"], "")

    def test_symlink_cache_area_is_rejected(self):
        (self.root / "results").mkdir()
        outside = self.base / "elsewhere"
        outside.mkdir()
        SolutionPdfMapStore(self.root).area.symlink_to(outside, target_is_directory=True)
        with self.assertRaises(HarnessError):
            self.prepare()
        self.assertEqual(self.client.calls, [])
        self.assertEqual(list(outside.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
