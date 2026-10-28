"""Invented crops and temporary exports only: no PDF, Paddle, credentials or API."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
import base64
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image

import diagram_assets as assets
import extract_paddle as extractor
import extract_paddle_gpu as gpu
import structure_exam as cli
import structuring
from test_structure_cli import QUESTION_RESPONSE, REFERENCE_RESPONSE, ScriptedStructurer


class Page(dict):
    def __init__(self, index, text, images):
        super().__init__(page_index=index)
        self.markdown = {"markdown_texts": text, "markdown_images": images}


class DiagramTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.output = self.root / "invented.paddle.md"
        self.diagram = Image.new("RGB", (11, 7), "red")
        self.solution_diagram = Image.new("RGB", (8, 5), "blue")
        for target in ("eth_harness.__main__.load_env", "eth_harness.storage.load_env",
                       "eth_harness.client.http.client.HTTPSConnection"):
            guard = patch(target, side_effect=AssertionError("Synthetic diagrams must stay offline"))
            guard.start()
            self.addCleanup(guard.stop)

    def collect(self, text=None, images=None, retain=True):
        if text is None:
            text = "Problem 1: inspect this invented diagram.\n![plot](imgs/plot.jpg)"
        if images is None:
            images = {"imgs/plot.jpg": self.diagram}
        with redirect_stderr(io.StringIO()):
            return extractor.collect_pages([Page(0, text, images)], 1, retain_images=retain)

    def export(self, **kwargs):
        return extractor.write_extraction(self.output, self.collect(**kwargs))

    def response(self, image_paths=None):
        response = deepcopy(QUESTION_RESPONSE)
        response["questions"][0]["images"] = image_paths if image_paths is not None else ["assets/page_0001_figure_0001.png"]
        return response

    def test_retains_actual_paddle_png_crop_and_marks_page_and_figure(self):
        result = self.collect()
        self.assertEqual((result.figure_count, len(result.images)), (1, 1))
        self.assertIn("![Figure page_0001_figure_0001: plot](assets/page_0001_figure_0001.png)", result.markdown)
        self.assertIn("FIGURE page_0001_figure_0001; PDF page 1", result.markdown)
        self.assertNotIn(extractor.FIGURE_PLACEHOLDER, result.markdown)
        figure = result.images[0]
        self.assertEqual((figure.id, figure.source_page), ("page_0001_figure_0001", 1))
        with Image.open(io.BytesIO(figure.png)) as crop:
            self.assertEqual((crop.format, crop.size, crop.getpixel((0, 0))), ("PNG", (11, 7), (255, 0, 0)))
            self.assertEqual(crop.tobytes(), self.diagram.tobytes())
        self.assertNotIn("PNG", repr(figure))

    def test_crop_transparency_is_preserved_without_resizing(self):
        rgba = Image.new("RGBA", (9, 4), (255, 0, 0, 70))
        result = self.collect(images={"imgs/plot.jpg": rgba})
        with Image.open(io.BytesIO(result.images[0].png)) as crop:
            self.assertEqual(crop.mode, "RGBA")
            self.assertEqual(crop.size, rgba.size)
            self.assertEqual(crop.tobytes(), rgba.tobytes())

    def test_incompatible_output_names_fail_before_ocr_with_simple_name_hint(self):
        source = self.root / "synthetic.pdf"
        source.write_bytes(b"synthetic path fixture")
        for name in ("Exam:2026.md", "back\\slash.md", ".hidden.md", "control\x01.md", "a" * 220 + ".md"):
            with self.subTest(name_length=len(name)), patch.object(extractor, "convert_pdf") as convert, \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as stderr:
                self.assertEqual(extractor.main([str(source), "--output", str(self.root / name)]), 1)
                self.assertIn("simple_name.md", stderr.getvalue())
                convert.assert_not_called()

    def test_html_markdown_duplicates_share_crop_and_missing_images_stay_omitted(self):
        result = self.collect('Problem 1\n<img src="imgs/plot.jpg">\n![same](imgs/plot.jpg)\n![missing](missing.png)')
        self.assertEqual(result.figure_count, 3)
        self.assertEqual(len(result.images), 1)
        self.assertEqual(result.markdown.count("](assets/page_0001_figure_0001.png)"), 2)
        self.assertEqual(result.markdown.count(extractor.FIGURE_PLACEHOLDER), 1)

    def test_unreferenced_paddle_images_are_not_exported_or_used_as_fallback(self):
        result = self.collect(images={"imgs/plot.jpg": self.diagram, "whole_page.png": self.solution_diagram})
        self.assertEqual(len(result.images), 1)
        missing = self.collect(images={"whole_page.png": self.solution_diagram})
        self.assertEqual(missing.images, ())
        self.assertIn(extractor.FIGURE_PLACEHOLDER, missing.markdown)

    def test_page_order_and_repeated_paddle_names_get_distinct_stable_ids(self):
        pages = [Page(1, "Problem 2 ![x](image.png)", {"image.png": self.solution_diagram}),
                 Page(0, "Problem 1 ![x](image.png)", {"image.png": self.diagram})]
        with redirect_stderr(io.StringIO()):
            result = extractor.collect_pages(pages, 2)
        self.assertEqual([figure.id for figure in result.images],
                         ["page_0001_figure_0001", "page_0002_figure_0001"])

    def test_text_only_optout_never_serializes_crops_or_writes_sidecar(self):
        with patch("extract_paddle.png_crop", side_effect=AssertionError("Image optout")):
            result = self.export(retain=False)
        self.assertIn(extractor.FIGURE_PLACEHOLDER, result.markdown)
        self.assertEqual(result.images, ())
        self.assertEqual([path.name for path in self.root.iterdir()], [self.output.name])

    def test_raw_export_sidecar_hash_page_mapping_and_private_pngs_round_trip(self):
        result = self.export()
        inventory = json.loads(assets.inventory_path(self.output).read_text())
        self.assertEqual(inventory, {"schema_version": 1,
            "markdown_sha256": hashlib.sha256(result.markdown.encode()).hexdigest(),
            "images": [{"id": "page_0001_figure_0001", "source_page": 1,
                        "path": "invented.paddle.assets/page_0001_figure_0001.png"}]})
        self.assertIn("](invented.paddle.assets/page_0001_figure_0001.png)", self.output.read_text())
        loaded = assets.load_inventory(self.output, result.markdown)
        self.assertEqual(loaded, result.images)
        self.assertEqual((self.root / "invented.paddle.assets").stat().st_mode & 0o777, 0o700)
        for path in (self.output, assets.inventory_path(self.output), self.root / inventory["images"][0]["path"]):
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_explicit_inventory_never_reads_unlisted_assets(self):
        result = self.export()
        (self.root / "invented.paddle.assets" / "unlisted.png").write_bytes(b"synthetic unreadable sentinel")
        original = assets._read
        with patch.object(assets, "_read", side_effect=lambda path, limit: (
                self.fail("Unlisted asset was read") if path.name == "unlisted.png" else original(path, limit))):
            self.assertEqual(assets.load_inventory(self.output, result.markdown), result.images)

    def test_modified_markdown_and_bad_inventory_paths_rejected_before_client(self):
        result = self.export()
        sidecar = assets.inventory_path(self.output)
        original = json.loads(sidecar.read_text())
        cases = []
        for path in ("../outside.png", "/absolute.png", "https://invalid.example/a.png", "invented.paddle.assets/unlisted.png"):
            altered = deepcopy(original)
            altered["images"][0]["path"] = path
            cases.append(altered)
        altered = deepcopy(original)
        altered["markdown_sha256"] = "0" * 64
        cases.append(altered)
        altered = deepcopy(original)
        altered["images"][0]["source_page"] = 2
        cases.append(altered)
        altered = deepcopy(original)
        altered["images"].append(deepcopy(altered["images"][0]))
        cases.append(altered)
        for inventory in cases:
            sidecar.write_text(json.dumps(inventory))
            factory = Mock(side_effect=AssertionError("Validate diagram inputs before credentials"))
            with self.assertRaises(cli.StructuringError):
                cli.run_structuring(self.output, self.root / "bundle", exam_id="invented", client_factory=factory)
            factory.assert_not_called()
        sidecar.write_text(json.dumps(original))
        with self.assertRaises(assets.DiagramError):
            assets.load_inventory(self.output, result.markdown + "changed")

    def test_missing_symlinked_and_invalid_png_crops_fail_without_substitution(self):
        result = self.export()
        target = self.root / "invented.paddle.assets/page_0001_figure_0001.png"
        target.unlink()
        with self.assertRaises(assets.DiagramError):
            assets.load_inventory(self.output, result.markdown)
        other = self.root / "other.png"
        other.write_bytes(result.images[0].png)
        target.symlink_to(other)
        with self.assertRaises(assets.DiagramError):
            assets.load_inventory(self.output, result.markdown)
        target.unlink()
        target.write_bytes(b"\x89PNG\r\n\x1a\ninvalid")
        with self.assertRaises(assets.DiagramError):
            assets.load_inventory(self.output, result.markdown)

    def test_raw_publication_failure_removes_owned_assets_but_preserves_race_winner(self):
        result = self.collect()
        original = extractor.write_output

        def collide(path, text):
            if path == self.output:
                self.output.write_text("synthetic competing writer")
            return original(path, text)

        with patch.object(extractor, "write_output", side_effect=collide), self.assertRaises(FileExistsError):
            extractor.write_extraction(self.output, result)
        self.assertEqual(self.output.read_text(), "synthetic competing writer")
        self.assertFalse(assets.inventory_path(self.output).exists())
        self.assertFalse((self.root / "invented.paddle.assets").exists())

    def test_existing_asset_directory_and_sidecar_are_not_overwritten(self):
        for kind in ("directory", "inventory"):
            with self.subTest(kind=kind):
                target = self.root / "invented.paddle.assets" if kind == "directory" else assets.inventory_path(self.output)
                target.mkdir() if kind == "directory" else target.write_text("synthetic existing inventory")
                with self.assertRaises(extractor.ExtractionError):
                    extractor.write_extraction(self.output, self.collect())
                self.assertFalse(self.output.exists())
                target.rmdir() if kind == "directory" else target.unlink()

    def test_structuring_copies_only_linked_primary_exam_crops_and_preserves_raw_hash(self):
        text = ("Problem 1: inspect the question diagram. ![question](question.png)\n"
                "Worked solution section: ![solution](solution.png)")
        result = self.export(text=text, images={"question.png": self.diagram, "solution.png": self.solution_diagram})
        client = ScriptedStructurer([self.response()])
        destination = self.root / "bundle"
        bundle = cli.run_structuring(self.output, destination, exam_id="invented", client_factory=lambda _: client)
        questions = json.loads((destination / "questions.json").read_text())
        self.assertEqual(questions["questions"][0]["images"], ["assets/page_0001_figure_0001.png"])
        self.assertEqual((destination / questions["questions"][0]["images"][0]).read_bytes(), result.images[0].png)
        self.assertFalse((destination / "assets/page_0001_figure_0002.png").exists())
        self.assertEqual(bundle["metadata"]["source_sha256"]["exam"], hashlib.sha256(result.markdown.encode()).hexdigest())
        request = json.loads(client.calls[0]["messages"][1]["content"])
        self.assertEqual(len(request["exam_images"]), 2)
        self.assertNotIn("invented.paddle.assets", request["exam_markdown"])
        self.assertIn("solution sections", client.calls[0]["messages"][0]["content"])
        self.assertTrue(any("Unlinked figures" in warning for warning in questions["warnings"]))
        manifest = json.loads((destination / "manifest.json").read_text())
        self.assertEqual(len(manifest["images"]), 1)
        self.assertEqual(manifest["images"][0]["source_page"], 1)

    def test_shared_diagram_can_link_multiple_questions_without_duplicate_files(self):
        self.export()
        response = self.response()
        second = deepcopy(response["questions"][0])
        second.update(question_id="q2", problem="2")
        response["questions"].append(second)
        client = ScriptedStructurer([response])
        destination = self.root / "bundle"
        cli.run_structuring(self.output, destination, exam_id="invented", client_factory=lambda _: client)
        self.assertEqual(len(list((destination / "assets").iterdir())), 1)
        saved = json.loads((destination / "questions.json").read_text())
        self.assertEqual(saved["questions"][0]["images"], saved["questions"][1]["images"])

    def test_reference_only_assets_are_never_opened_or_available_to_question_structuring(self):
        self.export()
        solution = self.root / "solutions.md"
        solution.write_text("<!-- PDF page 1 -->\nSYNTHETIC-SOLUTION-ONLY ![answer](solution.assets/answer.png)")
        assets.inventory_path(solution).write_text("Invalid sidecar: never inspect reference assets")
        client = ScriptedStructurer([self.response(), REFERENCE_RESPONSE])
        rubric = self.root / "rubric.md"
        rubric.write_text("<!-- PDF page 1 -->\nAward 2 points for the answer.")
        cli.run_structuring(self.output, self.root / "bundle", exam_id="invented", solutions_markdown=solution,
                            rubric_markdown=rubric, client_factory=lambda _: client)
        first = json.dumps(client.calls[0])
        self.assertNotIn("SYNTHETIC-SOLUTION-ONLY", first)
        self.assertNotIn("solution.assets", first)
        self.assertEqual(len(json.loads(client.calls[0]["messages"][1]["content"])["exam_images"]), 1)

    def test_unknown_duplicate_and_wrong_page_model_image_links_publish_no_bundle(self):
        self.export()
        for paths in (["../secret.png"], ["https://invalid.example/a.png"], ["assets/solution.png"],
                      ["assets/page_0001_figure_0001.png"] * 2):
            client = ScriptedStructurer([self.response(paths)])
            with self.assertRaises(cli.StructuringError):
                cli.run_structuring(self.output, self.root / "bundle", exam_id="invented", client_factory=lambda _: client)
            self.assertEqual(len(client.calls), 1)
            self.assertFalse((self.root / "bundle").exists())
        response = self.response()
        response["questions"][0]["source_pages"] = []
        with self.assertRaises(cli.StructuringError):
            cli.run_structuring(self.output, self.root / "bundle", exam_id="invented",
                                client_factory=lambda _: ScriptedStructurer([response]))

    def test_bundle_write_failure_removes_copied_assets_and_keeps_raw_export(self):
        result = self.export()
        client = ScriptedStructurer([self.response()])
        original = cli.os.open

        def fail_manifest(path, *args, **kwargs):
            if Path(path).name == "manifest.json":
                raise OSError("synthetic failure")
            return original(path, *args, **kwargs)

        with patch.object(cli.os, "open", side_effect=fail_manifest), self.assertRaises(cli.StructuringError):
            cli.run_structuring(self.output, self.root / "bundle", exam_id="invented", client_factory=lambda _: client)
        self.assertFalse((self.root / "bundle").exists())
        self.assertEqual(assets.load_inventory(self.output, result.markdown), result.images)

    def test_cpu_and_gpu_default_retention_reaches_structuring_after_local_assets_exist(self):
        source = self.root / "invented.pdf"
        source.write_bytes(b"invented path fixture, never parsed")
        extraction = self.collect()

        def structure(markdown, destination, **options):
            self.assertTrue(assets.inventory_path(self.output).exists())
            self.assertEqual(len(assets.load_inventory(self.output, markdown)), 1)
            self.assertEqual(options["exam_images"], extraction.images)
            self.assertEqual(options["exam_markdown_path"], self.output)

        with patch.object(gpu, "require_gpu"), patch.object(extractor, "convert_pdf", return_value=extraction), \
                patch.object(cli, "structure_texts", side_effect=structure) as structurer, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            code = gpu.main([str(source), "--output", str(self.output), "--structure", "--exam-id", "invented"])
        self.assertEqual(code, 0)
        structurer.assert_called_once()

    def test_gpu_forwards_text_only_optout(self):
        with patch.object(gpu, "require_gpu"), patch.object(gpu.extractor, "main", return_value=0) as shared:
            self.assertEqual(gpu.main(["synthetic.pdf", "--omit-images"]), 0)
        self.assertIn("--omit-images", shared.call_args.args[0])

    def test_real_extractor_bundle_app_solver_and_grader_share_exact_synthetic_pixels(self):
        from eth_harness.exams import ExamStore
        from eth_harness.structured_exams import prepare_grading

        extraction = self.export()
        destination = self.root / "bundles" / "invented"
        cli.run_structuring(self.output, destination, exam_id="invented",
                            client_factory=lambda _: ScriptedStructurer([self.response()]))
        store = ExamStore(self.root / "app", output_dir=destination.parent)
        exam_id = store.catalog()[0]["id"]
        exam = store.exam(exam_id)
        expected_url = "data:image/png;base64," + base64.b64encode(extraction.images[0].png).decode("ascii")
        self.assertEqual(exam["question_images"]["q1"][0]["data_url"], expected_url)
        solver = ScriptedStructurer([{"answer": "Synthetic diagram answer.", "selected_option": None}])
        run_id = store.run_exam(exam_id, solver, per_question=True)
        run = store.run(run_id)
        self.assertEqual(run["status"], "ok")
        self.assertEqual(len(solver.calls), 1)
        content = solver.calls[0]["messages"][1]["content"]
        self.assertEqual([part["image_url"]["url"] for part in content if part["type"] == "image_url"], [expected_url])
        plan = prepare_grading(run, store.structured_bundle_for_run(run))
        self.assertEqual(plan["cases"][0]["images"][0]["data_url"], expected_url)
        # Frozen pixels remain available after the original raw export is removed.
        (self.root / "invented.paddle.assets/page_0001_figure_0001.png").unlink()
        self.assertEqual(store.run(run_id)["question_images"]["q1"][0]["data_url"], expected_url)

    def test_more_than_eight_linked_question_diagrams_are_rejected(self):
        text = "Problem 1\n" + "\n".join(f"![diagram](figure{index}.png)" for index in range(9))
        self.export(text=text, images={f"figure{index}.png": self.diagram for index in range(9)})
        response = self.response([f"assets/page_0001_figure_{index + 1:04d}.png" for index in range(9)])
        with self.assertRaises(cli.StructuringError):
            cli.run_structuring(self.output, self.root / "bundle", exam_id="invented",
                                client_factory=lambda _: ScriptedStructurer([response]))
        self.assertFalse((self.root / "bundle").exists())

    def test_question_document_appears_atomically_after_assets_references_and_manifest(self):
        self.export()
        solution = self.root / "solutions.md"
        rubric = self.root / "rubric.md"
        solution.write_text("<!-- PDF page 1 -->\nSolution: four.")
        rubric.write_text("<!-- PDF page 1 -->\nAward 2 points for four.")
        destination = self.root / "bundle"
        original = cli.os.link

        def observe_publish(source, target, **kwargs):
            self.assertEqual(Path(source).name, ".questions.tmp")
            self.assertEqual(Path(target).name, "questions.json")
            self.assertFalse(Path(target).exists())
            for name in ("manifest.json", "solutions.json", "rubric.json"):
                json.loads((destination / name).read_text())
            self.assertTrue((destination / "assets/page_0001_figure_0001.png").is_file())
            return original(source, target, **kwargs)

        with patch.object(cli.os, "link", side_effect=observe_publish) as publish:
            cli.run_structuring(self.output, destination, exam_id="invented", solutions_markdown=solution,
                                rubric_markdown=rubric,
                                client_factory=lambda _: ScriptedStructurer([self.response(), REFERENCE_RESPONSE]))
        publish.assert_called_once()
        self.assertFalse((destination / ".questions.tmp").exists())
        self.assertTrue((destination / "questions.json").is_file())

    def test_atomic_question_publish_does_not_overwrite_competing_file(self):
        self.export()
        destination = self.root / "bundle"
        original = cli.os.link

        def collide(source, target, **kwargs):
            Path(target).write_text("synthetic competing question file")
            return original(source, target, **kwargs)

        with patch.object(cli.os, "link", side_effect=collide), self.assertRaises(cli.StructuringError):
            cli.run_structuring(self.output, destination, exam_id="invented",
                                client_factory=lambda _: ScriptedStructurer([self.response()]))
        self.assertEqual((destination / "questions.json").read_text(), "synthetic competing question file")
        self.assertEqual([path.name for path in destination.iterdir()], ["questions.json"])


if __name__ == "__main__":
    unittest.main()
