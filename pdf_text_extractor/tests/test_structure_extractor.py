"""Synthetic OCR-to-structure integration; no credentials, real PDFs, or inference."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import extract_paddle as extractor
import extract_paddle_gpu as gpu
import structure_exam


EXAM = "<!-- PDF page 1 -->\nProblem 1 (2 points): What is two plus two?\n"
SOLUTION = "<!-- PDF page 1 -->\nSYNTHETIC-SOLUTION: Problem 1: four.\n"
RUBRIC = "<!-- PDF page 1 -->\nSYNTHETIC-RUBRIC: Problem 1: award 2 points for four.\n"


class StructureExtractorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.exam = self.root / "invented-exam.pdf"
        self.solutions = self.root / "invented-solutions.pdf"
        self.rubric = self.root / "invented-rubric.pdf"
        for path in (self.exam, self.solutions, self.rubric):
            path.write_bytes(b"synthetic PDF path fixture; never parsed")
        self.output = self.root / "ocr" / "exam.md"
        self.exam_id = "synthetic_mechanics_2025"
        self.bundle = self.output.parent / self.exam_id
        for target in (
            "eth_harness.__main__.load_env",
            "eth_harness.storage.load_env",
            "eth_harness.__main__.make_client",
            "eth_harness.client.http.client.HTTPSConnection",
        ):
            guard = patch(target, side_effect=AssertionError("No credentials or network in wrapper tests"))
            guarded = guard.start()
            self.addCleanup(guard.stop)
            # Also catch an unexpected access whose assertion a CLI error
            # handler swallowed while returning a generic failure code.
            self.addCleanup(guarded.assert_not_called)

    def args(self, *extra):
        return [str(self.exam), "--output", str(self.output), *extra]

    def structured_args(self, *extra):
        return self.args("--structure", "--exam-id", self.exam_id, *extra)

    def run_cli(self, args, entrypoint=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                result = (entrypoint or extractor.main)(args)
            except SystemExit as exc:
                result = exc.code
        return result, stdout.getvalue(), stderr.getvalue()

    def fake_convert(self, source, device):
        texts = {self.exam: EXAM, self.solutions: SOLUTION, self.rubric: RUBRIC}
        self.assertIn(device, ("cpu", "gpu:0"))
        return extractor.Extraction(texts[Path(source).resolve()], 1, 0, ())

    def fake_structure(self, exam_markdown, output_dir, **options):
        self.assertEqual(exam_markdown, EXAM)
        destination = Path(output_dir)
        destination.mkdir(mode=0o700)
        names = ["questions.json", "manifest.json"]
        if options.get("solutions_markdown"):
            names.append("solutions.json")
        if options.get("rubric_markdown"):
            names.append("rubric.json")
        for name in names:
            (destination / name).write_text(json.dumps({"synthetic": True}))
        return {
            "output_dir": str(destination), "files": names,
            "question_count": 1, "solution_count": int("solutions.json" in names),
            "rubric_count": int("rubric.json" in names), "review_required": True,
        }

    def test_default_markdown_extraction_does_not_call_structuring_or_credentials(self):
        with patch.object(extractor, "convert_pdf", side_effect=self.fake_convert) as convert, \
                patch.object(structure_exam, "structure_texts", side_effect=AssertionError("Default path must stay local")) as structure:
            code, _, _ = self.run_cli(self.args())
        self.assertEqual(code, 0)
        convert.assert_called_once_with(self.exam, "cpu")
        structure.assert_not_called()
        self.assertEqual(self.output.read_text(), EXAM)
        self.assertEqual({path.name for path in self.output.parent.iterdir()}, {self.output.name})

    def test_structure_without_references_does_not_promote_exam_marks_to_rubric(self):
        with patch.object(extractor, "convert_pdf", side_effect=self.fake_convert) as convert, \
                patch.object(structure_exam, "structure_texts", side_effect=self.fake_structure) as structure:
            code, _, _ = self.run_cli(self.structured_args())
        self.assertEqual(code, 0)
        convert.assert_called_once_with(self.exam, "cpu")
        self.assertEqual(structure.call_count, 1)
        args, kwargs = structure.call_args
        self.assertEqual(args, (EXAM, self.bundle))
        self.assertEqual(kwargs["exam_id"], self.exam_id)
        self.assertIsNone(kwargs.get("solutions_markdown"))
        self.assertIsNone(kwargs.get("rubric_markdown"))
        self.assertIsNone(kwargs.get("model"))
        self.assertEqual({path.name for path in self.bundle.iterdir()}, {"questions.json", "manifest.json"})
        self.assertEqual(self.output.read_text(), EXAM)

    def test_reference_pdfs_stay_separate_and_are_not_flat_markdown_outputs(self):
        custom_bundle = self.root / "chosen-bundle"
        with patch.object(extractor, "convert_pdf", side_effect=self.fake_convert) as convert, \
                patch.object(structure_exam, "structure_texts", side_effect=self.fake_structure) as structure:
            code, _, _ = self.run_cli(self.structured_args(
                "--solutions-pdf", str(self.solutions), "--rubric-pdf", str(self.rubric),
                "--structured-output", str(custom_bundle), "--structure-model", "invented-model",
            ))
        self.assertEqual(code, 0)
        self.assertEqual(convert.call_count, 3)
        self.assertEqual({call.args[0] for call in convert.call_args_list}, {self.exam, self.solutions, self.rubric})
        args, kwargs = structure.call_args
        self.assertEqual(args, (EXAM, custom_bundle))
        self.assertEqual(kwargs["solutions_markdown"], SOLUTION)
        self.assertEqual(kwargs["rubric_markdown"], RUBRIC)
        self.assertEqual(kwargs["model"], "invented-model")
        self.assertNotIn("SYNTHETIC-SOLUTION", args[0])
        self.assertNotIn("SYNTHETIC-RUBRIC", args[0])
        self.assertEqual(self.output.read_text(), EXAM)
        self.assertEqual({path.name for path in self.output.parent.iterdir()}, {self.output.name})
        self.assertEqual({path.name for path in self.root.rglob("*.md")}, {self.output.name})

    def test_reference_pdf_paths_are_all_validated_before_any_ocr(self):
        wrong_extension = self.root / "not-a-pdf.txt"
        wrong_extension.write_text("synthetic reference")
        cases = (
            ("--solutions-pdf", self.root / "missing.pdf"),
            ("--rubric-pdf", self.root / "missing.pdf"),
            ("--solutions-pdf", wrong_extension),
            ("--rubric-pdf", self.root),
        )
        for flag, path in cases:
            with self.subTest(flag=flag, path=path.name), \
                    patch.object(extractor, "convert_pdf") as convert, \
                    patch.object(structure_exam, "structure_texts") as structure:
                code, _, _ = self.run_cli(self.structured_args(flag, str(path)))
                self.assertNotEqual(code, 0)
                convert.assert_not_called()
                structure.assert_not_called()
                self.assertFalse(self.output.exists())
                self.assertFalse(self.bundle.exists())

    def test_existing_or_symlinked_bundle_is_rejected_before_ocr(self):
        existing = self.root / "existing"
        existing.mkdir()
        sentinel = existing / "keep.txt"
        sentinel.write_text("synthetic existing bundle")
        linked = self.root / "linked-bundle"
        linked.symlink_to(self.root / "absent", target_is_directory=True)
        for destination in (existing, linked):
            with self.subTest(destination=destination.name), \
                    patch.object(extractor, "convert_pdf") as convert, \
                    patch.object(structure_exam, "structure_texts") as structure:
                code, _, _ = self.run_cli(self.structured_args("--structured-output", str(destination)))
                self.assertNotEqual(code, 0)
                convert.assert_not_called()
                structure.assert_not_called()
                self.assertFalse(self.output.exists())
        self.assertEqual(sentinel.read_text(), "synthetic existing bundle")

    def test_missing_exam_id_or_structuring_options_without_opt_in_fail_before_ocr(self):
        cases = (
            self.args("--structure"),
            self.args("--exam-id", self.exam_id),
            self.args("--solutions-pdf", str(self.solutions)),
            self.args("--rubric-pdf", str(self.rubric)),
            self.args("--structured-output", str(self.bundle)),
            self.args("--structure-model", "invented-model"),
            self.structured_args("--exam-id", "../escape"),
        )
        for args in cases:
            with self.subTest(options=args[3:]), patch.object(extractor, "convert_pdf") as convert, \
                    patch.object(structure_exam, "structure_texts") as structure:
                code, _, _ = self.run_cli(args)
                self.assertNotEqual(code, 0)
                convert.assert_not_called()
                structure.assert_not_called()
                self.assertFalse(self.output.exists())

    def test_structuring_failure_keeps_exam_markdown_without_bundle_or_reference_exports(self):
        with patch.object(extractor, "convert_pdf", side_effect=self.fake_convert), \
                patch.object(structure_exam, "structure_texts", side_effect=ValueError("synthetic structuring failure")) as structure:
            code, _, _ = self.run_cli(self.structured_args("--solutions-pdf", str(self.solutions)))
        self.assertNotEqual(code, 0)
        structure.assert_called_once()
        self.assertEqual(self.output.read_text(), EXAM)
        self.assertFalse(self.bundle.exists())
        self.assertEqual({path.name for path in self.output.parent.iterdir()}, {self.output.name})

    def test_failed_reference_ocr_never_calls_structurer_or_exports_reference_markdown(self):
        def fail_reference(source, device):
            if Path(source).resolve() == self.solutions:
                raise extractor.ExtractionError("synthetic reference OCR failure")
            return self.fake_convert(source, device)

        with patch.object(extractor, "convert_pdf", side_effect=fail_reference), \
                patch.object(structure_exam, "structure_texts") as structure:
            code, _, _ = self.run_cli(self.structured_args("--solutions-pdf", str(self.solutions)))
        self.assertNotEqual(code, 0)
        structure.assert_not_called()
        self.assertEqual(self.output.read_text(), EXAM)
        self.assertFalse(self.bundle.exists())
        self.assertEqual({path.name for path in self.output.parent.iterdir()}, {self.output.name})

    def test_gpu_forwards_identical_structure_options_to_shared_entrypoint(self):
        options = {
            "--exam-id": self.exam_id, "--solutions-pdf": str(self.solutions),
            "--rubric-pdf": str(self.rubric), "--structured-output": str(self.bundle),
            "--structure-model": "invented-gpu-model",
        }
        extra = [value for pair in options.items() for value in pair]
        with patch.object(gpu, "require_gpu") as require_gpu, \
                patch.object(gpu.extractor, "main", return_value=7) as shared:
            code, _, _ = self.run_cli(self.args("--structure", *extra), entrypoint=gpu.main)
        self.assertEqual(code, 7)
        require_gpu.assert_called_once()
        shared.assert_called_once()
        forwarded = shared.call_args.args[0]
        self.assertEqual(forwarded[0], str(self.exam))
        self.assertIn("--structure", forwarded)
        self.assertEqual(forwarded[forwarded.index("--device") + 1], "gpu:0")
        self.assertEqual(forwarded[forwarded.index("--output") + 1], str(self.output))
        for flag, value in options.items():
            self.assertEqual(forwarded[forwarded.index(flag) + 1], value)

    def test_gpu_invalid_structure_setup_fails_before_cuda_or_conversion(self):
        for args in (
            self.args("--structure"),
            self.args("--structure-model", "invented-model"),
            self.structured_args("--solutions-pdf", str(self.root / "missing.pdf")),
        ):
            with self.subTest(options=args[3:]), patch.object(gpu, "require_gpu") as require_gpu, \
                    patch.object(gpu.extractor, "main") as shared, \
                    patch.object(structure_exam, "structure_texts") as structure:
                code, _, _ = self.run_cli(args, entrypoint=gpu.main)
                self.assertNotEqual(code, 0)
                require_gpu.assert_not_called()
                shared.assert_not_called()
                structure.assert_not_called()

    def test_gpu_structure_runs_shared_pipeline_without_real_cuda(self):
        with patch.object(gpu, "require_gpu") as require_gpu, \
                patch.object(extractor, "convert_pdf", side_effect=self.fake_convert) as convert, \
                patch.object(structure_exam, "structure_texts", side_effect=self.fake_structure) as structure:
            code, _, _ = self.run_cli(self.structured_args(
                "--solutions-pdf", str(self.solutions), "--rubric-pdf", str(self.rubric),
                "--structure-model", "invented-gpu-model",
            ), entrypoint=gpu.main)
        self.assertEqual(code, 0)
        require_gpu.assert_called_once()
        self.assertEqual(convert.call_count, 3)
        self.assertTrue(all(call.args[1] == "gpu:0" for call in convert.call_args_list))
        self.assertEqual(structure.call_args.args, (EXAM, self.bundle))
        self.assertEqual(structure.call_args.kwargs["solutions_markdown"], SOLUTION)
        self.assertEqual(structure.call_args.kwargs["rubric_markdown"], RUBRIC)
        self.assertEqual(structure.call_args.kwargs["model"], "invented-gpu-model")
        self.assertEqual({path.name for path in self.root.rglob("*.md")}, {self.output.name})


if __name__ == "__main__":
    unittest.main()
