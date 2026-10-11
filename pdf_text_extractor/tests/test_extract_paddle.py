"""Synthetic unit tests; no model download or private PDF access."""
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import extract_paddle as extractor
from extract_paddle import Extraction, ExtractionError, FIGURE_PLACEHOLDER


class Page(dict):
    def __init__(self, index, text):
        super().__init__(page_index=index)
        self.markdown = {"markdown_texts": text}


class PaddleTests(unittest.TestCase):
    def collect(self, pages, expected):
        with redirect_stderr(io.StringIO()):
            return extractor.collect_pages(pages, expected)

    def test_order_and_formula_preserved(self):
        latex = r"$$\frac{x^{2}}{1+x}$$"
        result = self.collect([Page(1, "Problem 2"), Page(0, "Problem 1\n" + latex)], 2)
        self.assertIn(latex, result.markdown)
        self.assertLess(result.markdown.index("Problem 1"), result.markdown.index("Problem 2"))
        self.assertIn("<!-- PDF page 2 -->", result.markdown)

    def test_html_tables_preserved_and_images_marked(self):
        table = "<table><tr><td>0.25</td></tr></table>"
        text = table + '<img src="imgs/figure.png" alt="figure">\n![plot](imgs/plot.png)'
        result = self.collect([Page(0, text)], 1)
        self.assertIn(table, result.markdown)
        self.assertEqual(result.figure_count, 2)
        self.assertEqual(result.markdown.count(FIGURE_PLACEHOLDER), 2)
        self.assertNotIn("imgs/", result.markdown)

    def test_missing_duplicate_and_invalid_pages_fail(self):
        for pages in ([Page(0, "text")], [Page(0, "a"), Page(0, "b")], [Page(None, "a")], [Page(True, "a")], [Page(2, "a")]):
            with self.subTest(pages=pages), self.assertRaises(ExtractionError):
                self.collect(pages, 2)

    def test_empty_page_warns_and_entirely_empty_fails(self):
        result = self.collect([Page(0, "Problem 1"), Page(1, "")], 2)
        self.assertEqual(result.empty_pages, (2,))
        self.assertIn("NO TEXT EXTRACTED", result.markdown)
        with self.assertRaises(ExtractionError):
            self.collect([Page(0, '<div><img src="figure.png"></div>')], 1)

    def test_error_result_is_rejected(self):
        with self.assertRaises(ExtractionError):
            self.collect([{"error": "synthetic failure"}], 1)

    def test_cli_writes_result_without_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "dummy.pdf"
            source.write_bytes(b"dummy, never parsed")
            output = Path(directory) / "out.md"
            args = [str(source), "--output", str(output)]
            with patch.object(extractor, "convert_pdf", return_value=Extraction("Problem 1", 1, 0, ())) as convert:
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    self.assertEqual(extractor.main(args), 0)
                    self.assertEqual(extractor.main(args), 1)
                convert.assert_called_once_with(source.resolve(), "cpu")
            self.assertEqual(output.read_text(), "Problem 1")

    def test_local_version_is_explicit(self):
        # Stub the library entirely so this test never initializes Paddle.
        with patch.dict("sys.modules", {"paddleocr": __import__("types").SimpleNamespace(PaddleOCRVL=unittest.mock.Mock())}):
            from paddleocr import PaddleOCRVL
            extractor.make_pipeline("cpu")
            settings = PaddleOCRVL.call_args.kwargs
        self.assertEqual(settings["pipeline_version"], "v1.6")
        self.assertEqual(settings["vl_rec_model_name"], "PaddleOCR-VL-1.6-0.9B")
        self.assertEqual(settings["vl_rec_backend"], "native")
        self.assertFalse(settings["use_chart_recognition"])
        self.assertEqual(settings["markdown_ignore_labels"], [])


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "synthetic.pdf"
        # A path-validation fixture, never passed to a real PDF parser.
        self.source.write_bytes(b"synthetic test input")
        self.output = self.root / "result.md"

    def run_cli(self, *extra):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return extractor.main([str(self.source), "--output", str(self.output), *extra])

    def test_success_writes_markdown_and_preserves_input(self):
        result = extractor.Extraction("Problem 1: $x^2$\n", 1, 0, ())
        with patch.object(extractor, "convert_pdf", return_value=result) as convert:
            self.assertEqual(self.run_cli(), 0)
        self.assertEqual(self.output.read_text(), result.markdown)
        self.assertEqual(self.source.read_bytes(), b"synthetic test input")
        convert.assert_called_once_with(self.source.resolve(), "cpu")

    def test_existing_output_fails_before_conversion(self):
        self.output.write_text("Keep me")
        with patch.object(extractor, "convert_pdf") as convert:
            self.assertEqual(self.run_cli(), 1)
        convert.assert_not_called()
        self.assertEqual(self.output.read_text(), "Keep me")

    def test_failed_conversion_leaves_no_output(self):
        with patch.object(extractor, "convert_pdf", side_effect=extractor.ExtractionError("partial")):
            self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.output.exists())

    def test_write_race_does_not_overwrite_new_file(self):
        extractor.validate_paths(self.source, self.output)
        self.output.write_text("Created by another process")
        with self.assertRaises(FileExistsError):
            extractor.write_output(self.output, "Replacement")
        self.assertEqual(self.output.read_text(), "Created by another process")

    def test_directory_and_dangling_symlink_rejected(self):
        with self.assertRaises(extractor.ExtractionError):
            extractor.validate_paths(self.root, self.output)
        self.output.symlink_to(self.root / "missing.md")
        with self.assertRaises(extractor.ExtractionError):
            extractor.validate_paths(self.source, self.output)


if __name__ == "__main__":
    unittest.main()
