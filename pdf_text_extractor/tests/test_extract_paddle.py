"""Synthetic unit tests; no model download or private PDF access."""
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import extract_paddle as extractor
from extract_exam import Extraction, ExtractionError, FIGURE_PLACEHOLDER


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


if __name__ == "__main__":
    unittest.main()
