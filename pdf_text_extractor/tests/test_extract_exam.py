"""Synthetic-only tests: never discover or read private exam PDFs."""
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from docling_core.types.doc import (
    BoundingBox, DocItemLabel, DoclingDocument, ProvenanceItem, Size, TableCell, TableData,
)

import extract_exam as extractor


def provenance(page, text=""):
    return ProvenanceItem(
        page_no=page, charspan=(0, len(text)),
        bbox=BoundingBox(l=10, t=10, r=500, b=100),
    )


def document_with_pages(count):
    doc = DoclingDocument(name="synthetic")
    for page in range(1, count + 1):
        doc.add_page(page_no=page, size=Size(width=600, height=800))
    return doc


class MarkdownTests(unittest.TestCase):
    def test_question_order_latex_and_page_provenance(self):
        doc = document_with_pages(2)
        question = "Problem 1. Differentiate the following expression."
        doc.add_text(label=DocItemLabel.TEXT, text=question, prov=provenance(1, question))
        formula = r"f(x) = \frac{x^{2}}{1+x}"
        doc.add_text(label=DocItemLabel.FORMULA, text=formula, prov=provenance(1, formula))
        second = "Problem 2. Explain your reasoning."
        doc.add_text(label=DocItemLabel.TEXT, text=second, prov=provenance(2, second))
        result = extractor.render_document(doc)
        self.assertIn(question, result.markdown)
        self.assertIn(formula, result.markdown)
        self.assertIn("$$", result.markdown)
        self.assertLess(result.markdown.index(question), result.markdown.index(second))
        self.assertIn("<!-- PDF page 2 -->", result.markdown)
        self.assertEqual(result.page_count, 2)
        self.assertEqual(result.empty_pages, ())

    def test_figures_are_visible_omissions_not_guessed_descriptions(self):
        doc = document_with_pages(1)
        doc.add_text(label=DocItemLabel.TEXT, text="Use Figure 1.", prov=provenance(1))
        doc.add_picture(prov=provenance(1))
        result = extractor.render_document(doc)
        self.assertEqual(result.figure_count, 1)
        self.assertIn(extractor.FIGURE_PLACEHOLDER, result.markdown)
        self.assertNotIn("data:image", result.markdown)

    def test_empty_page_is_explicit(self):
        doc = document_with_pages(2)
        doc.add_text(label=DocItemLabel.TEXT, text="Question 1", prov=provenance(1))
        result = extractor.render_document(doc)
        self.assertEqual(result.empty_pages, (2,))
        self.assertIn("NO TEXT EXTRACTED", result.markdown)

    def test_table_values_remain_in_markdown(self):
        doc = document_with_pages(1)
        cells = [
            TableCell(text=value, start_row_offset_idx=row, end_row_offset_idx=row + 1,
                      start_col_offset_idx=column, end_col_offset_idx=column + 1,
                      column_header=(row == 0))
            for row, values in enumerate([["x", "P(X=x)"], ["0", "0.25"], ["1", "0.75"]])
            for column, value in enumerate(values)
        ]
        doc.add_table(data=TableData(num_rows=3, num_cols=2, table_cells=cells), prov=provenance(1))
        markdown = extractor.render_document(doc).markdown
        self.assertIn("P(X=x)", markdown)
        self.assertIn("0.25", markdown)
        self.assertIn("0.75", markdown)
        self.assertIn("|", markdown)

    def test_empty_or_picture_only_document_fails(self):
        for picture in (False, True):
            with self.subTest(picture=picture):
                doc = document_with_pages(1)
                if picture:
                    doc.add_picture(prov=provenance(1))
                with self.assertRaises(extractor.ExtractionError):
                    extractor.render_document(doc)


class PipelineTests(unittest.TestCase):
    def test_local_configuration_without_initializing_models(self):
        # Real Docling option types; stub only the model-owning constructor.
        with patch("docling.document_converter.DocumentConverter") as constructor:
            extractor.make_converter(ocr=True, formulas=True)
        from docling.datamodel.base_models import InputFormat
        options = constructor.call_args.kwargs["format_options"][InputFormat.PDF].pipeline_options
        self.assertTrue(options.do_ocr)
        self.assertTrue(options.do_formula_enrichment)
        self.assertTrue(options.do_table_structure)
        self.assertFalse(options.enable_remote_services)
        self.assertFalse(options.do_picture_description)

    def test_partial_conversion_is_rejected(self):
        from docling.datamodel.base_models import ConversionStatus
        with patch.object(extractor, "make_converter") as factory:
            factory.return_value.convert.return_value = SimpleNamespace(status=ConversionStatus.PARTIAL_SUCCESS)
            with self.assertRaisesRegex(extractor.ExtractionError, "fully succeed"):
                extractor.convert_pdf(Path("synthetic.pdf"))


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
            self.assertEqual(self.run_cli("--no-ocr"), 0)
        self.assertEqual(self.output.read_text(), result.markdown)
        self.assertEqual(self.source.read_bytes(), b"synthetic test input")
        self.assertFalse(convert.call_args.kwargs["ocr"])
        self.assertTrue(convert.call_args.kwargs["formulas"])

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
