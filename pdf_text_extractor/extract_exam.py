#!/usr/bin/env python3
"""Convert ONE explicitly selected local exam PDF to Markdown with LaTeX.

No directory discovery, answering, grading, or remote inference is performed.
Docling models may be downloaded on the first run. Importing this module or
requesting --help never opens a PDF or loads the extraction models.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys


FIGURE_PLACEHOLDER = "[FIGURE OMITTED: consult the original PDF if this question depends on it.]"


class ExtractionError(ValueError):
    """A conversion could not produce a complete, usable text export."""


@dataclass(frozen=True)
class Extraction:
    markdown: str
    page_count: int
    figure_count: int
    empty_pages: tuple[int, ...]


def make_converter(*, ocr: bool, formulas: bool):
    """Construct a local PDF-only pipeline; never configure hosted models."""
    try:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption
    except ImportError as exc:
        raise ExtractionError(
            "Docling is missing or incomplete. Install with: "
            "python -m pip install -r requirements.txt"
        ) from exc

    options = PdfPipelineOptions()
    options.enable_remote_services = False
    options.do_ocr = ocr
    options.do_formula_enrichment = formulas
    options.do_table_structure = True
    options.do_picture_description = False
    options.do_picture_classification = False
    options.generate_picture_images = False
    return DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)},
    )


def render_document(document) -> Extraction:
    """Keep source order/numbering; do not guess question boundaries or answers."""
    from docling_core.types.doc import ImageRefMode

    page_numbers = sorted(document.pages)
    if not page_numbers:
        raise ExtractionError("The converter returned no PDF pages.")

    sections = []
    empty_pages = []
    figure_count = 0
    has_text = False
    for page_number in page_numbers:
        markdown = document.export_to_markdown(
            page_no=page_number,
            image_mode=ImageRefMode.PLACEHOLDER,
            image_placeholder=FIGURE_PLACEHOLDER,
            include_annotations=False,
            traverse_pictures=False,
        ).strip()
        figure_count += markdown.count(FIGURE_PLACEHOLDER)
        if markdown.replace(FIGURE_PLACEHOLDER, "").strip():
            has_text = True
        else:
            empty_pages.append(page_number)
            markdown += "\n\n[NO TEXT EXTRACTED ON THIS PAGE: check the original PDF.]"
        sections.append(f"<!-- PDF page {page_number} -->\n\n{markdown.strip()}")

    if not has_text:
        raise ExtractionError(
            "No readable text was extracted. If this is a scan, enable OCR "
            "(omit --no-ocr). No output was written."
        )
    header = (
        "<!-- Exam transcription, not solutions. Original wording and numbering "
        "are retained where recognized. Figures are omitted; mathematical "
        "transcription and reading order require review against the PDF. -->"
    )
    return Extraction(
        markdown=header + "\n\n" + "\n\n".join(sections) + "\n",
        page_count=len(page_numbers),
        figure_count=figure_count,
        empty_pages=tuple(empty_pages),
    )


def convert_pdf(source: Path, *, ocr: bool = True, formulas: bool = True) -> Extraction:
    converter = make_converter(ocr=ocr, formulas=formulas)
    result = converter.convert(source, raises_on_error=False)
    from docling.datamodel.base_models import ConversionStatus

    # A partial document must never be presented as all exam questions.
    if result.status != ConversionStatus.SUCCESS:
        status = getattr(result.status, "value", str(result.status))
        raise ExtractionError(f"PDF conversion did not fully succeed ({status}). No output was written.")
    return render_document(result.document)


def validate_paths(source: Path, output: Path) -> tuple[Path, Path]:
    source = source.expanduser().resolve()
    # Do not resolve the final output component: a dangling symlink also counts
    # as an existing destination and must not redirect this write.
    output = output.expanduser().absolute()
    if source.suffix.lower() != ".pdf" or not source.is_file():
        raise ExtractionError("Input must be one existing local .pdf file, not a directory or URL.")
    if output.suffix.lower() != ".md":
        raise ExtractionError("Output must have a .md extension.")
    if source == output.resolve():
        raise ExtractionError("Input and output must be different files.")
    if output.exists() or output.is_symlink():
        raise ExtractionError("Output already exists. Choose a different --output path.")
    return source, output


def write_output(output: Path, markdown: str) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects against an output appearing during a
    # long model run. Only remove a file that this invocation created.
    with output.open("x", encoding="utf-8") as stream:
        try:
            stream.write(markdown)
            stream.flush()
        except BaseException:
            output.unlink(missing_ok=True)
            raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="One exam PDF; never scans the exams folder")
    parser.add_argument("-o", "--output", type=Path, help="New Markdown file (default: output/<exam>.md beside this script)")
    parser.add_argument("--no-ocr", action="store_true", help="Skip OCR; use only for PDFs with an existing text layer")
    parser.add_argument("--no-formulas", action="store_true", help="Skip formula-to-LaTeX recognition (faster, less reliable for maths)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    output = args.output or Path(__file__).resolve().parent / "output" / (args.pdf.stem + ".md")
    try:
        source, output = validate_paths(args.pdf, output)
        print("Extracting locally. First use may download model weights; this can take several minutes.", file=sys.stderr)
        extraction = convert_pdf(source, ocr=not args.no_ocr, formulas=not args.no_formulas)
        write_output(output, extraction.markdown)
    except (ExtractionError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        # Do not dump a backend traceback or document content by default.
        print(
            f"Extraction failed ({type(exc).__name__}). Check dependencies, "
            "available memory, and model-download connectivity. No new output was written.",
            file=sys.stderr,
        )
        return 1
    print(f"Wrote {output} ({extraction.page_count} pages; {extraction.figure_count} omitted figures).")
    if extraction.empty_pages:
        print("Review required: no text on PDF page(s) " + ", ".join(map(str, extraction.empty_pages)), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
