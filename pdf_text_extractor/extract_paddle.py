#!/usr/bin/env python3
"""Extract a PDF locally with PaddleOCR-VL 1.6; optionally structure it with Swiss AI."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import sys
import time

import structure_exam

FIGURE_PLACEHOLDER = "[FIGURE OMITTED: consult the original PDF if this question depends on it.]"


class ExtractionError(ValueError):
    """A conversion could not produce a complete, usable text export."""


@dataclass(frozen=True)
class Extraction:
    markdown: str
    page_count: int
    figure_count: int
    empty_pages: tuple[int, ...]


MODEL_NAME = "PaddleOCR-VL-1.6-0.9B"
PIPELINE_VERSION = "v1.6"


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


def make_pipeline(device: str):
    try:
        from paddleocr import PaddleOCRVL
    except ImportError as exc:
        raise ExtractionError(
            "Install the Paddle environment described in README.md "
            "(requirements-paddle.txt)."
        ) from exc
    gpu_options = {}
    if device.startswith("gpu"):
        from paddlex.inference import load_pipeline_config

        # Keep layout inference within consumer GPU memory limits. The upstream
        # defaults batch up to eight layout pages and 64 pipeline pages.
        config = load_pipeline_config("PaddleOCR-VL-1.6")
        config["batch_size"] = 1
        config["SubModules"]["LayoutDetection"]["batch_size"] = 1
        gpu_options["paddlex_config"] = config
    return PaddleOCRVL(
        **gpu_options,
        pipeline_version=PIPELINE_VERSION,
        vl_rec_model_name=MODEL_NAME,
        vl_rec_backend="native",
        device=device,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_layout_detection=True,
        use_chart_recognition=False,
        use_seal_recognition=False,
        use_ocr_for_image_block=False,
        # Keep numbering and footnotes: these can be part of a question.
        markdown_ignore_labels=[],
        use_queues=False,
    )


def omit_images(markdown: str) -> tuple[str, int]:
    """Replace Paddle's generated image references without reading image files."""
    markdown, html_count = re.subn(r"<img\b[^>]*>", FIGURE_PLACEHOLDER, markdown, flags=re.I)
    markdown, md_count = re.subn(r"!\[[^\]]*\]\((?:\\.|[^)])*\)", FIGURE_PLACEHOLDER, markdown)
    return markdown, html_count + md_count


def collect_pages(results, expected_pages: int) -> Extraction:
    pages = {}
    empty_pages = []
    figures = 0
    any_text = False
    for result in results:
        if result.get("error"):
            raise ExtractionError("Paddle reported a page error. No output was written.")
        index = result.get("page_index")
        if type(index) is not int or not 0 <= index < expected_pages or index in pages:
            raise ExtractionError("Missing, duplicate, or invalid PDF page index. No output was written.")
        exported = result.markdown
        markdown = exported.get("markdown_texts")
        if not isinstance(markdown, str):
            raise ExtractionError("Paddle returned no valid Markdown for a page.")
        markdown, count = omit_images(markdown)
        figures += count
        # HTML wrappers around pictures are not recognized problem text.
        visible = re.sub(r"<[^>]*>", "", markdown.replace(FIGURE_PLACEHOLDER, "")).strip()
        if visible:
            any_text = True
        else:
            empty_pages.append(index + 1)
            markdown += "\n\n[NO TEXT EXTRACTED ON THIS PAGE: check the original PDF.]"
        pages[index] = f"<!-- PDF page {index + 1} -->\n\n{markdown.strip()}"
        print(f"Recognized page {index + 1}/{expected_pages}.", file=sys.stderr, flush=True)
    if len(pages) != expected_pages:
        raise ExtractionError(f"Expected {expected_pages} pages, received {len(pages)}. No output was written.")
    if not any_text:
        raise ExtractionError("No readable text was extracted. No output was written.")
    header = (
        "<!-- PaddleOCR-VL 1.6 transcription. "
        "Figures are omitted. Check equations and reading order against the PDF. -->"
    )
    return Extraction(
        header + "\n\n" + "\n\n".join(pages[i] for i in sorted(pages)) + "\n",
        expected_pages, figures, tuple(sorted(empty_pages)),
    )


def convert_pdf(source: Path, device: str) -> Extraction:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ExtractionError("Install requirements-paddle.txt in the Paddle environment.") from exc
    with source.open("rb") as stream:
        reader = PdfReader(stream)
        if reader.is_encrypted:
            raise ExtractionError("Encrypted PDFs are not supported.")
        expected_pages = len(reader.pages)
    if not expected_pages:
        raise ExtractionError("The PDF contains no pages.")
    pipeline = make_pipeline(device)
    return collect_pages(pipeline.predict_iter(input=str(source)), expected_pages)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="One local PDF; no directory discovery")
    parser.add_argument("-o", "--output", type=Path, help="New .md file (default: output/<exam>.paddle.md)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "gpu:0"], help="cpu for Apple Silicon; gpu:0 needs a separate CUDA installation")
    structure_exam.add_structuring_arguments(parser)
    args = parser.parse_args(argv)
    output = args.output or Path(__file__).resolve().parent / "output" / (args.pdf.stem + ".paddle.md")
    started = time.monotonic()
    markdown_saved = False
    try:
        plan = structure_exam.validate_structuring_arguments(parser, args, output)
        if plan is not None:
            structure_exam.validate_pdf_source(args.pdf)
        source, output = validate_paths(args.pdf, output)
        print(f"Loading {MODEL_NAME} locally on {args.device}. First run downloads model weights.", file=sys.stderr, flush=True)
        extraction = convert_pdf(source, args.device)
        write_output(output, extraction.markdown)
        markdown_saved = True
        if plan is not None:
            print("Structuring explicitly selected documents through Swiss AI; outputs require review.", file=sys.stderr, flush=True)
            transcriptions = {key: convert_pdf(path, args.device).markdown
                              for key, path in plan["sources"].items()}
            structure_exam.structure_texts(
                extraction.markdown, plan["output_dir"], exam_id=args.exam_id,
                solutions_markdown=transcriptions.get("solutions"),
                rubric_markdown=transcriptions.get("rubric"), model=args.structure_model)
    except structure_exam.StructuringError as exc:
        prefix = "Markdown was saved; structuring failed. " if markdown_saved else ""
        print(f"Error: {prefix}{exc}", file=sys.stderr)
        return 1
    except (ExtractionError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Paddle extraction failed ({type(exc).__name__}). Check the preceding backend log and README setup instructions.", file=sys.stderr)
        return 1
    elapsed = time.monotonic() - started
    print(f"Wrote {output} ({extraction.page_count} pages; {extraction.figure_count} omitted figures; {elapsed:.1f}s).")
    if plan is not None:
        print(f"Wrote structured bundle to {plan['output_dir']}. Review questions, reference alignment and marking criteria before evaluation.")
    if extraction.empty_pages:
        print("Review required: no text on PDF page(s) " + ", ".join(map(str, extraction.empty_pages)), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
