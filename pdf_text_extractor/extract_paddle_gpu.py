#!/usr/bin/env python3
"""Extract one PDF with PaddleOCR-VL 1.6 on NVIDIA CUDA GPU 0."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import extract_paddle as extractor


def require_gpu() -> None:
    """Check CUDA before reading a PDF or loading model weights."""
    try:
        import paddle
    except ImportError as exc:
        raise extractor.ExtractionError(
            "GPU Paddle is unavailable. Run with --no-default-groups --group gpu; see README.md."
        ) from exc
    if not paddle.is_compiled_with_cuda():
        raise extractor.ExtractionError(
            "Paddle is CPU-only. Run with --no-default-groups --group gpu."
        )
    if paddle.device.cuda.device_count() < 1:
        raise extractor.ExtractionError(
            "No CUDA GPU is visible. Check nvidia-smi, your NVIDIA driver, and CUDA_VISIBLE_DEVICES."
        )
    paddle.set_device("gpu:0")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="One explicitly selected local PDF")
    parser.add_argument("-o", "--output", type=Path, help="New .md destination")
    parser.add_argument("--omit-images", action="store_true", help="Write text-only Markdown without figure crops")
    extractor.structure_exam.add_structuring_arguments(parser)
    args = parser.parse_args(argv)
    try:
        output = args.output or Path(__file__).resolve().parent / "output" / (args.pdf.stem + ".paddle.md")
        extractor.structure_exam.validate_structuring_arguments(parser, args, output)
        if args.structure:
            extractor.structure_exam.validate_pdf_source(args.pdf)
        require_gpu()
    except (extractor.ExtractionError, extractor.structure_exam.StructuringError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception:
        print("Error: CUDA initialization failed. Check the NVIDIA driver and GPU setup in README.md.", file=sys.stderr)
        return 1
    forwarded = [str(args.pdf), "--device", "gpu:0"]
    if args.output is not None:
        forwarded.extend(["--output", str(args.output)])
    if args.omit_images:
        forwarded.append("--omit-images")
    if args.structure:
        forwarded.append("--structure")
        for flag, value in (("--exam-id", args.exam_id), ("--solutions-pdf", args.solutions_pdf),
                            ("--rubric-pdf", args.rubric_pdf), ("--structured-output", args.structured_output),
                            ("--structure-model", args.structure_model)):
            if value is not None:
                forwarded.extend([flag, str(value)])
    return extractor.main(forwarded)


if __name__ == "__main__":
    raise SystemExit(main())
