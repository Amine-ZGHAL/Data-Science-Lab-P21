#!/usr/bin/env python3
"""Structure explicitly selected Markdown using Swiss AI; never discover files."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

from structuring import StructuringError, structure_documents, validate_exam_id
from diagram_assets import DiagramError, bundle_markdown, load_inventory, validate_figures

MAX_SOURCE_BYTES = 4 * 1024 * 1024
MAX_EXPORT_BYTES = 32 * 1024 * 1024


def _no_symlinks(path: Path) -> None:
    if any(item.is_symlink() for item in (path, *path.parents)):
        raise StructuringError("Structuring paths must not contain symlinks.")


def _path(path: Path) -> Path:
    return Path(os.path.abspath(Path(path).expanduser()))


def validate_destination(output_dir: Path) -> Path:
    destination = _path(output_dir)
    _no_symlinks(destination)
    if destination.exists():
        raise StructuringError("The structured output directory already exists. Choose a new directory.")
    parent = destination.parent
    while not parent.exists():
        parent = parent.parent
    if not parent.is_dir():
        raise StructuringError("The structured output parent must be a directory.")
    return destination


def validate_pdf_source(path: Path) -> Path:
    source = _path(path)
    _no_symlinks(source)
    if source.suffix.lower() != ".pdf" or not source.is_file():
        raise StructuringError("Select an existing local .pdf file for each supplied document.")
    return source


def _validate_markdown(path: Path) -> Path:
    source = _path(path)
    _no_symlinks(source)
    if source.suffix.lower() != ".md":
        raise StructuringError("Structuring sources must be explicitly selected local .md files.")
    try:
        info = source.stat()
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_SOURCE_BYTES:
            raise StructuringError("Each Markdown source must be a nonempty regular file of at most 4 MiB.")
    except OSError:
        raise StructuringError("Cannot open a selected Markdown source.") from None
    return source


def _read_markdown(path: Path) -> str:
    _no_symlinks(path)
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise StructuringError("Markdown sources must be regular files.")
            raw = stream.read(MAX_SOURCE_BYTES + 1)
        if len(raw) > MAX_SOURCE_BYTES:
            raise StructuringError("A selected Markdown source exceeds 4 MiB.")
        text = raw.decode("utf-8")
    except (OSError, UnicodeError):
        raise StructuringError("Cannot read a selected source as UTF-8 Markdown.") from None
    _validate_text(text)
    return text


def _validate_text(text) -> None:
    if not isinstance(text, str) or not text.strip() or "\x00" in text:
        raise StructuringError("Each supplied transcription must contain nonempty text.")
    try:
        if len(text.encode("utf-8")) > MAX_SOURCE_BYTES:
            raise StructuringError("A supplied transcription exceeds 4 MiB.")
    except UnicodeError:
        raise StructuringError("A supplied transcription is not valid UTF-8 text.") from None


def _validate_model(model) -> None:
    if model is not None and (not isinstance(model, str) or not model.strip()
                             or len(model) > 512 or any(ord(char) < 32 or ord(char) == 127 for char in model)):
        raise StructuringError("Choose a valid structuring model ID, or omit it to use the configured solver model.")


def _default_client(model):
    # This is the only credential boundary. Importing/help/validation never calls
    # it; an explicit structuring operation authorizes the existing local loader.
    try:
        from eth_harness.__main__ import make_client
        from eth_harness.client import ClientError
        from eth_harness.storage import HarnessError
    except ImportError:
        raise StructuringError("Use the repository's shared uv environment to run structuring.") from None
    try:
        app_root = Path(__file__).resolve().parent.parent / "eth_agent_harness"
        return make_client(app_root, "solver", model=model)
    except (HarnessError, ClientError) as exc:
        # These two existing boundary exceptions contain sanitized diagnostics.
        raise StructuringError(str(exc)) from None


def _publish_bundle(destination: Path, bundle: dict, exam_id: str, *, figures=()) -> None:
    available = validate_figures(figures)
    linked = {path for question in bundle["questions"]["questions"] for path in question.get("images", [])}
    if not linked <= set(available):
        raise StructuringError("A question diagram was not present in the primary exam crop inventory.")
    for question in bundle["questions"]["questions"]:
        paths = question.get("images", [])
        if len(paths) > 8 or sum(len(available[path].png) for path in paths) > 20 * 1024 * 1024:
            raise StructuringError("One question's diagram crops exceed the app limit of eight images or 20 MiB.")
    files = {"questions.json": bundle["questions"]}
    if bundle["solutions"] is not None:
        files["solutions.json"] = bundle["solutions"]
    if bundle["rubric"] is not None:
        files["rubric.json"] = bundle["rubric"]
    files["manifest.json"] = {"schema_version": 1, "exam_id": exam_id,
                              "status": "needs_review", "files": list(files),
                              "structuring": bundle["metadata"]}
    if linked:
        files["manifest.json"]["images"] = [{"id": available[path].id, "path": path,
                                             "source_page": available[path].source_page} for path in sorted(linked)]
    try:
        encoded = {name: (json.dumps(value, ensure_ascii=True, allow_nan=False, indent=2) + "\n").encode()
                   for name, value in files.items()}
    except (TypeError, ValueError, UnicodeError):
        raise StructuringError("The validated structure could not be serialized.") from None
    # The exact referenced crops are written before any question document.
    encoded = {**{path: available[path].png for path in sorted(linked)}, **encoded}
    if sum(map(len, encoded.values())) > MAX_EXPORT_BYTES:
        raise StructuringError("The structured export exceeds the local storage limit.")
    # Reserve the directory exclusively only after all model results validate.
    # questions.json is the UI discovery barrier: publish it atomically last,
    # after assets, references and the manifest are completely written.
    validate_destination(destination)
    owned = []
    created = False
    complete = False
    directory_identity = None
    asset_directory_identity = None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        _no_symlinks(destination)
        destination.mkdir(mode=0o700)
        created = True
        directory_info = destination.stat(follow_symlinks=False)
        directory_identity = (directory_info.st_dev, directory_info.st_ino)
        if linked:
            assets = destination / "assets"
            assets.mkdir(mode=0o700)
            info = assets.stat(follow_symlinks=False)
            asset_directory_identity = (info.st_dev, info.st_ino)
        question_bytes = encoded.pop("questions.json")
        for name, raw in [*encoded.items(), (".questions.tmp", question_bytes)]:
            _no_symlinks(destination)
            target = destination / name
            _no_symlinks(target)
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
            info = os.fstat(fd)
            owned.append((target, (info.st_dev, info.st_ino)))
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        temporary = destination / ".questions.tmp"
        questions_path = destination / "questions.json"
        _no_symlinks(destination)
        # Creating a hard link is atomic and exclusive; unlike replace(), it
        # cannot overwrite a questions file created by another writer.
        os.link(temporary, questions_path, follow_symlinks=False)
        info = questions_path.stat(follow_symlinks=False)
        owned.append((questions_path, (info.st_dev, info.st_ino)))
        _no_symlinks(destination)
        temporary.unlink()
        complete = True
    except OSError:
        raise StructuringError("Cannot publish the structured bundle; existing files were preserved.") from None
    finally:
        if created and not complete:
            # Clean up only files and the directory this invocation created.
            # A swapped directory/symlink must not redirect cleanup elsewhere.
            try:
                safe_path = not any(item.is_symlink() for item in (destination, *destination.parents))
                current = destination.stat(follow_symlinks=False)
                if safe_path and (current.st_dev, current.st_ino) == directory_identity:
                    for target, identity in reversed(owned):
                        try:
                            info = target.stat(follow_symlinks=False)
                            if (info.st_dev, info.st_ino) == identity:
                                target.unlink()
                        except OSError:
                            pass
                    if asset_directory_identity is not None:
                        assets = destination / "assets"
                        info = assets.stat(follow_symlinks=False)
                        if not assets.is_symlink() and (info.st_dev, info.st_ino) == asset_directory_identity:
                            assets.rmdir()
                    destination.rmdir()
            except OSError:
                pass


def structure_texts(exam_markdown: str, output_dir: Path, *, exam_id: str,
                    solutions_markdown: str | None = None, rubric_markdown: str | None = None,
                    model: str | None = None, client_factory=None,
                    exam_images=(), exam_markdown_path: Path | None = None) -> dict:
    validate_exam_id(exam_id)
    _validate_model(model)
    destination = validate_destination(output_dir)
    for text in (exam_markdown, solutions_markdown, rubric_markdown):
        if text is not None:
            _validate_text(text)
    if exam_markdown is None:
        raise StructuringError("An exam transcription is required.")
    original_hash = hashlib.sha256(exam_markdown.encode()).hexdigest()
    try:
        available = validate_figures(exam_images)
        if available and exam_markdown_path is not None:
            exam_markdown = bundle_markdown(exam_markdown, tuple(available.values()), exam_markdown_path)
        options = {}
        if available:
            options["exam_images"] = [{"id": figure.id, "path": path, "source_page": figure.source_page}
                                      for path, figure in available.items()]
        client = (client_factory or _default_client)(model)
        bundle = structure_documents(client, exam_markdown, exam_id=exam_id,
                                     solutions_markdown=solutions_markdown,
                                     rubric_markdown=rubric_markdown, **options)
        bundle["metadata"]["source_sha256"]["exam"] = original_hash
    except DiagramError as exc:
        raise StructuringError(str(exc)) from None
    except StructuringError:
        raise
    except Exception:
        raise StructuringError("Structuring failed; model and provider details were suppressed. No retry was attempted.") from None
    _publish_bundle(destination, bundle, exam_id, figures=exam_images)
    return bundle


def run_structuring(exam_markdown: Path, output_dir: Path, *, exam_id: str,
                    solutions_markdown: Path | None = None, rubric_markdown: Path | None = None,
                    model: str | None = None, client_factory=None) -> dict:
    validate_exam_id(exam_id)
    _validate_model(model)
    destination = validate_destination(output_dir)
    # Validate every source before reading any content or constructing a client.
    sources = {"exam": _validate_markdown(exam_markdown)}
    if solutions_markdown is not None:
        sources["solutions"] = _validate_markdown(solutions_markdown)
    if rubric_markdown is not None:
        sources["rubric"] = _validate_markdown(rubric_markdown)
    texts = {key: _read_markdown(path) for key, path in sources.items()}
    try:
        images = load_inventory(sources["exam"], texts["exam"])
    except DiagramError as exc:
        raise StructuringError(str(exc)) from None
    return structure_texts(texts["exam"], destination, exam_id=exam_id,
                           solutions_markdown=texts.get("solutions"), rubric_markdown=texts.get("rubric"),
                           model=model, client_factory=client_factory, exam_images=images,
                           exam_markdown_path=sources["exam"])


def add_structuring_arguments(parser) -> None:
    parser.add_argument("--structure", action="store_true", help="Explicitly send transcriptions to Swiss AI and export structured JSON")
    parser.add_argument("--exam-id", help="Stable exam identifier, required with --structure")
    parser.add_argument("--solutions-pdf", type=Path, help="Optional explicitly selected official solution PDF")
    parser.add_argument("--rubric-pdf", type=Path, help="Optional explicitly selected official marking rubric PDF")
    parser.add_argument("--structured-output", type=Path, help="New bundle directory (default: beside Markdown, named by exam ID)")
    parser.add_argument("--structure-model", help="Swiss AI model ID (default: configured solver model)")


def validate_structuring_arguments(parser, args, markdown_output: Path):
    supplied = any(getattr(args, key) is not None for key in
                   ("exam_id", "solutions_pdf", "rubric_pdf", "structured_output", "structure_model"))
    if not args.structure:
        if supplied:
            parser.error("Structuring options require --structure.")
        return None
    if not args.exam_id:
        parser.error("--structure requires --exam-id.")
    validate_exam_id(args.exam_id)
    _validate_model(args.structure_model)
    destination = validate_destination(args.structured_output or markdown_output.parent / args.exam_id)
    sources = {key: validate_pdf_source(path) for key, path in
               (("solutions", args.solutions_pdf), ("rubric", args.rubric_pdf)) if path is not None}
    return {"output_dir": destination, "sources": sources}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exam-markdown", type=Path, required=True)
    parser.add_argument("--solutions-markdown", type=Path)
    parser.add_argument("--rubric-markdown", type=Path)
    parser.add_argument("--exam-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", help="Swiss AI model ID (default: configured solver model)")
    args = parser.parse_args(argv)
    try:
        run_structuring(args.exam_markdown, args.output_dir, exam_id=args.exam_id,
                        solutions_markdown=args.solutions_markdown, rubric_markdown=args.rubric_markdown,
                        model=args.model)
    except StructuringError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception:
        print("Error: Structuring could not finish; input and provider details were suppressed.", file=sys.stderr)
        return 1
    print(f"Wrote structured exam bundle to {args.output_dir}. Review it before evaluation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
