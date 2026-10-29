"""Explicit local PDF selection and page images; no OCR, credentials, or APIs."""

from __future__ import annotations

import base64
from contextlib import closing, contextmanager
import hashlib
import io
import math
import os
from pathlib import Path
import re
import stat
import threading
from typing import Callable

from .image_assets import (MAX_IMAGE_BYTES, MAX_QUESTION_IMAGES,
                           MAX_REQUEST_IMAGE_BYTES, validate_image_snapshots)
from .storage import HarnessError


MAX_PDF_BYTES = 100 * 1024 * 1024
MAX_PDF_PAGES = 1000
MAX_RENDER_PIXELS = 40_000_000
_PDFIUM_LOCK = threading.RLock()
_ID = re.compile(r"pdf_[0-9a-f]{32}\Z")
Renderer = Callable[[bytes, list[int], int], list[bytes]]


def _identifier(root: Path, filename: str) -> str:
    return "pdf_" + hashlib.sha256((str(root) + "\0" + filename).encode("utf-8")).hexdigest()[:32]


def _pdfium():
    try:
        import pypdfium2
    except ImportError:
        raise HarnessError("PDF preview is unavailable. Install the shared project dependencies.") from None
    return pypdfium2


def _page_count(raw: bytes) -> int:
    pdfium = _pdfium()
    try:
        with _PDFIUM_LOCK, pdfium.PdfDocument(raw) as document:
            count = len(document)
    except Exception:
        raise HarnessError("This PDF cannot be opened. Use a valid PDF without a password.") from None
    if not 1 <= count <= MAX_PDF_PAGES:
        raise HarnessError("PDFs must contain between one and 1,000 pages.")
    return count


def _render_pages(raw: bytes, pages: list[int], dpi: int) -> list[bytes]:
    """Render only selected pages; PDFium calls are serialized across UI workers."""
    pdfium = _pdfium()
    rendered = []
    total = 0
    try:
        with _PDFIUM_LOCK, pdfium.PdfDocument(raw) as document:
            document.init_forms()
            for number in pages:
                with closing(document[number - 1]) as page:
                    width, height = page.get_size()
                    scale = dpi / 72
                    if (not all(math.isfinite(value) and value > 0 for value in (width, height))
                            or math.ceil(width * scale) * math.ceil(height * scale) > MAX_RENDER_PIXELS):
                        raise HarnessError("A PDF page is too large to preview at this resolution.")
                    with closing(page.render(scale=scale, fill_color=(255, 255, 255, 255),
                                             draw_annots=True, may_draw_forms=True)) as bitmap:
                        with bitmap.to_pil() as image:
                            stream = io.BytesIO()
                            image.save(stream, format="PNG")
                            png = stream.getvalue()
                total += len(png)
                if len(png) > MAX_IMAGE_BYTES or total > MAX_REQUEST_IMAGE_BYTES:
                    raise HarnessError("Selected PDF pages exceed the image size limit. Select fewer pages or a lower resolution.")
                rendered.append(png)
    except HarnessError:
        raise
    except Exception:
        raise HarnessError("The selected PDF pages could not be rendered.") from None
    return rendered


class PdfLibrary:
    """Top-level PDFs in an explicitly configured folder, read only on request.

    IDs identify folder/filename pairs without reading PDF contents during listing.
    Document hashes and page snapshots identify the actual selected PDF bytes.
    The optional renderer accepts (PDF bytes, one-based pages, DPI) for testing.
    """

    def __init__(self, root: Path | None, *, renderer: Renderer | None = None):
        self.root = Path(os.path.abspath(root)) if root is not None else None
        self._renderer = renderer if renderer is not None else _render_pages

    @contextmanager
    def _directory(self):
        if self.root is None:
            raise HarnessError("Choose a local PDF folder first.")
        fd = None
        try:
            # Walk explicit components by descriptor so a parent symlink swap
            # cannot redirect a later PDF open outside the configured folder.
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            fd = os.open(self.root.anchor, flags)
            for component in self.root.parts[1:]:
                child = os.open(component, flags, dir_fd=fd)
                os.close(fd)
                fd = child
        except OSError:
            if fd is not None:
                os.close(fd)
            raise HarnessError("The PDF folder is missing, unreadable, or contains symlinks.") from None
        try:
            yield fd
        finally:
            os.close(fd)

    def _entries(self, fd: int) -> list[dict]:
        entries = []
        try:
            with os.scandir(fd) as directory:
                for entry in directory:
                    # No recursion, links, hidden files, or reads of PDF contents.
                    if (entry.name.startswith(".") or Path(entry.name).suffix.casefold() != ".pdf"
                            or not entry.is_file(follow_symlinks=False)):
                        continue
                    try:
                        identifier = _identifier(self.root, entry.name)
                    except UnicodeError:
                        continue
                    entries.append({"id": identifier, "filename": entry.name,
                                    "title": Path(entry.name).stem})
        except OSError:
            raise HarnessError("The configured PDF folder cannot be listed.") from None
        return sorted(entries, key=lambda item: (item["filename"].casefold(), item["filename"]))

    def catalog(self) -> list[dict]:
        if self.root is None:
            return []
        with self._directory() as directory:
            return self._entries(directory)

    def _read(self, identifier: str) -> tuple[dict, bytes]:
        if not isinstance(identifier, str) or not _ID.fullmatch(identifier):
            raise HarnessError("Choose a PDF from the configured folder.")
        with self._directory() as directory:
            matches = [item for item in self._entries(directory) if item["id"] == identifier]
            if len(matches) != 1:
                raise HarnessError("The selected PDF is no longer available in the configured folder.")
            item = matches[0]
            try:
                fd = os.open(item["filename"], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                             dir_fd=directory)
                with os.fdopen(fd, "rb") as stream:
                    info = os.fstat(stream.fileno())
                    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_PDF_BYTES:
                        raise HarnessError("Select a regular PDF no larger than 100 MiB.")
                    raw = stream.read(MAX_PDF_BYTES + 1)
                if not 0 < len(raw) <= MAX_PDF_BYTES:
                    raise HarnessError("Select a regular PDF no larger than 100 MiB.")
            except OSError:
                raise HarnessError("The selected PDF is missing or unreadable.") from None
        if not raw.startswith(b"%PDF-"):
            raise HarnessError("The selected file is not a valid PDF.")
        return item, raw

    def document(self, identifier: str) -> dict:
        item, raw = self._read(identifier)
        return {**item, "sha256": hashlib.sha256(raw).hexdigest(),
                "page_count": _page_count(raw)}

    def render(self, identifier: str, pages: list[int], *, dpi: int = 144) -> list[dict]:
        if (not isinstance(pages, list) or not 1 <= len(pages) <= MAX_QUESTION_IMAGES
                or any(type(page) is not int or page < 1 for page in pages)
                or len(set(pages)) != len(pages)):
            raise HarnessError("Select one to eight different PDF pages using their page numbers.")
        if type(dpi) is not int or not 1 <= dpi <= 600:
            raise HarnessError("PDF preview resolution must be an integer from 1 to 600 DPI.")
        _, raw = self._read(identifier)
        count = _page_count(raw)
        if any(page > count for page in pages):
            raise HarnessError("A selected page is outside this PDF.")
        digest = hashlib.sha256(raw).hexdigest()
        try:
            rendered = self._renderer(raw, list(pages), dpi)
        except HarnessError:
            raise
        except Exception:
            raise HarnessError("The selected PDF pages could not be rendered.") from None
        if (not isinstance(rendered, list) or len(rendered) != len(pages)
                or any(not isinstance(png, bytes) or not png.startswith(b"\x89PNG\r\n\x1a\n")
                       or len(png) > MAX_IMAGE_BYTES for png in rendered)
                or sum(len(png) for png in rendered) > MAX_REQUEST_IMAGE_BYTES):
            raise HarnessError("Selected PDF pages could not be rendered within the image size limits.")
        snapshots = [{"path": f"pdf_pages/{digest}/page_{page:04d}.png",
                      "sha256": hashlib.sha256(png).hexdigest(), "mime_type": "image/png",
                      "data_url": "data:image/png;base64," + base64.b64encode(png).decode("ascii")}
                     for page, png in zip(pages, rendered)]
        return validate_image_snapshots(snapshots)
