"""Invented local PDFs only: no exam folders, credentials, OCR, or network."""

import base64
from copy import deepcopy
import hashlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import (ArrayObject, DecodedStreamObject, DictionaryObject,
                           NameObject, NumberObject)

from eth_harness import pdf_pages
from eth_harness.image_assets import validate_image_snapshots
from eth_harness.pdf_pages import PdfLibrary
from eth_harness.storage import HarnessError


def invented_pdf(path, *, count=3, annotation=False, encrypted=False):
    writer = PdfWriter()
    for index in range(count):
        page = writer.add_blank_page(width=100 + index * 10, height=80 + index * 10)
        content = DecodedStreamObject()
        color = ["1 0 0", "0 1 0", "0 0 1"][index % 3]
        content.set_data(f"{color} rg 10 10 30 20 re f\n".encode())
        page[NameObject("/Contents")] = writer._add_object(content)
        if annotation and index == 0:
            appearance = DecodedStreamObject()
            appearance.set_data(b"0 1 0 rg 0 0 20 20 re f\n")
            appearance.update({NameObject("/Type"): NameObject("/XObject"),
                               NameObject("/Subtype"): NameObject("/Form"),
                               NameObject("/BBox"): ArrayObject([NumberObject(n) for n in (0, 0, 20, 20)])})
            annot = DictionaryObject({NameObject("/Type"): NameObject("/Annot"),
                                      NameObject("/Subtype"): NameObject("/Stamp"),
                                      NameObject("/Rect"): ArrayObject([NumberObject(n) for n in (50, 10, 70, 30)]),
                                      NameObject("/F"): NumberObject(4),
                                      NameObject("/AP"): DictionaryObject({NameObject("/N"): writer._add_object(appearance)})})
            page[NameObject("/Annots")] = ArrayObject([writer._add_object(annot)])
    writer.add_metadata({"/Title": "UNREQUESTED_INTERNAL_METADATA", "/Author": "SYNTHETIC_AUTHOR"})
    if encrypted:
        writer.encrypt("invented-test-password")
    stream = io.BytesIO()
    writer.write(stream)
    raw = stream.getvalue()
    path.write_bytes(raw)
    return raw


def png(color=(12, 34, 56)):
    stream = io.BytesIO()
    Image.new("RGB", (3, 2), color).save(stream, format="PNG")
    return stream.getvalue()


class PdfLibraryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.folder = self.base / "invented-pdfs"
        self.folder.mkdir()
        self.library = PdfLibrary(self.folder)

    def sample(self, name="Invented questions.pdf", **kwargs):
        source = self.folder / name
        raw = invented_pdf(source, **kwargs)
        entry = next(item for item in self.library.catalog() if item["filename"] == name)
        return source, raw, entry

    def test_constructor_and_disabled_library_perform_no_file_or_engine_access(self):
        with patch("os.open", side_effect=AssertionError("open")), \
                patch("os.scandir", side_effect=AssertionError("list")), \
                patch.object(pdf_pages, "_pdfium", side_effect=AssertionError("renderer import")):
            library = PdfLibrary(self.folder)
            self.assertEqual(library.root, self.folder)
            disabled = PdfLibrary(None)
            self.assertEqual(disabled.catalog(), [])
            with self.assertRaises(HarnessError):
                disabled.document("pdf_" + "a" * 32)

    def test_catalog_is_top_level_metadata_only_without_reading_pdf_bytes(self):
        (self.folder / "b.PDF").write_bytes(b"not even opened")
        (self.folder / "A.pdf").write_bytes(b"not even opened")
        (self.folder / ".hidden.pdf").write_bytes(b"hidden")
        (self.folder / "notes.txt").write_text("unrelated")
        (self.folder / "nested").mkdir()
        (self.folder / "nested" / "inside.pdf").write_bytes(b"nested")
        (self.folder / "linked.pdf").symlink_to(self.folder / "A.pdf")
        with patch("os.fdopen", side_effect=AssertionError("read")), \
                patch.object(pdf_pages, "_pdfium", side_effect=AssertionError("parse")):
            entries = self.library.catalog()
        self.assertEqual([entry["filename"] for entry in entries], ["A.pdf", "b.PDF"])
        self.assertEqual(set(entries[0]), {"id", "filename", "title"})
        self.assertRegex(entries[0]["id"], r"^pdf_[0-9a-f]{32}$")

    def test_same_filename_in_different_folders_has_different_stable_ids(self):
        _, _, entry = self.sample()
        second = self.base / "second"
        second.mkdir()
        (second / entry["filename"]).write_bytes(b"not read for catalog")
        self.assertNotEqual(entry["id"], PdfLibrary(second).catalog()[0]["id"])
        self.assertEqual(entry, self.library.catalog()[0])

    def test_document_returns_only_selected_file_hash_and_page_count(self):
        source, raw, entry = self.sample()
        (self.folder / "unselected.pdf").write_bytes(b"UNSELECTED_PRIVATE_CONTENT")
        original = os.open
        reads = []
        def selected_only(path, flags, *args, **kwargs):
            if not flags & os.O_DIRECTORY:
                reads.append(path)
                self.assertEqual(path, source.name)
            return original(path, flags, *args, **kwargs)
        with patch("os.open", side_effect=selected_only), \
                patch("socket.socket", side_effect=AssertionError("network")):
            document = self.library.document(entry["id"])
        self.assertEqual(reads, [source.name])
        self.assertEqual(document, {**entry, "sha256": hashlib.sha256(raw).hexdigest(), "page_count": 3})
        self.assertNotIn("UNREQUESTED_INTERNAL_METADATA", repr(document))
        self.assertNotIn("UNSELECTED_PRIVATE_CONTENT", repr(document))

    def test_missing_unconfigured_symlink_and_non_directory_roots_are_rejected(self):
        regular = self.base / "file"
        regular.write_text("file")
        link = self.base / "link"
        link.symlink_to(self.folder, target_is_directory=True)
        for root in (self.base / "missing", regular, link, link / "child"):
            with self.subTest(root=root), self.assertRaises(HarnessError):
                PdfLibrary(root).catalog()

    def test_invalid_ids_do_not_read_any_pdf(self):
        with patch.object(self.library, "_directory", side_effect=AssertionError("directory")):
            for identifier in (None, "../exam.pdf", "pdf_bad", "pdf_" + "a" * 33, self.folder):
                with self.subTest(identifier=identifier), self.assertRaises(HarnessError):
                    self.library.document(identifier)

    def test_deleted_or_symlink_replaced_pdf_cannot_be_selected(self):
        source, _, entry = self.sample()
        source.unlink()
        with self.assertRaises(HarnessError):
            self.library.document(entry["id"])
        outside = self.base / "outside.pdf"
        invented_pdf(outside)
        source.symlink_to(outside)
        with self.assertRaises(HarnessError):
            self.library.document(entry["id"])

    def test_pdf_symlink_race_after_catalog_is_blocked(self):
        source, _, entry = self.sample()
        outside = self.base / "outside.pdf"
        invented_pdf(outside)
        original = self.library._entries
        def replace(fd):
            entries = original(fd)
            source.unlink()
            source.symlink_to(outside)
            return entries
        with patch.object(self.library, "_entries", side_effect=replace), self.assertRaises(HarnessError):
            self.library.document(entry["id"])

    def test_pdf_size_limit_is_checked_before_reading_or_parsing(self):
        source, raw, entry = self.sample()
        with patch.object(pdf_pages, "MAX_PDF_BYTES", len(raw) - 1), \
                patch.object(pdf_pages, "_page_count", side_effect=AssertionError("parse")), \
                self.assertRaises(HarnessError):
            self.library.document(entry["id"])
        source.write_bytes(b"")
        with self.assertRaises(HarnessError):
            self.library.document(entry["id"])

    def test_invalid_password_protected_and_excessive_page_pdfs_have_safe_errors(self):
        source, _, entry = self.sample()
        for raw in (b"SECRET_BAD_FILE", b"%PDF-1.7\nSECRET_BROKEN_PDF"):
            source.write_bytes(raw)
            with self.assertRaises(HarnessError) as caught:
                self.library.document(entry["id"])
            self.assertNotIn("SECRET", str(caught.exception))
        invented_pdf(source, encrypted=True)
        with self.assertRaises(HarnessError):
            self.library.document(entry["id"])
        invented_pdf(source)
        with patch.object(pdf_pages, "MAX_PDF_PAGES", 2), self.assertRaises(HarnessError):
            self.library.document(entry["id"])

    def test_render_calls_injected_renderer_once_with_only_selected_pages_in_order(self):
        _, raw, entry = self.sample()
        images = [png((0, 0, 255)), png((255, 0, 0))]
        renderer = Mock(return_value=images)
        library = PdfLibrary(self.folder, renderer=renderer)
        pages = [3, 1]
        with patch("socket.socket", side_effect=AssertionError("network")):
            snapshots = library.render(entry["id"], pages)
        renderer.assert_called_once_with(raw, [3, 1], 144)
        self.assertEqual(pages, [3, 1])
        digest = hashlib.sha256(raw).hexdigest()
        self.assertEqual([item["path"] for item in snapshots],
                         [f"pdf_pages/{digest}/page_0003.png", f"pdf_pages/{digest}/page_0001.png"])
        self.assertEqual([base64.b64decode(item["data_url"].split(",", 1)[1]) for item in snapshots], images)
        self.assertEqual(validate_image_snapshots(snapshots), snapshots)

    def test_bad_selection_and_resolution_fail_before_reading_or_rendering(self):
        renderer = Mock(side_effect=AssertionError("render"))
        library = PdfLibrary(self.folder, renderer=renderer)
        with patch.object(library, "_read", side_effect=AssertionError("read")):
            for pages in ([], [0], [-1], [True], [1.0], ["1"], [1, 1], list(range(1, 10)), (1,), None):
                with self.subTest(pages=pages), self.assertRaises(HarnessError):
                    library.render("pdf_" + "a" * 32, pages)
            for dpi in (True, 0, -1, 601, 72.5, "144", None):
                with self.subTest(dpi=dpi), self.assertRaises(HarnessError):
                    library.render("pdf_" + "a" * 32, [1], dpi=dpi)
        renderer.assert_not_called()

    def test_page_outside_document_never_reaches_renderer(self):
        _, _, entry = self.sample()
        renderer = Mock()
        with self.assertRaises(HarnessError):
            PdfLibrary(self.folder, renderer=renderer).render(entry["id"], [4])
        renderer.assert_not_called()

    def test_invalid_renderer_results_and_oversize_batch_are_rejected(self):
        _, _, entry = self.sample()
        for result in (None, [], ["text"], [b"bad"], [png(), png()]):
            with self.subTest(result=type(result)), self.assertRaises(HarnessError):
                PdfLibrary(self.folder, renderer=lambda *args: result).render(entry["id"], [1])
        picture = png()
        library = PdfLibrary(self.folder, renderer=lambda *args: [picture, picture])
        with patch.object(pdf_pages, "MAX_REQUEST_IMAGE_BYTES", len(picture) * 2 - 1), self.assertRaises(HarnessError):
            library.render(entry["id"], [1, 2])
        with patch.object(pdf_pages, "MAX_IMAGE_BYTES", len(picture) - 1), self.assertRaises(HarnessError):
            library.render(entry["id"], [1, 2])

    def test_renderer_exceptions_do_not_expose_pdf_content(self):
        _, _, entry = self.sample()
        def fail(*args):
            raise ValueError("SECRET_PDF_CONTENT")
        with self.assertRaises(HarnessError) as caught:
            PdfLibrary(self.folder, renderer=fail).render(entry["id"], [1])
        self.assertNotIn("SECRET", str(caught.exception))
        self.assertNotIn("SECRET", repr(caught.exception))

    def test_actual_render_preserves_full_page_shapes_annotations_and_white_background(self):
        _, _, entry = self.sample(annotation=True)
        snapshots = self.library.render(entry["id"], [1], dpi=72)
        raw = base64.b64decode(snapshots[0]["data_url"].split(",", 1)[1])
        with Image.open(io.BytesIO(raw)) as image:
            self.assertEqual(image.size, (100, 80))
            self.assertEqual(image.convert("RGB").getpixel((0, 0)), (255, 255, 255))
            self.assertEqual(image.convert("RGB").getpixel((20, 60)), (255, 0, 0))
            self.assertEqual(image.convert("RGB").getpixel((60, 60)), (0, 255, 0))

    def test_actual_render_gets_only_selected_page_objects_and_honors_dpi(self):
        _, _, entry = self.sample()
        import pypdfium2
        original = pypdfium2.PdfDocument.__getitem__
        accesses = []
        def selected(document, index):
            accesses.append(index)
            return original(document, index)
        with patch.object(pypdfium2.PdfDocument, "__getitem__", selected):
            snapshots = self.library.render(entry["id"], [3, 1])
        self.assertEqual(accesses, [2, 0])
        for snapshot, expected in zip(snapshots, [(240, 200), (200, 160)]):
            with Image.open(io.BytesIO(base64.b64decode(snapshot["data_url"].split(",", 1)[1]))) as image:
                self.assertEqual(image.size, expected)

    def test_large_page_pixel_guard_prevents_bitmap_allocation(self):
        _, _, entry = self.sample()
        import pypdfium2
        with patch.object(pdf_pages, "MAX_RENDER_PIXELS", 1), \
                patch.object(pypdfium2.PdfPage, "render", side_effect=AssertionError("allocation")), \
                self.assertRaises(HarnessError):
            self.library.render(entry["id"], [1])

    def test_snapshots_stay_immutable_when_source_pdf_changes(self):
        source, raw, entry = self.sample()
        snapshot = self.library.render(entry["id"], [1], dpi=72)
        saved = deepcopy(snapshot)
        invented_pdf(source, count=1, annotation=True)
        self.assertEqual(snapshot, saved)
        self.assertEqual(validate_image_snapshots(snapshot), saved)
        self.assertNotEqual(self.library.document(entry["id"])["sha256"], hashlib.sha256(raw).hexdigest())
        self.assertNotEqual(self.library.render(entry["id"], [1], dpi=72)[0]["path"], snapshot[0]["path"])


if __name__ == "__main__":
    unittest.main()
