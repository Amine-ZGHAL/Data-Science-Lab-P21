"""Native crop proposals on synthetic PDF pages only."""
import tempfile
from pathlib import Path
import unittest

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from eth_harness.pdf_pages import PdfLibrary
from eth_harness.solution_heading_hints import heading_hints
from eth_harness.storage import HarnessError


class HeadingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.library = PdfLibrary(self.root)
        self.groups = [{"problem": str(index), "problem_id": f"p{index}"} for index in (1, 2)]

    def make(self, *rows):
        writer = PdfWriter()
        font = DictionaryObject({NameObject(key): NameObject(value) for key, value in
                                 (("/Type", "/Font"), ("/Subtype", "/Type1"), ("/BaseFont", "/Helvetica"))})
        fonts = DictionaryObject({NameObject("/F"): writer._add_object(font)})
        for lines in rows:
            page = writer.add_blank_page(600, 800)
            page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): fonts})
            stream = DecodedStreamObject()
            stream.set_data("\n".join(f"BT /F 12 Tf 60 {800 - y} Td ({s}) Tj ET"
                                      for y, s in lines).encode())
            page[NameObject("/Contents")] = writer._add_object(stream)
        writer.write(self.root / "example.pdf")
        self.doc = self.library.document(self.library.catalog()[0]["id"])
        return heading_hints(self.library, self.doc, self.groups)

    def test_worked_solutions_begin_at_heading_and_keep_continuations(self):
        result = self.make([(60, "Problem 1")], [(380, "Solution:")], [(80, "More work")],
                           [(60, "Problem 2"), (560, "Solution:")])
        self.assertEqual([r["page"] for r in result["p1"]], [2, 3])
        self.assertTrue(.43 < result["p1"][0]["bbox"][1] < .475)
        self.assertEqual(result["p1"][1]["bbox"], [0, 0, 1, 1])
        self.assertEqual([r["page"] for r in result["p2"]], [4])

    def test_mcqs_share_one_boundary_in_the_space_above_next_heading(self):
        result = self.make([(50, "Question 1 Choose the correct answer."),
                            (375, "Last choice"), (400, "Question 2 Mark all correct statements.")])
        cut = result["p1"][0]["bbox"][3]
        self.assertEqual(cut, result["p2"][0]["bbox"][1])
        self.assertTrue(.47 < cut < .49)

    def test_ambiguous_and_unrecognised_layouts_have_no_hints(self):
        for headings in ([], ["Problem 1", "Solution:", "Problem 2"],
                         ["Question 1", "Question 2"], ["Problem 1", "Problem 1", "Problem 2"]):
            with self.subTest(headings=headings):
                self.assertEqual(self.make([(80 + i * 30, h) for i, h in enumerate(headings)]), {})

    def test_changed_document_is_rejected(self):
        self.make([])
        self.doc["sha256"] = "0" * 64
        with self.assertRaises(HarnessError):
            heading_hints(self.library, self.doc, self.groups)
