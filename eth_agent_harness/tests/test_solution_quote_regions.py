"""Locate scoring quotations on synthetic PDFs without any model calls."""

import unittest

from eth_harness.solution_quote_regions import locate_quotes
from eth_harness.storage import HarnessError
import test_solution_heading_hints as fixture


class QuoteRegionTests(unittest.TestCase):
    setUp = fixture.HeadingTests.setUp
    make = fixture.HeadingTests.make

    def find(self, *quotes):
        return locate_quotes(self.library, self.doc, quotes)

    def test_native_bounds_include_every_line_after_blank_page(self):
        self.make([], [(90, "Cover"), (240, "Credit for inter-"), (256, "mediate steps: 1.5 points."),
                       (280, "Penalty for missing units.")])
        result, = self.find("Credit for intermediate steps, 1.5 points!")
        page, left, top, right, bottom = result[0]
        self.assertEqual(page, 2)
        self.assertTrue(0.08 < left < 0.1 < right < 0.5)
        self.assertTrue(0.24 < top < 0.29 < 0.32 < bottom < 0.34)

    def test_partial_quotes_cannot_erase_scoring_signs_or_decimal(self):
        self.make([(100, "Wrong answer: -1 point."), (240, "Each step gives 1.5 points.")])
        self.assertEqual(self.find("Wrong answer 1 point", "1 point", "Each step gives 15 points",
                                   "Each step gives 1"), [None] * 4)
        self.assertIsNotNone(self.find("Wrong answer −1 point")[0])

    def test_only_unique_matches_and_independent_results(self):
        self.make([(200, "Two marks per part."), (220, "No penalty."), (260, "No penalty.")],
                  [(250, "Two marks per part!"), (270, "One choice only.")])
        multiple, repeated, unique, missing = self.find("Two marks per part", "No penalty",
                                                         "One choice only", "Full credit")
        self.assertIsNone(multiple)
        self.assertIsNone(repeated)
        self.assertIsNone(missing)
        self.assertEqual(unique[0][0], 2)

    def test_segmented_quote_retains_intervening_heading_and_no_substitutions(self):
        first = "One mark is awarded for correct intermediate results."
        last = "Two marks are awarded for a complete proof."
        self.make([(180, first), (200, "Type B"), (220, last)])
        match, altered = self.find(first + " " + last, first + " " + last.replace("Two", "Three"))
        self.assertLess(match[0][2], 180 / 800)
        self.assertGreater(match[0][4], 220 / 800)
        self.assertIsNone(altered)

    def test_empty_or_inaccessible_pages_are_not_a_match(self):
        self.make([])
        self.assertEqual(self.find("No penalty.", ""), [None, None])
        self.assertEqual(locate_quotes(None, self.doc, ["No penalty."]), [None])

    def test_changed_pdf_is_not_searched(self):
        self.make([(180, "Two marks per part.")])
        self.doc["sha256"] = "0" * 64
        with self.assertRaises(HarnessError):
            self.find("Two marks per part")
