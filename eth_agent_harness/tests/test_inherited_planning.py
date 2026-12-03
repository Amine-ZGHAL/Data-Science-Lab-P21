"""Invented planning inputs. No model or filesystem access."""
import json
import unittest

from eth_harness.diagram_source_separation import masked_source, v3_description_inventory, v3_diagram_coverage
from eth_harness.inherited_planning import INHERITED_SYSTEM, inherited_request, inherited_source


def problem(n, start, end):
    return {"id": f"md_{n}", "problem": str(n), "start_line": start, "end_line": end}


class InheritedPlanningTests(unittest.TestCase):
    def test_passages_and_figures_keep_their_scope_and_original_positions(self):
        source = ("Use meters.\r\nQuestions 1 and 2\r\n> Figure description: A circle.\r\n"
                  "> One dot.\r\n## Problem 1\r\n(a) Name the shape.\r\n## Problem 2\r\n"
                  "Count the dots.\r\n## Problem 3\r\nFind x.\r\n"
                  "## Solutions\r\nPRIVATE_KEY\r\n> Figure description: PRIVATE_DIAGRAM")
        split = {"questions": [problem(1, 5, 6), problem(2, 7, 8), problem(3, 9, 13)],
                 "context_ranges": [{"start_line": 1, "end_line": 1},
                                    {"start_line": 2, "end_line": 4, "applies_to": ["1", "2"]}]}
        selection, inventory = inherited_source(source, split)
        system, data = inherited_request(source, split, selection, inventory)
        self.assertEqual(system, INHERITED_SYSTEM)
        self.assertIn("figure_exceptions", system)
        self.assertIn('subproblem=""', system)
        self.assertEqual(data["problems"], split["questions"])
        self.assertEqual([r["applies_to"] for r in data["context_ranges"]], [[], ["1", "2"]])
        self.assertEqual([r["line_number"] for r in data["lines"]], [1, 2, 5, 6, 7, 8, 9, 10])
        self.assertEqual(data["diagram_descriptions"], [
            {"start_line": 3, "end_line": 4, "parent_ids": ["md_1", "md_2"],
             "text": "> Figure description: A circle.\r\n> One dot.\r\n"}])
        self.assertNotIn("diagram_3_4", json.dumps(data))
        self.assertNotIn("PRIVATE", json.dumps(data))
        self.assertEqual(inventory["excluded_count"], 1)

    def test_outside_figures_are_recorded_without_blocking_or_releasing_uncertainty(self):
        source = ("## Problem 1\nFind x.\n> Figure description: UNRELATED\n"
                  "> Figure description: Worked solution: MIXED\n")
        split = {"questions": [problem(1, 1, 2)], "context_ranges": []}
        selection, inventory = inherited_source(source, split)
        self.assertEqual(inventory["outside_refs"], ["diagram_3_3", "diagram_4_4"])
        self.assertEqual(inventory["ambiguous_refs"], [])
        self.assertEqual(v3_diagram_coverage(inventory, [])["status"], "complete")
        self.assertNotIn("MIXED", masked_source(source, selection))
        _, data = inherited_request(source, split, selection, inventory)
        self.assertNotIn("UNRELATED", json.dumps(data))
        self.assertNotIn("MIXED", json.dumps(data))
        legacy = v3_description_inventory(source, split)
        self.assertNotIn("outside_refs", legacy)
        self.assertEqual(v3_diagram_coverage(legacy, [])["status"], "blocked")

    def test_partial_figure_and_ambiguous_sections_touching_selected_source_still_block(self):
        sources = ("Find x.\n> Figure description: HIDDEN\n> cropped\n",
                   "Find x.\n## Answers\nHIDDEN\n")
        for source in sources:
            with self.subTest(source=source):
                split = {"questions": [problem(1, 1, 2)], "context_ranges": []}
                selection, inventory = inherited_source(source, split)
                self.assertEqual(v3_diagram_coverage(inventory, [])["status"], "blocked")
                self.assertEqual(inventory["outside_refs"], [])
                _, data = inherited_request(source, split, selection, inventory)
                self.assertNotIn("HIDDEN", json.dumps(data))
                self.assertEqual([item["line_number"] for item in data["lines"]], [1])
