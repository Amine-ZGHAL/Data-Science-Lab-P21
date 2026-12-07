"""Invented planning inputs. No model or filesystem access."""
import json
import unittest

from eth_harness.diagram_source_separation import masked_source, v3_description_inventory, v3_diagram_coverage
from eth_harness.inherited_planning import INHERITED_SYSTEM, inherited_request, inherited_source
from eth_harness.markdown_subquestions import INHERITED_DIAGRAM_POLICY, LEGACY_INHERITED_DIAGRAM_POLICY, _planning_request


def problem(n, start, end):
    return {"id": f"md_{n}", "problem": str(n), "start_line": start, "end_line": end}


class InheritedPlanningTests(unittest.TestCase):
    def test_bold_question_restores_public_input_from_the_same_first_split(self):
        source = ("**Question 7**\nCount the circles.\n**Solution:**\n"
                  "> Figure description: PRIVATE worked diagram.\nPRIVATE answer.\n"
                  "<!-- PDF page 5 -->\n\n+1/5/8+\n"
                  "**Question 8** *Mark the correct answer. (1 Point)*\nCount the triangles.\n"
                  "> Figure description: A public triangle.\n")
        split = {"questions": [problem(7, 1, 2), problem(8, 6, 11)], "context_ranges": []}
        # Reusing the first split still reproduces the original policy's review.
        legacy = v3_description_inventory(source, split, selected_only=True, bold_question_headings=False)
        self.assertEqual(legacy["source_selection"]["status"], "blocked")
        _, archived = _planning_request(source, split, LEGACY_INHERITED_DIAGRAM_POLICY)
        self.assertEqual([row["line_number"] for row in archived["lines"]], [1, 2])
        for heading in ("**Question 8** *Mark the correct answer. (1 Point)*", "**Question 8**"):
            with self.subTest(heading=heading):
                markdown = source.replace("**Question 8** *Mark the correct answer. (1 Point)*", heading)
                inventory = v3_description_inventory(markdown, split, selected_only=True, bold_question_headings=True)
                selection = inventory["source_selection"]
                self.assertEqual(selection["status"], "complete")
                self.assertNotIn("PRIVATE", masked_source(markdown, selection))
                _, data = _planning_request(markdown, split, INHERITED_DIAGRAM_POLICY)
                self.assertEqual(data["problems"], split["questions"])
                self.assertEqual(next(row["text"] for row in data["lines"] if row["line_number"] == 9),
                                 heading + "\n")
                self.assertIn({"line_number": 10, "text": "Count the triangles.\n"}, data["lines"])
                self.assertEqual([d["start_line"] for d in data["diagram_descriptions"]], [11])
                self.assertNotIn("PRIVATE", json.dumps(data))

    def test_question_references_cannot_release_solution_content(self):
        for false_boundary in ("See **Question 8** for comparison.", "**Question 8** gives the same result.",
                               "**Question 9**", "`**Question 8**`", "> **Question 8**",
                               "```md\n**Question 8**\n```", "**Question 8**\nExample.\n**Question 8**",
                               "> Figure description: A private drawing.\n> **Question 8**"):
            with self.subTest(false_boundary=false_boundary):
                source = f"**Question 7**\nCount circles.\n**Solution:**\n{false_boundary}\nPRIVATE answer."
                split = {"questions": [problem(7, 1, 2), problem(8, 4, len(source.splitlines()))],
                         "context_ranges": []}
                inventory = v3_description_inventory(source, split, selected_only=True, bold_question_headings=True)
                self.assertEqual(inventory["source_selection"]["status"], "blocked")
                self.assertNotIn("PRIVATE", masked_source(source, inventory["source_selection"]))

    def test_bold_question_does_not_end_an_answer_key_or_rubric(self):
        for label in ("## Official solutions", "**Solutions:**", "**Official solutions:**",
                      "**Answer key:**", "**Answer:**", "**Rubric:**"):
            with self.subTest(label=label):
                source = f"**Question 7**\nCount circles.\n{label}\n**Question 8**\nPRIVATE answer."
                split = {"questions": [problem(7, 1, 2), problem(8, 4, 5)], "context_ranges": []}
                inventory = v3_description_inventory(source, split, selected_only=True, bold_question_headings=True)
                self.assertEqual(inventory["source_selection"]["status"], "blocked")
                self.assertNotIn("PRIVATE", masked_source(source, inventory["source_selection"]))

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
