"""Synthetic source-only diagram preparation; no real exam material or I/O."""
from copy import deepcopy
import unittest

from eth_harness.diagram_descriptions import description_inventory
from eth_harness.diagram_source_separation import (
    REASON_CODES, SOURCE_POLICY, has_source_body, masked_source, source_projection, source_slice,
    v3_description_inventory, v3_diagram_coverage,
)
from eth_harness.storage import HarnessError


def selected(markdown, parents=None, shared=None):
    count = len(markdown.splitlines(keepends=True))
    return {"questions": parents or [{"id": "md_1", "start_line": 1, "end_line": count}],
            "context_ranges": shared or []}


class SourceSeparationTests(unittest.TestCase):
    def test_whole_solution_section_prose_equations_images_and_descriptions_removed(self):
        markdown = ("## Problem 1\nCompute the invented quantity.\n"
                    "### Official solution\nPRIVATE_PROSE\nPRIVATE_EQUATION\n"
                    "![private](images/private.png)\n> Figure description: PRIVATE_FIGURE\n"
                    "## Problem 2\nA separate task.\n> Figure description: public triangle.\n")
        split = selected(markdown)
        projection = source_projection(markdown, split)
        self.assertEqual(projection["status"], "complete")
        self.assertEqual(projection["excluded_ranges"], [{"start_line": 3, "end_line": 7,
                                                        "reason": "solution_section"}])
        visible = masked_source(markdown, projection)
        self.assertNotIn("PRIVATE", visible)
        self.assertNotIn("private.png", visible)
        self.assertIn("A separate task.", visible)
        inventory = v3_description_inventory(markdown, split, projection)
        self.assertEqual(inventory["excluded_count"], 1)
        self.assertEqual(inventory["ambiguous_refs"], [])
        self.assertEqual([item["id"] for item in inventory["descriptions"]], ["diagram_10_10"])
        self.assertEqual(v3_diagram_coverage(inventory, [{"diagram_refs": ["diagram_10_10"]}])["status"], "complete")

    def test_heading_hierarchy_keeps_nested_solution_content_private(self):
        markdown = ("# Exam\n## Problem 1\nTask text.\n## Solutions\n"
                    "### Step 1\nPRIVATE_FIRST\n#### Details\nPRIVATE_SECOND\n"
                    "## Problem 2\nPublic task.\n")
        projection = source_projection(markdown, selected(markdown))
        self.assertEqual(projection["excluded_ranges"][0]["end_line"], 8)
        visible = masked_source(markdown, projection)
        self.assertNotIn("PRIVATE", visible)
        self.assertIn("Public task.", visible)

    def test_quote_heading_scope_ends_before_unrelated_description(self):
        markdown = ("## Problem 1\nTask text.\n> ### Solution\n> PRIVATE\n"
                    "\n> Figure description: A public vector field.\n> Axes x and y.\n")
        projection = source_projection(markdown, selected(markdown))
        inventory = v3_description_inventory(markdown, selected(markdown), projection)
        self.assertEqual(projection["status"], "complete")
        self.assertEqual(projection["excluded_ranges"][0]["end_line"], 4)
        self.assertEqual(len(inventory["descriptions"]), 1)
        self.assertIn("public vector", inventory["descriptions"][0]["text"])

    def test_quote_bare_label_has_a_known_quote_endpoint(self):
        markdown = "Task.\n> Official solution:\n> PRIVATE\n\nPublic task.\n"
        projection = source_projection(markdown, selected(markdown))
        self.assertEqual(projection["status"], "complete")
        self.assertEqual(projection["excluded_ranges"], [{"start_line": 2, "end_line": 3,
                                                        "reason": "solution_label"}])
        self.assertIn("Public task.", masked_source(markdown, projection))

    def test_nested_quotes_do_not_taint_outer_quote(self):
        markdown = ("Task.\n> Public context.\n>> ## Solution\n>> PRIVATE\n\n"
                    "> Figure description: Public square.\n> Side a.\n")
        projection = source_projection(markdown, selected(markdown))
        inventory = v3_description_inventory(markdown, selected(markdown), projection)
        self.assertEqual(projection["excluded_ranges"][0]["end_line"], 4)
        self.assertEqual(len(inventory["descriptions"]), 1)

    def test_lazy_quote_continuation_is_masked_and_requires_review(self):
        markdown = ("# Problem 1\nFind x.\n> ## Solution\n> PRIVATE first paragraph\n"
                    "PRIVATE continued without quote prefix\n\n# Problem 2\nFind y.\n")
        projection = source_projection(markdown, selected(markdown))
        self.assertEqual(projection["status"], "blocked")
        self.assertEqual(projection["review_ranges"], [{"start_line": 5, "end_line": 5,
                                                      "reason": "uncertain_solution_boundary"}])
        self.assertNotIn("PRIVATE", masked_source(markdown, projection))
        self.assertIn("Find y.", masked_source(markdown, projection))

    def test_punctuated_solution_headers_are_explicit_sections(self):
        for label in ("Solution — Question 1", "Solutions - exercise 2", "Rubric: marking", "Answer key – 1"):
            with self.subTest(label=label):
                markdown = f"Task.\n## {label}\nPRIVATE\n## Problem 2\nTask 2.\n"
                projection = source_projection(markdown, selected(markdown))
                self.assertEqual(projection["status"], "complete")
                self.assertNotIn("PRIVATE", masked_source(markdown, projection))

    def test_part_task_and_lettered_solution_references_are_excluded(self):
        for label in ("Solution for part a", "Solution to task 2", "Solutions for the subquestions",
                      "Solution for subproblem 2.1", "Solution (a)", "Solution b)"):
            with self.subTest(label=label):
                markdown = f"Task.\n## {label}\nPRIVATE\n## Problem 2\nTask 2.\n"
                projection = source_projection(markdown, selected(markdown))
                self.assertEqual(projection["status"], "complete")
                self.assertNotIn("PRIVATE", masked_source(markdown, projection))

    def test_unsupported_solution_reference_heading_is_reviewed_not_released(self):
        markdown = "Task.\n## Solutions for what follows\nPRIVATE\n## Problem 2\nTask 2.\n"
        projection = source_projection(markdown, selected(markdown))
        self.assertEqual(projection["status"], "blocked")
        self.assertEqual(projection["review_ranges"][0]["reason"], "ambiguous_solution_label")
        self.assertNotIn("PRIVATE", masked_source(markdown, projection))

    def test_source_body_check_treats_only_heading_and_comment_as_empty(self):
        self.assertFalse(has_source_body("# Problem 1\n> ## Question 1.1\n<!-- PDF page 1 -->\n\n"))
        self.assertTrue(has_source_body("# Problem 1\n> Calculate the velocity.\n"))

    def test_ambiguous_label_within_explicit_solution_is_informational(self):
        markdown = "Task.\n## Solutions\n### Answer\nPRIVATE\n## Problem 2\nTask 2.\n"
        projection = source_projection(markdown, selected(markdown))
        self.assertEqual(projection["status"], "complete")
        self.assertEqual(projection["review_ranges"], [])

    def test_ambiguous_appendix_outside_source_is_conservatively_masked_for_review(self):
        markdown = "Task.\nSome context.\n\n# Answers\nUncertain source appendix.\n"
        split = selected(markdown, [{"id": "md_1", "start_line": 1, "end_line": 2}])
        projection = source_projection(markdown, split)
        self.assertEqual(projection["status"], "blocked")
        self.assertEqual(source_slice(markdown, split["questions"], projection), "Task.\nSome context.\n")

    def test_scientific_solution_words_are_not_structural_labels(self):
        markdown = ("## Solution of the transport equation\n"
                    "The solution is a concentration field; answer the question below.\n"
                    "> Figure description: A dilute solution in a vessel.\n"
                    "> The answer axis labels the recorded response.\n"
                    "A public paragraph mentions a solution: it is blue.\n"
                    "> Figure description: The solution curve crosses the origin.\n")
        projection = source_projection(markdown, selected(markdown))
        self.assertEqual(projection["excluded_ranges"], [])
        self.assertEqual(projection["review_ranges"], [])
        self.assertEqual(len(v3_description_inventory(markdown, selected(markdown))["descriptions"]), 2)

    def test_inline_label_inside_figure_blocks_only_that_figure(self):
        markdown = ("Task text.\n> Figure description: A triangle. Answer: PRIVATE\n"
                    "> More mixed content.\n\n> Figure description: A public circle.\n")
        projection = source_projection(markdown, selected(markdown))
        inventory = v3_description_inventory(markdown, selected(markdown), projection)
        self.assertEqual(projection["status"], "blocked")
        self.assertEqual(projection["excluded_ranges"], [])
        self.assertEqual(projection["review_ranges"], [{"start_line": 2, "end_line": 3,
                                                      "reason": "mixed_description_content"}])
        self.assertEqual(inventory["ambiguous_refs"], ["diagram_2_3"])
        self.assertEqual([item["id"] for item in inventory["descriptions"]], ["diagram_5_5"])
        visible = masked_source(markdown, projection)
        self.assertNotIn("PRIVATE", visible)
        self.assertIn("public circle", visible)

    def test_solution_heading_inside_figure_is_not_sticky(self):
        markdown = ("Task text.\n> Figure description: A mixed plot.\n> ## Solution\n"
                    "> PRIVATE\n\n> Figure description: Public plot.\n")
        projection = source_projection(markdown, selected(markdown))
        self.assertEqual(projection["excluded_ranges"], [])
        self.assertEqual(projection["review_ranges"][0]["end_line"], 4)
        self.assertEqual(v3_description_inventory(markdown, selected(markdown))["descriptions"][0]["id"], "diagram_6_6")

    def test_fenced_example_markers_do_not_change_source_scope(self):
        markdown = ("Task text.\n```markdown\n## Solutions\nFigure description: example only.\n"
                    "```\n> Figure description: Actual public diagram.\n")
        projection = source_projection(markdown, selected(markdown))
        self.assertEqual(projection["excluded_ranges"], [])
        self.assertEqual(projection["review_ranges"], [])
        self.assertEqual([item["id"] for item in v3_description_inventory(markdown, selected(markdown))["descriptions"]], ["diagram_6_6"])

    def test_quote_fence_cannot_swallow_later_unquoted_solution_heading(self):
        markdown = ("Task text.\n> ```markdown\n> ## Example\n"
                    "## Official solution\nPRIVATE\n## Problem 2\nPublic task.\n")
        projection = source_projection(markdown, selected(markdown))
        self.assertNotIn("PRIVATE", masked_source(markdown, projection))
        self.assertEqual(projection["excluded_ranges"][0]["start_line"], 4)

    def test_entire_code_fence_inside_solution_region_is_excluded(self):
        markdown = ("Task text.\n## Solutions\n```\n# fake higher heading\nPRIVATE\n```\n"
                    "## Problem 2\nPublic task.\n")
        projection = source_projection(markdown, selected(markdown))
        self.assertEqual(projection["excluded_ranges"][0]["end_line"], 6)
        self.assertNotIn("PRIVATE", masked_source(markdown, projection))

    def test_bare_label_without_trustworthy_end_blocks(self):
        markdown = "Task text.\nSolutions:\nPRIVATE\nA possibly unrelated task.\n"
        projection = source_projection(markdown, selected(markdown))
        self.assertEqual(projection["status"], "blocked")
        self.assertEqual(projection["excluded_ranges"], [])
        self.assertEqual(projection["review_ranges"][0]["reason"], "uncertain_solution_boundary")
        self.assertNotIn("PRIVATE", masked_source(markdown, projection))

    def test_answer_label_is_ambiguous_not_confirmed_solution(self):
        markdown = "Task text.\n### Answer\nPossibly a blank response area.\n### Question 2\nTask.\n"
        projection = source_projection(markdown, selected(markdown))
        self.assertEqual(projection["excluded_ranges"], [])
        self.assertEqual(projection["review_ranges"][0]["reason"], "ambiguous_solution_label")

    def test_empty_question_after_exclusion_is_blocked(self):
        markdown = "## Problem 1\n### Solution\nPRIVATE\n"
        projection = source_projection(markdown, selected(markdown))
        self.assertEqual(projection["status"], "blocked")
        self.assertIn("question_removed_by_source_separation", projection["reason_counts"])

    def test_outside_and_coarse_cut_descriptions_are_never_imported(self):
        markdown = ("Task text.\n> Figure description: A whole block.\n> Continuation.\n"
                    "Public text.\n> Figure description: Outside block.\n")
        split = selected(markdown, [{"id": "md_1", "start_line": 1, "end_line": 2}])
        inventory = v3_description_inventory(markdown, split)
        self.assertEqual(inventory["descriptions"], [])
        self.assertEqual(inventory["ambiguous_refs"], ["diagram_2_3", "diagram_5_5"])
        self.assertEqual(inventory["reason_counts"], {"coarse_range_cuts_description": 1,
                                                     "outside_approved_source": 1})
        self.assertEqual(v3_diagram_coverage(inventory, [])["status"], "blocked")
        self.assertNotIn("whole block", source_slice(markdown, split["questions"], inventory["source_selection"], inventory))

    def test_partial_subquestion_cuts_are_removed_inline_and_attached_whole(self):
        markdown = "Task.\n> Figure description: A whole block.\n> Continuation.\nUse it.\n"
        split = selected(markdown)
        inventory = v3_description_inventory(markdown, split)
        question = {"start_line": 3, "end_line": 4, "context_ranges": [], "diagram_refs": ["diagram_2_3"]}
        visible = source_slice(markdown, [question], inventory["source_selection"], inventory)
        self.assertEqual(visible, "\nUse it.\n")
        self.assertEqual(v3_diagram_coverage(inventory, [question])["status"], "complete")
        self.assertEqual(inventory["descriptions"][0]["text"], "> Figure description: A whole block.\n> Continuation.\n")

    def test_original_crlf_bytes_pages_and_terminal_line_are_preserved(self):
        markdown = ("<!-- PDF page 4 -->\r\nTask text.\r\n> Figure description: Exact α.\r\n"
                    "> β and γ.\r\n## Solutions\r\nPRIVATE")
        split = selected(markdown)
        projection = source_projection(markdown, split)
        inventory = v3_description_inventory(markdown, split, projection)
        description = inventory["descriptions"][0]
        self.assertEqual(description["text"], "> Figure description: Exact α.\r\n> β and γ.\r\n")
        self.assertEqual(description["source_pages"], [4])
        self.assertEqual(description["id"], "diagram_3_4")
        visible = masked_source(markdown, projection)
        self.assertTrue(visible.startswith("<!-- PDF page 4 -->\r\nTask text.\r\n"))
        self.assertEqual(len(visible.splitlines(keepends=True)), 6)
        self.assertEqual(visible.splitlines(keepends=True)[-1], " ")
        self.assertEqual(len(source_slice(markdown, split["questions"], projection, inventory).splitlines(keepends=True)), 6)

    def test_masking_preserves_all_splitlines_separator_positions(self):
        for newline in ("\v", "\f", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"):
            with self.subTest(newline=repr(newline)):
                markdown = newline.join(["Task.", "## Solutions", "PRIVATE", "## Problem 2", "Task 2."])
                projection = source_projection(markdown, selected(markdown))
                visible = masked_source(markdown, projection)
                self.assertEqual(len(visible.splitlines()), 5)
                self.assertNotIn("PRIVATE", visible)

    def test_shared_description_owners_and_duplicate_text_are_preserved(self):
        markdown = "> Figure description: A shared square.\nTask 1.\nTask 2.\n"
        split = selected(markdown, [{"id": "md_1", "start_line": 2, "end_line": 2},
                                    {"id": "md_2", "start_line": 3, "end_line": 3}],
                         [{"start_line": 1, "end_line": 1}])
        inventory = v3_description_inventory(markdown, split)
        self.assertEqual(inventory["descriptions"][0]["parent_ids"], ["md_1", "md_2"])
        coverage = v3_diagram_coverage(inventory, [])
        self.assertEqual(coverage["reason_counts"]["unmapped_description"], 1)

    def test_projection_is_deterministic_and_does_not_mutate_split(self):
        markdown = "Task.\n## Solutions\nPRIVATE\n"
        split = selected(markdown)
        before = deepcopy(split)
        projection = source_projection(markdown, split)
        self.assertEqual(projection, source_projection(markdown, split))
        self.assertEqual(split, before)
        self.assertEqual(projection["policy"], SOURCE_POLICY)
        self.assertLessEqual(set(projection["reason_counts"]), REASON_CODES)

    def test_tampered_projection_and_description_positions_rejected(self):
        markdown = "Task.\n> Figure description: Square.\n## Solutions\nPRIVATE\n"
        split = selected(markdown)
        projection = source_projection(markdown, split)
        changed = deepcopy(projection)
        changed["excluded_ranges"] = []
        with self.assertRaises(HarnessError):
            v3_description_inventory(markdown, split, changed)
        inventory = v3_description_inventory(markdown, split)
        inventory["description_ranges"][0]["end_line"] = 3
        with self.assertRaises(HarnessError):
            source_slice(markdown, split["questions"], projection, inventory)
        for bounds in ({"start_line": 0, "end_line": 1}, {"start_line": 1, "end_line": 99},
                       {"start_line": True, "end_line": 1}):
            with self.subTest(bounds=bounds), self.assertRaises(HarnessError):
                source_slice(markdown, [bounds], projection)

    def test_v2_solution_inventory_retains_its_old_ambiguity_behavior(self):
        markdown = "Task.\n## Solutions\n> Figure description: PRIVATE\n"
        split = selected(markdown)
        legacy = description_inventory(markdown, split)
        current = v3_description_inventory(markdown, split)
        self.assertEqual(legacy["ambiguous_refs"], ["diagram_3_3"])
        self.assertEqual(current["ambiguous_refs"], [])
        self.assertEqual(current["excluded_count"], 1)


if __name__ == "__main__":
    unittest.main()
