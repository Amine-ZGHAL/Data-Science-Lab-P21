"""Synthetic, source-only checks for inherited diagram assignments."""

import unittest

from eth_harness.diagram_inheritance import resolve_inheritance
from eth_harness.diagram_source_separation import v3_description_inventory


LINES = [
    "1.1 Count.", "1.2 Sum.", "1.3 Compare.", "2.1 Count.", "3.1 Count.",
    "<!-- PDF page 2 -->", "The following figure is for 1.1 and 1.3 only.",
    "> Figure description: Figure 7: A square.",
]
EXCEPTION = {"figure_line": 8, "parent_id": "md_1",
             "subproblems": ["1.3", "1.1"], "evidence_line": 7}


def resolve(exceptions, lines=LINES):
    markdown = "\n".join(lines)
    parents = [{"id": "md_" + label, "problem": label, "start_line": start, "end_line": end}
               for label, start, end in [("1", 1, 3), ("2", 4, 4), ("3", 5, 5)]]
    split = {"questions": parents,
             "context_ranges": [{"start_line": 6, "end_line": len(lines), "applies_to": ["1", "2"]}]}
    inventory = v3_description_inventory(markdown, split)
    targets = [{"parent_id": "md_" + label[0], "subproblem": label, "source_pages": [1]}
               for label in ["1.1", "1.2", "1.3", "2.1", "3.1"]]
    accepted, warnings = resolve_inheritance(markdown, split, inventory, targets, exceptions,
                                             inventory["source_selection"])
    return targets, accepted, warnings


class InheritanceTests(unittest.TestCase):
    def test_default_and_one_owner_exception_replay(self):
        targets, accepted, warnings = resolve([])
        self.assertEqual((accepted, warnings), ([], []))
        self.assertEqual([q["diagram_refs"] for q in targets], [["diagram_8_8"]] * 4 + [[]])
        narrowed, accepted, warnings = resolve([EXCEPTION])
        self.assertEqual(accepted, [{**EXCEPTION, "subproblems": ["1.1", "1.3"]}])
        self.assertFalse(warnings)
        self.assertEqual(narrowed[1]["diagram_refs"], [])
        self.assertEqual([q["source_pages"] for q in narrowed], [[1, 2], [1], [1, 2], [1, 2], [1]])
        self.assertEqual(resolve(accepted), (narrowed, accepted, warnings))

    def test_bad_or_conflicting_proposals_keep_default(self):
        default = resolve([])[0]
        cases = [None, {}, [EXCEPTION, EXCEPTION], [EXCEPTION, {**EXCEPTION, "subproblems": ["1.2"]}]]
        for change in ({"parent_id": "md_3"}, {"figure_line": True}, {"evidence_line": 4},
                       {"subproblems": []}, {"subproblems": ["1.1"]}, {"subproblems": ["1.1", "1.1"]},
                       {"subproblems": ["1.1", "2.1"]}, {"unexpected": 1}):
            cases.append([{**EXCEPTION, **change}])
        for proposals in cases:
            with self.subTest(proposals=proposals):
                targets, accepted, warnings = resolve(proposals)
                self.assertEqual(targets, default)
                self.assertFalse(accepted)
                self.assertTrue(warnings)

    def test_named_restriction_requires_unique_figure_and_approved_evidence(self):
        statement = "Figure 7 applies only to questions 1.1 and 1.3."
        lines = [statement, *LINES[1:6], "Shared givens.", LINES[7]]
        entry = {**EXCEPTION, "evidence_line": 1}
        self.assertTrue(resolve([entry], lines)[1])
        for altered, line in [
            (["Figure 7 is used in 1.1 and 1.3.", *lines[1:]], 1),
            (["Do not use Figure 7 only for 1.1 and 1.3.", *lines[1:]], 1),
            ([*lines, "> Figure description: Figure 7: A circle."], 1),
            ([*lines, "Figure 7 applies only to 1.2."], 1),
            ([*LINES, "## Solution", statement], 10),
            ([*LINES, "```", statement, "```"], 10),
            ([*LINES[:3], statement, *LINES[4:]], 4),
        ]:
            with self.subTest(line=line, altered=altered):
                targets, accepted, warnings = resolve([{**entry, "evidence_line": line}], altered)
                self.assertEqual(targets, resolve([], altered)[0])
                self.assertFalse(accepted)
                self.assertTrue(warnings)

    def test_internal_restriction_and_ambiguous_adjacent_figures(self):
        lines = [*LINES[:6], "Shared givens.", LINES[7], "> For 1.1 and 1.3 only."]
        self.assertTrue(resolve([{**EXCEPTION, "evidence_line": 9}], lines)[1])
        lines = [*LINES[:5], "> Figure description: A circle.",
                 "This figure is for 1.1 and 1.3 only.", LINES[7]]
        targets, accepted, warnings = resolve([EXCEPTION], lines)
        self.assertFalse(accepted)
        self.assertTrue(warnings)
        self.assertEqual(targets, resolve([], lines)[0])
