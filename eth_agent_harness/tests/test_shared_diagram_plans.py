"""Synthetic verbatim shared diagram planning, exclusion and frozen compatibility."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from eth_harness.diagram_descriptions import (attached_diagrams, description_inventory,
    parse_description_blocks, strip_diagram_descriptions)
from eth_harness.markdown_splitter import split_markdown
from eth_harness.markdown_subquestions import (DIAGRAM_POLICY, NUMBERED_POLICY,
    MARKDOWN_DIAGRAM_GROUP_SYSTEM, materialize_metadata, metadata_from_plan,
    prepare_subquestions, validate_plan)
from eth_harness.storage import HarnessError
from test_markdown_subquestions import Client, RUN_A, RUN_B

LINES = [
    '# Invented exam\n', '<!-- PDF page 1 -->\n',
    '> **Figure description:** A shared coordinate frame.\n', '> Its arrows are labelled x and y.\n',
    '## Problem 1\n', '### 1.1 First task\n', 'Use the triangle below.\n',
    '### 1.2 Second task\n', 'Use the same triangle independently.\n', '<!-- PDF page 2 -->\n',
    '> **Figure description:** A triangle with sides a and b.\n', '> The vertex is labelled C.\n',
    '## Problem 2\n', 'Use the shared coordinate frame.\n',
    '## Solutions to Problem 1\n', '> **Figure description:** PRIVATE_SOLUTION_DIAGRAM_SENTINEL.\n',
]
MARKDOWN = ''.join(LINES)


def split(markdown=MARKDOWN, *, end=12):
    value = {'questions': [{'problem': '1', 'start_line': 5, 'end_line': end},
                           {'problem': '2', 'start_line': 13, 'end_line': 14}],
             'context_ranges': [{'start_line': 1, 'end_line': 4}], 'warnings': []}
    return split_markdown(Client(value), markdown)[0]


def metadata():
    return {'questions': [
        {'parent_id': 'md_1', 'subproblem': '1.1', 'answer_labels': [''], 'start_line': 6,
         'end_line': 7, 'context_ranges': [{'start_line': 5, 'end_line': 5}],
         'depends_on': [], 'diagram_refs': ['diagram_3_4', 'diagram_11_12']},
        {'parent_id': 'md_1', 'subproblem': '1.2', 'answer_labels': [''], 'start_line': 8,
         'end_line': 12, 'context_ranges': [{'start_line': 5, 'end_line': 5}],
         'depends_on': [], 'diagram_refs': ['diagram_3_4', 'diagram_11_12']},
        {'parent_id': 'md_2', 'subproblem': '', 'answer_labels': [''], 'start_line': 13,
         'end_line': 14, 'context_ranges': [], 'depends_on': [], 'diagram_refs': ['diagram_3_4']},
    ], 'warnings': [], 'ambiguous_diagram_refs': []}


class SharedDiagramPlanTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.split = split()

    def plan(self, value=None, markdown=MARKDOWN, selected=None):
        return materialize_metadata(markdown, selected or self.split,
                                    metadata() if value is None else value, policy=DIAGRAM_POLICY)

    def prepare(self, value=None, *, markdown=MARKDOWN, selected=None, factory=None, run=RUN_A):
        client = Client(metadata() if value is None else value)
        return prepare_subquestions(self.root, markdown, selected or self.split,
            client_factory=factory or (lambda: client), origin_run_id=run, policy=DIAGRAM_POLICY)

    def test_shared_later_diagrams_preserve_text_locations_and_do_not_create_answer_dependencies(self):
        plan = self.plan()
        self.assertEqual(plan['policy'], DIAGRAM_POLICY)
        self.assertEqual(plan['diagram_coverage'], {'status': 'complete', 'unmapped_refs': [],
                                                   'ambiguous_refs': [], 'excluded_count': 1})
        common, later = plan['diagram_descriptions']
        self.assertEqual(common, {'id': 'diagram_3_4', 'start_line': 3, 'end_line': 4,
            'text': ''.join(LINES[2:4]), 'source_pages': [1], 'parent_ids': ['md_1', 'md_2']})
        self.assertEqual(later['text'], ''.join(LINES[10:12]))
        self.assertEqual(later['source_pages'], [2])
        self.assertEqual(plan['questions'][0]['source_pages'], [1, 2])
        self.assertEqual(plan['questions'][0]['depends_on'], [])
        self.assertEqual(plan['questions'][0]['context'], LINES[4])
        self.assertEqual(attached_diagrams(plan, plan['questions'][0]), [common, later])
        self.assertEqual(validate_plan(MARKDOWN, self.split, plan), plan)
        self.assertEqual(metadata_from_plan(plan), metadata())

    def test_planner_has_one_existing_request_and_no_solution_description(self):
        client = Client(metadata())
        prepared = self.prepare(factory=lambda: client)
        self.assertIsNotNone(prepared['plan'])
        self.assertEqual(len(client.calls), 1)
        messages, budget = client.calls[0]
        self.assertIsNone(budget)
        self.assertEqual(messages[0]['content'], MARKDOWN_DIAGRAM_GROUP_SYSTEM)
        payload = json.loads(messages[1]['content'])
        self.assertEqual(len(payload['diagram_descriptions']), 2)
        self.assertNotIn('PRIVATE_SOLUTION_DIAGRAM_SENTINEL', json.dumps(messages))
        self.assertEqual(payload['diagram_descriptions'][0]['text'], ''.join(LINES[2:4]))

    def test_missing_or_ambiguous_mapping_is_saved_but_never_cached(self):
        for ambiguous in (False, True):
            with self.subTest(ambiguous=ambiguous):
                value = metadata()
                for question in value['questions']:
                    question['diagram_refs'] = [ref for ref in question['diagram_refs'] if ref != 'diagram_11_12']
                if ambiguous:
                    value['ambiguous_diagram_refs'] = ['diagram_11_12']
                prepared = self.prepare(value)
                self.assertEqual(prepared['preparation']['status'], 'ok')
                plan = prepared['plan']
                self.assertEqual(plan['diagram_coverage']['status'], 'blocked')
                self.assertEqual(plan['diagram_coverage']['unmapped_refs'], ['diagram_11_12'])
                self.assertEqual(plan['diagram_coverage']['ambiguous_refs'], ['diagram_11_12'] if ambiguous else [])
                self.assertTrue(plan['warnings'])
                self.assertEqual(validate_plan(MARKDOWN, self.split, plan), plan)
                self.assertFalse(list((self.root / 'results' / 'markdown_subquestions').glob('*.json')))
        factory = Mock(return_value=Client(metadata()))
        self.assertEqual(self.prepare(factory=factory)['plan']['diagram_coverage']['status'], 'complete')
        factory.assert_called_once_with()
        cached = Mock(side_effect=AssertionError('Complete diagram plans are reusable without another model call.'))
        self.assertEqual(self.prepare(factory=cached, run=RUN_B)['preparation']['api_calls'], 0)
        cached.assert_not_called()

    def test_target_or_context_cannot_pass_a_partial_description_fragment(self):
        value = metadata()
        value['questions'][1]['end_line'] = 11
        plan = self.plan(value)
        self.assertEqual(plan['diagram_coverage']['status'], 'blocked')
        self.assertEqual(plan['diagram_coverage']['ambiguous_refs'], ['diagram_11_12'])
        self.assertEqual(validate_plan(MARKDOWN, self.split, plan), plan)

    def test_refs_reject_unknown_duplicates_and_conflicting_ambiguity(self):
        for index, refs in ((0, ['unknown']), (0, ['diagram_3_4'] * 2),
                            (0, 'diagram_3_4'), (0, [None])):
            with self.subTest(index=index, refs=refs):
                value = metadata(); value['questions'][index]['diagram_refs'] = refs
                with self.assertRaises(HarnessError): self.plan(value)
        value = metadata(); value['ambiguous_diagram_refs'] = ['diagram_11_12']
        with self.assertRaises(HarnessError): self.plan(value)
        for refs in (['unknown'], ['diagram_11_12'] * 2, None):
            value = metadata(); value['ambiguous_diagram_refs'] = refs
            with self.assertRaises(HarnessError): self.plan(value)

    def test_earlier_problem_can_share_later_problem_figure_without_answer_dependency(self):
        source = ('## Problem 1\nUse the figure provided with Problem 2.\n'
                  '## Problem 2\nDescribe the same shape independently.\n'
                  '> **Figure description:** A square with a diagonal.\n')
        coarse = split_markdown(Client({'questions': [
            {'problem': '1', 'start_line': 1, 'end_line': 2},
            {'problem': '2', 'start_line': 3, 'end_line': 5}],
            'context_ranges': [], 'warnings': []}), source)[0]
        value = {'questions': [
            {'parent_id': 'md_1', 'subproblem': '', 'answer_labels': [''],
             'start_line': 1, 'end_line': 2, 'context_ranges': [], 'depends_on': [],
             'diagram_refs': ['diagram_5_5']},
            {'parent_id': 'md_2', 'subproblem': '', 'answer_labels': [''],
             'start_line': 3, 'end_line': 5, 'context_ranges': [], 'depends_on': [],
             'diagram_refs': ['diagram_5_5']}], 'warnings': []}
        plan = self.plan(value, source, coarse)
        self.assertEqual(plan['diagram_descriptions'][0]['parent_ids'], ['md_2'])
        self.assertEqual(plan['diagram_coverage']['status'], 'complete')
        self.assertEqual(plan['questions'][0]['depends_on'], [])
        self.assertEqual(attached_diagrams(plan, plan['questions'][0]), plan['diagram_descriptions'])
        self.assertEqual(validate_plan(source, coarse, plan), plan)

    def test_diagram_sources_and_coverage_cannot_be_tampered_in_saved_plan(self):
        original = self.plan()
        mutations = [lambda p: p['diagram_descriptions'][0].update(text='Rewritten diagram'),
                     lambda p: p['diagram_descriptions'][0].update(source_pages=[9]),
                     lambda p: p['diagram_descriptions'][0].update(start_line=2),
                     lambda p: p['diagram_descriptions'][1].update(parent_ids=['md_2']),
                     lambda p: p['diagram_coverage'].update(excluded_count=0),
                     lambda p: p['questions'][0].update(diagram_refs=['unknown'])]
        for mutate in mutations:
            plan = deepcopy(original); mutate(plan)
            with self.assertRaises(HarnessError): validate_plan(MARKDOWN, self.split, plan)

    def test_partial_or_unselected_description_blocks_require_review_without_importing_text(self):
        partial = split(end=11)
        value = metadata(); value['questions'][1]['end_line'] = 11
        for question in value['questions']:
            question['diagram_refs'] = [ref for ref in question['diagram_refs'] if ref != 'diagram_11_12']
        client = Client(value)
        prepared = self.prepare(markdown=MARKDOWN, selected=partial, factory=lambda: client)
        self.assertEqual(prepared['plan']['diagram_coverage']['ambiguous_refs'], ['diagram_11_12'])
        self.assertNotIn('triangle with sides', json.dumps(client.calls))
        # A missing source range cannot be guessed to be question or solution.
        selected = {'questions': self.split['questions'], 'context': '', 'context_ranges': [], 'warnings': []}
        inventory = description_inventory(MARKDOWN, selected)
        self.assertEqual(inventory['ambiguous_refs'], ['diagram_3_4'])
        self.assertNotIn('coordinate frame', json.dumps(inventory['descriptions']))

    def test_selected_solution_or_mixed_description_is_blocked_and_not_sent_to_planner(self):
        for text in ('> **Figure description:** Solution: PRIVATE_MIXED_SENTINEL.\n',
                     '> **Figure description:** A triangle.\n> **Rubric:** PRIVATE_MIXED_SENTINEL.\n'):
            lines = list(LINES)
            lines[10:12] = [text, 'A separate ordinary line.\n']
            source = ''.join(lines)
            # Preserve positions for the one-line mixed example; for the
            # multiline form test the parser directly to avoid guessed bounds.
            parsed = parse_description_blocks(source)
            mixed = next(block for block in parsed if 'PRIVATE_MIXED_SENTINEL' in block['text'])
            self.assertTrue(mixed['solution'])
            if '\n>' not in text:
                value = metadata()
                for question in value['questions']:
                    question['diagram_refs'] = [ref for ref in question['diagram_refs'] if ref != 'diagram_11_12']
                client = Client(value)
                prepared = self.prepare(markdown=source, selected=split(source), factory=lambda: client)
                self.assertEqual(prepared['plan']['diagram_coverage']['status'], 'blocked')
                self.assertNotIn('PRIVATE_MIXED_SENTINEL', json.dumps(client.calls))

    def test_duplicate_blocks_have_separate_locations_but_attach_once(self):
        source = '## Problem 1\nFind x.\n> **Figure description:** Same triangle.\n> **Figure description:** Same triangle.\n'
        coarse = split_markdown(Client({'questions': [{'problem': '1', 'start_line': 1, 'end_line': 4}],
            'context_ranges': [], 'warnings': []}), source)[0]
        value = {'questions': [{'parent_id': 'md_1', 'subproblem': '', 'answer_labels': [''],
            'start_line': 1, 'end_line': 4, 'context_ranges': [], 'depends_on': [],
            'diagram_refs': ['diagram_3_3', 'diagram_4_4']}], 'warnings': []}
        plan = self.plan(value, source, coarse)
        self.assertEqual(len(plan['diagram_descriptions']), 2)
        self.assertEqual(len(attached_diagrams(plan, plan['questions'][0])), 1)
        self.assertEqual(strip_diagram_descriptions(source, plan), '## Problem 1\nFind x.\n')
        self.assertEqual(strip_diagram_descriptions('Unrelated text', plan), 'Unrelated text')
        shown_as_code = '```markdown\n> **Figure description:** Same triangle.\n```\n'
        actual = '> **Figure description:** Same triangle.\n'
        self.assertEqual(strip_diagram_descriptions(shown_as_code + actual, plan), shown_as_code)

    def test_old_policy_remains_identical_and_new_policy_without_figures_normalizes_empty_refs(self):
        source = '## Problem 1\nFind x.\n'
        coarse = split_markdown(Client({'questions': [{'problem': '1', 'start_line': 1, 'end_line': 2}],
            'context_ranges': [], 'warnings': []}), source)[0]
        value = {'questions': [{'parent_id': 'md_1', 'subproblem': '', 'answer_labels': [''],
            'start_line': 1, 'end_line': 2, 'context_ranges': [], 'depends_on': []}], 'warnings': []}
        old = materialize_metadata(source, coarse, value, policy=NUMBERED_POLICY)
        self.assertEqual(set(old), {'policy', 'questions', 'warnings'})
        self.assertNotIn('diagram_refs', old['questions'][0])
        new = self.plan(value, source, coarse)
        self.assertEqual(new['questions'][0]['diagram_refs'], [])
        self.assertEqual(new['diagram_descriptions'], [])
        self.assertEqual(new['diagram_coverage']['status'], 'complete')
        self.assertEqual(validate_plan(source, coarse, old), old)

    def test_quoted_solution_headings_exclude_descriptions_and_block_approved_ranges(self):
        for label in ('> **Solution:**\n', '> ## Solutions\n'):
            with self.subTest(label=label):
                source = ('## Problem 1\n' + label
                          + '> **Figure description:** PRIVATE_QUOTED_SOLUTION_SENTINEL.\n'
                          + '## Problem 2\nFind x.\n'
                          + '> **Figure description:** An ordinary square.\n')
                coarse = split_markdown(Client({'questions': [
                    {'problem': '1', 'start_line': 1, 'end_line': 3},
                    {'problem': '2', 'start_line': 4, 'end_line': 6}],
                    'context_ranges': [], 'warnings': []}), source)[0]
                inventory = description_inventory(source, coarse)
                self.assertEqual(inventory['excluded_count'], 1)
                self.assertEqual(inventory['ambiguous_refs'], ['diagram_3_3'])
                self.assertEqual([item['id'] for item in inventory['descriptions']], ['diagram_6_6'])
                self.assertEqual(inventory['descriptions'][0]['text'], '> **Figure description:** An ordinary square.\n')
                value = {'questions': [
                    {'parent_id': 'md_1', 'subproblem': '', 'answer_labels': [''],
                     'start_line': 1, 'end_line': 3, 'context_ranges': [], 'depends_on': [], 'diagram_refs': []},
                    {'parent_id': 'md_2', 'subproblem': '', 'answer_labels': [''],
                     'start_line': 4, 'end_line': 6, 'context_ranges': [], 'depends_on': [],
                     'diagram_refs': ['diagram_6_6']}], 'warnings': []}
                client = Client(value)
                result = self.prepare(value, markdown=source, selected=coarse, factory=lambda: client)
                self.assertEqual(result['plan']['diagram_coverage']['status'], 'blocked')
                self.assertNotIn('PRIVATE_QUOTED_SOLUTION_SENTINEL', json.dumps(client.calls))
                # Excluding the entire solution-bearing source range is safe;
                # its block is counted but cannot become solver context.
                safe = split_markdown(Client({'questions': [{'problem': '2', 'start_line': 4, 'end_line': 6}],
                    'context_ranges': [], 'warnings': []}), source)[0]
                safe_inventory = description_inventory(source, safe)
                self.assertEqual(safe_inventory['excluded_count'], 1)
                self.assertEqual(safe_inventory['ambiguous_refs'], [])
                self.assertNotIn('PRIVATE_QUOTED_SOLUTION_SENTINEL', json.dumps(safe_inventory))

    def test_crlf_pages_fences_and_solution_section_hierarchy(self):
        source = ('<!-- PDF page 3 -->\r\n> **Figure description:** A circle.\r\n> radius r.\r\n'
                  '```\n> **Figure description:** example inside code\n```\n'
                  '# Solutions\n## Problem 1\n> **Figure description:** Hidden reference.\n'
                  '# Questions\n> **Figure description:** Allowed again.\n')
        blocks = parse_description_blocks(source)
        self.assertEqual(len(blocks), 3)
        self.assertEqual(blocks[0]['text'], '> **Figure description:** A circle.\r\n> radius r.\r\n')
        self.assertEqual(blocks[0]['source_pages'], [3])
        self.assertEqual([block['solution'] for block in blocks], [False, True, False])


if __name__ == '__main__': unittest.main()
