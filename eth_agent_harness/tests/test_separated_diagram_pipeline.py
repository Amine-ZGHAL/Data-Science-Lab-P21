"""Invented v3 source separation through planning, solving and grading."""
from copy import deepcopy
import json
import unittest

from eth_harness.client import Completion
from eth_harness.markdown_splitter import MARKDOWN_SPLIT_SYSTEM, _materialize, _lines
from eth_harness.markdown_subquestions import (
    DIAGRAM_POLICY, SEPARATED_DIAGRAM_POLICY, MARKDOWN_SEPARATED_DIAGRAM_GROUP_SYSTEM,
    materialize_metadata, prepare_subquestions, validate_plan)
from eth_harness.markdown_subquestion_runs import run_subquestions, validate_subquestion_run
from eth_harness.python_exam import DEFAULT_SETTINGS, make_python_exam_client
from eth_harness.python_solver import PYTHON_SOLVER_POLICY, QWEN_SOLVER_MODEL
from eth_harness.storage import HarnessError
from eth_harness.structured_exams import prepare_grading, build_structured_cases
from test_answer_selection_integration import CONFIG, Judge, Solver
import test_markdown_subquestion_runs as legacy
from test_markdown_subquestion_runs import data
from test_multimodal_grading import image_snapshot
from test_python_exam import Formatter, Solver as PythonSolver, Tool


FIGURE = "> **Figure description:** FRAME_SENTINEL: a rectangle.\n> ![frame](figures/shared.png)\n> Its north edge is marked N.\n"
LINES = [
    '# Invented exam\n', 'GLOBAL_GIVEN: use SI units.\n', '## Solutions\n',
    'GLOBAL_SOLUTION_SENTINEL\n', '![secret](figures/secret.png)\n', '# Questions\n',
    '## Problem 1\n', '### 1.1 First task\n', 'Use the later rectangle.\n',
    '### Solution\n', 'PARENT_SOLUTION_SENTINEL\n', '![secret](figures/secret.png)\n',
    '### 1.2 Second task\n', 'Use the previous result.\n', *FIGURE.splitlines(keepends=True),
    '### Solutions\n', 'AFTER_SOLUTION_SENTINEL\n',
    '> **Figure description:** SOLUTION_FIGURE_SENTINEL\n', '> ![secret](figures/secret.png)\n',
    '## Problem 2\n', 'Use the rectangle from Problem 1 independently.\n',
]
MARKDOWN = ''.join(LINES)
WHOLE = {'questions': [{'problem': '1', 'start_line': 7, 'end_line': 21},
                       {'problem': '2', 'start_line': 22, 'end_line': 23}],
         'context_ranges': [{'start_line': 1, 'end_line': 6}], 'warnings': []}
TARGETS = {'questions': [
    {'parent_id': 'md_1', 'subproblem': '1.1', 'start_line': 8, 'end_line': 12,
     'context_ranges': [{'start_line': 7, 'end_line': 7}], 'depends_on': [],
     'answer_labels': [''], 'diagram_refs': ['diagram_15_17']},
    {'parent_id': 'md_1', 'subproblem': '1.2', 'start_line': 13, 'end_line': 16,
     'context_ranges': [{'start_line': 7, 'end_line': 12}], 'depends_on': ['1.1'],
     'answer_labels': [''], 'diagram_refs': ['diagram_15_17']},
    {'parent_id': 'md_2', 'subproblem': '', 'start_line': 22, 'end_line': 23,
     'context_ranges': [], 'depends_on': [], 'answer_labels': [''], 'diagram_refs': ['diagram_15_17']},
], 'warnings': [], 'ambiguous_diagram_refs': []}


class Structurer:
    model = 'invented-source-structurer'
    def __init__(self, targets=None):
        self.calls, self.targets = [], deepcopy(TARGETS if targets is None else targets)
    def complete(self, messages, max_tokens=None):
        self.calls.append(deepcopy(messages))
        if messages[0]['content'] == MARKDOWN_SPLIT_SYSTEM:
            result = WHOLE
        else:
            assert messages[0]['content'] == MARKDOWN_SEPARATED_DIAGRAM_GROUP_SYSTEM
            result = self.targets
        return Completion(json.dumps(result), 10, 10, 'stop')


class SeparatedDiagramPipelineTests(unittest.TestCase):
    setUp = legacy.MarkdownSubquestionRunTests.setUp
    record = legacy.MarkdownSubquestionRunTests.record

    def solve(self, *, python=False, targets=None, formatter_failures=()):
        record = self.record(MARKDOWN)
        record.update(model=QWEN_SOLVER_MODEL, requested_subquestion_policy=SEPARATED_DIAGRAM_POLICY,
                      answer_selection=deepcopy(CONFIG), answer_selection_results={})
        transport, tool = PythonSolver() if python else Solver(), Tool()
        transport.temperature = 0.7
        client = transport
        if python:
            record.update(solver_pipeline='qwen_python', python_settings=dict(DEFAULT_SETTINGS),
                          python_policy=PYTHON_SOLVER_POLICY,
                          python_counts=dict.fromkeys(('model_calls','http_attempts','python_calls','python_failures'), 0))
            client = make_python_exam_client(transport, tool)
        structurer, judge, formatter = Structurer(targets), Judge(), Formatter(failures=formatter_failures)
        run_subquestions(self.store, record, client, structurer, numbered_groups=True,
                         formatter_client=formatter, judge_client=judge, concurrency=1,
                         image_inventory=[image_snapshot('figures/shared.png'), image_snapshot('figures/secret.png')])
        return self.store.run(record['id']), transport, structurer, judge, formatter, tool

    def assert_source_safe(self, value):
        serialized = repr(value)
        for secret in ('GLOBAL_SOLUTION_SENTINEL', 'PARENT_SOLUTION_SENTINEL',
                       'AFTER_SOLUTION_SENTINEL', 'SOLUTION_FIGURE_SENTINEL', 'figures/secret.png'):
            self.assertNotIn(secret, serialized)

    def test_solution_regions_are_informational_and_partial_description_slices_are_safe(self):
        selected = _materialize(_lines(MARKDOWN), WHOLE)
        current = materialize_metadata(MARKDOWN, selected, TARGETS, policy=SEPARATED_DIAGRAM_POLICY)
        self.assertEqual(current['source_selection']['status'], 'complete')
        self.assertEqual(current['diagram_coverage']['status'], 'complete')
        self.assertEqual(current['diagram_coverage']['excluded_count'], 1)
        self.assertEqual(current['diagram_coverage']['ambiguous_refs'], [])
        self.assertTrue(current['source_selection']['excluded_ranges'])
        self.assert_source_safe(current['questions'])
        self.assert_source_safe(current['shared_context'])
        self.assertNotIn('FRAME_SENTINEL', current['questions'][1]['markdown'])
        self.assertEqual(current['diagram_descriptions'][0]['text'], FIGURE)
        self.assertEqual(current['questions'][2]['depends_on'], [])
        self.assertEqual(validate_plan(MARKDOWN, selected, current), current)
        # Old v2 retains exact old materialization, including its blocking rules.
        old = materialize_metadata(MARKDOWN, selected, TARGETS, policy=DIAGRAM_POLICY)
        self.assertEqual(old['diagram_coverage']['status'], 'blocked')
        self.assertIn('PARENT_SOLUTION_SENTINEL', old['questions'][0]['markdown'])
        self.assertNotIn('source_selection', old)
        self.assertEqual(validate_plan(MARKDOWN, selected, old), old)

    def test_every_candidate_judge_and_grader_receives_same_safe_source_and_pixels(self):
        for python in (False, True):
            with self.subTest(python=python):
                run, solver, structurer, judge, formatter, tool = self.solve(python=python)
                self.assertEqual(run['status'], 'ok')
                self.assertEqual(run['subquestion_plan']['policy'], SEPARATED_DIAGRAM_POLICY)
                self.assertEqual(len(structurer.calls), 0 if python else 2)
                for messages in structurer.calls[1:]:
                    self.assert_source_safe(messages)
                    payload = json.loads(messages[1]['content'])
                    self.assertEqual(payload['diagram_descriptions'][0]['text'], FIGURE)
                    self.assertTrue(all(line['line_number'] not in (3,4,5,10,11,12,18,19,20,21)
                                        for line in payload['lines']))
                calls = [messages for messages in solver.calls if len(messages) == 2]
                self.assertEqual(len(calls), 9)
                for messages in [*calls, *judge.calls]:
                    self.assert_source_safe(messages)
                    self.assertEqual(repr(messages).count('FRAME_SENTINEL'), 1)
                for messages in calls:
                    payload = data(messages)
                    self.assertEqual(payload['diagram_descriptions'][0]['text'], FIGURE)
                for question in run['solver_questions']['questions']:
                    self.assertEqual(question['images'], ['figures/shared.png'])
                self.assert_source_safe(run['solver_questions'])
                materials = prepare_grading(run, {'questions': run['solver_questions']})['materials']
                for case in build_structured_cases(run, materials, run['solver_questions']):
                    self.assert_source_safe(case)
                    self.assertEqual((case['question'] + case['context']).count(FIGURE), 1)
                self.assertEqual(len(tool.codes), 9 if python else 0)
                validate_subquestion_run(run)

    def test_projection_and_sanitized_text_tampering_are_rejected(self):
        run, *_ = self.solve()
        for change in ('mask', 'shared', 'question', 'image'):
            with self.subTest(change=change):
                altered = deepcopy(run)
                if change == 'mask':
                    altered['subquestion_plan']['source_selection']['excluded_ranges'] = []
                elif change == 'shared':
                    altered['subquestion_plan']['shared_context'] += 'Invented replacement'
                elif change == 'question':
                    altered['subquestion_plan']['questions'][0]['markdown'] += 'Invented replacement'
                else:
                    altered['markdown_question_images']['md_1'].append(image_snapshot('figures/secret.png'))
                with self.assertRaises(HarnessError):
                    validate_subquestion_run(altered)

    def test_unmapped_genuine_diagram_still_blocks_without_solver_calls_and_is_not_cached(self):
        targets = deepcopy(TARGETS)
        for question in targets['questions']:
            question['diagram_refs'] = []
        run, solver, _, judge, formatter, _ = self.solve(targets=targets)
        self.assertEqual(run['subquestion_plan']['diagram_coverage']['status'], 'blocked')
        self.assertEqual(run['subquestion_plan']['diagram_coverage']['unmapped_refs'], ['diagram_15_17'])
        self.assertEqual((solver.calls, judge.calls, formatter.calls), ([], [], []))
        fixed, solver, structurer, *_ = self.solve()
        self.assertEqual(fixed['status'], 'ok')
        self.assertEqual(len(structurer.calls), 1)  # only coarse envelope is reused
        self.assertEqual(len(solver.calls), 9)

    def test_whole_parent_removed_by_source_separation_stops_before_mapping_request(self):
        markdown = '## Problem 1\n### Solutions\nSOLUTION_ONLY_SENTINEL\n'
        whole = {'questions': [{'problem': '1', 'start_line': 1, 'end_line': 3}],
                 'context_ranges': [], 'warnings': []}
        record = self.record(markdown)
        record.update(model=QWEN_SOLVER_MODEL, requested_subquestion_policy=SEPARATED_DIAGRAM_POLICY)
        solver, structurer, formatter = Solver(), legacy.Structurer(whole, {}), Formatter()
        run_subquestions(self.store, record, solver, structurer, numbered_groups=True,
                         formatter_client=formatter)
        run = self.store.run(record['id'])
        self.assertEqual(run['status'], 'failed')
        self.assertEqual(run['markdown_source_review']['code'], 'source_boundaries_need_review')
        self.assertIsNone(run['subquestion_plan'])
        self.assertIsNone(run['subquestion_preparation'])
        self.assertEqual(len(structurer.calls), 1)
        self.assertEqual((solver.calls, formatter.calls), ([], []))
        self.assertEqual(run['api_calls'], 1)
        validate_subquestion_run(run)

    def test_selected_target_removed_by_source_separation_has_typed_durable_blocker(self):
        targets = deepcopy(TARGETS)
        targets['questions'][0].update(start_line=10, end_line=12)
        run, solver, structurer, judge, formatter, _ = self.solve(targets=targets)
        self.assertEqual(run['status'], 'failed')
        self.assertEqual(run['markdown_source_review']['code'], 'empty_selected_target')
        self.assertEqual(run['markdown_source_review']['target_ranges'], [{'start_line': 10, 'end_line': 12}])
        self.assertIsNone(run['subquestion_plan'])
        self.assertEqual(run['subquestion_preparation']['api_calls'], 1)
        self.assertEqual(len(structurer.calls), 2)
        self.assertEqual((solver.calls, judge.calls, formatter.calls), ([], [], []))
        validate_subquestion_run(run)
        altered = deepcopy(run)
        altered['markdown_source_review']['target_ranges'][0]['start_line'] = 9
        with self.assertRaises(HarnessError):
            validate_subquestion_run(altered)

    def test_heading_only_target_after_solution_mask_is_reviewed_not_solved(self):
        lines = list(LINES)
        lines[8] = '\n'
        markdown = ''.join(lines)
        record = self.record(markdown)
        record.update(model=QWEN_SOLVER_MODEL, requested_subquestion_policy=SEPARATED_DIAGRAM_POLICY)
        solver, structurer, formatter = Solver(), Structurer(), Formatter()
        run_subquestions(self.store, record, solver, structurer, numbered_groups=True,
                         formatter_client=formatter)
        run = self.store.run(record['id'])
        self.assertEqual(run['markdown_source_review']['code'], 'empty_selected_target')
        self.assertEqual(run['markdown_source_review']['target_ranges'], [{'start_line': 8, 'end_line': 12}])
        self.assertEqual((solver.calls, formatter.calls), ([], []))
        validate_subquestion_run(run)

    def test_retry_preserves_v3_projection_and_reuses_successful_candidates(self):
        parent, *_ = self.solve(formatter_failures=('md_1_q_1',))
        solver, judge, formatter = Solver(), Judge(), Formatter()
        child = self.store.run(self.store.retry_run(parent['id'], solver, question_id='md_1_q_1',
                                                   formatter_client=formatter, judge_client=judge))
        self.assertEqual(child['status'], 'ok')
        self.assertEqual(child['subquestion_plan'], parent['subquestion_plan'])
        self.assertEqual(child['requested_subquestion_policy'], SEPARATED_DIAGRAM_POLICY)
        self.assertEqual(child['answer_selection_results']['md_1_q_1'], parent['answer_selection_results']['md_1_q_1'])
        self.assertEqual(len(solver.calls), 3)  # dependent group only
        self.assert_source_safe(solver.calls)
        validate_subquestion_run(child)


if __name__ == '__main__':
    unittest.main()
