"""Synthetic numbered-group integration for exact candidate selection."""
from copy import deepcopy
import json
import threading
import unittest
from unittest.mock import patch

from eth_harness.answer_selection import validate_selection_config
from eth_harness.client import ClientError, Completion
from eth_harness.markdown_subquestion_runs import run_subquestions, validate_subquestion_run
from eth_harness.python_exam import DEFAULT_SETTINGS, make_python_exam_client, python_run_status
from eth_harness.python_solver import PYTHON_SOLVER_POLICY, QWEN_SOLVER_MODEL
from eth_harness.storage import HarnessError
from test_markdown_numbered_group_runs import NumberedStructurer, numbered_exam
import test_markdown_subquestion_runs as legacy
from test_markdown_subquestion_runs import data
from test_python_exam import Solver as PythonSolver, Formatter, Tool


CONFIG = validate_selection_config({"policy": "three-solver-judge-v1", "candidate_count": 3})


class Judge:
    model = QWEN_SOLVER_MODEL
    temperature = 0.0
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail
    def complete(self, messages, max_tokens=None):
        self.calls.append(deepcopy(messages))
        if self.fail:
            return Completion('{"agreement_groups":[[1,2],[3]],"selected_candidate":3}', 6, 4, 'stop')
        return Completion('{"agreement_groups":[[1,2],[3]],"selected_candidate":2}', 6, 4, 'stop')


class Solver:
    model = QWEN_SOLVER_MODEL
    temperature = 0.7
    def __init__(self, fail_first=False):
        self.calls, self.fail_first = [], fail_first
    def complete(self, messages, max_tokens=None):
        self.calls.append(deepcopy(messages))
        payload = data(messages)
        if self.fail_first:
            self.fail_first = False
            raise ClientError('Synthetic unavailable')
        text = '\n'.join('FINAL_' + payload['question_id'] + '_' + label for label in payload['answer_labels'])
        return Completion(text, 8, 5, 'stop')


class SelectionIntegrationTests(unittest.TestCase):
    setUp = legacy.MarkdownSubquestionRunTests.setUp
    record = legacy.MarkdownSubquestionRunTests.record

    def solve(self, *, solver=None, judge=None, formatter=None, python=False, concurrency=1):
        markdown, whole, targets = numbered_exam(1)
        record = self.record(markdown)
        record.update(model=QWEN_SOLVER_MODEL, answer_selection=deepcopy(CONFIG), answer_selection_results={})
        transport = solver or (PythonSolver() if python else Solver())
        transport.temperature = 0.7
        tool, events = Tool(), []
        if python:
            record.update(solver_pipeline='qwen_python', python_settings=dict(DEFAULT_SETTINGS),
                          python_policy=PYTHON_SOLVER_POLICY, python_counts={k:0 for k in ('model_calls','http_attempts','python_calls','python_failures')})
            client = make_python_exam_client(transport, tool, events.append)
        else:
            client = transport
        judge, formatter = judge or Judge(), formatter or Formatter()
        run_subquestions(self.store, record, client, NumberedStructurer(whole, targets),
                         numbered_groups=True, formatter_client=formatter, judge_client=judge, concurrency=concurrency)
        return self.store.run(record['id']), transport, judge, formatter, tool, events

    def test_three_python_candidates_selected_verbatim_and_independently_counted(self):
        run, solver, judge, formatter, tool, events = self.solve(python=True)
        self.assertEqual(run['status'], 'ok')
        self.assertEqual(len(tool.sessions), 12)
        self.assertEqual(len(judge.calls), 4)
        self.assertEqual(len(formatter.calls), 4)
        self.assertEqual(run['python_counts']['model_calls'], 24)
        self.assertEqual(run['python_counts']['python_calls'], 12)
        self.assertEqual(len({e['question_id'] for e in events}), 12)
        for result in run['markdown_results']:
            checkpoint = run['answer_selection_results'][result['question_id']]
            self.assertEqual(result['solver_request'], checkpoint['candidates'][1]['attempts'][0])
            self.assertEqual(checkpoint['selected_candidate'], 2)
        for call in judge.calls:
            self.assertNotIn('EXCLUDED_REFERENCE_SENTINEL', repr(call))
        # Three two-call candidates, one judge and one formatter per group, plus two preparation requests.
        self.assertEqual(run['api_calls'], 34)
        diagnostic = python_run_status(run)
        self.assertEqual(diagnostic["counts"], run["python_counts"])
        self.assertEqual(diagnostic["answer_selection_counts"]["candidate_attempts"], 12)

    def test_judge_failure_retry_reuses_all_three_candidates(self):
        parent, *_ = self.solve(judge=Judge(fail=True))
        qid = parent['subquestion_plan']['questions'][0]['id']
        solver, judge, formatter = Solver(), Judge(), Formatter()
        child = self.store.run(self.store.retry_run(parent['id'], solver, question_id=qid,
                              formatter_client=formatter, judge_client=judge))
        kept = child['answer_selection_results'][qid]
        self.assertEqual([len(x['attempts']) for x in kept['candidates']], [1,1,1])
        self.assertEqual(len(kept['judge_attempts']), 2)
        self.assertEqual(len([x for x in solver.calls if data(x)['question_id'] == qid]), 0)
        self.assertEqual(kept['selected_candidate'], 2)

    def test_failed_candidate_retry_preserves_other_candidates(self):
        parent, *_ = self.solve(solver=Solver(fail_first=True))
        qid = parent['subquestion_plan']['questions'][0]['id']
        previous = deepcopy(parent['answer_selection_results'][qid])
        solver = Solver()
        child = self.store.run(self.store.retry_run(parent['id'], solver, question_id=qid,
                              formatter_client=Formatter(), judge_client=Judge()))
        kept = child['answer_selection_results'][qid]
        self.assertEqual([len(x['attempts']) for x in kept['candidates']], [2,1,1])
        self.assertEqual(kept['candidates'][1:], previous['candidates'][1:])
        self.assertEqual(len([x for x in solver.calls if data(x)['question_id'] == qid]), 1)

    def test_formatter_retry_does_not_repeat_judge_or_candidates(self):
        parent, *_ = self.solve(formatter=Formatter(failures={'md_1_q_1'}))
        solver, judge = Solver(), Judge()
        child = self.store.run(self.store.retry_run(parent['id'], solver, question_id='md_1_q_1',
                              formatter_client=Formatter(), judge_client=judge))
        self.assertEqual(child['answer_selection_results']['md_1_q_1'], parent['answer_selection_results']['md_1_q_1'])
        self.assertEqual(len([x for x in solver.calls if data(x)['question_id'] == 'md_1_q_1']), 0)
        self.assertTrue(next(x for x in child['markdown_results'] if x['question_id']=='md_1_q_1')['solver_reused'])

    def test_checkpoint_failure_releases_other_workers_and_keeps_completed_candidate(self):
        original = self.store._write
        fired, errors = [], []
        def write(record):
            original(record)
            states = record.get('answer_selection_results', {}).values()
            if not fired and any(any(slot['attempts'] for slot in state['candidates']) for state in states):
                fired.append(record['id'])
                raise HarnessError('Synthetic checkpoint interruption')
        def work():
            try:
                with patch.object(self.store, '_write', side_effect=write):
                    self.solve(concurrency=2)
            except Exception as exc:
                errors.append(exc)
        thread = threading.Thread(target=work, daemon=True)
        thread.start(); thread.join(5)
        self.assertFalse(thread.is_alive(), 'Checkpoint failure deadlocked a waiting worker')
        self.assertTrue(errors)
        saved = self.store.run(fired[0])
        self.assertTrue(any(any(slot['attempts'] for slot in state['candidates'])
                            for state in saved['answer_selection_results'].values()))
        validate_subquestion_run(saved)
        qid = next(identifier for identifier, state in saved['answer_selection_results'].items()
                   if any(slot['attempts'] for slot in state['candidates']))
        retained = deepcopy(saved['answer_selection_results'][qid]['candidates'])
        solver = Solver()
        recovered = self.store.run(self.store.retry_run(saved['id'], solver, question_id=qid,
                                  formatter_client=Formatter(), judge_client=Judge()))
        current = recovered['answer_selection_results'][qid]['candidates']
        for prior, now in zip(retained, current):
            if prior['attempts']:
                self.assertEqual(prior, now)
        missing = sum(not slot['attempts'] for slot in retained)
        self.assertEqual(len([call for call in solver.calls if data(call)['question_id']==qid]), missing)

    def test_public_run_entrypoint_freezes_config_and_factory_model(self):
        markdown, whole, targets = numbered_exam(1)
        source = self.record(markdown)
        exam = {'id':source['exam_id'], 'title':source['exam_title'], 'filename':source['exam_filename'],
                'sha256':source['exam_sha256'], 'markdown':markdown, 'available':True, 'image_inventory':[]}
        factory_calls = []
        def judge_factory():
            factory_calls.append(True)
            return Judge()
        with patch.object(self.store, 'exam', return_value=exam):
            identifier = self.store.run_exam(source['exam_id'], Solver(), per_question=True,
                markdown_groups=True, markdown_subquestions=True, markdown_numbered_groups=True,
                preparation_client=NumberedStructurer(whole, targets), formatter_client=Formatter(),
                answer_selection={'policy':'three-solver-judge-v1','candidate_count':3},
                judge_factory=judge_factory)
        result = self.store.run(identifier)
        self.assertEqual(result['answer_selection'], CONFIG)
        self.assertEqual(factory_calls, [True])
        with patch.object(self.store, 'exam', side_effect=AssertionError('No source read')):
            with self.assertRaises(HarnessError):
                self.store.run_exam('invented', Solver(), answer_selection=CONFIG)

    def test_tampered_selection_and_wrong_judge_are_rejected(self):
        run, *_ = self.solve()
        changed = deepcopy(run)
        changed['markdown_results'][0]['solver_request']['raw_response'] = 'invented replacement'
        with self.assertRaises(HarnessError):
            validate_subquestion_run(changed)
        judge = Judge(); judge.model='different/model'
        with self.assertRaises(HarnessError):
            self.solve(judge=judge)
