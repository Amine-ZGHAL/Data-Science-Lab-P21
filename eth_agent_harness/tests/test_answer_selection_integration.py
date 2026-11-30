"""Synthetic numbered-group integration for exact candidate selection."""
from copy import deepcopy
from contextlib import contextmanager
from contextvars import ContextVar
import json
import threading
import unittest
from unittest.mock import patch

from eth_harness.answer_selection import (new_checkpoint_requests, outcome_request,
                                         run_selection_summary, select_answer, validate_selection_config)
from eth_harness.answer_formatter import DEFAULT_FORMATTER_MODEL
from eth_harness.client import ClientError, Completion
from eth_harness.markdown_subquestion_runs import run_subquestions, validate_subquestion_run
from eth_harness.python_exam import DEFAULT_SETTINGS, make_python_exam_client, python_run_status, solve_python_request
from eth_harness.question_controls import (QuestionControls, check_cancelled, job_scope, question_scope,
                                          register_cancel, request_group_scope)
from eth_harness.request_limiter import RateLimitedClient
from eth_harness.python_solver import PYTHON_SOLVER_POLICY, QWEN_SOLVER_MODEL
from eth_harness.storage import HarnessError
from test_markdown_numbered_group_runs import NumberedStructurer, numbered_exam
import test_markdown_subquestion_runs as legacy
from test_markdown_subquestion_runs import data
from test_python_exam import Solver as PythonSolver, Formatter, Tool, Limiter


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
        ids = [candidate['id'] for candidate in json.loads(messages[1]['content'][-1]['text'])['candidates']]
        if len(ids) == 2:
            return Completion(json.dumps({'agreement_groups': [ids],
                                          'selected_candidate': 2 if 2 in ids else ids[0]}), 6, 4, 'stop')
        return Completion('{"agreement_groups":[[1,2],[3]],"selected_candidate":2}', 6, 4, 'stop')


class Solver:
    model = QWEN_SOLVER_MODEL
    temperature = 0.7
    def __init__(self, fail_first=False):
        self.calls, self.fail_first = [], fail_first
        self.lock = threading.Lock()
    def complete(self, messages, max_tokens=None):
        with self.lock:
            self.calls.append(deepcopy(messages))
            fail = self.fail_first
            self.fail_first = False
        payload = data(messages)
        if fail:
            raise ClientError('Synthetic unavailable')
        text = '\n'.join('FINAL_' + payload['question_id'] + '_' + label for label in payload['answer_labels'])
        return Completion(text, 8, 5, 'stop')


class SelectionIntegrationTests(unittest.TestCase):
    setUp = legacy.MarkdownSubquestionRunTests.setUp
    record = legacy.MarkdownSubquestionRunTests.record

    def solve(self, *, solver=None, judge=None, formatter=None, python=False, concurrency=1, python_tool=None):
        markdown, whole, targets = numbered_exam(1)
        record = self.record(markdown)
        record.update(model=QWEN_SOLVER_MODEL, answer_selection=deepcopy(CONFIG), answer_selection_results={})
        transport = solver or (PythonSolver() if python else Solver())
        transport.temperature = 0.7
        tool, events = python_tool or Tool(), []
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

    def test_python_restart_reuses_finished_candidate_and_closes_unfinished_sessions(self):
        candidate = ContextVar("synthetic-python-candidate")
        entered = threading.Barrier(3)
        armed = threading.Event()
        releases = {index: threading.Event() for index in (1, 2)}
        calls, output, saved = {index: 0 for index in (1, 2, 3)}, {}, []
        controls, tool, judge = QuestionControls(), Tool(), Judge()

        class Transport:
            model, temperature = QWEN_SOLVER_MODEL, 0.7
            def complete(self, messages, max_tokens=None):
                index = candidate.get()
                calls[index] += 1
                if len(messages) == 2:
                    return Completion("<python>print(3 + 4)</python>", 3, 4, "stop")
                entered.wait(timeout=3)
                if index != 3:
                    with register_cancel(releases[index].set):
                        if not releases[index].wait(3):
                            raise AssertionError("Synthetic Python peer did not receive cancellation")
                        check_cancelled()
                        raise AssertionError("Canceled Python peer must not complete or resend")
                return Completion("Unchanged Python result: 7.", 5, 6, "stop")
            complete_stream = complete

        client = make_python_exam_client(RateLimitedClient(Transport(), Limiter()), tool)

        @contextmanager
        def observed_group():
            with request_group_scope() as group:
                allow = group.allow_restart_recovery
                def allow_after_saved():
                    self.assertEqual(saved[-1]["candidates"][2]["attempts"][-1]["status"], "ok")
                    allow()
                    armed.set()
                group.allow_restart_recovery = allow_after_saved
                yield group

        def solve(index):
            token = candidate.set(index)
            try:
                return solve_python_request(client, f"q:candidate:{index}", "Invented question", DEFAULT_SETTINGS)
            finally:
                candidate.reset(token)

        def work():
            try:
                with job_scope(controls, "job"), question_scope("q", "solving"):
                    output["result"] = select_answer(CONFIG, "Invented question", solve, judge,
                        solver_model=QWEN_SOLVER_MODEL, on_checkpoint=lambda state: saved.append(deepcopy(state)))
            except BaseException as exc:
                output["error"] = exc

        with patch("eth_harness.answer_selection.request_group_scope", side_effect=observed_group):
            thread = threading.Thread(target=work, daemon=True)
            thread.start()
            try:
                self.assertTrue(armed.wait(3))
                self.assertTrue(thread.is_alive())
                self.assertEqual(judge.calls, [])
                row = controls.snapshot("job")[0]
                controls.action("job", row["control_id"], "restart", row["revision"])
                thread.join(3)
                self.assertFalse(thread.is_alive())
            finally:
                controls.close_job("job")
                for release in releases.values():
                    release.set()
                thread.join(3)
        self.assertNotIn("error", output)
        result, checkpoint = output["result"]
        self.assertEqual(calls, {1: 2, 2: 2, 3: 2})
        self.assertEqual(result["raw_response"], "Unchanged Python result: 7.")
        self.assertEqual(result["python_metrics"]["counts"],
                         {"model_calls": 2, "http_attempts": 2, "python_calls": 1, "python_failures": 0})
        self.assertEqual([len(slot["attempts"]) for slot in checkpoint["candidates"]], [0, 0, 1])
        self.assertEqual(checkpoint["selection_method"], "sole_candidate")
        self.assertEqual(judge.calls, [])
        self.assertEqual(len(tool.sessions), 3)
        self.assertTrue(all(session["closed"] for session in tool.sessions))
        self.assertEqual(saved[-1], checkpoint)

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

    def test_failed_candidate_uses_two_valid_candidates_without_another_solver_attempt(self):
        run, solver, judge, formatter, *_ = self.solve(solver=Solver(fail_first=True))
        checkpoint = run['answer_selection_results']['md_1_q_1']
        valid = [slot['id'] for slot in checkpoint['candidates'] if slot['attempts'][-1]['status'] == 'ok']
        self.assertEqual(run['status'], 'ok')
        self.assertEqual(len(valid), 2)
        self.assertEqual([len(slot['attempts']) for slot in checkpoint['candidates']], [1, 1, 1])
        self.assertEqual(checkpoint['judge_attempts'][0]['candidate_ids'], valid)
        self.assertIn(checkpoint['selected_candidate'], valid)
        self.assertEqual((len(solver.calls), len(judge.calls), len(formatter.calls)), (12, 4, 4))

    def legacy_incomplete_parent(self, successful_ids, *, python=False):
        """Build a valid pre-fallback snapshot entirely from invented requests."""
        from eth_harness.markdown_subquestion_runs import _pending_format, _refresh
        qid = 'md_1_q_3'  # Independent leaf: recovery must not solve any descendants.

        class FailingGroupSolver(Solver):
            def complete(self, messages, max_tokens=None):
                if data(messages)['question_id'] == qid:
                    with self.lock:
                        self.calls.append(deepcopy(messages))
                    raise ClientError('Synthetic unavailable')
                return super().complete(messages, max_tokens=max_tokens)

        failed_client = PythonSolver(failures={qid}) if python else FailingGroupSolver()
        parent, *_ = self.solve(solver=failed_client, python=python)
        successful, *_ = self.solve(python=python)
        checkpoint = parent['answer_selection_results'][qid]
        complete = successful['answer_selection_results'][qid]
        self.assertEqual(checkpoint['input_sha256'], complete['input_sha256'])
        for candidate_id in successful_ids:
            checkpoint['candidates'][candidate_id - 1] = deepcopy(complete['candidates'][candidate_id - 1])
        self.assertEqual(checkpoint['judge_attempts'], [])
        self.assertIsNone(checkpoint['selected_candidate'])
        self.assertNotIn('selection_method', checkpoint)
        question = next(question for question in parent['subquestion_plan']['questions'] if question['id'] == qid)
        results = {result['question_id']: result for result in parent['markdown_results']}
        results[qid] = _pending_format(question, outcome_request(checkpoint), [])
        _refresh(parent, results, self.store)
        validate_subquestion_run(parent)
        self.store._write(parent)
        return self.store.run(parent['id']), qid

    def test_legacy_incomplete_selection_reuses_one_or_two_valid_candidates_after_reload(self):
        for python in (False, True):
            for successful_ids in ([3], [1, 3]):
                with self.subTest(python=python, successful_ids=successful_ids):
                    parent, qid = self.legacy_incomplete_parent(successful_ids, python=python)
                    previous = deepcopy(parent['answer_selection_results'][qid])
                    transport = PythonSolver() if python else Solver()
                    transport.temperature = 0.7
                    tool, events = Tool(), []
                    client = make_python_exam_client(transport, tool, events.append) if python else transport
                    judge, formatter = Judge(), Formatter()
                    child = self.store.run(self.store.retry_run(parent['id'], client, question_id=qid,
                        formatter_client=formatter, judge_client=judge))
                    checkpoint = child['answer_selection_results'][qid]
                    result = next(result for result in child['markdown_results'] if result['question_id'] == qid)
                    selected = previous['candidates'][checkpoint['selected_candidate'] - 1]['attempts'][-1]
                    expected_judge_calls = int(len(successful_ids) == 2)
                    self.assertEqual(child['status'], 'ok')
                    self.assertEqual(transport.calls, [])
                    self.assertEqual(tool.sessions, [])
                    self.assertEqual(events, [])
                    self.assertEqual(len(judge.calls), expected_judge_calls)
                    self.assertEqual(len(formatter.calls), 1)
                    self.assertEqual(child['formatter_model'], DEFAULT_FORMATTER_MODEL)
                    self.assertEqual(child['answer_formatting_policy'], parent['answer_formatting_policy'])
                    self.assertEqual(checkpoint['candidates'], previous['candidates'])
                    self.assertEqual(result['solver_request'], selected)
                    self.assertEqual(result['answers'][0]['answer'], selected['raw_response'])
                    self.assertEqual(len(new_checkpoint_requests(checkpoint, previous)), expected_judge_calls)
                    self.assertEqual(child['api_calls'] - parent['api_calls'], expected_judge_calls + 1)
                    if expected_judge_calls:
                        self.assertEqual(checkpoint['judge_attempts'][0]['candidate_ids'], successful_ids)
                        payload = json.loads(judge.calls[0][1]['content'][-1]['text'])
                        self.assertEqual([candidate['id'] for candidate in payload['candidates']], successful_ids)
                    else:
                        self.assertEqual(checkpoint['selection_method'], 'sole_candidate')
                        self.assertEqual(checkpoint['judge_attempts'], [])
                    if python:
                        self.assertEqual(child['python_counts'], parent['python_counts'])
                    counts = run_selection_summary(child)
                    self.assertEqual(counts['candidate_attempts'], 12)
                    self.assertEqual(counts['successful_candidates'], 9 + len(successful_ids))
                    self.assertEqual(counts['selected_groups'], 4)
                    self.assertEqual([result for result in child['markdown_results'] if result['question_id'] != qid],
                                     [result for result in parent['markdown_results'] if result['question_id'] != qid])
                    validate_subquestion_run(child)
                    self.assertEqual(self.store.run(child['id']), child)
                    self.assertEqual(self.store.run(parent['id']), parent)

    def test_parallel_python_candidates_keep_separate_live_sessions_and_counters(self):
        class SessionTool:
            def __init__(self):
                self.sessions, self.codes = [], []
                self.lock, self.first_group = threading.Lock(), threading.Barrier(3)
                self.active = self.maximum = 0

            def execute(self, code):
                raise AssertionError('Each candidate must use its own persistent session')

            @contextmanager
            def session(self):
                with self.lock:
                    state = {'id': len(self.sessions) + 1, 'closed': False, 'codes': []}
                    self.sessions.append(state)
                    self.active += 1
                    self.maximum = max(self.maximum, self.active)
                owner = self
                class Session:
                    def execute(self, code):
                        self_state = state
                        with owner.lock:
                            self_state['codes'].append(code)
                            owner.codes.append((self_state['id'], code))
                        if self_state['id'] <= 3:
                            owner.first_group.wait(timeout=3)
                        return {'status': 'ok', 'stdout': 'PYTHON_OUTPUT_ONLY: 7\n', 'stderr': '',
                                'elapsed_seconds': .001, 'truncated': False}
                try:
                    yield Session()
                finally:
                    with self.lock:
                        state['closed'] = True
                        self.active -= 1

        tool = SessionTool()
        run, _, _, _, _, events = self.solve(python=True, python_tool=tool)
        self.assertEqual(run['status'], 'ok')
        self.assertEqual(tool.maximum, 3)
        self.assertEqual(len(tool.sessions), 12)
        self.assertTrue(all(state['closed'] and len(state['codes']) == 1 for state in tool.sessions))
        finished = {event['question_id']: event for event in events if event['stage'] == 'finished'}
        self.assertEqual(len(finished), 12)
        self.assertTrue(all(event['model_calls'] == 2 and event['http_attempts'] == 2
                            and event['python_calls'] == 1 for event in finished.values()))
        self.assertEqual(run['python_counts'], {'model_calls': 24, 'http_attempts': 24,
                                                'python_calls': 12, 'python_failures': 0})

    def test_faster_candidates_checkpoint_before_slow_candidate_and_before_judge(self):
        from eth_harness import markdown_subquestion_runs as runner
        original_request, original_write = runner._solve_request, self.store._write
        entered = {index: threading.Event() for index in (1, 2, 3)}
        release = {index: threading.Event() for index in (1, 2, 3)}
        saved = {index: threading.Event() for index in (1, 2, 3)}
        snapshots, errors, finished = [], [], []
        writer_threads = set()
        judge, formatter = Judge(), Formatter()

        def solve(client, record, question, context, *, observer_id=None):
            if question['id'] == 'md_1_q_1':
                index = int(observer_id.rsplit(':', 1)[1])
                entered[index].set()
                if not release[index].wait(5):
                    raise AssertionError('Synthetic candidate was not released')
            return original_request(client, record, question, context, observer_id=observer_id)

        def write(record):
            original_write(record)
            writer_threads.add(threading.get_ident())
            state = record.get('answer_selection_results', {}).get('md_1_q_1')
            if state is not None:
                snapshots.append(deepcopy(state))
                for slot in state['candidates']:
                    if slot['attempts']:
                        saved[slot['id']].set()

        def work():
            try:
                with patch.object(runner, '_solve_request', side_effect=solve), \
                        patch.object(self.store, '_write', side_effect=write):
                    finished.append(self.solve(judge=judge, formatter=formatter, concurrency=1)[0])
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        try:
            for event in entered.values():
                self.assertTrue(event.wait(3), 'All three candidates must overlap before any is released')
            release[3].set()
            self.assertTrue(saved[3].wait(3))
            self.assertFalse(saved[1].is_set())
            self.assertFalse(saved[2].is_set())
            self.assertEqual(judge.calls, [])
            self.assertEqual(formatter.calls, [])
            release[2].set()
            self.assertTrue(saved[2].wait(3))
            self.assertFalse(saved[1].is_set())
            self.assertEqual(judge.calls, [])
            self.assertEqual(formatter.calls, [])
        finally:
            for event in release.values():
                event.set()
            thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(finished[0]['status'], 'ok')
        self.assertEqual(len(writer_threads), 1, 'Only the run coordinator may persist checkpoints')
        states = [[len(slot['attempts']) for slot in state['candidates']] for state in snapshots]
        self.assertIn([0, 0, 1], states)
        self.assertIn([0, 1, 1], states)
        self.assertIn([1, 1, 1], states)

    def test_formatter_retry_does_not_repeat_judge_or_candidates(self):
        parent, *_ = self.solve(formatter=Formatter(failures={'md_1_q_1'}))
        solver, judge = Solver(), Judge()
        child = self.store.run(self.store.retry_run(parent['id'], solver, question_id='md_1_q_1',
                              formatter_client=Formatter(), judge_client=judge))
        self.assertEqual(child['answer_selection_results']['md_1_q_1'], parent['answer_selection_results']['md_1_q_1'])
        self.assertEqual(len([x for x in solver.calls if data(x)['question_id'] == 'md_1_q_1']), 0)
        self.assertTrue(next(x for x in child['markdown_results'] if x['question_id']=='md_1_q_1')['solver_reused'])

    def test_unstarted_formatter_resumes_selected_python_text_without_solver_or_judge_calls(self):
        from eth_harness.markdown_subquestion_runs import _pending_format, _refresh
        from eth_harness.solver_retry_policy import continuous_retry_candidates
        parent, *_ = self.solve(python=True)
        qid = 'md_1_q_3'  # An independent leaf; unrelated saved answers stay exact.
        question = next(question for question in parent['subquestion_plan']['questions'] if question['id'] == qid)
        results = {result['question_id']: result for result in parent['markdown_results']}
        results[qid] = _pending_format(question, outcome_request(parent['answer_selection_results'][qid]), [])
        parent.update(status='truncated', error='Synthetic unfinished formatter')
        _refresh(parent, results, self.store)
        self.store._write(parent)
        parent = self.store.run(parent['id'])
        candidate = next(row for row in continuous_retry_candidates(parent) if row['question_id'] == qid)
        self.assertEqual((candidate['eligible'], candidate['code']), (True, 'saved_formatter'))
        solver, judge, formatter = PythonSolver(), Judge(), Formatter()
        solver.temperature = .7
        client = make_python_exam_client(solver, Tool())
        child = self.store.run(self.store.retry_run(parent['id'], client, question_id=qid,
                              formatter_client=formatter, judge_client=judge))
        self.assertEqual(solver.calls, [])
        self.assertEqual(judge.calls, [])
        self.assertEqual(len(formatter.calls), 1)
        self.assertEqual(child['answer_selection_results'], parent['answer_selection_results'])
        self.assertEqual(child['python_counts'], parent['python_counts'])
        self.assertEqual(child['status'], 'ok')
        self.assertEqual([row for row in child['markdown_results'] if row['question_id'] != qid],
                         [row for row in parent['markdown_results'] if row['question_id'] != qid])
        self.assertEqual(self.store.run(parent['id']), parent)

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
        self.assertEqual(len([call for call in solver.calls if data(call)['question_id']==qid]), 0)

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
