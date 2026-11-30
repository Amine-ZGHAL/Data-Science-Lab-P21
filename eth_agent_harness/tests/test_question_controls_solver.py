"""Synthetic in-place controls preserve independent work and solver checkpoints."""
from collections import Counter
from copy import deepcopy
import json
import threading
import time
import unittest
from unittest.mock import patch

from eth_harness.answer_selection import validate_selection_config
from eth_harness.client import Completion
from eth_harness.markdown_subquestion_runs import run_subquestions, validate_subquestion_run
from eth_harness.python_exam import DEFAULT_SETTINGS, make_python_exam_client
from eth_harness.python_solver import PYTHON_SOLVER_POLICY, QWEN_SOLVER_MODEL
from eth_harness.question_controls import (QuestionControls, check_cancelled,
                                           job_scope, register_cancel)
from eth_harness.request_limiter import RateLimitedClient, RequestLimiter
from test_answer_selection_integration import Judge
from test_markdown_numbered_group_runs import NumberedStructurer, numbered_exam
from test_markdown_subquestion_runs import data
import test_markdown_subquestion_runs as legacy
from test_python_exam import Formatter, Solver as PythonSolver, Tool


TARGET = "md_1_q_1"
CONFIG = validate_selection_config({"policy": "three-solver-judge-v1", "candidate_count": 3})


class BlockingCall:
    """A cancellable offline transport; it never makes an external request."""
    def __init__(self):
        self.entered, self.cancelled, self.release = (threading.Event() for _ in range(3))

    def wait(self):
        def cancelled():
            self.cancelled.set()
            self.release.set()
        with register_cancel(cancelled):
            self.entered.set()
            if not self.release.wait(5):
                raise AssertionError("Synthetic control test did not release the request")
            check_cancelled()


class Solver:
    model = QWEN_SOLVER_MODEL
    temperature = 0.7

    def __init__(self, *, block_at=1):
        self.block_at, self.block = block_at, BlockingCall()
        self.physical, self.successes = Counter(), Counter()
        self.independent_finished = threading.Event()
        self.lock = threading.Lock()

    def complete(self, messages, max_tokens=None):
        payload = data(messages)
        qid = payload["question_id"]
        with self.lock:
            self.physical[qid] += 1
            physical = self.physical[qid]
        if qid == TARGET and physical == self.block_at:
            self.block.wait()
        with self.lock:
            self.successes[qid] += 1
            candidate = self.successes[qid]
        text = "\n".join(f"CANDIDATE_{candidate}_{qid}_{label}" for label in payload["answer_labels"])
        if qid == "md_1_q_3":
            self.independent_finished.set()
        return Completion(text, 8, 5, "stop")


class BlockingFormatter(Formatter):
    def __init__(self):
        super().__init__()
        self.block, self.physical = BlockingCall(), Counter()

    def complete(self, messages, max_tokens=None):
        payload = json.loads(messages[1]["content"])
        qid = payload["expected_answers"][0]["id"].rsplit("_part_", 1)[0]
        self.physical[qid] += 1
        if qid == TARGET and self.physical[qid] == 1:
            self.block.wait()
        return super().complete(messages, max_tokens)


class QuestionControlsSolverTests(unittest.TestCase):
    setUp = legacy.MarkdownSubquestionRunTests.setUp
    record = legacy.MarkdownSubquestionRunTests.record

    def start(self, solver, *, selection=False, formatter=None, judge=None, python_tool=None, concurrency=2):
        markdown, whole, targets = numbered_exam(1)
        record = self.record(markdown)
        record["model"] = QWEN_SOLVER_MODEL
        if selection:
            record.update(answer_selection=deepcopy(CONFIG), answer_selection_results={})
        registry = QuestionControls()
        limiter = RequestLimiter(requests_per_minute=1000, spacing_seconds=0)
        client = RateLimitedClient(solver, limiter)
        if python_tool:
            record.update(solver_pipeline="qwen_python", python_settings=dict(DEFAULT_SETTINGS),
                          python_policy=PYTHON_SOLVER_POLICY,
                          python_counts={key: 0 for key in ("model_calls", "http_attempts", "python_calls", "python_failures")})
            client = make_python_exam_client(client, python_tool=python_tool)
        formatter = formatter or Formatter()
        judge = (judge or Judge()) if selection else None
        errors = []

        def work():
            try:
                with job_scope(registry, "test-job"):
                    run_subquestions(self.store, record, client, NumberedStructurer(whole, targets),
                        numbered_groups=True, formatter_client=RateLimitedClient(formatter, limiter),
                        judge_client=RateLimitedClient(judge, limiter) if judge else None,
                        concurrency=concurrency)
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=work, daemon=True)
        thread.start()

        def cleanup():
            for item in registry.snapshot("test-job"):
                try:
                    registry.action("test-job", item["control_id"], "restart", item["revision"])
                except Exception:
                    pass
            for value in (solver, formatter, judge):
                if hasattr(value, "block"):
                    value.block.release.set()
            if python_tool and hasattr(python_tool, "release"):
                python_tool.release.set()
            thread.join(5)
        self.addCleanup(cleanup)
        return record, registry, thread, errors, formatter, judge

    def target(self, registry, *, phase="solving", state=None):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            for item in registry.snapshot("test-job"):
                if (item["question_id"] == TARGET and item["phase"] == phase
                        and (state is None or item["state"] == state)):
                    return item
            time.sleep(0.005)
        self.fail(f"Synthetic target did not reach {phase}/{state}")

    def act(self, registry, action, *, phase="solving"):
        item = self.target(registry, phase=phase)
        registry.action("test-job", item["control_id"], action, item["revision"])

    def finish(self, record, thread, errors):
        thread.join(5)
        self.assertFalse(thread.is_alive(), "Question control deadlocked its coordinator")
        self.assertEqual(errors, [])
        saved = self.store.run(record["id"])
        validate_subquestion_run(saved)
        self.assertEqual(saved["status"], "ok")
        return saved

    def test_stopping_one_group_does_not_stop_an_independent_group(self):
        solver = Solver()
        record, registry, thread, errors, _, _ = self.start(solver)
        self.assertTrue(solver.block.entered.wait(3))
        self.act(registry, "stop")
        self.assertTrue(solver.block.cancelled.wait(3))
        stopped = self.target(registry, state="stopped")
        self.assertEqual(stopped["interrupted_calls"], 1)
        self.assertTrue(solver.independent_finished.wait(3))
        self.assertEqual(solver.physical[TARGET], 1)
        self.act(registry, "restart")
        saved = self.finish(record, thread, errors)
        self.assertEqual(solver.physical[TARGET], 2)
        self.assertEqual(solver.successes, Counter({f"md_1_q_{index}": 1 for index in range(1, 5)}))
        self.assertEqual(saved["api_calls"], 10)  # Two preparation, four solver and four formatter calls.

    def test_restart_keeps_saved_candidate_without_resending_cancelled_peers(self):
        class ParallelSolver(Solver):
            def __init__(self):
                super().__init__()
                self.blocks = [BlockingCall() for _ in range(3)]

            def complete(self, messages, max_tokens=None):
                payload = data(messages)
                qid = payload['question_id']
                with self.lock:
                    self.physical[qid] += 1
                    physical = self.physical[qid]
                if qid == TARGET and physical <= 3:
                    self.blocks[physical - 1].wait()
                with self.lock:
                    self.successes[qid] += 1
                if qid == 'md_1_q_3':
                    self.independent_finished.set()
                text = '\n'.join(f'CANDIDATE_{physical}_{qid}_{label}' for label in payload['answer_labels'])
                return Completion(text, 8, 5, 'stop')

        solver = ParallelSolver()
        first_saved = threading.Event()
        original_write = self.store._write
        retained = []

        def write(record):
            original_write(record)
            checkpoint = record.get('answer_selection_results', {}).get(TARGET)
            if checkpoint and not first_saved.is_set():
                ready = [slot for slot in checkpoint['candidates'] if slot['attempts']]
                if ready:
                    retained.append(deepcopy(ready[0]))
                    first_saved.set()

        with patch.object(self.store, '_write', side_effect=write):
            record, registry, thread, errors, _, judge = self.start(solver, selection=True)
            self.addCleanup(lambda: [block.release.set() for block in solver.blocks])
            for block in solver.blocks:
                self.assertTrue(block.entered.wait(3), 'The three candidate requests must overlap')
            solver.blocks[0].release.set()
            self.assertTrue(first_saved.wait(3), 'The first completed candidate must be saved while its peers run')
            prior = retained[0]
            self.assertEqual(len(prior['attempts']), 1)
            self.act(registry, 'stop')
            stopped = self.target(registry, state='stopped')
            self.assertEqual(stopped['interrupted_calls'], 2)
            self.assertTrue(all(block.cancelled.is_set() for block in solver.blocks[1:]))
            self.assertFalse(solver.blocks[0].cancelled.is_set())
            self.assertEqual(solver.physical[TARGET], 3)
            self.assertTrue(solver.independent_finished.wait(3))
            self.act(registry, 'restart')
            saved = self.finish(record, thread, errors)
        checkpoint = saved['answer_selection_results'][TARGET]
        self.assertEqual(checkpoint['candidates'][prior['id'] - 1], prior)
        self.assertEqual([len(slot["attempts"]) for slot in checkpoint["candidates"]], [1, 0, 0])
        self.assertEqual(checkpoint["selection_method"], "sole_candidate")
        self.assertEqual(checkpoint["selected_candidate"], prior["id"])
        self.assertEqual(solver.physical[TARGET], 3)
        self.assertEqual(solver.successes[TARGET], 1)
        self.assertEqual(len(judge.calls), 3)
        self.assertEqual(saved["api_calls"], 19)

    def test_formatter_control_preserves_all_candidates_and_judge(self):
        solver, formatter = Solver(block_at=99), BlockingFormatter()
        record, registry, thread, errors, _, judge = self.start(solver, selection=True, formatter=formatter)
        self.assertTrue(formatter.block.entered.wait(3))
        prior = deepcopy(self.store.run(record["id"])["answer_selection_results"][TARGET])
        self.act(registry, "stop", phase="formatting")
        self.target(registry, phase="formatting", state="stopped")
        self.act(registry, "restart", phase="formatting")
        saved = self.finish(record, thread, errors)
        self.assertEqual(saved["answer_selection_results"][TARGET], prior)
        self.assertEqual(solver.physical[TARGET], 3)
        self.assertEqual(len(judge.calls), 4)
        self.assertEqual(formatter.physical[TARGET], 2)
        self.assertEqual(saved["api_calls"], 22)

    def test_judge_restart_does_not_repeat_any_completed_candidate(self):
        class BlockingJudge(Judge):
            def __init__(self):
                super().__init__()
                self.block = BlockingCall()
                self.physical = 0
            def complete(self, messages, max_tokens=None):
                self.physical += 1
                if self.physical == 1:
                    self.block.wait()
                return super().complete(messages, max_tokens)

        solver, judge = Solver(block_at=99), BlockingJudge()
        record, registry, thread, errors, _, _ = self.start(
            solver, selection=True, judge=judge, concurrency=1)
        self.assertTrue(judge.block.entered.wait(3))
        prior = deepcopy(self.store.run(record["id"])["answer_selection_results"][TARGET]["candidates"])
        self.assertEqual([len(slot["attempts"]) for slot in prior], [1, 1, 1])
        self.act(registry, "restart")
        saved = self.finish(record, thread, errors)
        self.assertEqual(saved["answer_selection_results"][TARGET]["candidates"], prior)
        self.assertEqual(solver.physical[TARGET], 3)
        self.assertEqual(judge.physical, 5)
        self.assertEqual(len(judge.calls), 4)
        self.assertEqual(saved["api_calls"], 22)

    def test_stopping_during_python_finishes_step_without_repeating_it(self):
        class BlockingTool(Tool):
            def __init__(self):
                super().__init__()
                self.entered, self.release, self.finished = (threading.Event() for _ in range(3))
            def execute(self, code):
                if not self.codes:
                    self.entered.set()
                    if not self.release.wait(5):
                        raise AssertionError("Synthetic Python step was not released")
                result = super().execute(code)
                self.finished.set()
                return result

        solver, tool = PythonSolver(), BlockingTool()
        record, registry, thread, errors, _, _ = self.start(solver, python_tool=tool, concurrency=1)
        self.assertTrue(tool.entered.wait(3))
        self.act(registry, "stop")
        self.target(registry, state="stopped")
        tool.release.set()
        self.assertTrue(tool.finished.wait(3))
        self.assertEqual(len(solver.calls), 1)
        self.act(registry, "restart")
        saved = self.finish(record, thread, errors)
        self.assertEqual(len(tool.codes), 4)
        self.assertEqual(len(solver.calls), 8)
        self.assertEqual(saved["python_counts"]["model_calls"], 8)
        self.assertEqual(saved["python_counts"]["python_calls"], 4)


if __name__ == "__main__":
    unittest.main()
