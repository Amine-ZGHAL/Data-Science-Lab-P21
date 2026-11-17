"""Question controls exercise only invented grades, fake calls and temp storage."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

from eth_harness.grading_pipeline import MajorityGradingPipeline, _BallotClient
from eth_harness.question_controls import (QuestionControls, check_cancelled,
                                           job_scope, register_cancel)
from eth_harness.request_limiter import RateLimitedClient, RequestLimiter
from test_majority_grading import verdict
from test_parallel_assessments import ObservedStore, answer_materials, run_with_answers
from test_request_limiter import VirtualClock


class SyntheticVotes:
    model = "invented-controlled-grader"

    def __init__(self, *, block_first_question=False):
        self.block_first_question = block_first_question
        self.monitor = threading.Condition()
        self.calls = []
        self.waits = []

    def complete(self, messages, max_tokens=None):
        data = json.loads(messages[1]["content"])
        question = data["question"].split()[-1].rstrip(".")
        index = next(index for index, direction in enumerate(_BallotClient.DIRECTIONS)
                     if messages[0]["content"].endswith(direction))
        with self.monitor:
            key = (question, index)
            attempt = self.calls.count(key) + 1
            self.calls.append(key)
            self.monitor.notify_all()
        if self.block_first_question and question == "1" and index > 0 and attempt == 1:
            wake = threading.Event()
            with self.monitor:
                self.waits.append(wake)
            with register_cancel(wake.set):
                if not wake.wait(10):
                    raise AssertionError("Synthetic interrupted vote was not released.")
                check_cancelled()
        return verdict("correct", reason="Invented arithmetic is correct.")

    def await_calls(self, predicate):
        with self.monitor:
            if not self.monitor.wait_for(lambda: predicate(self.calls), timeout=5):
                raise AssertionError("Synthetic grading calls did not reach the expected state.")

    def release_all(self):
        with self.monitor:
            for wake in self.waits:
                wake.set()


class QuestionGradingControlTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = ObservedStore(Path(temporary.name).resolve())
        self.controls = QuestionControls()
        self.job_id = "synthetic-grading-job"

    def start(self, client, *, count=2, limiter=None):
        self.run = run_with_answers(count)
        self.original = deepcopy(self.run)
        limiter = limiter or RequestLimiter(requests_per_minute=1000, spacing_seconds=0)
        pipeline = MajorityGradingPipeline(RateLimitedClient(client, limiter))
        result = {}

        def work():
            try:
                with job_scope(self.controls, self.job_id):
                    result["record"] = self.store.assess(
                        self.run, answer_materials(count, mode="solution"), pipeline)
            except BaseException as exc:
                result["error"] = exc

        thread = threading.Thread(target=work, daemon=True)
        thread.start()

        def cleanup():
            for control in self.controls.snapshot(self.job_id):
                if control["state"] in {"stopped", "stopping"}:
                    self.controls.action(self.job_id, control["control_id"], "restart", control["revision"])
            client.release_all()
            thread.join(10)

        self.addCleanup(cleanup)
        return thread, result

    def await_control(self, identifier, predicate=lambda value: True):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            control = next((value for value in self.controls.snapshot(self.job_id)
                            if value["question_id"] == identifier and predicate(value)), None)
            if control is not None:
                return control
            time.sleep(0.005)
        self.fail("The synthetic question control did not reach its expected state.")

    def action(self, control, action):
        return self.controls.action(self.job_id, control["control_id"], action, control["revision"])

    def finish(self, thread, result):
        thread.join(10)
        self.assertFalse(thread.is_alive(), "Synthetic grading did not finish.")
        if "error" in result:
            raise result["error"]
        record = result["record"]
        self.assertEqual(record["status"], "complete")
        self.assertEqual(record["summary"]["failed"], 0)
        self.assertEqual(self.store.get(record["id"]), record)
        self.assertEqual(self.run, self.original)
        return record

    def test_stop_and_restart_preserves_completed_vote_and_other_answer(self):
        client = SyntheticVotes(block_first_question=True)
        thread, result = self.start(client)
        client.await_calls(lambda calls: len(calls) == 6)
        self.store.await_checkpoint(lambda record: [value["question_id"] for value in record["results"]] == ["2"])
        other_answer = deepcopy(self.store.checkpoints[-1]["results"][0])
        control = self.await_control("1", lambda value: value["active_calls"] == 2)
        self.assertEqual(control["phase"], "grading")
        self.assertNotIn("Invented", json.dumps(self.controls.snapshot(self.job_id)))
        self.action(control, "stop")
        paused = self.await_control("1", lambda value: value["state"] == "stopped")
        self.assertEqual(len(client.calls), 6)
        self.assertEqual(paused["interrupted_calls"], 2)
        self.assertTrue(thread.is_alive())
        self.action(paused, "restart")
        record = self.finish(thread, result)
        self.assertEqual(Counter(client.calls), Counter({("1", 0): 1, ("1", 1): 2, ("1", 2): 2,
                                                       ("2", 0): 1, ("2", 1): 1, ("2", 2): 1}))
        self.assertEqual(record["results"][1], other_answer)
        self.assertTrue(all(value["api_calls"] == 3 for value in record["results"]))
        self.assertTrue(all(ballot["status"] == "graded" for value in record["results"]
                            for ballot in value["voting"]["ballots"]))

    def test_votes_waiting_for_pacing_pause_without_a_failed_grade(self):
        client = SyntheticVotes()
        clock = VirtualClock()
        limiter = RequestLimiter(requests_per_minute=1, window_seconds=60, spacing_seconds=0,
                                 clock=clock, wait=clock.wait)
        thread, result = self.start(client, count=1, limiter=limiter)

        def release_pacing():
            # Test-failure cleanup must also release any synthetic FIFO waiter.
            for _ in range(3):
                clock.advance(61)
                time.sleep(0.01)

        self.addCleanup(release_pacing)
        client.await_calls(lambda calls: len(calls) == 1)
        clock.await_waiters(2)
        first = client.calls[0]
        self.action(self.await_control("1"), "stop")
        paused = self.await_control("1", lambda value: value["state"] == "stopped")
        clock.advance(61)
        self.assertEqual(client.calls, [first])
        self.action(paused, "restart")
        client.await_calls(lambda calls: len(calls) == 2)
        clock.advance(61)
        record = self.finish(thread, result)
        self.assertEqual(Counter(client.calls), Counter({("1", index): 1 for index in range(3)}))
        self.assertEqual(record["results"][0]["api_calls"], 3)
        self.assertEqual(record["results"][0]["verdict"], "correct")


if __name__ == "__main__":
    unittest.main()
