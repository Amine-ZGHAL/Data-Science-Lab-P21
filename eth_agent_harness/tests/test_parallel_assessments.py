"""Concurrent assessment checks use invented inputs and temporary storage only."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import threading
import unittest

from eth_harness.assessment_store import AssessmentStore
from eth_harness.client import Completion
from eth_harness.grading_contracts import (FAILURE_REASON, FAILURE_REVIEW_REASON,
                                          grading_mode)
from eth_harness.grading_pipeline import MajorityGradingPipeline
from eth_harness.request_limiter import RateLimitedClient, RequestLimiter
from eth_harness.storage import HarnessError
from test_assessment_store import invented_run
from test_request_limiter import VirtualClock


def run_with_answers(count=6):
    run = invented_run()
    run["exam_markdown"] = "Invented arithmetic questions for concurrent assessment."
    run["answers"] = [{"id": str(index), "problem": str(index), "subproblem": "",
                       "answer": f"Invented answer {index}.", "selected_option": None}
                      for index in range(1, count + 1)]
    return run


def answer_materials(count=6, *, mode="rubric"):
    return [{"answer_id": str(index), "question": f"Invented question {index}.",
             "reference_solution": f"Invented solution {index}." if mode == "solution" else "",
             "rubric": ([{"id": "correct", "description": "Correct invented result.", "max_points": 1}]
                        if mode == "rubric" else [])}
            for index in range(1, count + 1)]


def successful_result(case, reference=None):
    mode = grading_mode(case)
    rubric = case["rubric"]
    return {"question_id": case["question_id"], "mode": mode,
            "status": "needs_review" if mode == "reference_free" else "graded",
            "points": sum(item["max_points"] for item in rubric) if rubric else None,
            "max_points": sum(item["max_points"] for item in rubric) if rubric else None,
            "scores": [{"criterion_id": item["id"], "points": item["max_points"],
                        "reason": "The invented arithmetic is correct."} for item in rubric],
            "verdict": "correct", "reason": "The invented arithmetic is correct.",
            "review_required": True, "review_reason": "Provisional grade; review is available.",
            "reference_solution": (reference or "Invented independent reference."
                                   if mode == "reference_free" else case["reference_solution"]),
            "reference_reused": reference is not None,
            "usage": {"input_tokens": 20, "output_tokens": 10},
            "api_calls": 2 if mode == "reference_free" and reference is None else 1,
            "latency_seconds": 0.1}


class ControlledPipeline:
    class Client:
        model = "invented-parallel-grader"

    client = Client()
    budget = None

    def __init__(self, count=6, *, blocked=False, failed=(), invalid=(), frozen_failure=()):
        self.monitor = threading.Condition()
        self.calls = []
        self.active = 0
        self.max_active = 0
        self.failed, self.invalid = set(failed), set(invalid)
        self.frozen_failure = set(frozen_failure)
        self.release = {str(index): threading.Event() for index in range(1, count + 1)}
        if not blocked:
            self.release_all()

    def release_all(self):
        for event in self.release.values():
            event.set()

    def await_calls(self, *identifiers):
        with self.monitor:
            reached = self.monitor.wait_for(
                lambda: set(identifiers) <= {item["case"]["question_id"] for item in self.calls},
                timeout=5,
            )
            if not reached:
                raise AssertionError("Concurrent grading workers did not reach the expected answers.")

    def grade(self, case, *, generated_reference=None):
        identifier = case["question_id"]
        with self.monitor:
            self.calls.append({"case": deepcopy(case), "reference": generated_reference})
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.monitor.notify_all()
        try:
            if not self.release[identifier].wait(8):
                raise AssertionError("Synthetic grader was not released.")
            if identifier in self.failed:
                raise RuntimeError("PRIVATE_SYNTHETIC_PROVIDER_EXCEPTION")
            if identifier in self.invalid:
                return {"invalid": "PRIVATE_SYNTHETIC_INVALID_RESULT"}
            result = successful_result(case, generated_reference)
            if identifier in self.frozen_failure:
                result.update(status="failed", points=None, max_points=None, scores=[],
                              verdict="unassessable", reason=FAILURE_REASON,
                              review_reason=FAILURE_REVIEW_REASON)
            # A worker receives a detached case and cannot alter the frozen input.
            case["answer"]["text"] = "Synthetic worker-local mutation."
            return result
        finally:
            with self.monitor:
                self.active -= 1
                self.monitor.notify_all()


class ObservedStore(AssessmentStore):
    def __init__(self, root):
        super().__init__(root)
        self.monitor = threading.Condition()
        self.checkpoints = []
        self.writer_threads = set()

    def _write(self, record):
        super()._write(record)
        # Reload every checkpoint through the real schema/hash validator.
        checkpoint = self.get(record["id"])
        if checkpoint != record:
            raise AssertionError("A checkpoint changed after its persisted round-trip.")
        with self.monitor:
            self.writer_threads.add(threading.get_ident())
            self.checkpoints.append(checkpoint)
            self.monitor.notify_all()

    def await_checkpoint(self, predicate):
        with self.monitor:
            if not self.monitor.wait_for(lambda: any(predicate(item) for item in self.checkpoints), timeout=5):
                raise AssertionError("The expected grading checkpoint was not saved.")


class ParallelAssessmentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = ObservedStore(Path(temporary.name).resolve())

    def start(self, function, pipeline):
        outcome = {}

        def coordinate():
            outcome["thread"] = threading.get_ident()
            try:
                outcome["record"] = function()
            except BaseException as error:
                outcome["error"] = error

        thread = threading.Thread(target=coordinate, name="synthetic-assessment-coordinator")
        thread.start()

        def cleanup():
            pipeline.release_all()
            thread.join(10)

        self.addCleanup(cleanup)
        return thread, outcome

    def finish(self, thread, outcome):
        thread.join(10)
        self.assertFalse(thread.is_alive(), "Synthetic assessment did not finish.")
        if "error" in outcome:
            raise outcome["error"]
        return outcome["record"]

    def test_four_answers_overlap_refill_without_waiting_and_checkpoint_in_case_order(self):
        run, materials = run_with_answers(), answer_materials()
        original_run, original_materials = deepcopy(run), deepcopy(materials)
        pipeline = ControlledPipeline(blocked=True)
        thread, outcome = self.start(lambda: self.store.assess(run, materials, pipeline), pipeline)
        pipeline.await_calls("1", "2", "3", "4")
        self.assertEqual({item["case"]["question_id"] for item in pipeline.calls}, {"1", "2", "3", "4"})
        self.assertEqual(pipeline.max_active, 4)

        # Finishing the second answer must save a valid gap and immediately start
        # the fifth, even while the first answer remains blocked.
        pipeline.release["2"].set()
        pipeline.await_calls("5")
        self.store.await_checkpoint(lambda item: [result["question_id"] for result in item["results"]] == ["2"])
        pipeline.release["3"].set()
        pipeline.await_calls("6")
        self.assertFalse(pipeline.release["1"].is_set())
        self.assertLessEqual(pipeline.max_active, 4)
        pipeline.release_all()
        result = self.finish(thread, outcome)

        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["answer_concurrency"], 4)
        self.assertEqual([item["question_id"] for item in result["results"]], list("123456"))
        self.assertEqual(Counter(item["case"]["question_id"] for item in pipeline.calls), Counter("123456"))
        self.assertEqual(self.store.writer_threads, {outcome["thread"]})
        self.assertEqual(run, original_run)
        self.assertEqual(materials, original_materials)
        self.assertTrue(all(case["answer"]["text"] != "Synthetic worker-local mutation."
                            for case in result["cases"]))

    def test_failed_and_invalid_answers_are_isolated_without_automatic_retries(self):
        pipeline = ControlledPipeline(failed={"2"}, invalid={"4"})
        record = self.store.assess(run_with_answers(), answer_materials(), pipeline)
        self.assertEqual(record["status"], "partial")
        self.assertEqual(record["summary"], {"completed": 4, "failed": 2, "total": 6,
                                              "scored_count": 4, "points": 4, "max_points": 4})
        self.assertEqual([item["question_id"] for item in record["results"]], list("123456"))
        self.assertEqual([item["question_id"] for item in record["results"] if item["status"] == "failed"], ["2", "4"])
        self.assertEqual(Counter(item["case"]["question_id"] for item in pipeline.calls), Counter("123456"))
        self.assertNotIn("PRIVATE_SYNTHETIC", json.dumps(record))
        self.assertEqual(self.store.get(record["id"]), record)

    def test_retry_preserves_completed_results_and_reuses_frozen_reference(self):
        first = self.store.assess(run_with_answers(2), answer_materials(2, mode="reference_free"),
                                  ControlledPipeline(2, frozen_failure={"2"}))
        original = deepcopy(first)
        pipeline = ControlledPipeline(2)
        retried = self.store.retry(first["id"], pipeline)
        self.assertEqual([item["case"]["question_id"] for item in pipeline.calls], ["2"])
        self.assertEqual(pipeline.calls[0]["reference"], first["results"][1]["reference_solution"])
        self.assertEqual(retried["answer_concurrency"], 1)
        self.assertEqual(retried["results"][0], first["results"][0])
        self.assertTrue(retried["results"][1]["reference_reused"])
        self.assertEqual(retried["status"], "complete")
        self.assertEqual(retried["parent_id"], first["id"])
        self.assertEqual(self.store.get(first["id"]), original)

    def test_explicit_sequential_mode_and_historical_records_remain_readable(self):
        pipeline = ControlledPipeline(2)
        record = self.store.assess(run_with_answers(2), answer_materials(2), pipeline, concurrency=1)
        self.assertEqual(record["answer_concurrency"], 1)
        self.assertEqual([item["case"]["question_id"] for item in pipeline.calls], ["1", "2"])
        record.pop("answer_concurrency")
        self.store._write(record)
        self.assertEqual(self.store.get(record["id"]), record)

    def test_invalid_concurrency_is_rejected_before_grading_or_initial_write(self):
        for value in (0, -1, 5, True, 1.5, "4", None):
            pipeline = ControlledPipeline(1)
            with self.subTest(concurrency=value), self.assertRaises(HarnessError):
                self.store.assess(run_with_answers(1), answer_materials(1), pipeline, concurrency=value)
            self.assertEqual(pipeline.calls, [])
            self.assertEqual(self.store.checkpoints, [])
        failed = self.store.assess(run_with_answers(1), answer_materials(1), ControlledPipeline(1, failed={"1"}))
        checkpoints = len(self.store.checkpoints)
        for value in (0, 5, True):
            pipeline = ControlledPipeline(1)
            with self.subTest(retry_concurrency=value), self.assertRaises(HarnessError):
                self.store.retry(failed["id"], pipeline, concurrency=value)
            self.assertEqual(pipeline.calls, [])
            self.assertEqual(len(self.store.checkpoints), checkpoints)

    def test_parallel_answers_and_votes_share_ten_request_starts_per_minute(self):
        class Clock(VirtualClock):
            def wait(self, condition, timeout):
                with self.monitor:
                    self.condition = condition
                    self.waited.add(threading.get_ident())
                    self.monitor.notify_all()
                condition.wait()

        clock = Clock()
        limiter = RequestLimiter(clock=clock, wait=clock.wait, spacing_seconds=0)

        class Client:
            model = "invented-parallel-grader"

            def __init__(self):
                self.monitor = threading.Condition()
                self.starts = []

            def complete(self, messages, max_tokens=None):
                with self.monitor:
                    self.starts.append((clock(), max_tokens))
                    self.monitor.notify_all()
                return Completion(json.dumps({"verdict": "correct", "reason": "Invented work is correct.",
                                              "review_required": False, "review_reason": ""}), 20, 10, "stop")

            def await_starts(self, count):
                with self.monitor:
                    if not self.monitor.wait_for(lambda: len(self.starts) >= count, timeout=5):
                        raise AssertionError("Synthetic votes did not reach the request budget.")

        source = Client()
        pipeline = MajorityGradingPipeline(RateLimitedClient(source, limiter))
        # start() only uses release_all for cleanup; this assessment uses virtual
        # time instead of manually blocked answer workers.
        class Cleanup:
            @staticmethod
            def release_all():
                for _ in range(3):
                    clock.advance(60)

        thread, outcome = self.start(
            lambda: self.store.assess(run_with_answers(), answer_materials(mode="solution"), pipeline), Cleanup())
        try:
            source.await_starts(10)
            clock.await_waiters(2)
            self.assertGreaterEqual(limiter.snapshot()["waiting"], 2)
            self.assertEqual(Counter(moment for moment, _ in source.starts), {0.0: 10})
            clock.advance(60)
            record = self.finish(thread, outcome)
            self.assertEqual(record["status"], "complete")
            self.assertEqual(Counter(moment for moment, _ in source.starts), {0.0: 10, 60.0: 8})
            self.assertTrue(all(budget is None for _, budget in source.starts))
            self.assertEqual([item["api_calls"] for item in record["results"]], [3] * 6)
            self.assertEqual([item["question_id"] for item in record["results"]], list("123456"))
            self.assertEqual(limiter.snapshot()["waiting"], 0)
        finally:
            Cleanup.release_all()


if __name__ == "__main__":
    unittest.main()
