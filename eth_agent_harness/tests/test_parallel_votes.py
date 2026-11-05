"""Event-controlled concurrent grading checks using invented cases and responses."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import threading
import unittest

from eth_harness.grading_contracts import validate_result
from eth_harness.grading_pipeline import MajorityGradingPipeline, _BallotClient
from eth_harness.request_limiter import RateLimitedClient, RequestLimiter
from eth_harness.storage import HarnessError
from test_majority_grading import case, completion, reference, rubric_scores, verdict
from test_request_limiter import VirtualClock


class ControlledVotes:
    """Script responses by voter identity, never by thread arrival order."""

    def __init__(self, *responses, reference_response=None, clock=lambda: 0):
        self.responses = responses or (verdict(), verdict(), verdict())
        self.reference_response = reference() if reference_response is None else reference_response
        self.clock = clock
        self.condition = threading.Condition()
        self.calls = []
        self.entered = set()
        self.active = 0
        self.maximum_active = 0
        self.reference_entered = threading.Event()
        self.release_reference = threading.Event()
        self.release = [threading.Event() for _ in range(3)]
        self.finished = [threading.Event() for _ in range(3)]
        self.finished_order = []

    def await_votes(self, count):
        with self.condition:
            if not self.condition.wait_for(lambda: len(self.entered) >= count, timeout=5):
                raise AssertionError("Synthetic votes did not start concurrently.")

    def release_all(self):
        self.release_reference.set()
        for event in self.release:
            event.set()

    def complete(self, messages, max_tokens=None):
        return self._request(messages, max_tokens, "complete")

    def _request(self, messages, max_tokens, method):
        system = messages[0]["content"]
        index = next((index for index, direction in enumerate(_BallotClient.DIRECTIONS)
                      if system.endswith(direction)), None)
        with self.condition:
            self.calls.append({"index": index, "messages": deepcopy(messages),
                               "budget": max_tokens, "method": method, "started": self.clock()})
            if index is not None:
                self.entered.add(index)
                self.active += 1
                self.maximum_active = max(self.maximum_active, self.active)
            self.condition.notify_all()
        if index is None:
            self.reference_entered.set()
            if not self.release_reference.wait(5):
                raise AssertionError("Synthetic reference was never released.")
            response = self.reference_response
        else:
            if not self.release[index].wait(5):
                raise AssertionError("Synthetic ballot was never released.")
            with self.condition:
                self.active -= 1
                self.finished_order.append(index)
            self.finished[index].set()
            response = self.responses[index]
        if isinstance(response, Exception):
            raise response
        return response


class StreamingVotes(ControlledVotes):
    def complete(self, messages, max_tokens=None):
        raise AssertionError("A streaming-capable grader must preserve complete_json.")

    def complete_json(self, messages, max_tokens=None, *, validate):
        response = self._request(messages, max_tokens, "stream")
        validate(json.loads(response.content))
        return response


class ParallelVotesTests(unittest.TestCase):
    def test_three_votes_overlap_and_reverse_arrival_keeps_median_tie_order(self):
        client = ControlledVotes(rubric_scores(0, 1), rubric_scores(1, 0), rubric_scores(1.5, 0.5))
        source = case("rubric")
        original = deepcopy(source)
        with ThreadPoolExecutor(max_workers=1) as caller:
            future = caller.submit(MajorityGradingPipeline(client).grade, source)
            try:
                client.await_votes(3)
                self.assertEqual(client.maximum_active, 3)
                for index in (2, 1, 0):
                    client.release[index].set()
                    self.assertTrue(client.finished[index].wait(5))
                result = future.result(5)
            finally:
                client.release_all()
        self.assertEqual(client.finished_order, [2, 1, 0])
        ballots = result["voting"]["ballots"]
        self.assertEqual([[score["points"] for score in ballot["scores"]] for ballot in ballots],
                         [[0, 1], [1, 0], [1.5, 0.5]])
        self.assertEqual([score["points"] for score in result["scores"]], [1, 0])
        self.assertEqual(result["usage"], {"input_tokens": 60, "output_tokens": 30})
        self.assertEqual(result["api_calls"], 3)
        self.assertEqual(result["voting"]["concurrency"], 3)
        self.assertEqual(source, original)
        for call in client.calls:
            self.assertIsNone(call["budget"])
            self.assertNotIn("Arithmetic evidence", json.dumps(call["messages"]))

    def test_blind_reference_finishes_once_before_any_vote_starts(self):
        client = ControlledVotes()
        with ThreadPoolExecutor(max_workers=1) as caller:
            future = caller.submit(MajorityGradingPipeline(client).grade, case("reference_free"))
            try:
                self.assertTrue(client.reference_entered.wait(5))
                self.assertEqual(client.entered, set())
                self.assertEqual(len(client.calls), 1)
                payload = json.loads(client.calls[0]["messages"][1]["content"])
                self.assertEqual(set(payload), {"question", "context"})
                self.assertNotIn("WRONG_CANDIDATE", json.dumps(client.calls[0]))
                client.release_reference.set()
                client.await_votes(3)
                self.assertEqual(client.maximum_active, 3)
                client.release_all()
                result = future.result(5)
            finally:
                client.release_all()
        self.assertEqual(result["api_calls"], 4)
        self.assertEqual(result["voting"]["reference_generation"]["status"], "generated")
        self.assertEqual(sum(call["index"] is None for call in client.calls), 1)
        for call in client.calls[1:]:
            payload = json.loads(call["messages"][1]["content"])
            self.assertEqual(payload["reference_solution"], result["reference_solution"])
            self.assertEqual(payload["reference_origin"], "model_generated")

    def test_failed_or_unassessable_reference_does_not_submit_votes(self):
        for response in (RuntimeError("PRIVATE_PROVIDER_ERROR"), completion({"invalid": True}),
                         reference(assessable=False, text="")):
            client = ControlledVotes(reference_response=response)
            client.release_all()
            with self.subTest(response=type(response).__name__):
                result = MajorityGradingPipeline(client).grade(case("reference_free"))
                self.assertEqual(client.entered, set())
                self.assertEqual(len(client.calls), 1)
                self.assertEqual(result["api_calls"], 1)
                self.assertEqual(result["voting"]["ballots"], [])
                self.assertNotIn("concurrency", result["voting"])
                self.assertNotIn("PRIVATE_PROVIDER_ERROR", json.dumps(result))

    def test_one_concurrent_failure_is_isolated_counted_and_never_retried(self):
        client = ControlledVotes(verdict("correct"), RuntimeError("PRIVATE_PROVIDER_ERROR"),
                                 verdict("correct"))
        with ThreadPoolExecutor(max_workers=1) as caller:
            future = caller.submit(MajorityGradingPipeline(client).grade, case())
            try:
                client.await_votes(3)
                client.release_all()
                result = future.result(5)
            finally:
                client.release_all()
        self.assertEqual(result["verdict"], "correct")
        self.assertEqual(result["api_calls"], 3)
        self.assertEqual(len(client.calls), 3)
        self.assertEqual(result["voting"]["ballots"][1]["status"], "failed")
        self.assertEqual(result["usage"], {"input_tokens": None, "output_tokens": None})
        self.assertNotIn("PRIVATE_PROVIDER_ERROR", json.dumps(result))

    def test_streaming_is_preserved_for_three_concurrent_independent_votes(self):
        client = StreamingVotes()
        with ThreadPoolExecutor(max_workers=1) as caller:
            future = caller.submit(MajorityGradingPipeline(client).grade, case("reference_free"),
                                   generated_reference="FROZEN_REFERENCE: five.")
            try:
                client.await_votes(3)
                client.release_all()
                result = future.result(5)
            finally:
                client.release_all()
        self.assertEqual(result["api_calls"], 3)
        self.assertTrue(result["reference_reused"])
        self.assertEqual(result["voting"]["reference_generation"]["status"], "reused")
        self.assertEqual({call["method"] for call in client.calls}, {"stream"})
        self.assertEqual(len({call["messages"][0]["content"] for call in client.calls}), 3)
        self.assertEqual(len({call["messages"][1]["content"] for call in client.calls}), 1)
        self.assertTrue(all(call["budget"] is None for call in client.calls))

    def test_shared_request_gate_waits_before_entering_transport(self):
        clock = VirtualClock()
        limiter = RequestLimiter(2, clock=clock, wait=clock.wait, spacing_seconds=0)
        limiter.acquire()  # A different solver has already used one shared slot.
        source = ControlledVotes(clock=clock)
        source.release_all()
        client = RateLimitedClient(source, limiter)
        with ThreadPoolExecutor(max_workers=1) as caller:
            future = caller.submit(MajorityGradingPipeline(client).grade, case())
            try:
                source.await_votes(1)
                clock.await_waiters(2)
                self.assertEqual(len(source.calls), 1)
                self.assertEqual(limiter.snapshot()["waiting"], 2)
                clock.advance(60)
                result = future.result(5)
            finally:
                clock.advance(60)
                source.release_all()
        self.assertEqual(sorted(call["started"] for call in source.calls), [0, 60, 60])
        self.assertEqual(result["api_calls"], 3)
        self.assertEqual(limiter.snapshot()["waiting"], 0)

    def test_explicit_single_worker_and_strict_concurrency_validation(self):
        client = ControlledVotes()
        with ThreadPoolExecutor(max_workers=1) as caller:
            future = caller.submit(MajorityGradingPipeline(client, vote_concurrency=1).grade, case())
            try:
                for index in range(3):
                    client.await_votes(index + 1)
                    self.assertEqual(client.entered, set(range(index + 1)))
                    client.release[index].set()
                result = future.result(5)
            finally:
                client.release_all()
        self.assertEqual(client.maximum_active, 1)
        self.assertEqual(result["api_calls"], 3)
        self.assertEqual(result["voting"]["concurrency"], 1)
        for invalid in (0, 4, True, 1.0, "3", None):
            with self.subTest(invalid=invalid), self.assertRaises(HarnessError):
                MajorityGradingPipeline(client, vote_concurrency=invalid)

    def test_concurrency_metadata_is_validated_without_rejecting_historical_results(self):
        source = case()
        client = ControlledVotes()
        client.release_all()
        result = MajorityGradingPipeline(client).grade(source)
        self.assertEqual(validate_result(result, source), result)
        legacy = deepcopy(result)
        legacy["voting"].pop("concurrency")
        self.assertEqual(validate_result(legacy, source), legacy)
        for invalid in (0, 4, True, 3.0, "3", None):
            changed = deepcopy(result)
            changed["voting"]["concurrency"] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(HarnessError):
                validate_result(changed, source)


if __name__ == "__main__":
    unittest.main()
