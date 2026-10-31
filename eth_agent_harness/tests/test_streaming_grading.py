"""Synthetic streaming-grader integration checks; no transport or private data."""

from copy import deepcopy
import json
import math
import unittest

from eth_harness.client import Completion
from eth_harness.evaluation import grade_rubric
from eth_harness.grading_contracts import validate_result
from eth_harness.grading_pipeline import GradingPipeline, MajorityGradingPipeline
from eth_harness.storage import HarnessError


def case(mode="solution"):
    return {"question_id": "1(a)", "question": "What is 2 + 3?", "context": "Invented arithmetic.",
            "answer": {"text": "CANDIDATE_ONLY: the sum is nine.", "selected_option": "D"},
            "rubric": ([{"id": "calculation", "description": "Calculate five.", "max_points": 2},
                        {"id": "choice", "description": "Select option B.", "max_points": 1}]
                       if mode == "rubric" else []),
            "reference_solution": "The sum is five, option B." if mode != "reference_free" else ""}


def assessment():
    return {"verdict": "incorrect", "reason": "The addition and selected option are wrong.",
            "review_required": False, "review_reason": ""}


def reference():
    return {"reference_solution": "INDEPENDENT_REFERENCE: the sum is five, option B.",
            "assessable": True, "reason": "The operands are provided."}


def rubric_response():
    return {"scores": [{"criterion_id": "calculation", "points": 0, "reason": "Nine is not the sum."},
                       {"criterion_id": "choice", "points": 0, "reason": "The selected option is wrong."}],
            "review_required": False, "review_reason": ""}


def stream_response(payload, *, probes=(), validate_return=True, usage=(None, None), finish="stop"):
    return {"payload": payload, "probes": probes, "validate_return": validate_return,
            "usage": usage, "finish": finish}


class StreamingClient:
    """Exercise the grader's supplied stop validator before returning a response.

    Invalid probes are direct schema checks, not simulated model corrections.
    The transport's fragment parsing and stream closure have separate tests.
    """

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls, self.accepted_invalid, self.validators = [], [], []
        self.complete_calls = 0

    def complete(self, messages, max_tokens=None):
        self.complete_calls += 1
        raise AssertionError("Streaming must not fall back to a second request.")

    def complete_json(self, messages, max_tokens=None, *, validate):
        self.calls.append((deepcopy(messages), max_tokens))
        self.validators.append(validate)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        for probe in response["probes"]:
            try:
                validate(probe)
            except HarnessError:
                pass
            else:
                self.accepted_invalid.append(probe)
        if response["validate_return"]:
            validate(response["payload"])
        return Completion(json.dumps(response["payload"]), *response["usage"], response["finish"])


class LegacyClient:
    def __init__(self, *payloads):
        self.payloads, self.calls = list(payloads), []

    def complete(self, messages, max_tokens=None):
        self.calls.append((deepcopy(messages), max_tokens))
        return Completion(json.dumps(self.payloads.pop(0)), 20, 10, "stop")


def scripted_majority(client, budget=None):
    # These fixtures assign replies by call order to check grading policy.
    # test_parallel_votes exercises the production default with keyed workers.
    return MajorityGradingPipeline(client, budget, vote_concurrency=1)


class StreamingGradingTests(unittest.TestCase):
    def test_every_majority_mode_streams_all_votes_without_caps(self):
        for mode in ("solution", "rubric", "reference_free"):
            payload = rubric_response() if mode == "rubric" else assessment()
            responses = [stream_response(deepcopy(payload)) for _ in range(3)]
            if mode == "reference_free":
                responses.insert(0, stream_response(reference()))
            client = StreamingClient(*responses)
            with self.subTest(mode=mode):
                result = scripted_majority(client).grade(case(mode))
                self.assertEqual(result["verdict"], "incorrect")
                self.assertEqual(result["voting"]["agreement_count"], 3)
                self.assertEqual(result["api_calls"], 4 if mode == "reference_free" else 3)
                self.assertEqual(len(client.calls), result["api_calls"])
                self.assertEqual(client.complete_calls, 0)
                self.assertTrue(all(budget is None for _, budget in client.calls))
                self.assertEqual(result["usage"], {"input_tokens": None, "output_tokens": None})
                self.assertEqual(validate_result(result, case(mode)), result)

    def test_legacy_pipeline_uses_streaming_when_available(self):
        for mode in ("solution", "rubric", "reference_free"):
            payload = rubric_response() if mode == "rubric" else assessment()
            responses = [stream_response(payload, usage=(20, 10))]
            if mode == "reference_free":
                responses.insert(0, stream_response(reference(), usage=(15, 5)))
            client = StreamingClient(*responses)
            with self.subTest(mode=mode):
                result = GradingPipeline(client).grade(case(mode))
                self.assertEqual(result["verdict"], "incorrect")
                self.assertEqual(result["api_calls"], len(responses))
                self.assertEqual(result["usage"], {"input_tokens": 35 if mode == "reference_free" else 20,
                                                   "output_tokens": 15 if mode == "reference_free" else 10})
                self.assertEqual(client.complete_calls, 0)

    def test_solution_stop_validator_requires_complete_valid_assessment(self):
        valid = assessment()
        valid.update(reason="Invented grading evidence. " * 1000,
                     review_reason="Invented review detail. " * 1000)
        probes = [{"verdict": "incorrect"}, [], {**valid, "extra": True}]
        for field, value in [("verdict", "guess"), ("verdict", None), ("reason", ""),
                             ("reason", "bad\x00text"),
                             ("review_required", 0), ("review_reason", None),
                             ("review_reason", "bad\x00text")]:
            probes.append({**valid, field: value})
        probes.extend([{**valid, "review_required": True, "review_reason": ""},
                       {**valid, "verdict": "unassessable", "review_required": False}])
        client = StreamingClient(stream_response(valid, probes=probes))
        result = GradingPipeline(client).grade(case())
        self.assertEqual(result["verdict"], "incorrect")
        self.assertEqual(result["reason"], valid["reason"])
        self.assertEqual(result["review_reason"], valid["review_reason"])
        self.assertEqual(client.accepted_invalid, [])

    def test_reference_stop_validator_checks_meaningful_reference_and_flags(self):
        valid = reference()
        valid.update(reference_solution="Invented independent solution. " * 5000,
                     reason="Invented reference evidence. " * 1000)
        probes = [{"reference_solution": "five"}, [], {**valid, "extra": "unexpected"}]
        for field, value in [("assessable", 1), ("reference_solution", ""),
                             ("reference_solution", "bad\x00text"), ("reason", "")]:
            probes.append({**valid, field: value})
        client = StreamingClient(stream_response(valid, probes=probes),
                                 *(stream_response(assessment()) for _ in range(3)))
        result = scripted_majority(client).grade(case("reference_free"))
        self.assertEqual(client.accepted_invalid, [])
        self.assertEqual(result["verdict"], "incorrect")
        self.assertEqual(result["api_calls"], 4)
        self.assertEqual(result["reference_solution"], valid["reference_solution"])
        self.assertNotIn("CANDIDATE_ONLY", json.dumps(client.calls[0]))
        self.assertEqual(set(json.loads(client.calls[0][0][1]["content"])), {"question", "context"})

    def test_rubric_stop_validator_checks_all_criteria_bounds_and_reasons(self):
        valid = rubric_response()
        valid["scores"][0]["reason"] = "Invented rubric evidence. " * 1000
        valid["review_reason"] = "Invented review detail. " * 1000
        probes = [{"scores": valid["scores"]}, [], {**valid, "extra": "unexpected"},
                  {**valid, "scores": valid["scores"][:1]},
                  {**valid, "scores": valid["scores"] * 2},
                  {**valid, "review_required": True, "review_reason": ""},
                  {**valid, "review_required": 1}]
        for field, value in [("criterion_id", "unknown"), ("points", -1), ("points", 3),
                             ("points", True), ("points", math.nan), ("points", math.inf),
                             ("reason", ""), ("reason", "bad\x00text")]:
            invalid = deepcopy(valid)
            invalid["scores"][0][field] = value
            probes.append(invalid)
        client = StreamingClient(stream_response(valid, probes=probes))
        result = grade_rubric(client, {"_content": [{"type": "text", "text": "Invented question."}]},
                              case("rubric")["answer"], {"rubric": case("rubric")["rubric"]})
        self.assertEqual(result["points"], 0)
        self.assertEqual(result["max_points"], 3)
        self.assertEqual(result["scores"][0]["reason"], valid["scores"][0]["reason"])
        self.assertEqual(result["review_reason"], valid["review_reason"])
        self.assertEqual(client.accepted_invalid, [])
        self.assertEqual(client.complete_calls, 0)

    def test_completed_stream_is_still_validated_at_the_grading_boundary(self):
        for mode, malformed in [("solution", {"verdict": "correct"}),
                                ("rubric", {**rubric_response(), "scores": []}),
                                ("reference_free", {**reference(), "assessable": True, "reference_solution": ""})]:
            client = StreamingClient(stream_response(malformed, validate_return=False))
            with self.subTest(mode=mode):
                result = GradingPipeline(client).grade(case(mode))
                self.assertEqual(result["status"], "failed")
                self.assertEqual(result["api_calls"], 1)
                self.assertIsNone(result["points"])
                self.assertEqual(client.complete_calls, 0)

    def test_stream_failure_does_not_retry_with_nonstreaming_request(self):
        client = StreamingClient(RuntimeError("PRIVATE_PROVIDER_DETAIL"))
        result = GradingPipeline(client).grade(case())
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["api_calls"], 1)
        self.assertEqual(client.complete_calls, 0)
        self.assertEqual(result["usage"], {"input_tokens": None, "output_tokens": None})
        self.assertNotIn("PRIVATE_PROVIDER_DETAIL", json.dumps(result))

    def test_failed_stream_is_one_ballot_and_does_not_cancel_other_votes(self):
        client = StreamingClient(stream_response(assessment()), RuntimeError("stream failed"),
                                 stream_response(assessment()))
        result = scripted_majority(client).grade(case())
        self.assertEqual(result["verdict"], "incorrect")
        self.assertEqual(result["voting"]["agreement_count"], 2)
        self.assertEqual(result["api_calls"], 3)
        self.assertEqual(client.complete_calls, 0)
        self.assertEqual(result["voting"]["ballots"][1]["status"], "failed")

    def test_voter_directions_survive_streaming_wrappers_without_prior_votes(self):
        payloads = [{**assessment(), "reason": f"BALLOT_REASON_{i}"} for i in range(3)]
        client = StreamingClient(*(stream_response(payload) for payload in payloads))
        scripted_majority(client).grade(case())
        self.assertEqual(len({messages[0]["content"] for messages, _ in client.calls}), 3)
        self.assertEqual(len({messages[1]["content"] for messages, _ in client.calls}), 1)
        for messages, _ in client.calls:
            self.assertEqual([message["role"] for message in messages], ["system", "user"])
            self.assertNotIn("BALLOT_REASON_", json.dumps(messages))

    def test_streaming_retry_reuses_reference_with_exactly_three_new_votes(self):
        client = StreamingClient(*(stream_response(assessment(), usage=(10, 5)) for _ in range(3)))
        result = scripted_majority(client).grade(case("reference_free"), generated_reference="FROZEN_REFERENCE: five.")
        self.assertTrue(result["reference_reused"])
        self.assertEqual(result["api_calls"], 3)
        self.assertEqual(result["usage"], {"input_tokens": 30, "output_tokens": 15})
        for messages, _ in client.calls:
            self.assertEqual(json.loads(messages[1]["content"])["reference_solution"], "FROZEN_REFERENCE: five.")

    def test_complete_only_clients_remain_compatible_through_both_wrappers(self):
        for mode in ("solution", "rubric", "reference_free"):
            payload = rubric_response() if mode == "rubric" else assessment()
            payloads = [deepcopy(payload) for _ in range(3)]
            if mode == "reference_free":
                payloads.insert(0, reference())
            client = LegacyClient(*payloads)
            with self.subTest(mode=mode):
                result = scripted_majority(client).grade(case(mode))
                self.assertEqual(result["verdict"], "incorrect")
                self.assertEqual(len(client.calls), len(payloads))
                self.assertEqual(result["api_calls"], len(payloads))

    def test_schema_valid_but_truncated_completion_remains_failed(self):
        client = StreamingClient(stream_response(assessment(), finish="length"))
        result = GradingPipeline(client).grade(case())
        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["points"])
        self.assertEqual(result["api_calls"], 1)


if __name__ == "__main__":
    unittest.main()
