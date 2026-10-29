"""Safe grading-failure diagnostics using invented data and temporary storage."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from eth_harness.assessment_store import AssessmentStore
from eth_harness.client import ClientError, Completion
from eth_harness.grading_contracts import FAILURE_REASON, validate_result
from eth_harness.grading_pipeline import GradingPipeline, MajorityGradingPipeline
from eth_harness.storage import HarnessError


PRIVATE = "PRIVATE_EXCEPTION_BODY_CANARY_sk-secret-example"


def case(mode="solution"):
    return {"question_id": "1", "question": "Add two and three.", "context": "Invented arithmetic.",
            "answer": {"text": "Five.", "selected_option": None},
            "rubric": ([{"id": "sum", "description": "Correct sum.", "max_points": 2}]
                       if mode == "rubric" else []),
            "reference_solution": "Five." if mode != "reference_free" else ""}


def verdict():
    return Completion(json.dumps({"verdict": "correct", "reason": "The sum is correct.",
                                  "review_required": False, "review_reason": ""}), 20, 10, "stop")


def reference():
    return Completion(json.dumps({"reference_solution": "The sum is five.", "assessable": True,
                                  "reason": "Both operands are supplied."}), 20, 10, "stop")


def rubric_response(points=2):
    return Completion(json.dumps({"scores": [{"criterion_id": "sum", "points": points,
                                              "reason": "Arithmetic evidence."}],
                                  "review_required": False, "review_reason": ""}), 20, 10, "stop")


class Client:
    model = "invented-grader"

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def complete(self, messages, max_tokens=None):
        self.calls.append((deepcopy(messages), max_tokens))
        value = self.responses.pop(0)
        if isinstance(value, Exception):
            raise value
        return value


class StreamingClient(Client):
    def complete_json(self, messages, max_tokens=None, *, validate):
        result = self.complete(messages, max_tokens)
        validate(json.loads(result.content))
        return result


def majority(client):
    # Scripted replies test failure policy, independent of worker scheduling.
    return MajorityGradingPipeline(client, vote_concurrency=1)


def invented_run():
    return {"id": "run_" + "a" * 32, "exam_id": "exam_" + "b" * 32,
            "exam_sha256": "c" * 64, "exam_markdown": "Invented task: add two and three.",
            "status": "ok", "answers": [{"id": "1", "problem": "1", "subproblem": "",
                                           "answer": "Five.", "selected_option": None}]}


def materials():
    return [{"answer_id": "1", "question": "Add two and three.", "rubric": [],
             "reference_solution": "Five."}]


class DiagnosticAssertions:
    def assertDiagnostic(self, result, code, *, http_status=None, finish_reason=None):
        diagnostic = result["error"]
        self.assertEqual(set(diagnostic), {"code", "http_status", "finish_reason", "message"})
        self.assertEqual(diagnostic["code"], code)
        self.assertEqual(diagnostic["http_status"], http_status)
        self.assertEqual(diagnostic["finish_reason"], finish_reason)
        self.assertIsInstance(diagnostic["message"], str)
        self.assertTrue(diagnostic["message"].strip())
        self.assertNotIn(PRIVATE, json.dumps(result))


class GradingFailureDiagnosticTests(DiagnosticAssertions, unittest.TestCase):
    def test_typed_transport_failure_survives_both_request_wrappers_in_each_mode(self):
        for mode in ("rubric", "solution", "reference_free"):
            for client_type in (Client, StreamingClient):
                client = client_type(ClientError(PRIVATE, code="http_error", http_status=502))
                with self.subTest(mode=mode, client=client_type.__name__):
                    result = GradingPipeline(client).grade(case(mode))
                    self.assertEqual(result["status"], "failed")
                    self.assertEqual(result["reason"], FAILURE_REASON)
                    self.assertDiagnostic(result, "http_error", http_status=502)
                    self.assertEqual(result["api_calls"], 1)
                    self.assertEqual([budget for _, budget in client.calls], [None])
                    self.assertIsNone(result["points"])

    def test_safe_categories_remain_distinct(self):
        for code, http_status, finish_reason in (
                ("rate_limit", 429, None), ("timeout", None, None),
                ("incomplete_stream", None, None), ("connection_error", None, None),
                ("empty_answer", None, "stop"), ("output_limit", None, "length"),
                ("refused", None, "content_filter")):
            with self.subTest(code=code):
                result = GradingPipeline(Client(ClientError(
                    PRIVATE, code=code, http_status=http_status, finish_reason=finish_reason))).grade(case())
                self.assertDiagnostic(result, code, http_status=http_status, finish_reason=finish_reason)

    def test_untyped_exception_does_not_infer_a_category_from_its_private_message(self):
        result = GradingPipeline(Client(RuntimeError(PRIVATE + " HTTP 429 timeout length"))).grade(case())
        self.assertDiagnostic(result, "unknown")

    def test_invalid_json_and_valid_json_with_wrong_fields_are_different(self):
        for mode in ("solution", "rubric", "reference_free"):
            for content, code in (("{broken " + PRIVATE, "invalid_json"),
                                  (json.dumps({"unexpected": PRIVATE}), "invalid_fields")):
                with self.subTest(mode=mode, code=code):
                    result = GradingPipeline(Client(Completion(content, 20, 10, "stop"))).grade(case(mode))
                    self.assertDiagnostic(result, code)

    def test_invalid_rubric_point_values_are_field_failures(self):
        for points in (True, -1, 3, "2"):
            with self.subTest(points=points):
                result = GradingPipeline(Client(rubric_response(points))).grade(case("rubric"))
                self.assertDiagnostic(result, "invalid_fields")

    def test_output_limit_is_not_reported_as_invalid_json(self):
        for mode in ("rubric", "solution", "reference_free"):
            with self.subTest(mode=mode):
                result = GradingPipeline(Client(Completion("{" + PRIVATE, 20, 10, "length"))).grade(case(mode))
                self.assertDiagnostic(result, "output_limit", finish_reason="length")

    def test_reference_generated_before_failed_comparison_is_preserved(self):
        result = GradingPipeline(Client(reference(), ClientError(PRIVATE, code="timeout"))).grade(
            case("reference_free"))
        self.assertDiagnostic(result, "timeout")
        self.assertEqual(result["reference_solution"], "The sum is five.")
        self.assertEqual(result["api_calls"], 2)

    def test_success_has_no_failure_diagnostic(self):
        result = GradingPipeline(Client(verdict())).grade(case())
        self.assertNotIn("error", result)

    def test_failed_diagnostic_is_detached_when_validated(self):
        result = GradingPipeline(Client(ClientError(PRIVATE, code="rate_limit", http_status=429))).grade(case())
        validated = validate_result(result, case())
        validated["error"]["message"] = PRIVATE
        self.assertNotEqual(result["error"]["message"], PRIVATE)

    def test_diagnostic_tampering_is_rejected(self):
        result = GradingPipeline(Client(ClientError(PRIVATE, code="rate_limit", http_status=429))).grade(case())
        mutations = [lambda value: value["error"].update(message=PRIVATE),
                     lambda value: value["error"].update(code=PRIVATE),
                     lambda value: value["error"].update(http_status=True),
                     lambda value: value["error"].update(finish_reason=PRIVATE),
                     lambda value: value["error"].update(provider_body=PRIVATE),
                     lambda value: value.update(error=None)]
        for index, mutate in enumerate(mutations):
            damaged = deepcopy(result)
            mutate(damaged)
            with self.subTest(mutation=index), self.assertRaises(HarnessError):
                validate_result(damaged, case())
        successful = GradingPipeline(Client(verdict())).grade(case())
        successful["error"] = deepcopy(result["error"])
        with self.assertRaises(HarnessError):
            validate_result(successful, case())


class MajorityFailureDiagnosticTests(DiagnosticAssertions, unittest.TestCase):
    def test_one_failed_vote_retains_diagnostic_without_failing_the_majority(self):
        client = Client(verdict(), ClientError(PRIVATE, code="http_error", http_status=502), verdict())
        result = majority(client).grade(case())
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["verdict"], "correct")
        self.assertNotIn("error", result)
        self.assertDiagnostic(result["voting"]["ballots"][1], "http_error", http_status=502)
        self.assertEqual(result["api_calls"], 3)
        self.assertEqual(len(client.calls), 3)
        self.assertTrue(all(budget is None for _, budget in client.calls))

    def test_three_identical_failures_have_the_shared_category(self):
        client = Client(*(ClientError(PRIVATE, code="rate_limit", http_status=429) for _ in range(3)))
        result = majority(client).grade(case())
        self.assertDiagnostic(result, "rate_limit", http_status=429)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["api_calls"], 3)
        self.assertIsNone(result["points"])
        for ballot in result["voting"]["ballots"]:
            self.assertDiagnostic(ballot, "rate_limit", http_status=429)

    def test_mixed_failures_keep_each_vote_category_and_safe_aggregate(self):
        client = Client(ClientError(PRIVATE, code="timeout"),
                        ClientError(PRIVATE, code="http_error", http_status=502),
                        Completion("{" + PRIVATE, 20, 10, "length"))
        result = majority(client).grade(case())
        self.assertDiagnostic(result, "unknown")
        self.assertEqual([ballot["error"]["code"] for ballot in result["voting"]["ballots"]],
                         ["timeout", "http_error", "output_limit"])
        self.assertEqual(result["api_calls"], 3)
        self.assertEqual(len(client.calls), 3)

    def test_failed_blind_reference_has_diagnostic_before_any_votes_are_made(self):
        client = Client(ClientError(PRIVATE, code="incomplete_stream"))
        result = majority(client).grade(case("reference_free"))
        self.assertDiagnostic(result, "incomplete_stream")
        self.assertDiagnostic(result["voting"]["reference_generation"], "incomplete_stream")
        self.assertEqual(result["voting"]["ballots"], [])
        self.assertEqual(result["api_calls"], 1)
        self.assertEqual(len(client.calls), 1)

    def test_aggregate_diagnostic_must_match_the_validated_ballots(self):
        result = majority(Client(*(ClientError(PRIVATE, code="timeout") for _ in range(3)))).grade(case())
        replacement = GradingPipeline(Client(ClientError(PRIVATE, code="rate_limit", http_status=429))).grade(case())
        result["error"] = replacement["error"]
        with self.assertRaises(HarnessError):
            validate_result(result, case())


class AssessmentDiagnosticPersistenceTests(DiagnosticAssertions, unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.store = AssessmentStore(Path(self.temporary.name).resolve())

    def test_majority_vote_diagnostics_survive_storage_and_reload(self):
        client = Client(verdict(), ClientError(PRIVATE, code="http_error", http_status=502), verdict())
        record = self.store.assess(invented_run(), materials(), majority(client), concurrency=1)
        loaded = self.store.get(record["id"])
        self.assertEqual(record, loaded)
        self.assertDiagnostic(loaded["results"][0]["voting"]["ballots"][1], "http_error", http_status=502)
        self.assertNotIn(PRIVATE, self.store._path(record["id"]).read_text())

    def test_store_fallback_keeps_safe_error_when_a_pipeline_raises(self):
        class BrokenPipeline:
            client = Client()
            budget = None

            def grade(self, case):
                raise ClientError(PRIVATE, code="http_error", http_status=502)

        record = self.store.assess(invented_run(), materials(), BrokenPipeline(), concurrency=1)
        self.assertDiagnostic(record["results"][0], "http_error", http_status=502)
        self.assertEqual(self.store.get(record["id"]), record)
        self.assertNotIn(PRIVATE, self.store._path(record["id"]).read_text())

    def test_old_majority_records_without_diagnostics_still_load_and_retry(self):
        record = self.store.assess(invented_run(), materials(), majority(Client(
            *(ClientError(PRIVATE, code="timeout") for _ in range(3)))), concurrency=1)
        old = deepcopy(record)
        result = old["results"][0]
        result.pop("error", None)
        result["voting"]["reference_generation"].pop("error", None)
        for ballot in result["voting"]["ballots"]:
            ballot.pop("error", None)
        self.store._write(old)
        self.assertEqual(self.store.get(old["id"]), old)
        retried = self.store.retry(old["id"], majority(Client(verdict(), verdict(), verdict())), concurrency=1)
        self.assertEqual(retried["status"], "complete")
        self.assertEqual(retried["parent_id"], old["id"])
        self.assertNotIn("error", retried["results"][0])
        self.assertEqual(self.store.get(old["id"]), old)

    def test_old_single_records_without_diagnostics_still_validate(self):
        result = GradingPipeline(Client(ClientError(PRIVATE, code="timeout"))).grade(case())
        result.pop("error", None)
        self.assertEqual(validate_result(result, case()), result)


if __name__ == "__main__":
    unittest.main()
