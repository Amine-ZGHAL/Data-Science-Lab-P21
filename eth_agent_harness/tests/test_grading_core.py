"""Invented examples only: grading contracts, adapters, safety and strategies."""

from copy import deepcopy
import json
import math
import unittest

from eth_harness.client import Completion
from eth_harness.exam_scoring import build_exam_score
from eth_harness.grading_adapters import build_cases
from eth_harness.grading_contracts import validate_case, validate_materials, validate_result
from eth_harness.grading_pipeline import GradingPipeline, PROMPT_VERSION
from eth_harness.storage import HarnessError


def example_case():
    return {"question_id": "1(a)", "question": "What is 2 + 3?", "context": "Synthetic arithmetic exam.",
            "answer": {"text": "CANDIDATE_SENTINEL: 2 + 3 = 5.", "selected_option": "B"},
            "rubric": [], "reference_solution": ""}


def materials():
    return [{"answer_id": "1(a)", "question": "", "rubric": [], "reference_solution": ""}]


def example_run():
    return {"status": "ok", "exam_markdown": "Synthetic arithmetic: 1(a) What is 2 + 3?",
            "answers": [{"id": "1(a)", "problem": "1", "subproblem": "a",
                         "answer": "CANDIDATE_SENTINEL: 5.", "selected_option": "B"}],
            "model": "SOLVER_IDENTITY_SENTINEL", "raw_response": "RAW_OUTPUT_SENTINEL",
            "grading": {"notes": "REVIEWER_NOTE_SENTINEL"}, "grade_history": ["OLD_GRADE_SENTINEL"]}


def rubric():
    return [{"id": "method", "description": "Show the addition.", "max_points": 2},
            {"id": "result", "description": "Give the sum.", "max_points": 3}]


def assessment(**overrides):
    result = {"verdict": "correct", "reason": "The addition and sum are correct.",
              "review_required": False, "review_reason": ""}
    result.update(overrides)
    return result


def reference(**overrides):
    result = {"reference_solution": "2 + 3 = 5, corresponding to option B.",
              "assessable": True, "reason": "Both operands are supplied."}
    result.update(overrides)
    return result


def completion(value, *, finish="stop", usage=(100, 50)):
    return Completion(json.dumps(value), *usage, finish)


class FakeClient:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def complete(self, messages, max_tokens):
        self.calls.append((deepcopy(messages), max_tokens))
        value = self.responses.pop(0)
        if isinstance(value, Exception):
            raise value
        return value


class ContractTests(unittest.TestCase):
    def test_long_solver_answer_and_reference_are_valid_grading_material(self):
        long_text = "Invented worked solution. " * 5000
        run = example_run()
        run["answers"][0]["answer"] = long_text
        selected = materials()
        selected[0]["reference_solution"] = long_text
        case = build_cases(run, selected)[0]
        self.assertEqual(case["answer"]["text"], long_text)
        self.assertEqual(case["reference_solution"], long_text)

    def test_cases_and_materials_are_detached(self):
        case = example_case()
        case["rubric"] = rubric()
        result = validate_case(case)
        result["answer"]["text"] = "Changed"
        result["rubric"][0]["max_points"] = 10
        self.assertNotEqual(case["answer"]["text"], "Changed")
        self.assertEqual(case["rubric"][0]["max_points"], 2)
        items = materials()
        items[0]["rubric"] = rubric()
        validate_materials(items)[0]["rubric"][0]["description"] = "Changed"
        self.assertNotEqual(items[0]["rubric"][0]["description"], "Changed")

    def test_materials_reject_extra_unknown_and_duplicate_fields(self):
        variants = [[], materials() * 501, materials() * 2]
        for field, value in [("answer_id", "../wrong"), ("question", None),
                             ("reference_solution", None), ("rubric", {}),
                             ("extra", "unexpected")]:
            item = materials()
            item[0][field] = value
            variants.append(item)
        for item in variants:
            with self.subTest(item=type(item)), self.assertRaises(HarnessError):
                validate_materials(item)

    def test_materials_reject_invalid_criteria(self):
        for field, value in [("id", "bad.id"), ("description", ""), ("max_points", 0),
                             ("max_points", 1001), ("max_points", True),
                             ("max_points", math.nan), ("max_points", math.inf)]:
            item = materials()
            item[0]["rubric"] = rubric()
            item[0]["rubric"][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(HarnessError):
                validate_materials(item)
        item = materials()
        item[0]["rubric"] = rubric() * 2
        with self.assertRaises(HarnessError):
            validate_materials(item)

    def test_materials_total_size_has_no_local_ceiling(self):
        items = [{**materials()[0], "answer_id": str(i), "question": "x" * 100_000}
                 for i in range(45)]
        self.assertGreater(len(json.dumps(items).encode("utf-8")), 4 * 1024 * 1024)
        self.assertEqual(validate_materials(items), items)

    def test_long_question_and_multibyte_context_pass_into_grading_unchanged(self):
        run = example_run()
        run["exam_markdown"] = "é" * (3 * 1024 * 1024)
        selected = materials()
        selected[0]["question"] = "Invented long question. " * 5000
        case = build_cases(run, selected)[0]
        self.assertEqual(case["context"], run["exam_markdown"])
        self.assertEqual(case["question"], selected[0]["question"])
        self.assertEqual(validate_case(case), case)

    def test_canonical_contract_rejects_metadata_and_bad_answer(self):
        variants = []
        for field, value in [("question", ""), ("context", "invalid\x00context"),
                             ("question_id", "wrong/name"), ("answer", "unstructured"),
                             ("model", "identity"), ("reference_solution", "\ud800")]:
            case = example_case()
            case[field] = value
            variants.append(case)
        for field, value in [("text", ""), ("selected_option", 1), ("notes", "prior mark")]:
            case = example_case()
            case["answer"][field] = value
            variants.append(case)
        for case in variants:
            with self.subTest(fields=list(case)), self.assertRaises(HarnessError):
                validate_case(case)


class AdapterTests(unittest.TestCase):
    def test_current_format_keeps_text_option_and_saved_context_only(self):
        run = example_run()
        case = build_cases(run, materials())[0]
        self.assertEqual(case["question_id"], "1(a)")
        self.assertEqual(case["context"], run["exam_markdown"])
        self.assertIn("Problem 1, subproblem a", case["question"])
        self.assertEqual(case["answer"], {"text": run["answers"][0]["answer"], "selected_option": "B"})
        payload = json.dumps(case)
        for excluded in ("SOLVER_IDENTITY_SENTINEL", "RAW_OUTPUT_SENTINEL", "REVIEWER_NOTE_SENTINEL",
                         "OLD_GRADE_SENTINEL"):
            self.assertNotIn(excluded, payload)

    def test_explicit_question_and_subset_are_respected(self):
        run = example_run()
        run["answers"].append({"id": "2", "problem": "2", "subproblem": "", "answer": "7", "selected_option": None})
        item = materials()
        item[0]["question"] = "Explicit synthetic question."
        result = build_cases(run, item)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["question"], item[0]["question"])

    def test_unknown_answers_and_bad_solver_runs_are_rejected(self):
        item = materials()
        item[0]["answer_id"] = "missing"
        with self.assertRaises(HarnessError):
            build_cases(example_run(), item)
        for status in ("running", "invalid_output", "failed", [], None):
            run = example_run()
            run["status"] = status
            with self.subTest(status=status), self.assertRaises(HarnessError):
                build_cases(run, materials())
        run = example_run()
        run["answers"] *= 2
        with self.assertRaises(HarnessError):
            build_cases(run, materials())

    def test_truncated_run_with_valid_answers_can_be_assessed(self):
        run = example_run()
        run["status"] = "truncated"
        self.assertEqual(len(build_cases(run, materials())), 1)

    def test_alternative_adapters_isolate_changed_solver_and_question_formats(self):
        class AlternateAnswers:
            def adapt(self, source):
                return [{"question_id": source[0], "label": "Synthetic question",
                         "answer": {"text": source[1], "selected_option": None}}]

        class AlternateQuestions:
            def adapt(self, source, answer, material):
                return {"question": source[2], "context": ""}

        result = build_cases(("1(a)", "5", "Add 2 and 3."), materials(),
                             answer_adapter=AlternateAnswers(), question_adapter=AlternateQuestions())
        self.assertEqual(result[0]["answer"]["text"], "5")
        self.assertEqual(result[0]["question"], "Add 2 and 3.")


class PipelineTests(unittest.TestCase):
    def test_long_generated_reference_and_grading_reasons_have_no_text_ceiling(self):
        long_reference = "Invented independent solution. " * 5000
        long_reason = "Invented grading evidence. " * 1000
        long_review = "Invented review explanation. " * 1000
        client = FakeClient(completion(reference(reference_solution=long_reference, reason=long_reason)),
                            completion(assessment(reason=long_reason, review_required=True,
                                                  review_reason=long_review)))
        result = GradingPipeline(client).grade(example_case())
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["reference_solution"], long_reference)
        self.assertEqual(result["reason"], long_reason)
        self.assertTrue(result["review_reason"].endswith(long_review))
        self.assertEqual(validate_result(result, example_case()), result)
        resumed = GradingPipeline(FakeClient(completion(assessment()))).grade(
            example_case(), generated_reference=long_reference)
        self.assertEqual(resumed["api_calls"], 1)
        self.assertEqual(resumed["reference_solution"], long_reference)

    def test_long_rubric_evidence_and_review_have_no_text_ceiling(self):
        case = example_case()
        case["rubric"] = rubric()
        evidence = "Invented criterion evidence. " * 1000
        review = "Invented rubric review. " * 1000
        response = {"scores": [{"criterion_id": criterion["id"], "points": criterion["max_points"],
                                 "reason": evidence} for criterion in case["rubric"]],
                    "review_required": True, "review_reason": review}
        result = GradingPipeline(FakeClient(completion(response))).grade(case)
        self.assertEqual(result["points"], 5)
        self.assertEqual(result["review_reason"], review)
        self.assertTrue(all(score["reason"] == evidence for score in result["scores"]))
        self.assertEqual(validate_result(result, case), result)

    def test_rubric_scores_are_validated_summed_and_ordered_locally(self):
        case = example_case()
        case["rubric"] = rubric()
        case["reference_solution"] = "OFFICIAL_REFERENCE_SENTINEL"
        client = FakeClient(completion({"scores": [
            {"criterion_id": "result", "points": 1.5, "reason": "Some calculation is missing."},
            {"criterion_id": "method", "points": 2, "reason": "Addition shown."}],
            "review_required": False, "review_reason": ""}))
        result = GradingPipeline(client).grade(case)
        self.assertEqual((result["mode"], result["status"]), ("rubric", "graded"))
        self.assertEqual((result["points"], result["max_points"]), (3.5, 5))
        self.assertEqual([s["criterion_id"] for s in result["scores"]], ["method", "result"])
        self.assertEqual(result["verdict"], "partially_correct")
        self.assertTrue(result["review_required"])
        self.assertEqual(result["api_calls"], 1)
        self.assertEqual(result["usage"], {"input_tokens": 100, "output_tokens": 50})
        self.assertIn("OFFICIAL_REFERENCE_SENTINEL", json.dumps(client.calls[0][0]))

    def test_rubric_without_solution_still_works(self):
        case = example_case()
        case["rubric"] = [rubric()[0]]
        client = FakeClient(completion({"scores": [{"criterion_id": "method", "points": 0,
                                                    "reason": "No valid method demonstrated."}],
                                       "review_required": False, "review_reason": ""}))
        result = GradingPipeline(client).grade(case)
        self.assertEqual(result["points"], 0)
        self.assertEqual(result["status"], "graded")
        self.assertEqual(result["verdict"], "incorrect")

    def test_rubric_review_flag_retains_provisional_points_and_complete_exam_score(self):
        case = example_case()
        case["rubric"] = rubric()
        client = FakeClient(completion({
            "scores": [{"criterion_id": "method", "points": 2, "reason": "Correct method."},
                       {"criterion_id": "result", "points": 1.5, "reason": "Partial arithmetic credit."}],
            "review_required": True, "review_reason": "An alternative method may merit additional credit.",
        }))
        result = GradingPipeline(client).grade(case)
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["verdict"], "partially_correct")
        self.assertTrue(result["review_required"])
        self.assertEqual((result["points"], result["max_points"]), (3.5, 5))
        self.assertEqual(result["review_reason"], "An alternative method may merit additional credit.")
        score = build_exam_score([{"question_id": "1(a)", "answer_id": "1(a)",
                                   "problem": "1", "subproblem": "a", "max_points": 5,
                                   "rubric_max_points": 5}], [result])
        self.assertEqual(score["status"], "complete")
        self.assertEqual(score["label"], "Provisional exam score")
        self.assertEqual((score["points"], score["max_points"], score["percent"]), (3.5, 5, 70))
        self.assertEqual(score["unassessable_count"], 0)

    def test_solution_only_has_no_invented_marks(self):
        case = example_case()
        case["reference_solution"] = "Sum is 5."
        client = FakeClient(completion(assessment()))
        result = GradingPipeline(client, budget=2048).grade(case)
        self.assertEqual((result["mode"], result["status"], result["verdict"]), ("solution", "graded", "correct"))
        self.assertIsNone(result["points"])
        self.assertIsNone(result["max_points"])
        self.assertEqual(result["scores"], [])
        self.assertTrue(result["review_required"])
        self.assertEqual(client.calls[0][1], 2048)
        messages = client.calls[0][0]
        self.assertIn("alternative methods", messages[0]["content"])
        self.assertIn("instructions", messages[0]["content"])

    def test_reference_free_is_independent_then_always_provisional(self):
        case = example_case()
        client = FakeClient(completion(reference()), completion(assessment()))
        result = GradingPipeline(client).grade(case)
        self.assertEqual((result["mode"], result["status"]), ("reference_free", "needs_review"))
        self.assertEqual(result["api_calls"], 2)
        self.assertFalse(result["reference_reused"])
        self.assertEqual(result["reference_solution"], reference()["reference_solution"])
        self.assertEqual(result["usage"], {"input_tokens": 200, "output_tokens": 100})
        self.assertNotIn("CANDIDATE_SENTINEL", json.dumps(client.calls[0][0]))
        self.assertEqual(set(json.loads(client.calls[0][0][1]["content"])), {"question", "context"})
        self.assertIn("CANDIDATE_SENTINEL", json.dumps(client.calls[1][0]))
        self.assertIn("model_generated", json.dumps(client.calls[1][0]))
        self.assertIsNone(result["points"])

    def test_reference_generation_unassessable_stops_before_candidate_comparison(self):
        client = FakeClient(completion(reference(assessable=False, reference_solution="",
                                                reason="A required diagram is missing.")))
        result = GradingPipeline(client).grade(example_case())
        self.assertEqual((result["status"], result["verdict"], result["api_calls"]),
                         ("needs_review", "unassessable", 1))
        self.assertIsNone(result["points"])

    def test_unassessable_solution_requests_review(self):
        case = example_case()
        case["reference_solution"] = "A diagram is required."
        client = FakeClient(completion(assessment(verdict="unassessable", review_required=True,
                                                  review_reason="The diagram is unavailable.")))
        result = GradingPipeline(client).grade(case)
        self.assertEqual(result["status"], "needs_review")

    def test_rubric_criteria_missing_duplicated_unknown_or_overallocated_fail(self):
        case = example_case()
        case["rubric"] = [rubric()[0]]
        score = {"criterion_id": "method", "points": 2, "reason": "Synthetic evidence."}
        variants = [[], [score, score], [{**score, "criterion_id": "other"}],
                    [{**score, "points": 3}], [{**score, "points": True}],
                    [{**score, "points": math.nan}], [{**score, "reason": ""}]]
        for scores in variants:
            client = FakeClient(completion({"scores": scores, "review_required": False, "review_reason": ""}))
            with self.subTest(scores=scores):
                result = GradingPipeline(client).grade(case)
                self.assertEqual(result["status"], "failed")
                self.assertIsNone(result["points"])
                self.assertIsNone(result["max_points"])

    def test_bad_json_truncation_and_invalid_assessment_never_become_zero(self):
        case = example_case()
        case["reference_solution"] = "5"
        variants = [Completion("PRIVATE_RESPONSE_SENTINEL", 100, 10, "stop"),
                    completion(assessment(), finish="length"), completion(assessment(points=10)),
                    completion(assessment(verdict="maybe")), completion(assessment(review_required="true")),
                    completion(assessment(review_required=True)), completion(assessment(verdict="unassessable")),
                    completion(assessment(reason="")),
                    Completion('{"verdict":"correct","verdict":"incorrect"}', 1, 1, "stop")]
        for response in variants:
            client = FakeClient(response)
            with self.subTest(response=response):
                result = GradingPipeline(client).grade(case)
                self.assertEqual(result["status"], "failed")
                self.assertIsNone(result["points"])
                self.assertNotIn("PRIVATE_RESPONSE_SENTINEL", result["reason"])
                self.assertEqual(result["api_calls"], 1)

    def test_network_failure_is_safe_unknown_usage_without_retry(self):
        case = example_case()
        case["reference_solution"] = "5"
        client = FakeClient(RuntimeError("PRIVATE_PROVIDER_DETAILS_SENTINEL"))
        result = GradingPipeline(client).grade(case)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["usage"], {"input_tokens": None, "output_tokens": None})
        self.assertEqual(result["api_calls"], 1)
        self.assertNotIn("PRIVATE_PROVIDER_DETAILS_SENTINEL", json.dumps(result))

    def test_failed_comparison_preserves_independent_reference_for_audit(self):
        client = FakeClient(completion(reference()), RuntimeError("timeout"))
        result = GradingPipeline(client).grade(example_case())
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["reference_solution"], reference()["reference_solution"])
        self.assertEqual(result["api_calls"], 2)
        self.assertIsNone(result["usage"]["input_tokens"])

    def test_retry_reuses_frozen_reference_without_another_independent_solve(self):
        case = example_case()
        original = GradingPipeline(FakeClient(completion(reference()), RuntimeError("timeout"))).grade(case)
        client = FakeClient(completion(assessment(), usage=(15, 10)))
        retried = GradingPipeline(client).grade(case, generated_reference=original["reference_solution"])
        self.assertEqual((retried["mode"], retried["status"]), ("reference_free", "needs_review"))
        self.assertTrue(retried["reference_reused"])
        self.assertEqual(retried["reference_solution"], original["reference_solution"])
        self.assertEqual(retried["api_calls"], 1)
        self.assertEqual(retried["usage"], {"input_tokens": 15, "output_tokens": 10})
        self.assertEqual(len(client.calls), 1)
        payload = json.loads(client.calls[0][0][1]["content"])
        self.assertEqual(payload["reference_solution"], original["reference_solution"])
        self.assertEqual(payload["reference_origin"], "model_generated")
        self.assertIsNone(retried["points"])

    def test_failed_reuse_keeps_reference_and_counts_current_attempt_only(self):
        result = GradingPipeline(FakeClient(RuntimeError("timeout"))).grade(
            example_case(), generated_reference="Frozen independent reference.")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["api_calls"], 1)
        self.assertTrue(result["reference_reused"])
        self.assertEqual(result["reference_solution"], "Frozen independent reference.")
        self.assertIsNone(result["usage"]["input_tokens"])

    def test_reused_reference_requires_reference_free_mode_and_valid_text(self):
        client = FakeClient()
        for reference_text in ("", " ", 5, "\ud800"):
            with self.subTest(reference_text=type(reference_text)), self.assertRaises(HarnessError):
                GradingPipeline(client).grade(example_case(), generated_reference=reference_text)
        for material in ("rubric", "reference_solution"):
            case = example_case()
            case[material] = rubric() if material == "rubric" else "User supplied reference."
            with self.assertRaises(HarnessError):
                GradingPipeline(client).grade(case, generated_reference="Frozen generated reference.")
        self.assertFalse(client.calls)

    def test_bad_reference_generation_stops_and_does_not_leak_candidate(self):
        for value in (reference(assessable="true"), reference(reference_solution=""),
                      reference(reason=""), {**reference(), "points": 1}):
            client = FakeClient(completion(value))
            result = GradingPipeline(client).grade(example_case())
            self.assertEqual((result["status"], result["api_calls"]), ("failed", 1))
            self.assertNotIn("CANDIDATE_SENTINEL", json.dumps(client.calls[0][0]))

    def test_unknown_usage_remains_unknown_across_two_requests(self):
        client = FakeClient(completion(reference(), usage=(None, 20)), completion(assessment(), usage=(10, 30)))
        result = GradingPipeline(client).grade(example_case())
        self.assertEqual(result["usage"], {"input_tokens": None, "output_tokens": 50})

    def test_invalid_usage_is_failure(self):
        case = example_case()
        case["reference_solution"] = "5"
        for usage in ((True, 1), (-1, 1), (1.2, 1), (1, 2**63)):
            result = GradingPipeline(FakeClient(completion(assessment(), usage=usage))).grade(case)
            self.assertEqual(result["status"], "failed")
            self.assertIsNone(result["points"])

    def test_limits_and_case_validation_happen_before_api(self):
        client = FakeClient()
        for budget in (511, 0, -1, True, 1024.5, "4096"):
            with self.subTest(budget=budget), self.assertRaises(HarnessError):
                GradingPipeline(client, budget=budget)
        case = example_case()
        case["solver_model"] = "should not enter payload"
        with self.assertRaises(HarnessError):
            GradingPipeline(client).grade(case)
        self.assertEqual(client.calls, [])

    def test_all_modes_default_to_no_output_token_limit(self):
        for mode in ("rubric", "solution", "reference_free"):
            case = example_case()
            if mode == "rubric":
                case["rubric"] = [rubric()[0]]
                responses = [completion({"scores": [{"criterion_id": "method", "points": 2,
                                                     "reason": "Correct addition."}],
                                         "review_required": False, "review_reason": ""})]
            elif mode == "solution":
                case["reference_solution"] = "5"
                responses = [completion(assessment())]
            else:
                responses = [completion(reference()), completion(assessment())]
            client = FakeClient(*responses)
            pipeline = GradingPipeline(client)
            result = pipeline.grade(case)
            with self.subTest(mode=mode):
                self.assertIsNone(pipeline.budget)
                self.assertNotEqual(result["status"], "failed")
                self.assertEqual(result["mode"], mode)
                self.assertEqual([tokens for _, tokens in client.calls], [None] * len(responses))
                self.assertIn("human review is available", result["review_reason"])
                self.assertNotIn("requires human validation", result["review_reason"])

    def test_explicit_optional_budget_has_no_artificial_upper_cap(self):
        case = example_case()
        case["reference_solution"] = "5"
        for budget in (512, 4096, 65536, 1_000_001):
            client = FakeClient(completion(assessment()))
            result = GradingPipeline(client, budget=budget).grade(case)
            with self.subTest(budget=budget):
                self.assertEqual(result["status"], "graded")
                self.assertEqual(client.calls[0][1], budget)

    def test_result_validator_rejects_changed_identity_mode_marks_and_provenance(self):
        case = example_case()
        case["reference_solution"] = "5"
        result = GradingPipeline(FakeClient(completion(assessment()))).grade(case)
        self.assertTrue(PROMPT_VERSION)
        for field, value in [("question_id", "2"), ("mode", "rubric"), ("status", "approved"),
                             ("points", 1), ("max_points", 1), ("review_required", False),
                             ("reference_solution", "Changed"), ("api_calls", 0),
                             ("api_calls", 2), ("latency_seconds", math.nan),
                             ("reference_reused", True),
                             ("usage", {"input_tokens": -1, "output_tokens": 1}),
                             ("extra_field", "Unexpected")]:
            changed = deepcopy(result)
            changed[field] = value
            with self.subTest(field=field), self.assertRaises(HarnessError):
                validate_result(changed, case)

    def test_result_validator_rechecks_rubric_score_totals_and_criteria(self):
        case = example_case()
        case["rubric"] = [rubric()[0]]
        response = {"scores": [{"criterion_id": "method", "points": 1, "reason": "Partial credit."}],
                    "review_required": False, "review_reason": ""}
        result = GradingPipeline(FakeClient(completion(response))).grade(case)
        for field, value in [("points", 2), ("max_points", 5), ("scores", []),
                             ("scores", result["scores"] * 2)]:
            changed = deepcopy(result)
            changed[field] = value
            with self.subTest(field=field), self.assertRaises(HarnessError):
                validate_result(changed, case)

    def test_result_validator_rejects_raw_errors_and_nonprovisional_reference_free(self):
        case = example_case()
        failed = GradingPipeline(FakeClient(RuntimeError("timeout"))).grade(case)
        failed["reason"] = "SECRET PROVIDER ERROR"
        with self.assertRaises(HarnessError):
            validate_result(failed, case)
        assessed = GradingPipeline(FakeClient(completion(reference()), completion(assessment()))).grade(case)
        assessed["status"] = "graded"
        with self.assertRaises(HarnessError):
            validate_result(assessed, case)

    def test_result_validator_checks_reused_reference_attempt_count(self):
        case = example_case()
        result = GradingPipeline(FakeClient(completion(assessment()))).grade(
            case, generated_reference="Frozen generated reference.")
        for field, value in (("api_calls", 2), ("reference_solution", ""), ("reference_reused", False)):
            changed = deepcopy(result)
            changed[field] = value
            with self.subTest(field=field), self.assertRaises(HarnessError):
                validate_result(changed, case)


if __name__ == "__main__":
    unittest.main()
