"""Synthetic majority-grader checks; no credentials, real data or network calls."""

from copy import deepcopy
import json
import unittest

from eth_harness.client import Completion
from eth_harness.grading_contracts import validate_result
from eth_harness.grading_pipeline import (GradingPipeline, MAJORITY_PROMPT_VERSION,
                                          MajorityGradingPipeline, PROMPT_VERSION)
from eth_harness.storage import HarnessError


def case(mode="solution"):
    return {"question_id": "1(a)", "question": "What is 2 + 3?", "context": "Invented arithmetic task.",
            "answer": {"text": "WRONG_CANDIDATE: 2 + 3 = 9.", "selected_option": "D"},
            "rubric": ([{"id": "addition", "description": "Compute the sum correctly.", "max_points": 2},
                        {"id": "option", "description": "Select option B for five.", "max_points": 2}]
                       if mode == "rubric" else []),
            "reference_solution": "2 + 3 = 5, option B." if mode != "reference_free" else ""}


def completion(value, *, finish="stop", usage=(20, 10)):
    return Completion(json.dumps(value), *usage, finish)


def verdict(value="incorrect", *, reason="The supplied sum and option are wrong.", review=False):
    return completion({"verdict": value, "reason": reason,
                       "review_required": review or value == "unassessable",
                       "review_reason": "Insufficient evidence." if review or value == "unassessable" else ""})


def rubric_scores(addition=0, option=0, *, review=False):
    return completion({"scores": [{"criterion_id": "addition", "points": addition, "reason": "Arithmetic evidence."},
                                  {"criterion_id": "option", "points": option, "reason": "Choice evidence."}],
                       "review_required": review, "review_reason": "Check the reasoning." if review else ""})


def reference(*, assessable=True, text="INDEPENDENT_REFERENCE: 2 + 3 = 5, option B."):
    return completion({"reference_solution": text, "assessable": assessable,
                       "reason": "The operands are supplied." if assessable else "The diagram is missing."})


class FakeClient:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def complete(self, messages, max_tokens):
        self.calls.append((deepcopy(messages), max_tokens))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def scripted_majority(client, budget=None):
    # These fixtures assign replies by call order to check grading policy.
    # test_parallel_votes exercises the production default with keyed workers.
    return MajorityGradingPipeline(client, budget, vote_concurrency=1)


class MajorityGradingTests(unittest.TestCase):
    def test_long_generated_and_reused_reference_survives_voting_validation(self):
        long_text = "Invented independent reference. " * 5000
        client = FakeClient(reference(text=long_text), verdict(), verdict(), verdict())
        result = scripted_majority(client).grade(case("reference_free"))
        self.assertEqual(result["verdict"], "incorrect")
        self.assertEqual(result["reference_solution"], long_text)
        self.assertEqual(validate_result(result, case("reference_free")), result)
        resumed = scripted_majority(FakeClient(verdict(), verdict(), verdict())).grade(
            case("reference_free"), generated_reference=long_text)
        self.assertEqual(resumed["api_calls"], 3)
        self.assertEqual(resumed["reference_solution"], long_text)

    def test_wrong_answers_have_majority_incorrect_in_each_mode(self):
        # Fake judgements test the application policy, not a real model's accuracy.
        for mode in ("solution", "rubric", "reference_free"):
            responses = ([rubric_scores(), rubric_scores(2, 2), rubric_scores()]
                         if mode == "rubric" else [verdict(), verdict("correct"), verdict()])
            if mode == "reference_free":
                responses.insert(0, reference())
            client = FakeClient(*responses)
            with self.subTest(mode=mode):
                result = scripted_majority(client).grade(case(mode))
                self.assertEqual(result["verdict"], "incorrect")
                self.assertEqual(result["voting"]["agreement_count"], 2)
                self.assertEqual(result["voting"]["winner"], "incorrect")
                self.assertEqual(result["voting"]["total"], 3)
                self.assertEqual(len(result["voting"]["ballots"]), 3)
                self.assertEqual(result["api_calls"], 4 if mode == "reference_free" else 3)
                self.assertEqual(result["points"], 0 if mode == "rubric" else None)
                self.assertEqual(result["max_points"], 4 if mode == "rubric" else None)
                self.assertTrue(all(budget is None for _, budget in client.calls))
                self.assertEqual(validate_result(result, case(mode)), result)

    def test_two_agreeing_votes_survive_one_failure_without_turning_it_into_a_zero(self):
        client = FakeClient(verdict("correct"), RuntimeError("SECRET_PROVIDER_DETAIL"), verdict("correct"))
        result = scripted_majority(client).grade(case())
        self.assertEqual(result["verdict"], "correct")
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["usage"], {"input_tokens": None, "output_tokens": None})
        self.assertEqual(result["api_calls"], 3)
        self.assertEqual(result["voting"]["ballots"][1]["status"], "failed")
        self.assertIsNone(result["voting"]["ballots"][1]["points"])
        self.assertNotIn("SECRET_PROVIDER_DETAIL", json.dumps(result))

    def test_three_distinct_substantive_verdicts_have_no_majority(self):
        result = scripted_majority(FakeClient(verdict("correct"), verdict("partially_correct"), verdict())).grade(case())
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["verdict"], "unassessable")
        self.assertIsNone(result["points"])
        self.assertIsNone(result["voting"]["winner"])
        self.assertEqual(result["voting"]["agreement_count"], 1)

    def test_failures_and_unassessable_votes_abstain(self):
        variants = [(verdict(), verdict("unassessable"), verdict("unassessable")),
                    (verdict(), RuntimeError("down"), RuntimeError("down"))]
        for responses in variants:
            with self.subTest(responses=len(responses)):
                result = scripted_majority(FakeClient(*responses)).grade(case())
                self.assertEqual(result["verdict"], "unassessable")
                self.assertEqual(result["status"], "needs_review")
                self.assertEqual(result["voting"]["agreement_count"], 1)
                self.assertIsNone(result["points"])

    def test_all_failures_are_failed_not_incorrect(self):
        client = FakeClient(RuntimeError("network"), completion({"wrong": "schema"}),
                            completion({"verdict": "incorrect"}, finish="length"))
        result = scripted_majority(client).grade(case())
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["verdict"], "unassessable")
        self.assertEqual(result["api_calls"], 3)
        self.assertIsNone(result["points"])
        self.assertEqual(result["voting"]["agreement_count"], 0)
        self.assertEqual([ballot["status"] for ballot in result["voting"]["ballots"]], ["failed"] * 3)

    def test_rubric_marks_use_only_the_two_agreeing_ballots(self):
        client = FakeClient(rubric_scores(1, 0), rubric_scores(0, 2), rubric_scores(2, 2))
        result = scripted_majority(client).grade(case("rubric"))
        self.assertEqual(result["verdict"], "partially_correct")
        self.assertEqual(result["points"], 1.5)
        self.assertEqual([score["points"] for score in result["scores"]], [0.5, 1])
        self.assertEqual(result["max_points"], 4)
        self.assertIn("Mean", result["reason"])

    def test_three_agreeing_rubric_ballots_use_median_total_with_stable_ties(self):
        result = scripted_majority(FakeClient(
            rubric_scores(0, 1), rubric_scores(1, 0), rubric_scores(1.5, 0.5))).grade(case("rubric"))
        self.assertEqual(result["voting"]["agreement_count"], 3)
        self.assertEqual([score["points"] for score in result["scores"]], [1, 0])
        self.assertEqual(result["points"], 1)
        self.assertIn("median total", result["reason"])

    def test_partial_rubric_votes_cannot_combine_into_full_credit(self):
        question = case("rubric")
        question["rubric"] = [{"id": str(i), "description": f"Invented criterion {i}.", "max_points": 1}
                              for i in range(3)]
        responses = [completion({"scores": [{"criterion_id": str(i), "points": int(i != missing),
                                             "reason": "One step is wrong."} for i in range(3)],
                                 "review_required": False, "review_reason": ""}) for missing in range(3)]
        result = scripted_majority(FakeClient(*responses)).grade(question)
        self.assertEqual(result["verdict"], "partially_correct")
        self.assertEqual(result["points"], 2)
        self.assertEqual(result["max_points"], 3)
        self.assertEqual([score["points"] for score in result["scores"]], [1, 0, 1])
        self.assertEqual(result["voting"]["agreement_count"], 3)

    def test_rubric_disagreement_keeps_marks_null(self):
        result = scripted_majority(FakeClient(rubric_scores(), rubric_scores(1, 0),
                                                    rubric_scores(2, 2))).grade(case("rubric"))
        self.assertEqual(result["verdict"], "unassessable")
        self.assertEqual(result["scores"], [])
        self.assertIsNone(result["points"])
        self.assertIsNone(result["max_points"])
        self.assertEqual(validate_result(result, case("rubric")), result)

    def test_review_flag_is_informational_for_valid_rubric_majority(self):
        result = scripted_majority(FakeClient(
            rubric_scores(1, 0, review=True), rubric_scores(1, 0, review=True), rubric_scores(1, 0))).grade(case("rubric"))
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["verdict"], "partially_correct")
        self.assertEqual(result["points"], 1)

    def test_ballots_are_stateless_distinct_and_do_not_see_other_votes(self):
        client = FakeClient(*(verdict(reason=f"PRIVATE_BALLOT_REASON_{i}") for i in range(3)))
        scripted_majority(client).grade(case())
        self.assertEqual(len({messages[0]["content"] for messages, _ in client.calls}), 3)
        self.assertEqual(len({messages[1]["content"] for messages, _ in client.calls}), 1)
        for messages, _ in client.calls:
            self.assertEqual([message["role"] for message in messages], ["system", "user"])
            self.assertNotIn("PRIVATE_BALLOT_REASON_", json.dumps(messages))

    def test_reference_is_generated_blind_once_then_shared_across_three_votes(self):
        client = FakeClient(reference(), verdict(), verdict(), verdict())
        result = scripted_majority(client).grade(case("reference_free"))
        generation = json.loads(client.calls[0][0][1]["content"])
        self.assertEqual(set(generation), {"question", "context"})
        self.assertNotIn("WRONG_CANDIDATE", json.dumps(client.calls[0]))
        for messages, _ in client.calls[1:]:
            data = json.loads(messages[1]["content"])
            self.assertEqual(data["reference_solution"], result["reference_solution"])
            self.assertEqual(data["reference_origin"], "model_generated")
            self.assertIn("WRONG_CANDIDATE", data["candidate_answer"]["text"])
        self.assertEqual(result["usage"], {"input_tokens": 80, "output_tokens": 40})
        self.assertFalse(result["reference_reused"])
        self.assertEqual(result["voting"]["reference_generation"]["status"], "generated")
        self.assertTrue(all(ballot["reference_reused"] for ballot in result["voting"]["ballots"]))

    def test_reference_retry_reuses_frozen_text_but_gets_three_fresh_votes(self):
        first = scripted_majority(FakeClient(reference(), RuntimeError("down"),
                                                   RuntimeError("down"), RuntimeError("down"))).grade(case("reference_free"))
        self.assertEqual(first["status"], "failed")
        frozen = first["reference_solution"]
        original = deepcopy(first)
        client = FakeClient(verdict(), verdict(), verdict())
        retried = scripted_majority(client).grade(case("reference_free"), generated_reference=frozen)
        self.assertEqual(first, original)
        self.assertTrue(retried["reference_reused"])
        self.assertEqual(retried["reference_solution"], frozen)
        self.assertEqual(retried["api_calls"], 3)
        self.assertEqual(retried["usage"], {"input_tokens": 60, "output_tokens": 30})
        self.assertEqual(retried["voting"]["reference_generation"]["status"], "reused")
        self.assertEqual(retried["voting"]["reference_generation"]["api_calls"], 0)

    def test_reference_generation_failure_or_unassessable_stops_before_voting(self):
        for response, status in [(RuntimeError("SECRET"), "failed"),
                                 (completion({"bad": "schema"}), "failed"),
                                 (reference(assessable=False, text=""), "needs_review")]:
            with self.subTest(status=status):
                client = FakeClient(response)
                result = scripted_majority(client).grade(case("reference_free"))
                self.assertEqual(result["status"], status)
                self.assertEqual(result["api_calls"], 1)
                self.assertEqual(result["voting"]["ballots"], [])
                self.assertEqual(result["verdict"], "unassessable")
                self.assertNotIn("SECRET", json.dumps(result))
                self.assertIsNone(result["points"])

    def test_unknown_usage_remains_unknown_per_field(self):
        unknown = completion({"verdict": "incorrect", "reason": "Wrong sum.",
                              "review_required": False, "review_reason": ""}, usage=(None, 10))
        result = scripted_majority(FakeClient(unknown, verdict(), verdict())).grade(case())
        self.assertEqual(result["usage"], {"input_tokens": None, "output_tokens": 30})

    def test_explicit_optional_budget_and_prompt_versions(self):
        client = FakeClient(verdict(), verdict(), verdict())
        majority = scripted_majority(client, budget=65000)
        majority.grade(case())
        self.assertEqual([budget for _, budget in client.calls], [65000] * 3)
        self.assertEqual(majority.prompt_version, MAJORITY_PROMPT_VERSION)
        self.assertEqual(GradingPipeline(client).prompt_version, PROMPT_VERSION)
        self.assertNotEqual(MAJORITY_PROMPT_VERSION, PROMPT_VERSION)
        for invalid in (0, 511, True, 512.5, "512"):
            with self.subTest(invalid=invalid), self.assertRaises(HarnessError):
                scripted_majority(client, budget=invalid)

    def test_invalid_reused_reference_fails_before_requests(self):
        client = FakeClient()
        pipeline = scripted_majority(client)
        for mode, text in [("solution", "generated"), ("rubric", "generated"),
                           ("reference_free", ""), ("reference_free", "\ud800")]:
            with self.subTest(mode=mode), self.assertRaises(HarnessError):
                pipeline.grade(case(mode), generated_reference=text)
        self.assertEqual(client.calls, [])

    def test_saved_majority_aggregate_is_recomputed_and_ballots_validated(self):
        source = scripted_majority(FakeClient(rubric_scores(1, 0), rubric_scores(0, 2),
                                                   rubric_scores(2, 2))).grade(case("rubric"))
        mutations = [lambda value: value.update(points=4),
                     lambda value: value.update(verdict="correct"),
                     lambda value: value.update(api_calls=1),
                     lambda value: value["usage"].update(input_tokens=1),
                     lambda value: value["voting"].update(agreement_count=3),
                     lambda value: value["voting"].update(winner="incorrect"),
                     lambda value: value["voting"].update(winner=[]),
                     lambda value: value["voting"].update(total=True),
                     lambda value: value["voting"]["ballots"].pop(),
                     lambda value: value["voting"]["ballots"][0].update(verdict="correct"),
                     lambda value: value["voting"]["ballots"][0].update(voting={}),
                     lambda value: value["voting"]["ballots"][0]["scores"][0].update(points=100),
                     lambda value: value["voting"]["reference_generation"].update(api_calls=1)]
        for mutate in mutations:
            corrupted = deepcopy(source)
            mutate(corrupted)
            with self.subTest(mutation=mutations.index(mutate)), self.assertRaises(HarnessError):
                validate_result(corrupted, case("rubric"))
        detached = validate_result(source, case("rubric"))
        detached["voting"]["ballots"][0]["scores"][0]["reason"] = "Changed"
        self.assertNotEqual(source["voting"]["ballots"][0]["scores"][0]["reason"], "Changed")

    def test_legacy_results_still_validate_without_voting_metadata(self):
        legacy = GradingPipeline(FakeClient(verdict())).grade(case())
        self.assertNotIn("voting", legacy)
        self.assertEqual(legacy["api_calls"], 1)
        self.assertEqual(validate_result(legacy, case()), legacy)


if __name__ == "__main__":
    unittest.main()
