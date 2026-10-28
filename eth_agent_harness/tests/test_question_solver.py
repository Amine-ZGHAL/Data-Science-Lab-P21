"""Pure isolated-solver tests using invented questions and scripted completions."""

from copy import deepcopy
import json
import unittest

from eth_harness.client import ClientError, Completion, EmptyAnswerError
from eth_harness.question_solver import (QUESTION_BASELINE_SYSTEM, QUESTION_STRUCTURE_SYSTEM,
                                         prepare_questions, request_totals, solve_question)
from eth_harness.storage import HarnessError


def questions():
    return {"schema_version": 1, "exam_id": "synthetic", "review_required": True,
            "warnings": ["LOCAL_WARNING_ONLY"], "context": "GLOBAL_CONTEXT: use SI units.",
            "questions": [{"question_id": "1a", "problem": "1", "subproblem": "a",
                           "question": "FIRST_QUESTION: calculate 2 + 3.",
                           "context": "FIRST_CONTEXT: two operands.",
                           "choices": [{"label": "A", "text": "four"}, {"label": "B", "text": "five"}],
                           "source_pages": [1], "max_points": 7},
                          {"question_id": "1b", "problem": "1", "subproblem": "b",
                           "question": "SECOND_QUESTION: calculate 3 + 4.",
                           "context": "SECOND_CONTEXT: addition.", "choices": [],
                           "source_pages": [1], "max_points": None}]}


def prepared_response():
    document = questions()
    return {key: document[key] for key in ("context", "questions", "warnings")}


def completed(payload=None, *, finish="stop", usage=(20, 10)):
    return Completion(json.dumps(payload or {"answer": "ANSWER_ONE_ONLY: five.", "selected_option": "B"}),
                      *usage, finish)


class FakeClient:
    model = "synthetic-model"

    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def complete(self, messages, max_tokens=None):
        self.calls.append((deepcopy(messages), max_tokens))
        value = self.responses.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    def complete_json(self, *args, **kwargs):
        raise AssertionError("Solving and question preparation must remain nonstreaming.")


class QuestionSolverTests(unittest.TestCase):
    def test_each_request_has_only_target_context_and_no_grading_metadata(self):
        document = questions()
        client = FakeClient(completed(), completed({"answer": "Seven.", "selected_option": None}))
        first = solve_question(client, document["questions"][0], shared_context=document["context"])
        second = solve_question(client, document["questions"][1], shared_context=document["context"])
        self.assertEqual(first["answer"]["id"], "1a")
        self.assertEqual(second["answer"]["id"], "1b")
        for index, (messages, budget) in enumerate(client.calls):
            self.assertEqual(messages[0], {"role": "system", "content": QUESTION_BASELINE_SYSTEM})
            self.assertEqual([message["role"] for message in messages], ["system", "user"])
            self.assertIsNone(budget)
            data = json.loads(messages[1]["content"])
            self.assertEqual(set(data), {"question_id", "problem", "subproblem", "question", "context", "shared_context", "choices"})
            self.assertEqual(data["shared_context"], document["context"])
            self.assertNotIn("max_points", data)
            self.assertNotIn("source_pages", data)
            self.assertNotIn("LOCAL_WARNING_ONLY", messages[1]["content"])
            self.assertNotIn("ANSWER_ONE_ONLY", messages[1]["content"])
            other = "SECOND_" if index == 0 else "FIRST_"
            self.assertNotIn(other, messages[1]["content"])

    def test_question_preparation_is_one_separate_call_with_no_invented_reference_fields(self):
        client = FakeClient(completed(prepared_response()))
        document, preparation = prepare_questions(client, "Invented exam transcription.", exam_id="stable_exam")
        self.assertEqual(len(client.calls), 1)
        self.assertIsNone(client.calls[0][1])
        self.assertEqual(client.calls[0][0][0]["content"], QUESTION_STRUCTURE_SYSTEM)
        self.assertIn("Exclude worked solutions, answer keys", QUESTION_STRUCTURE_SYSTEM)
        self.assertEqual(document["exam_id"], "stable_exam")
        self.assertEqual(document["schema_version"], 1)
        self.assertEqual(preparation["status"], "ok")
        self.assertEqual(preparation["source"], "model")
        self.assertEqual(preparation["api_calls"], 1)
        self.assertNotIn("solutions", document)

    def test_extra_reference_fields_or_duplicate_ids_make_preparation_fail(self):
        extra = prepared_response()
        extra["solutions"] = ["REFERENCE_NOT_ALLOWED"]
        duplicate = prepared_response()
        duplicate["questions"][1]["question_id"] = "1a"
        extra_question_field = prepared_response()
        extra_question_field["questions"][0]["solution"] = "REFERENCE_NOT_ALLOWED"
        for payload in (extra, duplicate, extra_question_field):
            with self.subTest(payload=list(payload)):
                document, result = prepare_questions(FakeClient(completed(payload)), "Invented text.", exam_id="exam")
                self.assertIsNone(document)
                self.assertEqual(result["status"], "invalid_output")

    def test_truncated_preparation_is_not_used_as_a_complete_inventory(self):
        document, result = prepare_questions(FakeClient(completed(prepared_response(), finish="length")),
                                             "Invented text.", exam_id="exam")
        self.assertIsNone(document)
        self.assertEqual(result["status"], "truncated")

    def test_canonical_identity_comes_from_inventory_not_model(self):
        question = questions()["questions"][0]
        bad = {"answer": "Five.", "selected_option": "B", "id": "another-question"}
        result = solve_question(FakeClient(completed(bad)), question)
        self.assertEqual(result["status"], "invalid_output")
        self.assertIsNone(result["answer"])
        good = solve_question(FakeClient(completed()), question)
        self.assertEqual({key: good["answer"][key] for key in ("id", "problem", "subproblem")},
                         {"id": "1a", "problem": "1", "subproblem": "a"})

    def test_malformed_and_cut_off_answers_keep_their_raw_output(self):
        question = questions()["questions"][0]
        invalid = solve_question(FakeClient(Completion("Plain text answer", 10, 5, "stop")), question)
        self.assertEqual(invalid["status"], "invalid_output")
        self.assertEqual(invalid["raw_response"], "Plain text answer")
        self.assertIsNone(invalid["answer"])
        truncated = solve_question(FakeClient(completed(finish="length")), question)
        self.assertEqual(truncated["status"], "truncated")
        self.assertIsNotNone(truncated["answer"])
        self.assertEqual(truncated["finish_reason"], "length")

    def test_empty_answer_diagnostics_and_safe_request_errors(self):
        question = questions()["questions"][0]
        empty = EmptyAnswerError(finish_reason="length", input_tokens=10, output_tokens=30,
                                 reasoning_present=True, reasoning_tokens=30)
        result = solve_question(FakeClient(empty), question)
        self.assertEqual(result["status"], "truncated")
        self.assertIsNone(result["answer"])
        self.assertEqual(result["usage"], {"input_tokens": 10, "output_tokens": 30})
        self.assertEqual(result["response_diagnostics"], {"reasoning_present": True, "reasoning_tokens": 30,
                                                         "final_answer_present": False})
        failure = solve_question(FakeClient(RuntimeError("SECRET_PROVIDER_DETAIL")), question)
        self.assertEqual(failure["status"], "failed")
        self.assertNotIn("SECRET_PROVIDER_DETAIL", json.dumps(failure))
        diagnostic = "The Swiss AI connection timed out. No retry was attempted."
        self.assertEqual(solve_question(FakeClient(ClientError(diagnostic)), question)["error"], diagnostic)

    def test_optional_explicit_budget_and_unknown_usage_are_preserved(self):
        client = FakeClient(completed(prepared_response()), completed(usage=(None, 7)))
        _, preparation = prepare_questions(client, "Invented text.", exam_id="exam", budget=8000)
        result = solve_question(client, questions()["questions"][0], budget=8000)
        self.assertEqual([budget for _, budget in client.calls], [8000, 8000])
        self.assertEqual(request_totals(preparation, [result]),
                         {"api_calls": 2, "usage": {"input_tokens": None, "output_tokens": 17}})

    def test_invalid_question_and_budget_stop_before_request(self):
        client = FakeClient()
        invalid = questions()["questions"][0]
        invalid["reference_solution"] = "not allowed"
        with self.assertRaises(HarnessError):
            solve_question(client, invalid)
        with self.assertRaises(HarnessError):
            solve_question(client, questions()["questions"][0], budget=True)
        with self.assertRaises(HarnessError):
            prepare_questions(client, "", exam_id="exam")
        self.assertEqual(client.calls, [])


if __name__ == "__main__":
    unittest.main()
