"""Pure structuring tests using invented text and injected clients only."""

from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace
import unittest

import structuring
from structuring import StructuringError, structure_documents, validate_exam_id


EXAM = "<!-- PDF page 1 -->\nInvented exam. Problem 1(a): what is 2 + 2? A. 3 B. 4\n<!-- PDF page 2 -->\nEnd."
SOLUTIONS = "<!-- PDF page 3 -->\nSOLUTION-SENTINEL: 1(a): 2 + 2 = 4, choice B. 2 points for the correct sum."
RUBRIC = "<!-- PDF page 7 -->\nRUBRIC-SENTINEL: 1(a): Award 2 points for the correct sum."


def question_response():
    return {"context": "Answer the invented arithmetic question.", "questions": [
        {"question_id": "1(a)", "problem": "1", "subproblem": "a",
         "question": "What is 2 + 2?", "context": "Use the supplied choices.",
         "choices": [{"label": "A", "text": "3"}, {"label": "B", "text": "4"}],
         "source_pages": [1], "max_points": 2}], "warnings": []}


def reference_response(*, solutions=True, rubric=True, source="rubric"):
    return {"solutions": ([{"question_id": "1(a)", "solution": "2 + 2 = 4.",
                            "selected_option": "B", "source_pages": [3]}] if solutions else []),
            "rubrics": ([{"question_id": "1(a)", "criteria": [
                {"id": "sum", "description": "Correct sum", "max_points": 2}],
                "source": source, "source_pages": [3 if source == "solutions" else 7]}] if rubric else []),
            "warnings": []}


def completion(value, *, finish="stop", input_tokens=20, output_tokens=10):
    return SimpleNamespace(content=value if isinstance(value, str) else json.dumps(value),
                           finish_reason=finish, input_tokens=input_tokens, output_tokens=output_tokens)


class FakeClient:
    model = "synthetic-structuring-model"

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def complete(self, messages, max_tokens):
        self.calls.append((deepcopy(messages), max_tokens))
        if not self.responses:
            raise AssertionError("Unexpected extra request")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class StructuringTests(unittest.TestCase):
    def test_exam_only_one_uncapped_request_and_separate_schema(self):
        client = FakeClient(completion(question_response()))
        bundle = structure_documents(client, EXAM, exam_id="invented-2026")
        self.assertEqual(set(bundle), {"questions", "solutions", "rubric", "metadata"})
        document = bundle["questions"]
        self.assertEqual(set(document), {"schema_version", "exam_id", "context", "questions", "review_required", "warnings"})
        self.assertEqual(document["schema_version"], 1)
        self.assertEqual(document["exam_id"], "invented-2026")
        self.assertTrue(document["review_required"])
        self.assertEqual(document["questions"], question_response()["questions"])
        self.assertIsNone(bundle["solutions"])
        self.assertIsNone(bundle["rubric"])
        self.assertEqual(len(client.calls), 1)
        self.assertIsNone(client.calls[0][1])
        self.assertEqual(json.loads(client.calls[0][0][1]["content"]), {"exam_markdown": EXAM})
        self.assertIn("do not solve", client.calls[0][0][0]["content"].lower())
        metadata = bundle["metadata"]
        self.assertEqual(metadata["api_calls"], 1)
        self.assertEqual(metadata["model"], client.model)
        self.assertEqual(metadata["usage"], {"input_tokens": 20, "output_tokens": 10})
        self.assertEqual(metadata["source_sha256"], {"exam": hashlib.sha256(EXAM.encode()).hexdigest()})
        self.assertEqual(metadata["reference_warnings"], [])
        self.assertGreaterEqual(metadata["latency_seconds"], 0)

    def test_reference_pass_separated_and_both_documents_provisional(self):
        client = FakeClient(completion(question_response()), completion(reference_response()))
        bundle = structure_documents(client, EXAM, exam_id="test", solutions_markdown=SOLUTIONS, rubric_markdown=RUBRIC)
        self.assertEqual(len(client.calls), 2)
        self.assertEqual([tokens for _, tokens in client.calls], [None, None])
        first = json.dumps(client.calls[0][0])
        self.assertNotIn("SOLUTION-SENTINEL", first)
        self.assertNotIn("RUBRIC-SENTINEL", first)
        second = json.loads(client.calls[1][0][1]["content"])
        self.assertEqual(second["questions"], bundle["questions"]["questions"])
        self.assertEqual(second["solutions_markdown"], SOLUTIONS)
        self.assertEqual(second["rubric_markdown"], RUBRIC)
        self.assertNotIn("exam_markdown", second)
        self.assertNotIn("SOLUTION-SENTINEL", json.dumps(bundle["questions"]))
        for name, list_name in (("solutions", "solutions"), ("rubric", "rubrics")):
            self.assertEqual(set(bundle[name]), {"schema_version", "exam_id", list_name, "review_required", "warnings"})
            self.assertTrue(bundle[name]["review_required"])
        self.assertEqual(bundle["metadata"]["usage"], {"input_tokens": 40, "output_tokens": 20})
        self.assertEqual(set(bundle["metadata"]["source_sha256"]), {"exam", "solutions", "rubric"})

    def test_optional_references_only_create_documents_with_entries(self):
        cases = [
            ({"solutions_markdown": SOLUTIONS}, reference_response(rubric=False), True, False),
            ({"solutions_markdown": SOLUTIONS}, reference_response(source="solutions"), True, True),
            ({"rubric_markdown": RUBRIC}, reference_response(solutions=False), False, True),
            ({"rubric_markdown": RUBRIC}, reference_response(solutions=False, rubric=False), False, False),
        ]
        for inputs, response, has_solutions, has_rubric in cases:
            client = FakeClient(completion(question_response()), completion(response))
            bundle = structure_documents(client, EXAM, exam_id="test", **inputs)
            with self.subTest(inputs=list(inputs)):
                self.assertEqual(bundle["solutions"] is not None, has_solutions)
                self.assertEqual(bundle["rubric"] is not None, has_rubric)
                self.assertEqual(bundle["metadata"]["api_calls"], 2)

    def test_maximum_points_alone_does_not_create_rubric(self):
        client = FakeClient(completion(question_response()), completion(reference_response(rubric=False)))
        bundle = structure_documents(client, EXAM, exam_id="test", solutions_markdown=SOLUTIONS)
        self.assertEqual(bundle["questions"]["questions"][0]["max_points"], 2)
        self.assertIsNone(bundle["rubric"])
        self.assertIn("A bare total is not a rubric", client.calls[1][0][0]["content"])

    def test_local_figure_and_empty_ocr_warnings_are_not_model_dependent(self):
        text = EXAM + "\n[FIGURE OMITTED: consult the original PDF.]\n[NO TEXT EXTRACTED ON THIS PAGE]\n<!-- PDF page 4 -->"
        client = FakeClient(completion(question_response()))
        warnings = structure_documents(client, text, exam_id="test")["questions"]["warnings"]
        self.assertTrue(any("figures" in item for item in warnings))
        self.assertTrue(any("no OCR text" in item for item in warnings))

    def test_reference_warnings_never_enter_question_document(self):
        response = reference_response()
        response["warnings"] = ["REFERENCE-WARNING-SENTINEL"]
        client = FakeClient(completion(question_response()), completion(response))
        bundle = structure_documents(client, EXAM, exam_id="test", solutions_markdown=SOLUTIONS + "\n[FIGURE OMITTED]", rubric_markdown=RUBRIC)
        self.assertNotIn("REFERENCE-WARNING-SENTINEL", json.dumps(bundle["questions"]))
        self.assertIn("REFERENCE-WARNING-SENTINEL", bundle["solutions"]["warnings"])
        self.assertTrue(any("figures" in item for item in bundle["solutions"]["warnings"]))

    def test_missing_page_markers_warn_and_empty_page_references_are_valid(self):
        response = question_response()
        response["questions"][0]["source_pages"] = []
        bundle = structure_documents(FakeClient(completion(response)), "Invented question", exam_id="test")
        self.assertTrue(any("no PDF page markers" in item for item in bundle["questions"]["warnings"]))

    def test_source_without_page_markers_cannot_claim_invented_page_numbers(self):
        with self.assertRaises(StructuringError):
            structure_documents(FakeClient(completion(question_response())), "Invented question", exam_id="test")
        response = reference_response(rubric=False)
        client = FakeClient(completion(question_response()), completion(response))
        with self.assertRaises(StructuringError):
            structure_documents(client, EXAM, exam_id="test", solutions_markdown="Invented solution without page markers.")
        response = reference_response(solutions=False)
        client = FakeClient(completion(question_response()), completion(response))
        with self.assertRaises(StructuringError):
            structure_documents(client, EXAM, exam_id="test", rubric_markdown="Invented rubric without page markers.")

    def test_reference_warnings_survive_when_no_reference_documents_are_produced(self):
        response = reference_response(solutions=False, rubric=False)
        response["warnings"] = ["REFERENCE-ONLY-WARNING-SENTINEL: No explicit marking conditions found."]
        client = FakeClient(completion(question_response()), completion(response))
        bundle = structure_documents(client, EXAM, exam_id="test", rubric_markdown=RUBRIC + "\n[NO TEXT EXTRACTED]")
        self.assertIsNone(bundle["solutions"])
        self.assertIsNone(bundle["rubric"])
        self.assertIn(response["warnings"][0], bundle["metadata"]["reference_warnings"])
        self.assertTrue(any("no OCR text" in warning for warning in bundle["metadata"]["reference_warnings"]))
        self.assertNotIn("REFERENCE-ONLY-WARNING-SENTINEL", json.dumps(bundle["questions"]))

    def test_invalid_source_text_and_exam_id_fail_before_calls(self):
        for identifier in ("../escape", "bad/name", "", ".", "a" * 81, None, "a\n"):
            with self.subTest(identifier=identifier), self.assertRaises(StructuringError):
                validate_exam_id(identifier)
        self.assertEqual(validate_exam_id("ETH-2026_exam.1"), "ETH-2026_exam.1")
        variants = [None, "", " ", "x\x00", "\ud800"]
        for text in variants:
            client = FakeClient()
            with self.subTest(kind=type(text)), self.assertRaises(StructuringError):
                structure_documents(client, text, exam_id="test")
            self.assertFalse(client.calls)
        for name in ("solutions_markdown", "rubric_markdown"):
            client = FakeClient()
            with self.assertRaises(StructuringError):
                structure_documents(client, EXAM, exam_id="test", **{name: ""})
            self.assertFalse(client.calls)

    def test_source_documents_can_exceed_former_four_mib_limit(self):
        padding = "é" * (3 * 1024 * 1024)
        exam, solutions, rubric = (text + padding for text in (EXAM, SOLUTIONS, RUBRIC))
        client = FakeClient(completion(question_response()), completion(reference_response()))
        bundle = structure_documents(client, exam, exam_id="test", solutions_markdown=solutions,
                                     rubric_markdown=rubric)
        first = json.loads(client.calls[0][0][1]["content"])
        second = json.loads(client.calls[1][0][1]["content"])
        self.assertEqual(first["exam_markdown"], exam)
        self.assertEqual(second["solutions_markdown"], solutions)
        self.assertEqual(second["rubric_markdown"], rubric)
        self.assertEqual(bundle["metadata"]["source_sha256"], {
            name: hashlib.sha256(text.encode()).hexdigest()
            for name, text in (("exam", exam), ("solutions", solutions), ("rubric", rubric))})

    def test_combined_request_can_exceed_former_thirty_two_mib_cap(self):
        payload = {"context": "x" * (32 * 1024 * 1024 + 1)}
        client = FakeClient(completion(question_response()))
        response = structuring._Requests(client).complete("Invented structuring instructions", payload)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(response, question_response())
        self.assertEqual(json.loads(client.calls[0][0][1]["content"]), payload)
        self.assertIsNone(client.calls[0][1])

    def test_generated_question_text_can_exceed_former_output_caps(self):
        response = question_response()
        response["context"] = "x" * (8 * 1024 * 1024 + 1)
        response["questions"][0]["question"] = "q" * 100_001
        response["questions"][0]["choices"][0]["text"] = "c" * 10_001
        response["warnings"] = ["w" * 2001]
        bundle = structure_documents(FakeClient(completion(response)), EXAM, exam_id="test")
        self.assertEqual(bundle["questions"]["context"], response["context"])
        self.assertEqual(bundle["questions"]["questions"], response["questions"])
        self.assertIn(response["warnings"][0], bundle["questions"]["warnings"])

    def test_bad_model_id_rejected_before_calls(self):
        for model in (None, "", "m\n", "m" * 513):
            client = FakeClient()
            client.model = model
            with self.subTest(model=model), self.assertRaises(StructuringError):
                structure_documents(client, EXAM, exam_id="test")
            self.assertFalse(client.calls)

    def test_generated_reference_text_has_no_length_ceiling(self):
        response = reference_response()
        response["solutions"][0]["solution"] = "s" * 100_001
        response["rubrics"][0]["criteria"][0]["description"] = "r" * 10_001
        client = FakeClient(completion(question_response()), completion(response))
        bundle = structure_documents(client, EXAM, exam_id="test", solutions_markdown=SOLUTIONS, rubric_markdown=RUBRIC)
        self.assertEqual(bundle["solutions"]["solutions"], response["solutions"])
        self.assertEqual(bundle["rubric"]["rubrics"], response["rubrics"])

    def test_invalid_question_schema_and_labels_rejected(self):
        variants = []
        for field, value in (("question_id", "../bad"), ("problem", ""), ("subproblem", []),
                             ("question", ""), ("context", None), ("max_points", True),
                             ("max_points", 0), ("max_points", -1), ("max_points", float("inf")),
                             ("max_points", "2"), ("solution", "Must not be present")):
            response = question_response()
            response["questions"][0][field] = value
            variants.append(response)
        variants += [{**question_response(), "extra": "not allowed"},
                     {**question_response(), "questions": []},
                     {**question_response(), "questions": question_response()["questions"] * 2},
                     {**question_response(), "questions": question_response()["questions"] * 501}]
        for response in variants:
            client = FakeClient(completion(response))
            with self.subTest(response_fields=list(response)), self.assertRaises(StructuringError):
                structure_documents(client, EXAM, exam_id="test")

    def test_duplicate_choices_and_invalid_question_pages_rejected(self):
        for field, value in (("choices", [{"label": "A", "text": "3"}] * 2),
                             ("choices", [{"label": "A", "text": ""}]),
                             ("source_pages", [3]), ("source_pages", [True]),
                             ("source_pages", [1, 1]), ("source_pages", [0]),
                             ("source_pages", [1.0]), ("source_pages", "1")):
            response = question_response()
            response["questions"][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(StructuringError):
                structure_documents(FakeClient(completion(response)), EXAM, exam_id="test")

    def test_reference_ids_choices_and_pages_are_checked_against_correct_source(self):
        for kind, field, value in (("solutions", "question_id", "missing"),
                                  ("solutions", "selected_option", "C"),
                                  ("solutions", "selected_option", "B, B"),
                                  ("solutions", "source_pages", [7]),
                                  ("rubrics", "question_id", "missing"),
                                  ("rubrics", "source", "exam"),
                                  ("rubrics", "source_pages", [3])):
            response = reference_response()
            response[kind][0][field] = value
            client = FakeClient(completion(question_response()), completion(response))
            with self.subTest(kind=kind, field=field), self.assertRaises(StructuringError):
                structure_documents(client, EXAM, exam_id="test", solutions_markdown=SOLUTIONS, rubric_markdown=RUBRIC)

    def test_duplicate_and_extra_reference_fields_rejected(self):
        variants = [{**reference_response(), "extra": True}]
        for kind in ("solutions", "rubrics"):
            response = reference_response()
            response[kind] *= 2
            variants.append(response)
            response = reference_response()
            response[kind][0]["extra"] = True
            variants.append(response)
        for response in variants:
            with self.assertRaises(StructuringError):
                structure_documents(FakeClient(completion(question_response()), completion(response)),
                                    EXAM, exam_id="test", solutions_markdown=SOLUTIONS, rubric_markdown=RUBRIC)

    def test_reference_entries_require_their_source_document(self):
        client = FakeClient(completion(question_response()), completion(reference_response()))
        with self.assertRaises(StructuringError):
            structure_documents(client, EXAM, exam_id="test", rubric_markdown=RUBRIC)
        client = FakeClient(completion(question_response()), completion(reference_response()))
        with self.assertRaises(StructuringError):
            structure_documents(client, EXAM, exam_id="test", solutions_markdown=SOLUTIONS)

    def test_criteria_require_unique_ids_and_positive_finite_points(self):
        for field, value in (("id", "bad.id"), ("description", ""), ("max_points", True),
                             ("max_points", 0), ("max_points", -1), ("max_points", 1001),
                             ("max_points", float("nan")), ("max_points", "2")):
            response = reference_response()
            response["rubrics"][0]["criteria"][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(StructuringError):
                structure_documents(FakeClient(completion(question_response()), completion(response)),
                                    EXAM, exam_id="test", solutions_markdown=SOLUTIONS, rubric_markdown=RUBRIC)
        for criteria in ([], reference_response()["rubrics"][0]["criteria"] * 2):
            response = reference_response()
            response["rubrics"][0]["criteria"] = criteria
            with self.assertRaises(StructuringError):
                structure_documents(FakeClient(completion(question_response()), completion(response)),
                                    EXAM, exam_id="test", solutions_markdown=SOLUTIONS, rubric_markdown=RUBRIC)

    def test_multiple_selected_choices_and_null_question_points(self):
        questions = question_response()
        questions["questions"][0]["max_points"] = None
        references = reference_response(rubric=False)
        references["solutions"][0]["selected_option"] = "A, B"
        bundle = structure_documents(FakeClient(completion(questions), completion(references)), EXAM,
                                     exam_id="test", solutions_markdown=SOLUTIONS)
        self.assertIsNone(bundle["questions"]["questions"][0]["max_points"])
        self.assertEqual(bundle["solutions"]["solutions"][0]["selected_option"], "A, B")

    def test_truncated_api_and_malformed_errors_are_safe_and_never_retried(self):
        invalid = [RuntimeError("PRIVATE_PROVIDER_SENTINEL"),
                   completion("PRIVATE_RESPONSE_SENTINEL"),
                   completion('{"context":"a","context":"b","questions":[],"warnings":[]}'),
                   completion(question_response(), finish="length"), completion([], finish="stop")]
        for response in invalid:
            client = FakeClient(response)
            with self.subTest(response=type(response)), self.assertRaises(StructuringError) as error:
                structure_documents(client, EXAM, exam_id="test")
            self.assertNotIn("PRIVATE_", str(error.exception))
            self.assertEqual(len(client.calls), 1)
        client = FakeClient(completion(question_response()), RuntimeError("PRIVATE_REFERENCE_PROVIDER_SENTINEL"))
        with self.assertRaises(StructuringError) as error:
            structure_documents(client, EXAM, exam_id="test", solutions_markdown=SOLUTIONS)
        self.assertNotIn("PRIVATE_", str(error.exception))
        self.assertEqual(len(client.calls), 2)

    def test_unknown_usage_stays_unknown_and_invalid_usage_is_rejected(self):
        client = FakeClient(completion(question_response(), input_tokens=None, output_tokens=4),
                            completion(reference_response(rubric=False), input_tokens=5, output_tokens=6))
        result = structure_documents(client, EXAM, exam_id="test", solutions_markdown=SOLUTIONS)
        self.assertEqual(result["metadata"]["usage"], {"input_tokens": None, "output_tokens": 10})
        for value in (True, -1, "2", 0.5, 2**63):
            with self.subTest(value=value), self.assertRaises(StructuringError):
                structure_documents(FakeClient(completion(question_response(), input_tokens=value)), EXAM, exam_id="test")


if __name__ == "__main__":
    unittest.main()
