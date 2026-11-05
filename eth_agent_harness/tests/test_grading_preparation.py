"""Shared marking preparation uses invented sources and offline completions."""

from copy import deepcopy
import json
import unittest

from eth_harness.exam_scoring import build_exam_score
from eth_harness.grading_preparation import (FAILURE_REASON, LEGACY_POLICY, POLICY,
                                             prepare_marking, validate_marking)
from eth_harness.storage import HarnessError
from test_multimodal_grading import (CompleteOnlyClient, StreamingClient,
                                     image_snapshot, image_urls, text_content)


def read_response(*points, parent=10, supported=True, reason=""):
    return {"questions": [{"question_id": identifier, "max_points": maximum,
                           "evidence": f"{identifier} [{maximum} points]" if maximum is not None else "",
                           "marking_instructions": ""} for identifier, maximum in points],
            "problem_max_points": parent, "problem_evidence": f"Problem 1 [{parent} points]" if parent else "",
            "marking_instructions": "", "supported": supported, "reason": reason}


def prepared(mode="markdown", *, canonical=False, missing=False):
    image = image_snapshot("exam/diagram.png")
    reference = image_snapshot("solution/page.png", color=(3, 9, 27))
    shared = "Synthetic shared context: g = 10."
    text = "Problem 1: a [2 points], b [8 points]."
    run = {"source_mode": "extracted", "model": "PRIVATE_MODEL_SENTINEL",
           "grading": {"notes": "PRIVATE_MANUAL_SENTINEL"}}
    if mode == "markdown":
        run.update(execution_mode="markdown_questions",
                   markdown_split={"context": shared, "questions": [{"id": "mdq_1", "problem": "1", "markdown": text}]},
                   markdown_answer_questions={"solver_a": "mdq_1", "solver_b": "mdq_1"},
                   markdown_question_images={"mdq_1": [image]})
    elif mode == "pdf":
        run.update(source_mode="pdf_pages", pdf_batches=[{"id": "batch_1", "label": "Problem 1"}],
                   pdf_answer_batches={"solver_a": "batch_1", "solver_b": "batch_1"},
                   pdf_batch_images={"batch_1": [image]})
    materials, cases, inventory, questions = [], [], [], []
    for part in ("a", "b"):
        answer_id = "solver_" + part
        identifier = "canonical_" + part if canonical else answer_id
        absent = missing and part == "b"
        inventory.append({"question_id": identifier, "answer_id": None if absent else answer_id,
                          "problem": "1", "subproblem": part, "max_points": None,
                          "rubric_max_points": None})
        questions.append({"question_id": identifier, "problem": "1", "subproblem": part,
                          "question": "Original question " + part, "context": "Local givens.",
                          "choices": [], "source_pages": [1], "max_points": None})
        if not absent:
            materials.append({"answer_id": answer_id, "question": "Original question " + part,
                              "rubric": [], "reference_solution": "Official solution " + part})
            cases.append({"question_id": answer_id, "question": "Original question " + part,
                          "context": shared, "answer": {"text": "PRIVATE_CANDIDATE_SENTINEL", "selected_option": "A"},
                          "rubric": [], "reference_solution": "Official solution " + part,
                          "images": [deepcopy(image)], "reference_images": [deepcopy(reference)]})
    document = {"schema_version": 1, "exam_id": "invented", "review_required": False,
                "warnings": [], "context": shared, "questions": questions}
    run["solver_questions"] = document
    return run, materials, cases, inventory


class SharedMarkingPreparationTests(unittest.TestCase):
    def test_markdown_exact_problem_context_and_solution_pages_read_once_without_answers(self):
        inputs = prepared()
        original = deepcopy(inputs)
        client = StreamingClient(read_response(("solver_a", 2), ("solver_b", 8)))
        result = prepare_marking(*inputs, client)
        self.assertEqual(inputs, original)
        self.assertEqual(len(client.calls), 1)
        messages, cap = client.calls[0]
        self.assertIsNone(cap)
        data = json.loads(messages[1]["content"][0]["text"])
        self.assertEqual(data["question_sources"], [{"question": inputs[0]["markdown_split"]["questions"][0]["markdown"],
                                                    "context": inputs[0]["markdown_split"]["context"]}])
        self.assertEqual([item["question_id"] for item in data["questions"]], ["solver_a", "solver_b"])
        self.assertEqual(len(image_urls(messages)), 2)
        self.assertIn("Official solution page (reference material): solution/page.png", text_content(messages))
        for sentinel in ("PRIVATE_CANDIDATE_SENTINEL", "PRIVATE_MODEL_SENTINEL", "PRIVATE_MANUAL_SENTINEL"):
            self.assertNotIn(sentinel, json.dumps(messages))
        self.assertEqual(result["marking"]["policy"], POLICY)
        self.assertEqual(result["marking"]["batches"][0]["source_kinds"],
                         ["question_text", "question_images", "solution_text", "solution_images"])
        self.assertEqual([item["max_points"] for item in result["inventory"]], [2, 8])
        self.assertEqual([item["rubric_max_points"] for item in result["inventory"]], [2, 8])
        grades = [{"question_id": "solver_" + part, "mode": "rubric", "status": "graded", "verdict": "correct",
                   "points": points, "max_points": maximum} for part, points, maximum in (("a", 2, 2), ("b", 4, 8))]
        score = build_exam_score(result["inventory"], grades)
        self.assertEqual((score["points"], score["max_points"], score["percent"]), (6, 10, 60))

    def test_pdf_uses_same_reader_and_sources_policy(self):
        result = prepare_marking(*prepared("pdf"), StreamingClient(read_response(("solver_a", 2), ("solver_b", 8))))
        self.assertEqual(result["marking"]["policy"], POLICY)
        self.assertEqual(result["marking"]["batches"][0]["batch_id"], "batch_1")
        self.assertEqual(result["marking"]["batches"][0]["source_kinds"],
                         ["question_images", "solution_text", "solution_images"])

    def test_incomplete_printed_allocations_reach_the_score_denominator(self):
        for mode in ("markdown", "pdf", "structured"):
            with self.subTest(mode=mode):
                result = prepare_marking(*prepared(mode), StreamingClient(
                    read_response(("solver_a", 2), ("solver_b", 6), parent=10)))
                grades = [{"question_id": "solver_" + part, "mode": "rubric", "status": "graded",
                           "verdict": "correct", "points": maximum, "max_points": maximum}
                          for part, maximum in (("a", 2), ("b", 6))]
                score = build_exam_score(result["inventory"], grades)
                self.assertEqual((score["points"], score["max_points"], score["status"]), (8, 10, "incomplete"))
                self.assertIsNone(score["percent"])
                self.assertTrue(score["points_are_subtotal"])

    def test_missing_printed_allocation_remains_unknown_after_preparation(self):
        result = prepare_marking(*prepared(), StreamingClient(read_response(("solver_a", 2), ("solver_b", None))))
        grades = [{"question_id": "solver_a", "mode": "rubric", "status": "graded",
                   "verdict": "correct", "points": 2, "max_points": 2},
                  {"question_id": "solver_b", "mode": "solution", "status": "graded",
                   "verdict": "correct", "points": None, "max_points": None}]
        score = build_exam_score(result["inventory"], grades)
        self.assertEqual((score["points"], score["max_points"], score["status"]), (2, 10, "incomplete"))
        self.assertIsNone(score["percent"])
        self.assertIsNone(result["inventory"][1]["max_points"])
        self.assertFalse(result["materials"][1]["rubric"])

    def test_structured_source_and_external_ids_preserve_canonical_targets_and_answer_mapping(self):
        inputs = prepared("structured", canonical=True, missing=True)
        client = CompleteOnlyClient(read_response(("canonical_a", 2), ("canonical_b", 8)))
        document = deepcopy(inputs[0]["solver_questions"])
        inputs[0]["solver_questions"]["questions"] = []  # Explicit canonical document wins.
        result = prepare_marking(*inputs, client, questions=document)
        payload = json.loads(client.calls[0][0][1]["content"][0]["text"])
        self.assertEqual([item["question_id"] for item in payload["question_sources"]], ["canonical_a", "canonical_b"])
        self.assertIn("Local givens.", payload["question_sources"][0]["context"])
        self.assertEqual(result["materials"][0]["answer_id"], "solver_a")
        self.assertEqual(result["materials"][0]["rubric"][0]["max_points"], 2)
        self.assertEqual(result["inventory"][1]["max_points"], 8)
        self.assertIsNone(result["inventory"][1]["answer_id"])

    def test_markdown_external_ids_and_missing_answer_share_original_problem(self):
        inputs = prepared(canonical=True, missing=True)
        client = StreamingClient(read_response(("canonical_a", 2), ("canonical_b", 8)))
        result = prepare_marking(*inputs, client)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(result["marking"]["batches"][0]["batch_id"], "mdq_1")
        self.assertEqual([item["max_points"] for item in result["inventory"]], [2, 8])
        self.assertEqual(result["cases"][0]["rubric"][0]["max_points"], 2)

    def test_provided_rubric_and_known_maximum_survive_missing_printed_points(self):
        inputs = prepared()
        criteria = [{"id": "given", "max_points": 2, "description": "Supplied criterion."}]
        inputs[1][0]["rubric"] = deepcopy(criteria)
        inputs[2][0]["rubric"] = deepcopy(criteria)
        inputs[3][0].update(max_points=2, rubric_max_points=2)
        result = prepare_marking(*inputs, StreamingClient(read_response(("solver_a", None), ("solver_b", 8))))
        self.assertEqual(result["materials"][0]["rubric"], criteria)
        self.assertEqual(result["cases"][0]["rubric"], criteria)
        self.assertEqual(result["inventory"][0]["max_points"], 2)
        self.assertTrue(result["marking"]["warnings"])

    def test_parent_total_and_unsupported_rules_never_create_invented_allocations(self):
        for reply in (read_response(("solver_a", None), ("solver_b", None)),
                      read_response(("solver_a", 10), ("solver_b", 10)),
                      read_response(("solver_a", 2), ("solver_b", 8), supported=False, reason="Negative marks.")):
            with self.subTest(reply=reply):
                result = prepare_marking(*prepared(), StreamingClient(reply))
                self.assertEqual([item["max_points"] for item in result["inventory"]], [None, None])
                self.assertTrue(all(not case["rubric"] for case in result["cases"]))
                self.assertEqual(result["marking"]["batches"][0]["status"], "needs_review")

    def test_failure_is_saved_without_retry_or_provider_details(self):
        client = StreamingClient(RuntimeError("PRIVATE_PROVIDER_SENTINEL"))
        result = prepare_marking(*prepared(), client)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(result["marking"]["batches"][0]["reason"], FAILURE_REASON)
        self.assertEqual(result["marking"]["batches"][0]["api_calls"], 1)
        self.assertNotIn("PRIVATE_PROVIDER_SENTINEL", json.dumps(result))

    def test_replacement_candidate_answers_never_reach_point_reader(self):
        inputs = prepared()
        inputs[2][0]["answer"] = {"text": "WRONG_CUSTOM_TEST_SENTINEL", "selected_option": None}
        client = StreamingClient(read_response(("solver_a", 2), ("solver_b", 8)))
        prepare_marking(*inputs, client)
        self.assertNotIn("WRONG_CUSTOM_TEST_SENTINEL", json.dumps(client.calls))

    def test_legacy_saved_marking_metadata_remains_valid_without_source_kinds(self):
        marking = prepare_marking(*prepared(), StreamingClient(read_response(("solver_a", 2), ("solver_b", 8))))["marking"]
        marking["policy"] = LEGACY_POLICY
        for batch in marking["batches"]:
            del batch["source_kinds"]
        self.assertEqual(validate_marking(marking), marking)
        for policy, change in ((POLICY, None), (LEGACY_POLICY, ["question_text"])):
            invalid = deepcopy(marking)
            invalid["policy"] = policy
            if change is not None:
                invalid["batches"][0]["source_kinds"] = change
            with self.assertRaises(HarnessError):
                validate_marking(invalid)

    def test_invalid_new_source_kinds_are_rejected_and_metadata_is_detached(self):
        marking = prepare_marking(*prepared(), StreamingClient(read_response(("solver_a", 2), ("solver_b", 8))))["marking"]
        for kinds in ([], ["candidate_answer"], ["question_text", "question_text"], "question_text", [None]):
            invalid = deepcopy(marking)
            invalid["batches"][0]["source_kinds"] = kinds
            with self.assertRaises(HarnessError):
                validate_marking(invalid)
        detached = validate_marking(marking)
        detached["batches"][0]["source_kinds"].clear()
        self.assertTrue(marking["batches"][0]["source_kinds"])

    def test_legacy_run_without_canonical_inventory_does_not_read_points(self):
        inputs = prepared()
        client = StreamingClient()
        result = prepare_marking(*inputs[:3], None, client)
        self.assertIsNone(result["marking"])
        self.assertIsNone(result["inventory"])
        self.assertEqual(result["cases"], inputs[2])
        self.assertEqual(client.calls, [])


if __name__ == "__main__":
    unittest.main()
