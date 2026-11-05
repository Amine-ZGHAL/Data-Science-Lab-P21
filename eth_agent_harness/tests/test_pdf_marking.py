"""Printed exam points use synthetic pixels and offline scripted completions."""

from copy import deepcopy
import json
import unittest

from eth_harness.exam_scoring import build_exam_score
from eth_harness.grading_pipeline import GradingPipeline
from eth_harness.pdf_marking import (FAILURE_REASON, MARKING_SYSTEM, prepare_pdf_marking,
                                     validate_marking)
from eth_harness.storage import HarnessError
from test_multimodal_grading import (CompleteOnlyClient, StreamingClient, image_snapshot,
                                     image_urls)


def question(identifier, points, *, evidence=None, rules=""):
    return {"question_id": identifier, "max_points": points,
            "evidence": evidence if evidence is not None else f"Subpart {identifier} [{points} points]" if points else "",
            "marking_instructions": rules}


def response(*items, parent=None, rules="", supported=True, reason=""):
    return {"questions": list(items), "problem_max_points": parent,
            "problem_evidence": f"Problem 1: {parent} points" if parent else "",
            "marking_instructions": rules, "supported": supported, "reason": reason}


def prepared(*, second_batch=False, existing_rubric=False):
    image = image_snapshot("pdf_pages/invented/page_0001.png")
    reference_image = image_snapshot("pdf_pages/invented-solution/page_0003.png", color=(9, 1, 3))
    run = {"source_mode": "pdf_pages", "model": "SOLVER_MODEL_SENTINEL",
           "grading": {"notes": "PREVIOUS_GRADE_SENTINEL"},
           "pdf_batches": [{"id": "batch_1", "label": "Problem 1"}],
           "pdf_answer_batches": {"b1_a": "batch_1", "b1_b": "batch_1"},
           "pdf_batch_images": {"batch_1": [image]},
           "pdf_solution_images": {"batch_1": [reference_image]}}
    if second_batch:
        run["pdf_batches"].append({"id": "batch_2", "label": "Problem 2"})
        run["pdf_answer_batches"]["b1_b"] = "batch_2"
        run["pdf_batch_images"]["batch_2"] = [image_snapshot("pdf_pages/invented/page_0002.png")]
    rubric = [{"id": "existing", "max_points": 3, "description": "Existing user rubric."}] if existing_rubric else []
    materials, cases, inventory = [], [], []
    for index, identifier in enumerate(("b1_a", "b1_b")):
        criteria = deepcopy(rubric if index == 0 else [])
        materials.append({"answer_id": identifier, "question": "Synthetic question text.",
                          "rubric": criteria, "reference_solution": "REFERENCE_SOLUTION_SENTINEL"})
        cases.append({"question_id": identifier, "question": "Synthetic question text.", "context": "Context.",
                      "answer": {"text": "CANDIDATE_ANSWER_SENTINEL", "selected_option": "A"},
                      "rubric": deepcopy(criteria), "reference_solution": "REFERENCE_SOLUTION_SENTINEL",
                      "images": [deepcopy(image)], "reference_images": [deepcopy(reference_image)]})
        inventory.append({"question_id": identifier, "answer_id": identifier,
                          "problem": "2" if second_batch and index else "1", "subproblem": "b" if index else "a",
                          "max_points": None, "rubric_max_points": 3 if criteria else None,
                          "solver_status": "ok"})
    return run, materials, cases, inventory


class PrintedMarkingTests(unittest.TestCase):
    def test_reads_question_and_official_sources_without_candidate_or_solver_metadata(self):
        inputs = prepared()
        client = StreamingClient(response(question("b1_a", 2), question("b1_b", 8), parent=10))
        progress = []
        result = prepare_pdf_marking(*inputs, client, progress=progress.append)
        self.assertEqual(len(client.calls), 1)
        messages, cap = client.calls[0]
        self.assertIsNone(cap)
        self.assertEqual(client.complete_calls, 0)
        self.assertEqual(messages[0]["content"], MARKING_SYSTEM)
        self.assertEqual(json.loads(messages[1]["content"][0]["text"]), {
            "page_group": "Problem 1", "questions": [{"question_id": "b1_a", "problem": "1", "subproblem": "a"},
                                                        {"question_id": "b1_b", "problem": "1", "subproblem": "b"}],
            "question_sources": [], "reference_solutions": [
                {"question_id": "b1_a", "text": "REFERENCE_SOLUTION_SENTINEL"},
                {"question_id": "b1_b", "text": "REFERENCE_SOLUTION_SENTINEL"}]})
        self.assertEqual(image_urls(messages), [inputs[0]["pdf_batch_images"]["batch_1"][0]["data_url"],
                                                inputs[0]["pdf_solution_images"]["batch_1"][0]["data_url"]])
        for secret in ("CANDIDATE_ANSWER_SENTINEL", "SOLVER_MODEL_SENTINEL", "PREVIOUS_GRADE_SENTINEL"):
            self.assertNotIn(secret, json.dumps(messages))
        self.assertIn("REFERENCE_SOLUTION_SENTINEL", json.dumps(messages))
        self.assertIn(inputs[0]["pdf_solution_images"]["batch_1"][0]["data_url"], json.dumps(messages))
        self.assertEqual(result["marking"]["batches"][0]["source_kinds"],
                         ["question_images", "solution_text", "solution_images"])
        self.assertTrue(progress)
        self.assertEqual(result["marking"]["batches"][0]["status"], "read")
        self.assertNotIn("data_url", json.dumps(result["marking"]))

    def test_explicit_two_and_eight_points_use_actual_partial_credit(self):
        result = prepare_pdf_marking(*prepared(), StreamingClient(response(question("b1_a", 2), question("b1_b", 8), parent=10)))
        self.assertEqual([item["max_points"] for item in result["inventory"]], [2, 8])
        self.assertEqual([item["rubric_max_points"] for item in result["inventory"]], [2, 8])
        grader = StreamingClient(*[
            {"scores": [{"criterion_id": "printed_points", "points": value, "reason": "Demonstrated correct intermediate work."}],
             "review_required": False, "review_reason": ""} for value in (2, 4)])
        grades = [GradingPipeline(grader).grade(case) for case in result["cases"]]
        score = build_exam_score(result["inventory"], grades)
        self.assertEqual((score["points"], score["max_points"], score["percent"], score["policy"]), (6, 10, 60, "provided_points"))
        self.assertEqual([grade["points"] for grade in grades], [2, 4])
        self.assertIn("actual partial credit", result["cases"][1]["rubric"][0]["description"])
        self.assertIn("fixed 50%", result["cases"][1]["rubric"][0]["description"])

    def test_input_objects_and_saved_run_are_not_mutated(self):
        inputs = prepared()
        original = deepcopy(inputs)
        result = prepare_pdf_marking(*inputs, CompleteOnlyClient(response(question("b1_a", 2), question("b1_b", 8))))
        self.assertEqual(inputs, original)
        result["cases"][0]["images"][0]["path"] = "different"
        result["materials"][0]["reference_solution"] = "different"
        self.assertEqual(inputs, original)
        self.assertEqual(result["marking"]["batches"][0]["usage"], {"input_tokens": 20, "output_tokens": 10})

    def test_existing_rubric_is_preserved_and_conflicting_printed_maximum_is_not_hidden(self):
        inputs = prepared(existing_rubric=True)
        result = prepare_pdf_marking(*inputs, StreamingClient(response(question("b1_a", 2), question("b1_b", 8))))
        self.assertEqual(result["materials"][0]["rubric"], inputs[1][0]["rubric"])
        self.assertEqual(result["cases"][0]["rubric"], inputs[2][0]["rubric"])
        self.assertEqual((result["inventory"][0]["max_points"], result["inventory"][0]["rubric_max_points"]), (2, 3))
        score = build_exam_score(result["inventory"], [])
        self.assertEqual(score["status"], "unavailable")
        self.assertEqual(score["conflict_count"], 1)

    def test_parent_only_total_is_not_repeated_or_automatically_split(self):
        result = prepare_pdf_marking(*prepared(), StreamingClient(response(question("b1_a", None), question("b1_b", None), parent=10)))
        self.assertEqual([item["max_points"] for item in result["inventory"]], [None, None])
        self.assertTrue(all(not item["rubric"] for item in result["cases"]))
        self.assertEqual(result["marking"]["batches"][0]["status"], "needs_review")
        self.assertTrue(result["marking"]["warnings"])
        self.assertTrue(any("whole-problem total" in warning for warning in result["marking"]["warnings"]))
        score = build_exam_score(result["inventory"], [])
        self.assertEqual((score["policy"], score["status"], score["max_points"]), ("provided_points", "incomplete", 10))
        self.assertIsNone(score["percent"])

    def test_incomplete_target_set_preserves_visible_subpart_points_below_parent(self):
        inputs = prepared()
        result = prepare_pdf_marking(*inputs, StreamingClient(response(question("b1_a", 2), question("b1_b", 3), parent=10)))
        self.assertEqual([item["max_points"] for item in result["inventory"]], [2, 3])
        self.assertTrue(any("missing subparts" in warning for warning in result["marking"]["warnings"]))

    def test_long_unsupported_reason_is_saved_without_truncating_warning(self):
        reason = "Invented marking explanation. " * 1000
        result = prepare_pdf_marking(*prepared(), StreamingClient(response(
            question("b1_a", 2), question("b1_b", 8), supported=False, reason=reason)))
        self.assertTrue(result["marking"]["warnings"][0].endswith(reason))
        self.assertEqual(result["marking"]["batches"][0]["reason"], reason)
        self.assertEqual(result["marking"]["batches"][0]["status"], "needs_review")

    def test_missing_run_images_use_frozen_case_images_without_source_file_access(self):
        inputs = prepared()
        inputs[0]["pdf_batch_images"] = {}
        client = StreamingClient(response(question("b1_a", 2), question("b1_b", 8)))
        result = prepare_pdf_marking(*inputs, client)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(result["marking"]["batches"][0]["status"], "read")
        self.assertEqual(result["marking"]["batches"][0]["api_calls"], 1)
        self.assertIn(inputs[2][0]["images"][0]["data_url"], image_urls(client.calls[0][0]))

    def test_repeated_parent_maximum_is_rejected_as_unsupported_and_requires_review(self):
        result = prepare_pdf_marking(*prepared(), StreamingClient(response(question("b1_a", 10), question("b1_b", 10), parent=10)))
        self.assertEqual([item["max_points"] for item in result["inventory"]], [None, None])
        batch = result["marking"]["batches"][0]
        self.assertFalse(batch["supported"])
        self.assertEqual(batch["status"], "needs_review")
        self.assertIn("conflict", batch["reason"])

    def test_explicit_equal_allocation_and_partial_credit_rules_are_retained(self):
        rules = "The two subparts are worth 5 points each. Award 1 point for a correct unit."
        result = prepare_pdf_marking(*prepared(), StreamingClient(response(
            question("b1_a", 5, evidence=rules), question("b1_b", 5, evidence=rules), parent=10, rules=rules)))
        self.assertEqual([item["max_points"] for item in result["inventory"]], [5, 5])
        for case in result["cases"]:
            self.assertIn(rules, case["rubric"][0]["description"])

    def test_negative_marking_rule_is_flagged_instead_of_silently_simulated(self):
        result = prepare_pdf_marking(*prepared(), StreamingClient(response(
            question("b1_a", 2), question("b1_b", 8), rules="Deduct 1 point for each wrong choice.",
            supported=False, reason="Negative marking is not supported by zero-to-maximum rubrics.")))
        self.assertTrue(all(not item["rubric"] for item in result["cases"]))
        self.assertEqual(result["marking"]["batches"][0]["status"], "needs_review")
        self.assertIn("Negative marking", result["marking"]["warnings"][0])

    def test_reader_failure_has_no_provider_details_or_retry_and_other_groups_continue(self):
        client = StreamingClient(RuntimeError("PRIVATE_PROVIDER_ERROR_SENTINEL"), response(question("b1_b", 8)))
        result = prepare_pdf_marking(*prepared(second_batch=True), client)
        self.assertEqual(len(client.calls), 2)
        self.assertEqual([batch["api_calls"] for batch in result["marking"]["batches"]], [1, 1])
        self.assertEqual([batch["status"] for batch in result["marking"]["batches"]], ["failed", "read"])
        self.assertEqual([item["max_points"] for item in result["inventory"]], [None, 8])
        self.assertNotIn("PRIVATE_PROVIDER_ERROR_SENTINEL", json.dumps(result))
        self.assertEqual(result["marking"]["batches"][0]["reason"], FAILURE_REASON)

    def test_unknown_duplicate_missing_invalid_or_unproven_points_fail_safely(self):
        examples = [
            response(question("wrong", 2), question("b1_b", 8)),
            response(question("b1_a", 2), question("b1_a", 8)),
            response(question("b1_a", 2)),
            response(question("b1_a", -2), question("b1_b", 8)),
            response(question("b1_a", True), question("b1_b", 8)),
            response(question("b1_a", 2, evidence=""), question("b1_b", 8)),
            response(question("b1_a", float("nan")), question("b1_b", 8)),
            {**response(question("b1_a", 2), question("b1_b", 8)), "extra": "unwanted"},
        ]
        for example in examples:
            with self.subTest(example=example):
                client = StreamingClient(example)
                result = prepare_pdf_marking(*prepared(), client)
                self.assertEqual(result["marking"]["batches"][0]["status"], "failed")
                self.assertEqual(len(client.calls), 1)
                self.assertTrue(all(not case["rubric"] for case in result["cases"]))

    def test_reader_does_not_require_new_solver_metadata_or_original_pdf_files(self):
        inputs = prepared()
        self.assertNotIn("solver_concurrency", inputs[0])
        result = prepare_pdf_marking(*inputs, StreamingClient(response(question("b1_a", 2), question("b1_b", 8))))
        self.assertEqual(result["marking"]["batches"][0]["status"], "read")

    def test_legacy_pdf_wrapper_applies_shared_preparation_to_markdown_cases(self):
        inputs = prepared()
        inputs[0]["source_mode"] = "extracted_markdown"
        client = StreamingClient(response(question("b1_a", 2), question("b1_b", 8)))
        original = deepcopy(inputs)
        result = prepare_pdf_marking(*inputs, client)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual([item["max_points"] for item in result["inventory"]], [2, 8])
        self.assertEqual(result["marking"]["policy"], "printed-points-v2")
        self.assertEqual(inputs, original)
        self.assertIsNot(result["cases"], inputs[2])

    def test_saved_metadata_strict_validation_and_detachment(self):
        result = prepare_pdf_marking(*prepared(), StreamingClient(response(question("b1_a", 2), question("b1_b", 8))))
        marking = result["marking"]
        detached = validate_marking(marking)
        detached["batches"][0]["questions"][0]["evidence"] = "changed"
        self.assertNotEqual(detached, marking)
        mutations = [
            lambda item: item.update(extra="field"),
            lambda item: item["batches"][0].update(status=[]),
            lambda item: item["batches"][0].update(api_calls=True),
            lambda item: item["batches"][0].update(supported=False),
            lambda item: item["batches"].append(deepcopy(item["batches"][0])),
            lambda item: item["batches"][0]["questions"][1].update(question_id="b1_a"),
            lambda item: item["batches"][0].update(usage={"input_tokens": -1, "output_tokens": 1}),
            lambda item: item["batches"][0]["questions"][0].update(max_points=1001),
            lambda item: item["batches"][0].update(status="failed"),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                changed = deepcopy(marking)
                mutate(changed)
                with self.assertRaises(HarnessError):
                    validate_marking(changed)


if __name__ == "__main__":
    unittest.main()
