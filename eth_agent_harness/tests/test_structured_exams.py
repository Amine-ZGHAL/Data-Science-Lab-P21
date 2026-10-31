"""Invented structured documents only; import/adapters never access files or APIs."""

from copy import deepcopy
import json
import math
import unittest

from eth_harness.storage import HarnessError
from eth_harness.structured_exams import (build_structured_cases, prepare_grading,
                                          render_questions, validate_documents,
                                          validate_questions)


def header():
    return {"schema_version": 1, "exam_id": "invented-2026", "review_required": True, "warnings": []}


def questions():
    return {**header(), "context": "GLOBAL-CONTEXT: use SI units.", "warnings": ["QUESTION-WARNING-SENTINEL"],
            "questions": [
                {"question_id": "1a", "problem": "1", "subproblem": "a", "question": "Find the net force.",
                 "context": "PART-A-CONTEXT: mass 2 kg; acceleration 3 m/s².", "choices": [], "source_pages": [1], "max_points": 2},
                {"question_id": "1b", "problem": "1", "subproblem": "b", "question": "Find kinetic energy.",
                 "context": "PART-B-CONTEXT: mass 2 kg; speed 2 m/s.", "choices": [], "source_pages": [1], "max_points": 3},
                {"question_id": "2", "problem": "2", "subproblem": "", "question": "Which is the SI force unit?",
                 "context": "PART-2-CONTEXT", "choices": [{"label": "A", "text": "kg"}, {"label": "B", "text": "N"}],
                 "source_pages": [2], "max_points": None}]}


def solutions():
    return {**header(), "warnings": ["REFERENCE-WARNING-SENTINEL"], "solutions": [
        {"question_id": "1a", "solution": "OFFICIAL-SOLUTION-SENTINEL: F = 2 × 3 = 6 N.",
         "selected_option": None, "source_pages": [1]},
        {"question_id": "2", "solution": "The newton is the SI force unit.", "selected_option": "B", "source_pages": [2]}]}


def rubric():
    return {**header(), "rubrics": [
        {"question_id": "1a", "criteria": [{"id": "force", "description": "RUBRIC-SENTINEL: apply F=ma.", "max_points": 2}],
         "source": "rubric", "source_pages": [1]},
        {"question_id": "1b", "criteria": [{"id": "energy", "description": "Apply the energy formula.", "max_points": 3}],
         "source": "solutions", "source_pages": [1]}]}


def run():
    return {"status": "ok", "exam_markdown": "UNRELATED-FULL-EXAM-SENTINEL",
            "model": "SOLVER-IDENTITY-SENTINEL", "grading": {"notes": "MANUAL-NOTE-SENTINEL"},
            "answers": [{"id": "legacy-a", "problem": "1", "subproblem": "a", "answer": "F = ma = 6 N.", "selected_option": None},
                        {"id": "2", "problem": "2", "subproblem": "", "answer": "The newton.", "selected_option": "B"}]}


class StructuredValidationTests(unittest.TestCase):
    def test_extractor_schemas_validate_without_blocking_review_flag(self):
        documents = validate_documents(questions(), solutions(), rubric())
        self.assertEqual(set(documents), {"questions", "solutions", "rubric"})
        self.assertTrue(documents["questions"]["review_required"])
        self.assertEqual(documents["rubric"]["rubrics"][1]["source"], "solutions")
        reviewed = questions()
        reviewed["review_required"] = False
        self.assertFalse(validate_questions(reviewed)["review_required"])

    def test_validators_return_detached_data(self):
        q, s, r = questions(), solutions(), rubric()
        result = validate_documents(q, s, r)
        result["questions"]["questions"][2]["choices"][0]["text"] = "changed"
        result["questions"]["warnings"].append("changed")
        result["solutions"]["solutions"][0]["source_pages"].append(9)
        result["rubric"]["rubrics"][0]["criteria"][0]["description"] = "changed"
        self.assertEqual(q, questions())
        self.assertEqual(s, solutions())
        self.assertEqual(r, rubric())

    def test_optional_documents_remain_absent(self):
        result = validate_documents(questions())
        self.assertIsNone(result["solutions"])
        self.assertIsNone(result["rubric"])
        self.assertEqual(validate_documents(questions(), rubric=rubric())["rubric"], rubric())

    def test_document_schema_exam_identity_and_flags(self):
        for field, value in (("schema_version", True), ("schema_version", 2), ("exam_id", "../bad"),
                             ("review_required", "true"), ("warnings", "warning"), ("extra", "field")):
            document = questions()
            document[field] = value
            with self.subTest(field=field), self.assertRaises(HarnessError):
                validate_questions(document)
        for source in ("solutions", "rubric"):
            document = solutions() if source == "solutions" else rubric()
            document["exam_id"] = "other-exam"
            with self.subTest(source=source), self.assertRaises(HarnessError):
                validate_documents(questions(), **{source: document})

    def test_invalid_question_ids_duplicates_marks_and_pages(self):
        for field, value in (("question_id", "../bad"), ("problem", ""), ("subproblem", None),
                             ("question", ""), ("context", None), ("max_points", True),
                             ("max_points", 0), ("max_points", -1), ("max_points", math.inf),
                             ("max_points", math.nan), ("source_pages", [True]),
                             ("source_pages", [1, 1]), ("source_pages", [1000000]), ("extra", "field")):
            document = questions()
            document["questions"][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(HarnessError):
                validate_questions(document)
        for entries in ([], questions()["questions"] * 2, questions()["questions"] * 167):
            document = questions()
            document["questions"] = entries
            with self.assertRaises(HarnessError):
                validate_questions(document)

    def test_choices_and_reference_selection_must_match(self):
        duplicate = questions()
        duplicate["questions"][2]["choices"].append({"label": " A ", "text": "duplicate"})
        with self.assertRaises(HarnessError):
            validate_questions(duplicate)
        for selected in ("C", "B, B", True):
            document = solutions()
            document["solutions"][1]["selected_option"] = selected
            with self.subTest(selected=selected), self.assertRaises(HarnessError):
                validate_documents(questions(), document)
        multiple = solutions()
        multiple["solutions"][1]["selected_option"] = "A, B"
        self.assertEqual(validate_documents(questions(), multiple)["solutions"]["solutions"][1]["selected_option"], "A, B")

    def test_unknown_duplicate_and_extra_reference_entries_fail(self):
        for kind, entries_key in (("solutions", "solutions"), ("rubric", "rubrics")):
            for mutation in ("unknown", "duplicate", "extra"):
                document = solutions() if kind == "solutions" else rubric()
                if mutation == "unknown":
                    document[entries_key][0]["question_id"] = "unknown"
                elif mutation == "duplicate":
                    document[entries_key].append(deepcopy(document[entries_key][0]))
                else:
                    document[entries_key][0]["unexpected"] = True
                with self.subTest(kind=kind, mutation=mutation), self.assertRaises(HarnessError):
                    validate_documents(questions(), **{kind: document})

    def test_rubric_points_and_criterion_identity_use_existing_grading_limits(self):
        for value in (0, -1, 1001, True, math.inf, math.nan):
            document = rubric()
            document["rubrics"][0]["criteria"][0]["max_points"] = value
            with self.subTest(value=value), self.assertRaises(HarnessError):
                validate_documents(questions(), rubric=document)
        for criteria in ([], rubric()["rubrics"][0]["criteria"] * 2):
            document = rubric()
            document["rubrics"][0]["criteria"] = criteria
            with self.assertRaises(HarnessError):
                validate_documents(questions(), rubric=document)

    def test_long_question_choices_and_warning_are_preserved(self):
        document = questions()
        document["questions"][2]["question"] = "Invented question. " * 10000
        document["questions"][2]["choices"][0]["text"] = "Invented choice. " * 1000
        document["warnings"] = ["Invented warning. " * 200]
        self.assertEqual(validate_questions(document), document)
        self.assertIn(document["questions"][2]["question"], render_questions(document))
        self.assertIn(document["questions"][2]["choices"][0]["text"], render_questions(document))

    def test_long_structured_solution_and_rubric_are_preserved(self):
        document = solutions()
        document["solutions"][0]["solution"] = "Invented reference. " * 10000
        criteria = rubric()
        criteria["rubrics"][0]["criteria"][0]["description"] = "Invented criterion. " * 10000
        bundle = validate_documents(questions(), document, criteria)
        plan = prepare_grading(run(), bundle)
        self.assertEqual(plan["cases"][0]["reference_solution"], document["solutions"][0]["solution"])
        self.assertEqual(plan["cases"][0]["rubric"], criteria["rubrics"][0]["criteria"])


class StructuredAdapterTests(unittest.TestCase):
    def test_large_shared_context_can_be_rendered_and_graded(self):
        document = questions()
        document["context"] = "é" * (3 * 1024 * 1024)
        rendered = render_questions(document)
        self.assertGreater(len(rendered.encode("utf-8")), 4 * 1024 * 1024)
        self.assertIn(document["context"], rendered)
        plan = prepare_grading(run(), {"questions": document})
        self.assertEqual(plan["cases"][0]["context"], document["context"] + "\n\n"
                         + document["questions"][0]["context"])

    def test_question_renderer_keeps_canonical_labels_context_and_choices_only(self):
        document = questions()
        result = render_questions(document)
        self.assertIn("Question ID: 1a", result)
        self.assertIn("Problem 1, subproblem a", result)
        self.assertIn("GLOBAL-CONTEXT", result)
        self.assertIn("PART-A-CONTEXT", result)
        self.assertIn("B. N", result)
        for excluded in ("QUESTION-WARNING-SENTINEL", "OFFICIAL-SOLUTION-SENTINEL", "RUBRIC-SENTINEL",
                         "review_required", "max_points"):
            self.assertNotIn(excluded, result)

    def test_prepare_grading_aligns_saved_ids_and_keeps_missing_inventory(self):
        plan = prepare_grading(run(), validate_documents(questions(), solutions(), rubric()))
        self.assertEqual([item["answer_id"] for item in plan["materials"]], ["legacy-a", "2"])
        self.assertEqual([item["question_id"] for item in plan["cases"]], ["legacy-a", "2"])
        self.assertEqual(plan["inventory"], [
            {"question_id": "1a", "answer_id": "legacy-a", "problem": "1", "subproblem": "a", "max_points": 2, "rubric_max_points": 2},
            {"question_id": "1b", "answer_id": None, "problem": "1", "subproblem": "b", "max_points": 3, "rubric_max_points": 3},
            {"question_id": "2", "answer_id": "2", "problem": "2", "subproblem": "", "max_points": None, "rubric_max_points": None},
        ])
        first, second = plan["cases"]
        self.assertEqual(first["question"], "Find the net force.")
        self.assertEqual(first["context"], questions()["context"] + "\n\n" + questions()["questions"][0]["context"])
        self.assertIn("Selected option: B", second["reference_solution"])
        self.assertEqual(second["answer"]["selected_option"], "B")
        self.assertTrue(any("1 structured question" in warning for warning in plan["warnings"]))
        for excluded in ("PART-B-CONTEXT", "UNRELATED-FULL-EXAM-SENTINEL", "SOLVER-IDENTITY-SENTINEL", "MANUAL-NOTE-SENTINEL", "REFERENCE-WARNING-SENTINEL"):
            self.assertNotIn(excluded, json.dumps(plan["cases"]))

    def test_no_reference_documents_never_invents_rubric_from_question_marks(self):
        plan = prepare_grading(run(), {"questions": questions()})
        self.assertTrue(all(item["rubric"] == [] and item["reference_solution"] == "" for item in plan["cases"]))
        self.assertTrue(all(item["rubric_max_points"] is None for item in plan["inventory"]))
        self.assertEqual(plan["inventory"][0]["max_points"], 2)

    def test_exact_ids_require_agreeing_labels_and_fallback_labels_are_unique(self):
        original = run()
        original["answers"][0]["id"] = "1a"
        plan = prepare_grading(original, {"questions": questions()})
        self.assertEqual(plan["inventory"][0]["answer_id"], "1a")
        original["answers"][0]["problem"] = " 1 "
        original["answers"][0]["subproblem"] = " a "
        self.assertEqual(prepare_grading(original, {"questions": questions()})["inventory"][0]["answer_id"], "1a")

    def test_conflicting_ids_unknown_labels_and_duplicate_mappings_fail(self):
        variants = []
        conflict = run()
        conflict["answers"][0]["id"] = "1b"
        variants.append(conflict)
        unknown = run()
        unknown["answers"][0]["problem"] = "99"
        variants.append(unknown)
        duplicated = run()
        duplicated["answers"].append({**duplicated["answers"][0], "id": "another-id"})
        variants.append(duplicated)
        for source in variants:
            with self.assertRaises(HarnessError):
                prepare_grading(source, {"questions": questions()})

    def test_ambiguous_label_matching_fails_without_a_matching_canonical_id(self):
        document = questions()
        document["questions"][1]["subproblem"] = "a"
        with self.assertRaises(HarnessError):
            prepare_grading(run(), {"questions": document})
        exact = run()
        exact["answers"][0]["id"] = "1a"
        self.assertEqual(prepare_grading(exact, {"questions": document})["inventory"][0]["answer_id"], "1a")

    def test_custom_materials_preserve_references_and_allow_explicit_question_override(self):
        materials = [{"answer_id": "legacy-a", "question": "", "rubric": [], "reference_solution": "Custom reference."}]
        cases = build_structured_cases(run(), materials, questions())
        self.assertEqual(cases[0]["question"], "Find the net force.")
        self.assertEqual(cases[0]["reference_solution"], "Custom reference.")
        self.assertNotIn("PART-B-CONTEXT", cases[0]["context"])
        materials[0]["question"] = "Explicit edited question."
        self.assertEqual(build_structured_cases(run(), materials, questions())[0]["question"], materials[0]["question"])
        materials[0]["answer_id"] = "missing"
        with self.assertRaises(HarnessError):
            build_structured_cases(run(), materials, questions())

    def test_failed_or_unstructured_solver_runs_fail_but_truncated_valid_answers_work(self):
        for status in ("running", "failed", "invalid_output"):
            source = run()
            source["status"] = status
            with self.subTest(status=status), self.assertRaises(HarnessError):
                prepare_grading(source, {"questions": questions()})
        source = run()
        source["status"] = "truncated"
        self.assertEqual(len(prepare_grading(source, {"questions": questions()})["cases"]), 2)
        source["answers"] = []
        with self.assertRaises(HarnessError):
            prepare_grading(source, {"questions": questions()})

    def test_original_run_and_documents_remain_unchanged(self):
        source = run()
        bundle = {"questions": questions(), "solutions": solutions(), "rubric": rubric()}
        before = deepcopy((source, bundle))
        plan = prepare_grading(source, bundle)
        plan["cases"][0]["rubric"][0]["max_points"] = 9
        plan["materials"][0]["rubric"][0]["description"] = "changed"
        self.assertEqual((source, bundle), before)


if __name__ == "__main__":
    unittest.main()
