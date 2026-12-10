"""Offline parent scoring, using only invented exam inputs and completions."""
from copy import deepcopy
import json
import unittest

from eth_harness.estimated_points import (ERROR, POLICY, can_group, diagnose_grouping, grouping_candidates,
    prepare_grouped_scoring, validate_grouped_inputs, validate_grouped_scoring)
from eth_harness.exam_scoring import build_exam_score
from eth_harness.grading_preparation import prepare_marking
from eth_harness.storage import HarnessError
from test_grading_preparation import prepared, read_response
from test_multimodal_grading import StreamingClient, CompleteOnlyClient, image_urls


def fixture(*, first=2, parent=10, missing=False, supported=True):
    run, materials, cases, inventory = prepared(canonical=True, missing=missing)
    marked = prepare_marking(run, materials, cases, inventory, StreamingClient(read_response(
        ("canonical_a", first), ("canonical_b", None), parent=parent,
        supported=supported, reason="Negative marks unsupported" if not supported else "")))
    return run, marked["materials"], marked["cases"], marked["inventory"], marked["marking"]


def proposal(a=2, b=8, *, total=10):
    return {"supported": True, "total": total, "allocations": [
        {"question_id": "canonical_a", "max_points": a},
        {"question_id": "canonical_b", "max_points": b}]}


def process(inputs=None, response=None):
    inputs = fixture() if inputs is None else inputs
    client = StreamingClient(proposal() if response is None else response)
    client.model = "SyntheticGrader"
    return prepare_grouped_scoring(*inputs, client), client


class EstimatedPointsTests(unittest.TestCase):
    def test_blind_allocation_preserves_frozen_inputs_and_parent_total(self):
        inputs = fixture()
        before = deepcopy(inputs)
        result, client = process(inputs)
        self.assertEqual(inputs, before)
        self.assertEqual(len(client.calls), 1)
        messages, cap = client.calls[0]
        self.assertIsNone(cap)
        self.assertEqual(len(image_urls(messages)), 2)
        self.assertNotIn("PRIVATE_CANDIDATE_SENTINEL", json.dumps(messages))
        self.assertNotIn("PRIVATE_MODEL_SENTINEL", json.dumps(messages))
        self.assertNotIn("PRIVATE_MANUAL_SENTINEL", json.dumps(messages))
        payload = json.loads(messages[1]["content"][0]["text"])
        self.assertEqual(payload["known_parent_total"], 10)
        self.assertEqual(payload["questions"], [
            {"question_id": "canonical_a", "fixed_max_points": 2},
            {"question_id": "canonical_b", "fixed_max_points": None}])
        metadata = result["grouped_scoring"]
        self.assertEqual(metadata["policy"], POLICY)
        group = metadata["groups"][0]
        self.assertEqual(group["total_basis"], "printed")
        self.assertEqual([a["basis"] for a in group["allocations"]], ["printed", "estimated"])
        self.assertEqual(group["api_calls"], 1)
        self.assertEqual(group["model"], "SyntheticGrader")
        self.assertEqual(metadata["original_inventory"], inputs[3])
        self.assertEqual(metadata["original_marking"], inputs[4])

    def test_composite_contains_each_verbatim_answer_and_original_reference(self):
        inputs = fixture()
        inputs[2][0]["answer"] = {"text": "VERBATIM A\n x = 1", "selected_option": "B"}
        inputs[2][1]["answer"] = {"text": "VERBATIM B\t y = 2", "selected_option": None}
        result, _ = process(inputs)
        self.assertEqual(len(result["cases"]), 1)
        case = result["cases"][0]
        self.assertEqual(case["question_id"], "solver_a")
        answers = json.loads(case["answer"]["text"])
        self.assertEqual([x["answer"] for x in answers], [x["answer"] for x in inputs[2]])
        self.assertIn("Official solution a", case["reference_solution"])
        self.assertIn("Official solution b", case["reference_solution"])
        self.assertEqual(len(case["reference_images"]), 1)
        self.assertEqual([x["max_points"] for x in case["rubric"]], [2, 8])
        self.assertIn(json.dumps(inputs[2][0]["rubric"], ensure_ascii=False), case["rubric"][0]["description"])
        self.assertEqual(result["inventory"][0]["question_id"], "canonical_a")
        validate_grouped_inputs(result["grouped_scoring"], result["materials"], result["cases"], result["inventory"])
        score = build_exam_score(result["inventory"], [{"question_id": "solver_a", "mode": "rubric",
            "status": "graded", "verdict": "partially_correct", "points": 6, "max_points": 10}])
        self.assertEqual(score["percent"], 60)

    def test_unknown_total_is_proposed_by_grader_not_fixed_default(self):
        result, _ = process(fixture(first=2, parent=None), proposal(2, 5, total=7))
        group = result["grouped_scoring"]["groups"][0]
        self.assertEqual((group["total"], group["total_basis"]), (7, "estimated"))
        self.assertEqual(result["inventory"][0]["max_points"], 7)

    def test_fully_unknown_allocation_and_total(self):
        result, _ = process(fixture(first=None, parent=None), proposal(4, 9, total=13))
        self.assertTrue(all(x["basis"] == "estimated" for x in result["grouped_scoring"]["groups"][0]["allocations"]))

    def test_preserves_existing_rubric_weight_without_printed_child(self):
        inputs = fixture(first=None)
        rubric = [{"id": "original", "description": "Original criterion", "max_points": 3}]
        inputs[1][0]["rubric"] = deepcopy(rubric)
        inputs[2][0]["rubric"] = deepcopy(rubric)
        inputs[3][0]["rubric_max_points"] = 3
        result, _ = process(inputs, proposal(3, 7))
        self.assertEqual(result["grouped_scoring"]["groups"][0]["allocations"][0]["basis"], "rubric")
        self.assertIn("Original criterion", result["cases"][0]["rubric"][0]["description"])

    def test_rejects_invalid_proposals_without_mutation(self):
        bad = [proposal(3, 7), proposal(2, 7), proposal(2, 9, total=11), proposal(0, 10),
               proposal(True, 9), proposal(2, 1000, total=1002), proposal(2, float("nan")),
               {"supported": False, "total": None, "allocations": []}]
        duplicate = proposal(); duplicate["allocations"][1]["question_id"] = "canonical_a"; bad.append(duplicate)
        unknown = proposal(); unknown["allocations"][1]["question_id"] = "unknown"; bad.append(unknown)
        extra = proposal(); extra["answer"] = "DO NOT EXPOSE"; bad.append(extra)
        for response in bad:
            with self.subTest(response=response):
                inputs = fixture(); before = deepcopy(inputs)
                with self.assertRaisesRegex(HarnessError, "Original grading remains unchanged"):
                    process(inputs, response)
                self.assertEqual(inputs, before)

    def test_decimal_sum_exact_not_close_enough(self):
        inputs = fixture(first=None, parent=0.3)
        result, _ = process(inputs, proposal(0.1, 0.2, total=0.3))
        self.assertEqual(result["grouped_scoring"]["groups"][0]["total"], 0.3)
        with self.assertRaises(HarnessError):
            process(inputs, proposal(0.1, 0.20000000001, total=0.3))

    def test_missing_answer_coverage_skipped_without_calls(self):
        inputs = fixture(missing=True)
        result, client = process(inputs)
        self.assertEqual(client.calls, [])
        self.assertEqual(result["inventory"], inputs[3])
        self.assertEqual(result["cases"], inputs[2])
        self.assertEqual(result["grouped_scoring"]["groups"], [])
        self.assertTrue(result["grouped_scoring"]["warnings"])

    def test_unsupported_rules_and_conflicting_known_marks_skipped(self):
        for kind in ("unsupported", "overallocated", "rubric_conflict"):
            inputs = fixture(supported=kind != "unsupported")
            if kind == "overallocated":
                for item in inputs[3]: item["point_group"]["max_points"] = 1
            elif kind == "rubric_conflict":
                inputs[3][0]["rubric_max_points"] = 3
                inputs[1][0]["rubric"][0]["max_points"] = 3
                inputs[2][0]["rubric"][0]["max_points"] = 3
            result, client = process(inputs)
            self.assertEqual(client.calls, [])
            self.assertEqual(result["inventory"], inputs[3])

    def test_known_complete_weights_do_not_trigger_regrading(self):
        run, materials, cases, inventory = prepared(canonical=True)
        marked = prepare_marking(run, materials, cases, inventory, StreamingClient(read_response(
            ("canonical_a", 2), ("canonical_b", 8))))
        result, client = process((run, marked["materials"], marked["cases"], marked["inventory"], marked["marking"]))
        self.assertEqual(client.calls, [])
        self.assertEqual(result["cases"], marked["cases"])

    def test_other_parent_and_missing_rows_are_retained_exactly(self):
        inputs = fixture()
        row = {"question_id": "other", "answer_id": None, "problem": "2", "subproblem": "",
               "max_points": None, "rubric_max_points": None, "solver_status": "failed"}
        inputs[3].append(row)
        result, _ = process(inputs)
        self.assertEqual(result["inventory"][1], row)

    def test_unrelated_saved_parent_inputs_remain_exactly_unchanged(self):
        inputs = fixture()
        material = {"answer_id": "other_answer", "question": "Another invented question", "rubric": [
            {"id": "fixed", "description": "Untouched original criterion", "max_points": 5}],
            "reference_solution": "Untouched official reference"}
        case = {"question_id": "other_answer", "question": material["question"], "context": "Other context",
                "answer": {"text": "UNCHANGED SAVED ANSWER", "selected_option": None},
                "rubric": deepcopy(material["rubric"]), "reference_solution": material["reference_solution"]}
        row = {"question_id": "other_question", "answer_id": "other_answer", "problem": "2", "subproblem": "",
               "max_points": 5, "rubric_max_points": 5, "solver_status": "ok"}
        inputs[1].append(material); inputs[2].append(case); inputs[3].append(row)
        result, client = process(inputs)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(result["materials"][1], material)
        self.assertEqual(result["cases"][1], case)
        self.assertEqual(result["inventory"][1], row)
        altered = deepcopy(result)
        altered["cases"][1]["answer"]["text"] = "changed"
        with self.assertRaises(HarnessError):
            validate_grouped_inputs(result["grouped_scoring"], altered["materials"], altered["cases"], altered["inventory"])

    def test_image_only_and_absent_references_do_not_create_fake_reference_text(self):
        for images_present in (True, False):
            inputs = fixture()
            for material, case in zip(inputs[1], inputs[2]):
                material["reference_solution"] = case["reference_solution"] = ""
                if not images_present:
                    case.pop("reference_images")
            result, _ = process(inputs)
            self.assertEqual(result["cases"][0]["reference_solution"], "")
            self.assertEqual(result["materials"][0]["reference_solution"], "")
            self.assertEqual(bool(result["cases"][0].get("reference_images")), images_present)

    def test_reordered_materials_rejected_before_any_call(self):
        inputs = fixture()
        inputs[1].reverse()
        client = StreamingClient(proposal())
        with self.assertRaises(HarnessError):
            prepare_grouped_scoring(*inputs, client)
        self.assertEqual(client.calls, [])

    def test_automatic_estimation_requires_finished_official_grades_and_known_totals(self):
        from eth_harness.estimated_points import can_auto_group
        def assessment(**kwargs):
            _, materials, cases, inventory, marking = fixture(**kwargs)
            return dict(status="complete", materials=materials, cases=cases,
                        grading_context={"inventory": inventory}, printed_marking=marking,
                        results=[dict(status="needs_review", verdict="incorrect",
                                      question_id=c["question_id"]) for c in cases])
        self.assertTrue(can_auto_group(assessment()))
        self.assertFalse(can_auto_group(assessment(parent=None)))
        self.assertFalse(can_auto_group(assessment(supported=False)))
        self.assertFalse(can_auto_group(assessment(missing=True)))
        for changes in (dict(kind="test"), dict(status="running"), dict(results=[]), dict(grouped_scoring={})):
            self.assertFalse(can_auto_group(dict(assessment(), **changes)))
        for changes in (dict(verdict="unassessable"), dict(status="failed"), dict(question_id="wrong")):
            record = assessment()
            record["results"][0].update(changes)
            self.assertFalse(can_auto_group(record))
        record = assessment()
        record["cases"][0].update(reference_images=[], reference_solution="")
        self.assertFalse(can_auto_group(record))

    def test_automatic_estimation_skips_unknown_totals_in_a_mixed_exam(self):
        inputs = fixture()
        material = dict(answer_id="other", question="Another question", rubric=[], reference_solution="Key")
        inputs[1].append(material)
        inputs[2].append(dict(question_id="other", question="Another question", context="",
                              answer={"text": "A", "selected_option": None}, rubric=[], reference_solution="Key"))
        inputs[3].append(dict(question_id="other_q", answer_id="other", problem="2", subproblem="",
                              max_points=None, rubric_max_points=None, solver_status="ok"))
        client = StreamingClient(proposal())
        result = prepare_grouped_scoring(*inputs, client, known_totals_only=True)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(len(result["grouped_scoring"]["groups"]), 1)
        self.assertEqual(result["materials"][-1], material)
        self.assertIsNone(result["inventory"][-1]["max_points"])

    def test_preflight_and_detachment(self):
        inputs = fixture()
        assessment = {"materials": inputs[1], "cases": inputs[2], "grading_context": {"inventory": inputs[3]},
                      "printed_marking": inputs[4]}
        self.assertTrue(can_group(assessment))
        result, _ = process(inputs)
        assessment["grouped_scoring"] = result["grouped_scoring"]
        self.assertFalse(can_group(assessment))
        self.assertFalse(can_group({}))
        checked = validate_grouped_scoring(result["grouped_scoring"])
        checked["original_cases"][0]["answer"]["text"] = "changed"
        self.assertNotEqual(checked, result["grouped_scoring"])

    def test_tampered_groups_and_hash_rejected(self):
        result, _ = process()
        changes = [lambda x: x["groups"][0].update(source_sha256="0" * 64),
                   lambda x: x["groups"][0].update(representative_id="solver_b"),
                   lambda x: x["groups"][0].update(member_question_ids=["canonical_a"]),
                   lambda x: x["groups"][0].update(total_basis="estimated"),
                   lambda x: x["groups"][0]["allocations"][0].update(basis="estimated"),
                   lambda x: x["groups"].append(deepcopy(x["groups"][0])),
                   lambda x: x["groups"][0].update(api_calls=0),
                   lambda x: x["groups"][0]["source"].update(answer="private")]
        for change in changes:
            value = deepcopy(result["grouped_scoring"]); change(value)
            with self.assertRaises(HarnessError): validate_grouped_scoring(value)

    def test_tampered_composites_and_unrelated_inventory_rejected(self):
        result, _ = process()
        for target in ("cases", "materials", "inventory"):
            altered = deepcopy(result)
            if target == "inventory": altered[target][0]["max_points"] = 11
            elif target == "cases": altered[target][0]["answer"]["text"] += " changed"
            else: altered[target][0]["reference_solution"] += " changed"
            with self.assertRaises(HarnessError):
                validate_grouped_inputs(result["grouped_scoring"], altered["materials"], altered["cases"], altered["inventory"])

    def test_safe_error_hides_provider_details(self):
        client = StreamingClient(RuntimeError("SECRET_PROVIDER_DETAIL"))
        with self.assertRaises(HarnessError) as error:
            prepare_grouped_scoring(*fixture(), client)
        self.assertEqual(str(error.exception), ERROR)
        self.assertEqual(len(client.calls), 1)

    def test_complete_client_and_material_question_fallback_supported(self):
        inputs = fixture(); inputs[1][0]["question"] = ""
        result = prepare_grouped_scoring(*inputs, CompleteOnlyClient(proposal()))
        self.assertEqual(result["grouped_scoring"]["groups"][0]["usage"], {"input_tokens": 20, "output_tokens": 10})
        self.assertIn("Original question a", result["cases"][0]["question"])

    def test_diagnostics_distinguish_original_schema_failures_without_content(self):
        inputs = fixture()
        assessment = {"materials": inputs[1], "cases": inputs[2], "grading_context": {"inventory": inputs[3]},
                      "printed_marking": inputs[4]}
        changes = {
            "materials_cases_count_mismatch": lambda x: x["cases"].pop(),
            "materials_cases_id_order_mismatch": lambda x: x["materials"].reverse(),
            "materials_cases_rubric_mismatch": lambda x: x["materials"][0].update(rubric=[]),
            "materials_cases_reference_mismatch": lambda x: x["materials"][0].update(reference_solution="changed"),
            "inventory_answer_mismatch": lambda x: x["grading_context"]["inventory"][0].update(answer_id=None),
            "missing_inventory_total": lambda x: x["grading_context"]["inventory"][0].update(rubric_max_points=None, max_points=None),
            "invalid_marking": lambda x: x.update(printed_marking={}),
        }
        for reason, change in changes.items():
            candidate = deepcopy(assessment); change(candidate)
            before = deepcopy(candidate)
            diagnostic = diagnose_grouping(candidate)
            self.assertEqual(diagnostic["reasons"], [reason])
            self.assertFalse(diagnostic["eligible"])
            self.assertEqual(candidate, before)
            serialized = json.dumps(diagnostic)
            for forbidden in ("canonical_a", "solver_a", "PRIVATE_", "Original", "Official", "data:"):
                self.assertNotIn(forbidden, serialized)
        self.assertEqual(diagnose_grouping(None)["reasons"], ["invalid_assessment"])
        self.assertEqual(diagnose_grouping({})["reasons"], ["invalid_materials"])

    def test_continuation_added_printed_rubric_with_stale_inventory_is_compatible(self):
        inputs = fixture()
        # A recovered answer acquired the rubric of its existing printed maximum,
        # while continuation retained the original inventory cache unchanged.
        inputs[3][0]["rubric_max_points"] = None
        before = deepcopy(inputs)
        assessment = {"materials": inputs[1], "cases": inputs[2], "grading_context": {"inventory": inputs[3]},
                      "printed_marking": inputs[4]}
        diagnostic = diagnose_grouping(assessment)
        self.assertTrue(diagnostic["eligible"])
        self.assertEqual(diagnostic["rubric_total_counts"]["missing_inventory_total"], 1)
        self.assertTrue(can_group(assessment))
        result, _ = process(inputs)
        self.assertEqual(inputs, before)
        self.assertEqual(result["grouped_scoring"]["original_inventory"], before[3])
        self.assertEqual(result["grouped_scoring"]["groups"][0]["allocations"][0],
                         {"question_id": "canonical_a", "max_points": 2, "basis": "printed"})
        validate_grouped_inputs(result["grouped_scoring"], result["materials"], result["cases"], result["inventory"])

    def test_float_rubric_sum_roundoff_is_observable_and_compatible(self):
        inputs = fixture(first=0.3)
        rubric = [{"id": "one", "description": "First fixed criterion", "max_points": 0.1},
                  {"id": "two", "description": "Second fixed criterion", "max_points": 0.2}]
        inputs[1][0]["rubric"] = deepcopy(rubric)
        inputs[2][0]["rubric"] = deepcopy(rubric)
        inputs[3][0]["rubric_max_points"] = 0.3
        assessment = {"materials": inputs[1], "cases": inputs[2], "grading_context": {"inventory": inputs[3]},
                      "printed_marking": inputs[4]}
        diagnostic = diagnose_grouping(assessment)
        self.assertTrue(diagnostic["eligible"])
        self.assertEqual(diagnostic["rubric_total_counts"]["numeric_roundoff"], 1)
        result, _ = process(inputs, proposal(0.3, 9.7))
        self.assertEqual(result["grouped_scoring"]["original_inventory"], inputs[3])
        self.assertEqual(result["grouped_scoring"]["original_cases"][0]["rubric"], rubric)

    def test_missing_case_rubric_and_real_numeric_conflicts_remain_rejected(self):
        for kind in ("missing_case_rubric", "genuine_numeric_conflict", "missing_inventory_total"):
            inputs = fixture()
            if kind == "missing_case_rubric":
                inputs[1][0]["rubric"] = []
                inputs[2][0]["rubric"] = []
            elif kind == "genuine_numeric_conflict":
                inputs[3][0]["rubric_max_points"] = 3
            else:
                inputs[3][0]["rubric_max_points"] = None
                inputs[3][0]["max_points"] = 3
            assessment = {"materials": inputs[1], "cases": inputs[2], "grading_context": {"inventory": inputs[3]},
                          "printed_marking": inputs[4]}
            diagnostic = diagnose_grouping(assessment)
            self.assertFalse(diagnostic["eligible"])
            self.assertEqual(diagnostic["reasons"], [kind])
            self.assertEqual(diagnostic["rubric_total_counts"][kind], 1)
            self.assertFalse(can_group(assessment))
            client = StreamingClient(proposal())
            with self.assertRaises(HarnessError):
                prepare_grouped_scoring(*inputs, client)
            self.assertEqual(client.calls, [])

    def test_diagnostics_compatible_material_question_and_missing_marking(self):
        inputs = fixture()
        inputs[1][0]["question"] = ""
        assessment = {"materials": inputs[1], "cases": inputs[2], "grading_context": {"inventory": inputs[3]}}
        diagnostic = diagnose_grouping(assessment)
        self.assertTrue(diagnostic["eligible"])
        self.assertTrue(can_group(assessment))
        self.assertEqual(diagnostic["group_counts"], {"total": 1, "unresolved": 1,
            "inventory_eligible": 1, "marking_eligible": 1, "excluded": {}})

    def test_diagnostics_classify_inventory_and_marking_exclusions(self):
        inputs = fixture(missing=True)
        assessment = {"materials": inputs[1], "cases": inputs[2], "grading_context": {"inventory": inputs[3]},
                      "printed_marking": inputs[4]}
        diagnostic = diagnose_grouping(assessment)
        self.assertEqual(diagnostic["reasons"], ["missing_answer_coverage"])
        self.assertEqual(diagnostic["group_counts"]["excluded"], {"missing_answer_coverage": 1})
        inputs = fixture()
        assessment = {"materials": inputs[1], "cases": inputs[2], "grading_context": {"inventory": inputs[3]},
                      "printed_marking": inputs[4]}
        assessment["printed_marking"]["batches"][0]["problem_max_points"] = 11
        diagnostic = diagnose_grouping(assessment)
        self.assertEqual(diagnostic["reasons"], ["marking_parent_total_mismatch"])
        self.assertEqual(diagnostic["group_counts"]["inventory_eligible"], 1)
        self.assertEqual(diagnostic["group_counts"]["marking_eligible"], 0)
        self.assertFalse(can_group(assessment))

    def test_no_printed_metadata_uses_missing_child_weights_only(self):
        run, materials, cases, inventory = prepared(canonical=True)
        result, _ = process((run, materials, cases, inventory, None), proposal(4, 6))
        self.assertEqual(result["grouped_scoring"]["groups"][0]["total_basis"], "estimated")
        self.assertEqual(grouping_candidates(inventory)[0]["member_question_ids"], ["canonical_a", "canonical_b"])


if __name__ == "__main__":
    unittest.main()
