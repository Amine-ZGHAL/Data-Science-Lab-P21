"""Joint official-solution preparation using invented material and offline clients."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from eth_harness.grading_preparation import JOINT_POLICY, apply_joint_marking, marking_status, validate_marking
from eth_harness.storage import HarnessError
from test_pdf_marking import prepared, question, response
from test_multimodal_grading import image_snapshot
from test_request_limiter import auto_advance_limiter
import test_subquestion_ui as fixtures
import test_ui


def joint(*responses):
    batches = []
    for index, data in enumerate(responses):
        status = marking_status(data)
        batches.append({**data, "batch_id": f"problem_{index + 1}", "status": status,
                        "source_kinds": ["question_text", "solution_images"],
                        "api_calls": int(not index), "latency_seconds": 0 if index else 1.5,
                        "usage": {"input_tokens": 0 if index else 42, "output_tokens": 0 if index else 11}})
    return {"policy": JOINT_POLICY, "batches": batches, "warnings": []}


class JointMarkingTests(unittest.TestCase):
    def test_many_groups_one_request_and_zero_on_cache_hit(self):
        _, materials, cases, inventory = prepared(second_batch=True, existing_rubric=True)
        marks = joint(response(question("b1_a", 3), parent=3), response(question("b1_b", 5), parent=5))
        inputs = (materials, cases, inventory, marks)
        original = deepcopy(inputs)
        for reuse in (False, True):
            result = apply_joint_marking(*inputs, reused=reuse)
            batches = result["marking"]["batches"]
            self.assertEqual(sum(b["api_calls"] for b in batches), int(not reuse))
            self.assertEqual(sum(b["usage"]["input_tokens"] for b in batches), 0 if reuse else 42)
            self.assertEqual(sum(b["latency_seconds"] for b in batches), 0 if reuse else 1.5)
            self.assertEqual(result["cases"][0]["rubric"], cases[0]["rubric"])
            self.assertEqual(result["materials"][1]["rubric"][0]["max_points"], 5)
            self.assertEqual(inputs, original)
        marks["batches"][1]["api_calls"] = 1
        with self.assertRaises(HarnessError):
            validate_marking(marks)

    def test_match_ids_and_preserve_total_even_with_no_answer_or_points(self):
        _, materials, cases, inventory = prepared()
        inventory[1]["answer_id"] = None
        marks = joint(response(question("b1_b", None), question("b1_a", 2), parent=10))
        result = apply_joint_marking(materials[:1], cases[:1], inventory, marks)
        self.assertEqual(result["cases"][0]["rubric"][0]["max_points"], 2)
        self.assertIsNone(result["inventory"][1]["max_points"])
        self.assertEqual(result["inventory"][1]["point_group"]["max_points"], 10)
        self.assertTrue(result["marking"]["warnings"])

    def test_reject_incomplete_or_cross_problem_groups(self):
        _, materials, cases, inventory = prepared(second_batch=True)
        for marks in (joint(response(question("b1_a", 2))),
                      joint(response(question("b1_b", 8)), response(question("b1_a", 2))),
                      joint(response(question("b1_a", 2), question("b1_b", 8)))):
            with self.assertRaises(HarnessError):
                apply_joint_marking(materials, cases, inventory, marks)

    def test_conflicting_partial_maxima_cannot_award_marks(self):
        _, materials, cases, inventory = prepared()
        marks = joint(response(question("b1_a", 10), question("b1_b", None), parent=5))
        result = apply_joint_marking(materials, cases, inventory, marks)
        self.assertFalse(result["inventory"][0]["point_group"]["supported"])
        self.assertEqual(result["cases"][0]["rubric"], [])


class JointMarkingUITests(test_ui.UITestCase):
    def test_individual_grading_offers_only_a_unique_match_without_assigned_pages(self):
        run = {"id": "invented", "exam_filename": "example.md", "answer_formatting_policy": "full-response-v1"}
        self.app.solution_filename_map = {"example.md": "official.pdf"}
        entry = {"filename": "official.pdf", "id": "invented-pdf"}
        with patch.object(self.app.exam_store, "run", return_value=run), \
                patch.object(self.app.run_solution_store, "selection", side_effect=lambda _: dict(assignments=[])) as selection, \
                patch.object(self.app.pdf_library, "catalog", return_value=[entry]) as catalog, \
                patch.object(self.app.pdf_library, "document", side_effect=AssertionError("Only list filenames")):
            self.assertEqual(self.app.run_solution_pages(run["id"])["matching_official_pdf"], "official.pdf")
            catalog.return_value = [entry, {**entry, "filename": "Official.PDF"}]
            self.assertNotIn("matching_official_pdf", self.app.run_solution_pages(run["id"]))
            selection.side_effect = lambda _: dict(assignments=[{"answer_id": "a", "pages": [1]}])
            catalog.side_effect = AssertionError("Keep explicitly selected pages")
            self.assertNotIn("matching_official_pdf", self.app.run_solution_pages(run["id"]))

    def test_full_response_assessment_skips_separate_point_reader(self):
        output = self.root / "invented"
        output.mkdir()
        (output / "numbered.md").write_text(fixtures.NUMBERED_EXAM)
        cache = self.root / "shared-solutions"
        self.app = fixtures.UIApp(self.root, exam_output=output, shared_solution_cache=cache)
        self.app._request_limiter = auto_advance_limiter()
        self.exam_id = self.app.state()["exams"][0]["id"]
        run, _ = fixtures.NumberedGroupUIWorkflowTests.solve(self)
        marks = joint(response(*(question(a["id"], n) for a, n in zip(run["answers"], (2, 8, 4, 4, 4))),
                               parent=22))
        image = image_snapshot("solution_pdf_maps/example/region.png")

        def attach(root, saved, cases):
            return [{**case, "reference_solution": "", "reference_images": [image]} for case in cases]

        for reuse in (False, True):
            grader = fixtures.PointsGrader()
            with patch("eth_harness.__main__.make_client", return_value=grader), \
                    patch("eth_harness.solution_pdf_preparation.prepare_run_solution_pdf",
                          return_value={"reused": reuse}) as prepare, \
                    patch("eth_harness.solution_pdf_preparation.apply_run_solution_pdf", side_effect=attach), \
                    patch("eth_harness.solution_pdf_preparation.read_joint_marking", return_value=marks), \
                    patch("eth_harness.ui_server.prepare_marking") as separate:
                job = self.finish(self.app, self.app.start_exam_assessment(
                    {"run_id": run["id"], "model": grader.model, "solution_pdf": True}))
            prepare.assert_called_once()
            self.assertTrue(prepare.call_args.kwargs["combined"])
            self.assertEqual(prepare.call_args.kwargs["shared_cache"], cache)
            separate.assert_not_called()
            saved = self.app.assessment_store.get(job["assessment_id"])
            self.assertEqual(saved["printed_marking"]["batches"][0]["api_calls"], int(not reuse))
            self.assertEqual(saved["status"], "complete")
            self.assertEqual(len(grader.calls), 9)
            self.assertFalse(grader.marking_calls)
            self.assertEqual([r["max_points"] for r in saved["results"]], [2, 8, 4, 4, 4])
            self.assertTrue(all(case["reference_images"] == [image] for case in saved["cases"]))
