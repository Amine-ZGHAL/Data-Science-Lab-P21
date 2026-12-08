"""Automatic grading-only descendants with invented official images and clients."""
import json
import re
from unittest.mock import patch

from eth_harness.client import ClientError, Completion
from eth_harness.exam_batches import BATCH_ASSESSMENT
from eth_harness.evaluation import GRADER_SYSTEM
from test_joint_marking_ui import joint
from test_multimodal_grading import image_snapshot, verdict
from test_pdf_marking import question, response
from test_request_limiter import auto_advance_limiter
import test_subquestion_ui as fixtures
import test_ui


class Grader:
    model = "invented-auto-weight-grader"

    def __init__(self):
        self.allocations = []
        self.fail = False
        self.invalid_total = False

    def complete_json(self, messages, max_tokens=None, *, validate):
        if self.fail:
            raise ClientError("Invented failed grade")
        system = messages[0]["content"]
        if system.startswith(GRADER_SYSTEM):
            criteria = json.JSONDecoder().raw_decode(system[len(GRADER_SYSTEM):])[0]["rubric"]
            value = {"scores": [{"criterion_id": c["id"], "points": 1, "reason": "Invented partial credit."}
                                for c in criteria], "review_required": False, "review_reason": ""}
        else:
            data = fixtures.data(messages)
            if "known_parent_total" in data:
                self.allocations.append(data)
                value = {"total": 11 if self.invalid_total else 10, "supported": True,
                         "allocations": [{"question_id": q["question_id"], "max_points": 2}
                                         for q in data["questions"]]}
            elif "questions" in data:
                value = {"results": [dict(verdict(), question_id=q["question_id"]) for q in data["questions"]]}
            else:
                value = verdict()
        validate(value)
        return Completion(json.dumps(value), 20, 10, "stop")


class AutoPointsTests(test_ui.UITestCase):
    def setUp(self):
        super().setUp()
        output = self.root / "invented"
        output.mkdir()
        (output / "numbered.md").write_text(re.sub(r" \(\d+ points\)", "", fixtures.NUMBERED_EXAM))
        self.app = fixtures.UIApp(self.root, exam_output=output)
        self.app._request_limiter = auto_advance_limiter()
        self.exam_id = self.app.state()["exams"][0]["id"]
        self.saved, _ = fixtures.NumberedGroupUIWorkflowTests.solve(self)
        self.grader = Grader()
        client = patch("eth_harness.__main__.make_client", return_value=self.grader)
        self.make = client.start()
        self.addCleanup(client.stop)

    def grade(self, *, total=10, **options):
        marks = joint(response(*(question(a["id"], None) for a in self.saved["answers"]), parent=total))
        image = image_snapshot("solution_pdf_maps/example/region.png")

        def attach(root, saved, cases):
            return [{**case, "reference_solution": "", "reference_images": [image]} for case in cases]

        with patch("eth_harness.solution_pdf_preparation.prepare_run_solution_pdf", return_value={"reused": True}), \
                patch("eth_harness.solution_pdf_preparation.apply_run_solution_pdf", side_effect=attach), \
                patch("eth_harness.solution_pdf_preparation.read_joint_marking", return_value=marks):
            job = self.finish(self.app, self.app.start_exam_assessment(
                {"run_id": self.saved["id"], "model": self.grader.model, "solution_pdf": True, **options}))
        return job, self.app.assessment_store.get(job["assessment_id"])

    def test_individual_job_returns_weighted_child_and_keeps_original(self):
        job, child = self.grade()
        self.assertNotIn("error", job)
        self.assertEqual(child["exam_score"]["scoring_basis"], "grader_estimated")
        self.assertEqual(child["exam_score"]["percent"], 50)
        self.assertEqual(len(self.grader.allocations), 1)
        parent = self.app.assessment_store.get(child["parent_id"])
        self.assertEqual(len(parent["results"]), 5)
        self.assertNotIn("grouped_scoring", parent)
        self.assertEqual(self.app.exam_run_detail(self.saved["id"]), self.saved)
        self.make.assert_called_once_with(self.root, "grader", model=self.grader.model)

    def test_retry_estimates_once_all_grades_are_saved(self):
        self.grader.fail = True
        _, failed = self.grade()
        self.assertFalse(self.grader.allocations)
        self.grader.fail = False
        job = self.finish(self.app, self.app.retry_exam_assessment({"assessment_id": failed["id"]}))
        child = self.app.assessment_store.get(job["assessment_id"])
        retry = self.app.assessment_store.get(child["parent_id"])
        self.assertEqual(retry["parent_id"], failed["id"])
        self.assertEqual(child["exam_score"]["percent"], 50)
        self.assertEqual(len(self.grader.allocations), 1)

    def test_batch_defers_estimation_until_the_coordinator_launches_it(self):
        token = BATCH_ASSESSMENT.set(True)
        try:
            _, parent = self.grade()
            self.assertEqual(parent["status"], "complete")
            self.assertFalse(self.grader.allocations)
            job = self.finish(self.app, self.app.resolve_exam_points(
                {"assessment_id": parent["id"], "known_totals_only": True}))
        finally:
            BATCH_ASSESSMENT.reset(token)
        self.assertEqual(self.app.assessment_store.get(job["assessment_id"])["parent_id"], parent["id"])
        self.assertEqual(len(self.grader.allocations), 1)

    def test_custom_answers_and_unknown_totals_do_not_trigger_estimation(self):
        self.grade(total=None)
        self.grade(test_answers=[{"answer_id": a["id"], "text": "Invented test", "selected_option": None}
                                 for a in self.saved["answers"]])
        self.assertFalse(self.grader.allocations)

    def test_bad_proposal_preserves_original_grade_and_reports_failure(self):
        self.grader.invalid_total = True
        job, parent = self.grade()
        self.assertIn("Automatic point estimation could not finish", job["error"])
        self.assertEqual(parent["status"], "complete")
        self.assertNotIn("grouped_scoring", parent)
        self.assertEqual(len(self.app.assessment_store.for_run(self.saved)["assessments"]), 1)
