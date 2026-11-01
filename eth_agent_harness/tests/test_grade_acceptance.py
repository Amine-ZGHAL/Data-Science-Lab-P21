"""Accept combined model marks using invented temporary records only."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eth_harness.assessment_store import AssessmentStore
from eth_harness.exams import ExamStore
from eth_harness.grade_acceptance import accept_grader_score
from eth_harness.storage import HarnessError
from test_assessment_store import FakePipeline
from test_exams import FakeClient, MARKDOWN


class PartialCreditPipeline(FakePipeline):
    def grade(self, case):
        result = super().grade(case)
        if case["question_id"] == "1a":
            if result["mode"] == "rubric":
                result["scores"][0]["points"] /= 2
                result["points"] /= 2
            result["verdict"] = "partially_correct"
            result["status"] = "needs_review"
        return result


class GradeAcceptanceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root = self.base / "invented-app"
        self.root.mkdir()
        self.output = self.base / "invented-extractor-output"
        self.output.mkdir()
        (self.output / "invented.md").write_text(MARKDOWN)
        self.exams = ExamStore(self.root, self.output)
        identifier = self.exams.run_exam(self.exams.catalog()[0]["id"], FakeClient())
        self.run = self.exams.run(identifier)
        self.assessments = AssessmentStore(self.root)

    def make_assessment(self, *, missing=False, collision=False, equal_weight=False,
                        selected=None, kind="grading", pipeline=None, inventory=True):
        materials, expected = [], []
        for index, answer in enumerate(self.run["answers"]):
            maximum = (2, 6)[index]
            materials.append({"answer_id": answer["id"], "question": "Invented arithmetic?",
                              "reference_solution": "An invented reference answer.",
                              "rubric": [] if equal_weight else [{"id": "correct",
                                  "description": "Correct result", "max_points": maximum}]})
            expected.append({"question_id": "official" + str(index + 1),
                             "answer_id": answer["id"], "problem": answer["problem"],
                             "subproblem": answer["subproblem"],
                             "max_points": None if equal_weight else maximum,
                             "rubric_max_points": None if equal_weight else maximum})
        if missing:
            expected.append({"question_id": "1a" if collision else "missing3",
                             "answer_id": None, "problem": "3", "subproblem": "",
                             "max_points": None if equal_weight else 2,
                             "rubric_max_points": None})
        if selected is not None:
            materials = [materials[index] for index in selected]
        return self.assessments.assess(self.run, materials, pipeline or PartialCreditPipeline(),
                                       inventory=expected if inventory else None, kind=kind)

    def accept(self, assessment, revision=0):
        return accept_grader_score(self.exams, self.assessments, run_id=self.run["id"],
                                   assessment_id=assessment["id"], revision=revision)

    def assert_not_saved(self, assessment, revision=0):
        before = self.exams.run(self.run["id"])
        with self.assertRaises(HarnessError):
            self.accept(assessment, revision)
        self.assertEqual(self.exams.run(self.run["id"]), before)

    def test_accepts_sum_of_weighted_marks_instead_of_average_percentages(self):
        assessment = self.make_assessment()
        with patch("eth_harness.storage.load_env", side_effect=AssertionError("credential access")), \
                patch("socket.socket", side_effect=AssertionError("model request")):
            saved = self.accept(assessment)
        grading = saved["grading"]
        self.assertTrue(grading["finalized"])
        self.assertEqual(grading["summary"]["points"], 7)
        self.assertEqual(grading["summary"]["max_points"], 8)
        self.assertEqual(grading["summary"]["percent"], 87.5)
        self.assertEqual([item["points"] for item in grading["items"]], [1, 6])
        self.assertEqual(grading["source"], {"kind": "model_assessment", "assessment_id": assessment["id"],
                                          "model": "invented-grader", "policy": "provided_points",
                                          "provisional": True})
        self.assertEqual(self.assessments.get(assessment["id"]), assessment)

    def test_missing_answer_is_zero_with_its_full_point_weight(self):
        saved = self.accept(self.make_assessment(missing=True))
        self.assertEqual(saved["grading"]["summary"]["percent"], 70)
        missing = saved["grading"]["items"][-1]
        self.assertEqual((missing["id"], missing["points"], missing["max_points"]), ("missing3", 0, 2))
        self.assertEqual(len(saved["answers"]), 2)

    def test_missing_question_id_cannot_take_an_existing_answer_id(self):
        assessment = self.make_assessment(missing=True, collision=True)
        saved = self.accept(assessment)
        items = saved["grading"]["items"]
        self.assertEqual(len({item["id"] for item in items}), 3)
        self.assertEqual(items[0]["id"], "1a")
        self.assertTrue(items[-1]["id"].startswith("missing_"))
        self.assertEqual(items[-1]["problem"], "3")
        repeated = self.accept(assessment, revision=1)
        self.assertEqual(repeated["grading"]["items"][-1]["id"], items[-1]["id"])

    def test_accepts_equal_weight_estimates_and_review_required_results(self):
        assessment = self.make_assessment(equal_weight=True)
        self.assertTrue(assessment["exam_score"]["review_required"])
        self.assertTrue(all(result["review_required"] for result in assessment["results"]))
        saved = self.accept(assessment)
        self.assertEqual(saved["grading"]["summary"]["percent"], 75)
        self.assertEqual(saved["grading"]["source"]["policy"], "equal_weight")
        self.assertTrue(saved["grading"]["source"]["provisional"])

    def test_preserves_notes_and_provenance_after_reopen_and_in_catalog(self):
        manual = deepcopy(self.run["grading"]["items"])
        manual[0]["notes"] = "Invented reviewer note retained."
        self.exams.save_grades(self.run["id"], {"revision": 0, "finalized": False, "items": manual})
        saved = self.accept(self.make_assessment(), revision=1)
        self.assertEqual(saved["grading"]["items"][0]["notes"], manual[0]["notes"])
        reopened = ExamStore(self.root, self.output).run(saved["id"])
        self.assertEqual(reopened, saved)
        summary = self.exams.exam(self.run["exam_id"])["runs"][0]
        self.assertEqual(summary["grading"]["source"], saved["grading"]["source"])
        self.assertEqual(len(saved["grade_history"]), 2)

    def test_manual_save_clears_active_source_and_keeps_accepted_history(self):
        accepted = self.accept(self.make_assessment())
        source = deepcopy(accepted["grading"]["source"])
        changed = deepcopy(accepted["grading"]["items"])
        changed[0]["points"] = 0
        saved = self.exams.save_grades(self.run["id"], {"revision": 1, "finalized": False, "items": changed})
        self.assertNotIn("source", saved["grading"])
        self.assertEqual(saved["grade_history"][-1]["grading"]["source"], source)
        self.assertEqual(ExamStore(self.root, self.output).run(saved["id"]), saved)

    def test_manual_payload_cannot_supply_model_provenance(self):
        accepted = self.accept(self.make_assessment())
        payload = {"revision": 1, "finalized": True, "items": accepted["grading"]["items"],
                   "source": accepted["grading"]["source"]}
        with self.assertRaises(HarnessError):
            self.exams.save_grades(self.run["id"], payload)
        self.assertEqual(self.exams.run(self.run["id"]), accepted)

    def test_rejects_test_assessments(self):
        self.assert_not_saved(self.make_assessment(kind="test"))

    def test_rejects_failed_or_partial_assessments(self):
        self.assert_not_saved(self.make_assessment(pipeline=FakePipeline(failed={"2"})))

    def test_rejects_running_assessment(self):
        assessment = self.make_assessment()
        assessment["status"] = "running"
        self.assessments._write(assessment)
        self.assert_not_saved(assessment)

    def test_rejects_running_solver(self):
        assessment = self.make_assessment()
        self.run["status"] = "running"
        self.exams._write(self.run)
        self.assert_not_saved(assessment)

    def test_rejects_incomplete_combined_score_even_if_selected_grades_finished(self):
        assessment = self.make_assessment(selected=(0,))
        self.assertEqual(assessment["status"], "complete")
        self.assertEqual(assessment["exam_score"]["status"], "incomplete")
        self.assert_not_saved(assessment)

    def test_rejects_full_score_that_does_not_cover_all_solver_answers(self):
        assessment = self.make_assessment(selected=(0,))
        assessment["grading_context"]["inventory"] = assessment["grading_context"]["inventory"][:1]
        self.assessments._write(assessment)
        self.assert_not_saved(assessment)

    def test_rejects_old_assessments_without_combined_score(self):
        self.assert_not_saved(self.make_assessment(inventory=False))

    def test_rejects_another_run_exam_or_snapshot(self):
        for field, value in (("run_id", "run_" + "f" * 32),
                             ("exam_id", "exam_" + "f" * 32), ("exam_sha256", "f" * 64)):
            with self.subTest(field=field):
                assessment = self.make_assessment()
                assessment[field] = value
                self.assessments._write(assessment)
                self.assert_not_saved(assessment)

    def test_rejects_stale_and_invalid_revisions_without_writing(self):
        assessment = self.make_assessment()
        for revision in (1, -1, True, None, "0"):
            with self.subTest(revision=revision):
                self.assert_not_saved(assessment, revision=revision)
        self.accept(assessment)
        self.assert_not_saved(assessment)

    def test_damaged_non_numeric_assessment_score_is_rejected_on_load(self):
        assessment = self.make_assessment()
        assessment["exam_score"]["points"] = "not a numeric total"
        self.assessments._path(assessment["id"]).write_text(json.dumps(assessment))
        self.assert_not_saved(assessment)

    def test_invalid_saved_provenance_is_rejected_on_load(self):
        saved = self.accept(self.make_assessment())
        saved["grading"]["source"]["provisional"] = "yes"
        self.exams._record_path(saved["id"]).write_text(json.dumps(saved))
        with self.assertRaises(HarnessError):
            self.exams.run(saved["id"])


if __name__ == "__main__":
    unittest.main()
