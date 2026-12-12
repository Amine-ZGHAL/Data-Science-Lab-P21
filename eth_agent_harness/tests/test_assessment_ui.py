"""Exam assessment UI integration using invented temporary fixtures only."""
from copy import deepcopy
import json
from unittest.mock import patch

from eth_harness.client import ClientError, Completion
from eth_harness.storage import HarnessError
from eth_harness.ui_server import PYTHON_GRADER_MODEL, UIApp, make_server
import test_exams as exam_fixtures
import test_ui as fixtures
from test_request_limiter import auto_advance_limiter
from marking_fixtures import is_marking, neutral_marking


def singleton_response(messages, response):
    """Keep legacy, custom-answer and blind calls separate from full responses."""
    content = messages[1]["content"]
    if isinstance(content, str):
        data = json.loads(content)
        if "questions" in data and "candidate_answer" in data:
            question, = data["questions"]
            return {"results": [{"question_id": question["question_id"], **response}]}
    return response


class AssessmentGrader:
    model = "synthetic-assessment-grader"

    def __init__(self, fail_calls=()):
        self.calls = []
        self.marking_calls = []
        self.fail_calls = set(fail_calls)

    def complete(self, messages, max_tokens):
        if is_marking(messages):
            self.marking_calls.append((deepcopy(messages), max_tokens))
            return Completion(json.dumps(neutral_marking(messages)), 30, 15, "stop")
        self.calls.append((deepcopy(messages), max_tokens))
        if len(self.calls) in self.fail_calls:
            raise ClientError("Synthetic provider failure")
        answer = {
            "scores": [{"criterion_id": "correct", "points": 2,
                        "reason": "The invented answer gives four."}],
            "review_required": False, "review_reason": "",
        }
        return Completion(json.dumps(singleton_response(messages, answer)), 30, 15, "stop")


class QueuedGrader(AssessmentGrader):
    def __init__(self, responses):
        super().__init__()
        # Existing integration scenarios specify one judgment per question;
        # the majority policy makes three independent requests for that judgment.
        self.responses = [deepcopy(response) for response in responses
                          for _ in range(1 if isinstance(response, dict) and "assessable" in response else 3)]

    def complete(self, messages, max_tokens):
        if is_marking(messages):
            self.marking_calls.append((deepcopy(messages), max_tokens))
            return Completion(json.dumps(neutral_marking(messages)), 30, 15, "stop")
        self.calls.append((deepcopy(messages), max_tokens))
        response = singleton_response(messages, self.responses[len(self.calls) - 1])
        return Completion(json.dumps(response), 30, 15, "stop")


class AssessmentFixtures:
    def prepare_exam(self):
        self.output = self.root / "invented-extractor-output"
        self.output.mkdir()
        (self.output / "invented.paddle.md").write_text(exam_fixtures.MARKDOWN)
        self.app = UIApp(self.root, exam_output=self.output)
        self.app._request_limiter = auto_advance_limiter()
        self.exam_id = self.app.state()["exams"][0]["id"]

    def run_exam(self, client=None, *, legacy=False):
        client = client or exam_fixtures.FakeClient()
        # Keep the historical fixture labels readable while exercising the UI's
        # saved numbered-question groups and their canonical part answer IDs.
        self.answer_aliases = {} if legacy else {"1a": "md_1_q_1_part_1", "2": "md_2_q_1_part_1"}
        if legacy:
            return self.app.exam_store.run_exam(self.exam_id, client, 4096)
        with patch("eth_harness.__main__.make_client", return_value=client):
            return self.finish(self.app, self.app.start_exam_run({
                "exam_id": self.exam_id, "model": client.model, "budget": 4096,
            }))["run_id"]

    def materials(self, ids=("1a", "2")):
        return [{"answer_id": self.answer_id(identifier),
                 "question": "Invented arithmetic: what is two plus two?",
                 "rubric": [{"id": "correct", "description": "Give four as the answer.",
                             "max_points": 2}],
                 "reference_solution": "SYNTHETIC-PRIVATE-SOLUTION: two plus two is four."}
                for identifier in ids]

    def answer_id(self, identifier):
        return getattr(self, "answer_aliases", {}).get(identifier, identifier)

    def assessment_payload(self, identifier, **changes):
        payload = {"run_id": identifier, "model": "synthetic-assessment-grader",
                   "budget": 4096, "materials": self.materials()}
        payload.update(changes)
        return payload

    def assess(self, run_id, client=None, **changes):
        grader = client or AssessmentGrader()
        with patch("eth_harness.__main__.make_client", return_value=grader):
            job = self.finish(self.app, self.app.start_exam_assessment(
                self.assessment_payload(run_id, **changes)))
        self.assertEqual(job["run_id"], run_id)
        return self.app.exam_assessments(run_id)["assessments"][0], grader


class AssessmentUIWorkflowTests(AssessmentFixtures, fixtures.UITestCase):
    def setUp(self):
        super().setUp()
        self.prepare_exam()

    def test_assessment_uses_grader_and_preserves_solver_and_manual_history(self):
        solver = exam_fixtures.FakeClient()
        run_id = self.run_exam(solver)
        record = self.app.exam_run_detail(run_id)
        items = deepcopy(record["grading"]["items"])
        items[0].update(points=0.5, notes="SYNTHETIC-MANUAL-NOTE")
        manual = self.app.manual_grade({"run_id": run_id, "revision": 0,
                                        "finalized": False, "items": items})
        grader = AssessmentGrader()
        with patch("eth_harness.__main__.make_client", return_value=grader) as make:
            job = self.finish(self.app, self.app.start_exam_assessment(self.assessment_payload(run_id)))
        make.assert_called_once_with(self.root, "grader", model=grader.model)
        self.assertEqual(job["run_id"], run_id)
        self.assertEqual(self.app.exam_run_detail(run_id), manual)
        self.assertEqual(len(solver.calls), 4)  # Boundaries, grouping and two solves.
        self.assertEqual(solver.formatting_calls, [])
        self.assertEqual(len(grader.calls), 6)
        self.assertNotIn("SYNTHETIC-PRIVATE-SOLUTION", json.dumps(solver.calls))
        self.assertNotIn("SYNTHETIC-PRIVATE-SOLUTION", json.dumps(solver.formatting_calls))
        self.assertIn("SYNTHETIC-PRIVATE-SOLUTION", json.dumps(grader.calls))
        self.assertNotIn("SYNTHETIC-MANUAL-NOTE", json.dumps(grader.calls))
        saved = self.app.exam_assessments(run_id)["assessments"]
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]["run_id"], run_id)
        self.assertEqual(saved[0]["model"], grader.model)
        self.assertEqual(saved[0]["status"], "complete")
        self.assertTrue(all(item["review_required"] for item in saved[0]["results"]))
        self.assertTrue(all(item["reference_reused"] is False for item in saved[0]["results"]))
        reopened = UIApp(self.root, exam_output=self.output)
        self.assertEqual(reopened.exam_assessments(run_id)["assessments"], saved)

    def test_empty_assessment_history_is_local_and_does_not_construct_client(self):
        run_id = self.run_exam()
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("Read must stay offline")):
            self.assertEqual(self.app.exam_assessments(run_id)["assessments"], [])

    def test_invalid_top_level_input_rejected_before_client_construction(self):
        run_id = self.run_exam()
        changes = ({"model": 3}, {"model": "m" * 513}, {"budget": True},
                   {"budget": 0}, {"budget": 511},
                   {"budget": 512.5}, {"budget": "4096"}, {"run_id": "../.env"},
                   {"run_id": "run_" + "f" * 32}, {"materials": []},
                   {"materials": {}}, {"api_key": "synthetic-forbidden-field"})
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("Validate before credentials")) as make:
            for change in changes:
                with self.subTest(change=change), self.assertRaises(HarnessError):
                    self.app.start_exam_assessment(self.assessment_payload(run_id, **change))
            for payload in (None, [], {"run_id": run_id}):
                with self.subTest(payload=payload), self.assertRaises(HarnessError):
                    self.app.start_exam_assessment(payload)
        make.assert_not_called()
        self.assertFalse(self.app.status()["busy"])

    def test_invalid_materials_rejected_before_client_construction(self):
        run_id = self.run_exam()
        cases = []
        for field, value in (("answer_id", "missing"), ("question", "\x00"),
                             ("question", 3), ("rubric", "not-a-rubric"),
                             ("reference_solution", 3), ("api_key", "forbidden")):
            material = self.materials(("1a",))[0]
            material[field] = value
            cases.append([material])
        duplicate = self.materials(("1a", "1a"))
        cases.append(duplicate)
        for bad_points in (True, -1, float("inf")):
            material = self.materials(("1a",))[0]
            material["rubric"][0]["max_points"] = bad_points
            cases.append([material])
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("Validate before credentials")) as make:
            for materials in cases:
                with self.subTest(materials=materials), self.assertRaises(HarnessError):
                    self.app.start_exam_assessment(self.assessment_payload(run_id, materials=materials))
        make.assert_not_called()

    def test_partial_selection_grades_only_selected_answer(self):
        run_id = self.run_exam()
        assessment, grader = self.assess(run_id, materials=self.materials(("1a",)))
        self.assertEqual(len(grader.calls), 3)
        self.assertEqual([item["question_id"] for item in assessment["results"]], ["md_1_q_1_part_1"])
        self.assertEqual(assessment["summary"]["total"], 1)
        self.assertFalse(self.app.exam_run_detail(run_id)["grading"]["finalized"])

    def test_configured_model_fallback_and_blank_question_use_saved_snapshot(self):
        run_id = self.run_exam()
        material = self.materials(("1a",))[0]
        material["question"] = ""
        (self.output / "invented.paddle.md").unlink()
        grader = AssessmentGrader()
        with patch("eth_harness.__main__.make_client", return_value=grader) as make:
            self.finish(self.app, self.app.start_exam_assessment(self.assessment_payload(
                run_id, model="", materials=[material])))
        make.assert_called_once_with(self.root, "grader", model=PYTHON_GRADER_MODEL)
        self.assertEqual(len(grader.calls), 3)
        self.assertIn("# Invented arithmetic", json.dumps(grader.calls))
        assessment = self.app.exam_assessments(run_id)["assessments"][0]
        self.assertIn("# Invented arithmetic", assessment["cases"][0]["context"])
        self.assertNotIn("Choose A:3 or B:4", assessment["cases"][0]["context"])
        self.assertNotIn(exam_fixtures.MARKDOWN, json.dumps(grader.calls))
        self.assertEqual(assessment["model"], grader.model)

    def test_solution_only_mode_returns_verdict_without_invented_numeric_marks(self):
        run_id = self.run_exam()
        material = self.materials(("1a",))[0]
        material["rubric"] = []
        grader = QueuedGrader([{"verdict": "correct", "reason": "Both give four.",
                                "review_required": False, "review_reason": ""}])
        assessment, _ = self.assess(run_id, grader, materials=[material])
        result = assessment["results"][0]
        self.assertEqual(result["mode"], "solution")
        self.assertEqual(result["verdict"], "correct")
        self.assertIsNone(result["points"])
        self.assertIsNone(result["max_points"])
        self.assertIsNone(assessment["summary"]["points"])
        self.assertEqual(len(grader.calls), 3)

    def test_reference_free_mode_solves_blind_then_reviews_without_numeric_marks(self):
        run_id = self.run_exam()
        material = self.materials(("1a",))[0]
        material.update(rubric=[], reference_solution="")
        grader = QueuedGrader([
            {"reference_solution": "An independent invented solution: four.", "assessable": True,
             "reason": "The question contains sufficient information."},
            {"verdict": "correct", "reason": "The candidate also gives four.",
             "review_required": False, "review_reason": ""},
        ])
        assessment, _ = self.assess(run_id, grader, materials=[material])
        result = assessment["results"][0]
        self.assertEqual(result["mode"], "reference_free")
        self.assertEqual(result["status"], "needs_review")
        self.assertIsNone(result["points"])
        self.assertIsNone(result["max_points"])
        self.assertEqual(len(grader.calls), 4)
        candidate = exam_fixtures.ANSWERS[0]["answer"]
        self.assertNotIn(candidate, json.dumps(grader.calls[0]))
        self.assertIn(candidate, json.dumps(grader.calls[1]))

    def test_legacy_material_reuse_matches_exam_snapshot_without_inheriting_assessments(self):
        first = self.run_exam(legacy=True)
        self.assess(first)
        second = self.run_exam(legacy=True)
        reused = self.app.exam_assessments(second)
        self.assertEqual(reused["assessments"], [])
        self.assertEqual(reused["materials"], self.materials())
        (self.output / "invented.paddle.md").write_text(exam_fixtures.MARKDOWN + "\nNew synthetic version.")
        third = self.run_exam(legacy=True)
        self.assertEqual(self.app.exam_assessments(third)["materials"], [])

    def test_legacy_material_reuse_requires_matching_problem_and_subproblem_labels(self):
        first = self.run_exam(legacy=True)
        self.assess(first, materials=self.materials(("1a",)))
        for changes in ({"problem": "2"}, {"subproblem": "b"}):
            answers = deepcopy(exam_fixtures.ANSWERS)
            answers[0].update(changes)
            with self.subTest(changes=changes):
                second = self.run_exam(exam_fixtures.FakeClient(content=json.dumps({"answers": answers})), legacy=True)
                history = self.app.exam_assessments(second)
                self.assertEqual(history["assessments"], [])
                self.assertEqual(history["materials"], [])

    def test_legacy_valid_answers_in_truncated_solver_run_can_be_assessed(self):
        run_id = self.run_exam(exam_fixtures.FakeClient(finish_reason="length"), legacy=True)
        self.assertEqual(self.app.exam_run_detail(run_id)["status"], "truncated")
        assessment, grader = self.assess(run_id)
        self.assertEqual(len(grader.calls), 6)
        self.assertEqual(assessment["status"], "complete")

    def test_legacy_failed_and_unstructured_solver_runs_rejected_before_client(self):
        clients = (exam_fixtures.FakeClient(error=ClientError("Synthetic solver failure")),
                   exam_fixtures.FakeClient(content="Unstructured invented answer: four."))
        for client in clients:
            run_id = self.run_exam(client, legacy=True)
            with patch("eth_harness.__main__.make_client", side_effect=AssertionError("No grader for unusable run")) as make, \
                    self.assertRaises(HarnessError):
                self.app.start_exam_assessment(self.assessment_payload(run_id))
            make.assert_not_called()

    def test_incomplete_freeform_solver_response_is_not_formatted_or_graded(self):
        solver = exam_fixtures.FakeClient(finish_reason="length")
        run_id = self.run_exam(solver)
        record = self.app.exam_run_detail(run_id)
        self.assertEqual(record["answers"], [])
        self.assertEqual(solver.formatting_calls, [])
        self.assertTrue(all(item["status"] == "truncated" for item in record["markdown_results"]))
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("No grader for incomplete work")), \
                self.assertRaises(HarnessError):
            self.app.start_exam_assessment(self.assessment_payload(run_id))

    def test_grader_failure_is_recorded_without_automatic_retry(self):
        run_id = self.run_exam()
        assessment, grader = self.assess(run_id, AssessmentGrader(fail_calls=range(1, 7)))
        self.assertEqual(len(grader.calls), 6)
        self.assertEqual(assessment["status"], "failed")
        self.assertEqual(assessment["summary"]["failed"], 2)
        for result in assessment["results"]:
            self.assertEqual(result["status"], "failed")
            self.assertIsNone(result["points"])
        self.assertEqual(self.app.exam_run_detail(run_id)["grading"]["revision"], 0)

    def test_unexpected_pipeline_failure_saves_safe_failed_results(self):
        run_id = self.run_exam()
        with patch("eth_harness.ui_server.MajorityGradingPipeline.grade_group", side_effect=RuntimeError("SYNTHETIC-SENSITIVE-DETAIL")):
            assessment, grader = self.assess(run_id)
        self.assertEqual(assessment["status"], "failed")
        self.assertEqual(assessment["summary"]["failed"], 2)
        self.assertNotIn("SYNTHETIC-SENSITIVE-DETAIL", json.dumps(assessment))
        self.assertFalse(grader.calls)

    def test_explicit_retry_preserves_original_and_successful_results(self):
        run_id = self.run_exam()
        original, first_grader = self.assess(run_id, AssessmentGrader(fail_calls=(4, 5, 6)))
        original = deepcopy(original)
        self.assertEqual(len(first_grader.calls), 6)
        self.assertEqual(original["status"], "partial")
        retry_grader = AssessmentGrader()
        with patch("eth_harness.__main__.make_client", return_value=retry_grader):
            job = self.finish(self.app, self.app.retry_exam_assessment({"assessment_id": original["id"]}))
        self.assertEqual(job["run_id"], run_id)
        self.assertEqual(len(retry_grader.calls), 3)
        records = self.app.exam_assessments(run_id)["assessments"]
        self.assertEqual(len(records), 2)
        before = next(item for item in records if item["id"] == original["id"])
        after = next(item for item in records if item["parent_id"] == original["id"])
        self.assertEqual(before, original)
        self.assertEqual(after["status"], "complete")
        self.assertIsNone(after["budget"])
        self.assertIsNone(retry_grader.calls[0][1])
        successful = next(item for item in original["results"] if item["status"] != "failed")
        self.assertIn(successful, after["results"])

    def test_retry_rejects_success_and_extra_or_invalid_fields_before_client(self):
        run_id = self.run_exam()
        complete, _ = self.assess(run_id)
        payloads = ({"assessment_id": complete["id"]}, {"assessment_id": "../.env"},
                    {"assessment_id": complete["id"], "model": "another-model"}, {}, None)
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("No automatic retry")) as make:
            for payload in payloads:
                with self.subTest(payload=payload), self.assertRaises(HarnessError):
                    self.app.retry_exam_assessment(payload)
        make.assert_not_called()

    def test_demo_mode_rejects_live_assessment_and_retry(self):
        app = UIApp(self.root, demo_only=True, exam_output=self.output)
        run_id = self.finish(app, app.start_exam_demo())["run_id"]
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("Demo stays offline")) as make:
            with self.assertRaises(HarnessError):
                app.start_exam_assessment(self.assessment_payload(run_id))
            with self.assertRaises(HarnessError):
                app.retry_exam_assessment({"assessment_id": "assessment_" + "0" * 32})
        make.assert_not_called()


class AssessmentHTTPTests(AssessmentFixtures, fixtures.UITestCase):
    request = fixtures.UIHTTPTests.request

    def setUp(self):
        super().setUp()
        self.prepare_exam()
        with patch("eth_harness.ui_server.LocalServer", fixtures.MemoryServer):
            self.server = make_server(self.root, port=0, exam_output=self.output)
        self.app = self.server.app
        self.app._request_limiter = auto_advance_limiter()

    def test_routes_start_list_and_explicit_retry_keep_solver_run_identity(self):
        run_id = self.run_exam()
        with patch("eth_harness.__main__.make_client", return_value=AssessmentGrader(fail_calls=(4, 5, 6))):
            status, _, body = self.request("/api/exam-assess", "POST", self.assessment_payload(run_id))
            self.assertEqual(status, 200)
            self.assertEqual(self.finish(self.app, json.loads(body))["run_id"], run_id)
        status, headers, body = self.request("/api/exam-assessments/" + run_id)
        self.assertEqual(status, 200)
        self.assertEqual(headers["content-type"], "application/json; charset=utf-8")
        self.assertEqual(headers["cache-control"], "no-store")
        original = json.loads(body)["assessments"][0]
        with patch("eth_harness.__main__.make_client", return_value=AssessmentGrader()):
            status, _, body = self.request("/api/exam-assess-retry", "POST", {"assessment_id": original["id"]})
            self.assertEqual(status, 200)
            self.assertEqual(self.finish(self.app, json.loads(body))["run_id"], run_id)
        self.assertEqual(len(self.app.exam_assessments(run_id)["assessments"]), 2)

    def test_copy_completed_grading_setup_to_another_markdown_run(self):
        source = self.run_exam()
        saved, _ = self.assess(source)
        answers = deepcopy(exam_fixtures.ANSWERS)
        answers[0]["answer"] = "Invented answer from the second solver."
        target = self.run_exam(exam_fixtures.FakeClient(content=json.dumps({"answers": answers}),
                                                       model="synthetic-second-solver"))
        path = f"/api/exam-grading-setups/{target}"

        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("Copying must be local")):
            status, _, body = self.request(path)
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body), {"setups": [{
                "id": saved["id"], "run_id": source, "model": saved["model"],
                "created_at": saved["created_at"], "answer_count": len(saved["materials"]),
            }]})
            status, _, body = self.request(f"{path}/{saved['id']}")
            self.assertEqual(status, 200)
            materials = json.loads(body)["materials"]
            self.assertEqual(materials, self.materials())
            self.assertEqual(self.app.exam_assessments(target)["assessments"], [])

        copied, grader = self.assess(target, materials=materials)
        self.assertEqual(copied["materials"], saved["materials"])
        self.assertEqual(copied["run_id"], target)
        self.assertIn(answers[0]["answer"], json.dumps(grader.calls))
        self.assertEqual(self.app.assessment_store.get(saved["id"])["materials"], self.materials())

        (self.output / "invented.paddle.md").write_text(exam_fixtures.MARKDOWN + "\nNew synthetic version.")
        revised = self.run_exam()
        revised_path = f"/api/exam-grading-setups/{revised}"
        self.assertEqual(json.loads(self.request(revised_path)[2]), {"setups": []})
        self.assertEqual(self.request(f"{revised_path}/{saved['id']}")[0], 400)

    def test_reference_free_retry_reuses_frozen_generated_solution_via_api(self):
        run_id = self.run_exam()
        material = self.materials(("1a",))[0]
        material.update(rubric=[], reference_solution="")
        generated = "SYNTHETIC-FROZEN-REFERENCE: two plus two equals four."
        first_grader = QueuedGrader([
            {"reference_solution": generated, "assessable": True,
             "reason": "The invented question has enough information."},
            {"unexpected": "Invalid invented assessment response"},
        ])
        with patch("eth_harness.__main__.make_client", return_value=first_grader):
            status, _, body = self.request("/api/exam-assess", "POST",
                                            self.assessment_payload(run_id, materials=[material]))
            self.assertEqual(status, 200)
            self.assertEqual(self.finish(self.app, json.loads(body))["run_id"], run_id)
        status, _, body = self.request("/api/exam-assessments/" + run_id)
        self.assertEqual(status, 200)
        parent = json.loads(body)["assessments"][0]
        self.assertEqual(len(first_grader.calls), 4)
        self.assertEqual(parent["status"], "failed")
        self.assertEqual(parent["results"][0]["reference_solution"], generated)
        self.assertIs(parent["results"][0]["reference_reused"], False)
        self.assertEqual(parent["cases"][0]["reference_solution"], "")
        before_solver = self.app.exam_run_detail(run_id)

        retry_grader = QueuedGrader([
            {"verdict": "correct", "reason": "The candidate agrees with the frozen solution.",
             "review_required": False, "review_reason": ""},
        ])
        with patch("eth_harness.__main__.make_client", return_value=retry_grader):
            status, _, body = self.request("/api/exam-assess-retry", "POST", {"assessment_id": parent["id"]})
            self.assertEqual(status, 200)
            self.assertEqual(self.finish(self.app, json.loads(body))["run_id"], run_id)
        status, _, body = self.request("/api/exam-assessments/" + run_id)
        self.assertEqual(status, 200)
        records = json.loads(body)["assessments"]
        self.assertEqual(len(records), 2)
        self.assertEqual(next(record for record in records if record["id"] == parent["id"]), parent)
        child = next(record for record in records if record["parent_id"] == parent["id"])
        self.assertEqual(child["status"], "complete")
        self.assertEqual(len(retry_grader.calls), 3)
        self.assertIn(generated, json.dumps(retry_grader.calls))
        self.assertEqual(child["cases"], parent["cases"])
        self.assertEqual(child["materials"], parent["materials"])
        self.assertEqual(child["input_sha256"], parent["input_sha256"])
        self.assertEqual(child["answer_labels"], parent["answer_labels"])
        result = child["results"][0]
        self.assertEqual(result["mode"], "reference_free")
        self.assertIs(result["reference_reused"], True)
        self.assertEqual(result["reference_solution"], generated)
        self.assertEqual(result["api_calls"], 3)
        self.assertEqual(result["status"], "needs_review")
        self.assertIsNone(result["points"])
        self.assertIsNone(result["max_points"])
        self.assertEqual(self.app.exam_run_detail(run_id), before_solver)

    def test_assessment_routes_require_token_and_local_origin_before_side_effects(self):
        paths = (("GET", "/api/exam-assessments/run_" + "0" * 32),
                 ("GET", "/api/exam-grading-setups/run_" + "0" * 32),
                 ("GET", "/api/exam-grading-setups/run_" + "0" * 32 + "/assessment_" + "0" * 32),
                 ("POST", "/api/exam-assess"), ("POST", "/api/exam-assess-retry"))
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("No unauthorized work")) as make:
            for method, path in paths:
                with self.subTest(path=path):
                    self.assertEqual(self.request(path, method, authenticated=False)[0], 400)
                    self.assertEqual(self.request(path, method, headers={"Origin": "https://invalid.example"})[0], 400)
                    self.assertEqual(self.request(path, method, headers={"Host": "invalid.example"})[0], 400)
        make.assert_not_called()
        self.assertFalse(self.app.status()["busy"])

    def test_assessment_routes_reject_traversal_and_unexpected_fields(self):
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("No invalid work")) as make:
            self.assertEqual(self.request("/api/exam-assessments/../../.env")[0], 400)
            self.assertEqual(self.request("/api/exam-assess", "POST", {"api_key": "invented"})[0], 400)
            self.assertEqual(self.request("/api/exam-assess-retry", "POST", {"assessment_id": "../.env"})[0], 400)
        make.assert_not_called()
