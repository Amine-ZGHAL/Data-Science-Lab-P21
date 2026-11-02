"""Structured-exam grading integration using invented temporary JSON only."""
from copy import deepcopy
import json
import threading
from unittest.mock import patch

from eth_harness.client import ClientError, Completion
from eth_harness.grading_pipeline import _BallotClient
from eth_harness.storage import HarnessError
from eth_harness.request_limiter import RequestLimiter
from eth_harness.ui_server import UIApp, make_server
import eth_harness.exams as exams
import test_exams as solver_fixtures
import test_ui as fixtures
from test_request_limiter import VirtualClock
from marking_fixtures import is_marking, neutral_marking


def header():
    return {"schema_version": 1, "exam_id": "invented-structured", "review_required": True, "warnings": []}


def question_document():
    return {**header(), "context": "Use the invented arithmetic data.", "questions": [
        {"question_id": "q1", "problem": "1", "subproblem": "", "question": "What is two plus two?",
         "context": "", "choices": [], "source_pages": [1], "max_points": 2},
        {"question_id": "q2", "problem": "2", "subproblem": "", "question": "Choose the value of three plus three.",
         "context": "", "choices": [{"label": "A", "text": "5"}, {"label": "B", "text": "6"}],
         "source_pages": [1], "max_points": 6},
    ]}


def solution_document():
    return {**header(), "solutions": [
        {"question_id": "q1", "solution": "SYNTHETIC-OFFICIAL-ONE: four.", "selected_option": None, "source_pages": [1]},
        {"question_id": "q2", "solution": "SYNTHETIC-OFFICIAL-TWO: six.", "selected_option": "B", "source_pages": [1]},
    ]}


def rubric_document():
    return {**header(), "rubrics": [{"question_id": "q1", "source": "rubric", "source_pages": [1],
        "criteria": [{"id": "correct", "description": "SYNTHETIC-CRITERION: the answer is four.", "max_points": 2}]}]}


ANSWERS = [
    {"id": "legacy-one", "problem": "1", "subproblem": "", "answer": "Two plus two equals four.", "selected_option": None},
    {"id": "legacy-two", "problem": "2", "subproblem": "", "answer": "Three plus three equals six, option B.", "selected_option": "B"},
]


def verdict(value="correct"):
    return {"verdict": value, "reason": "Synthetic assessment evidence.",
            "review_required": value == "unassessable", "review_reason": "Insufficient data." if value == "unassessable" else ""}


def rubric_response(points=1):
    return {"scores": [{"criterion_id": "correct", "points": points, "reason": "Synthetic criterion evidence."}],
            "review_required": False, "review_reason": ""}


def generated_reference():
    return {"reference_solution": "An independently generated invented solution.", "assessable": True,
            "reason": "Enough invented information."}


class ScriptedGrader:
    model = "invented-structured-grader"

    def __init__(self, responses, *, question_ids=("q1", "q2")):
        # Bind planned evidence to its question and independent voter, so real
        # concurrent UI execution cannot give one answer another's response.
        self.responses = {}
        remaining = list(responses)
        for identifier in question_ids:
            if not remaining:
                break
            response = remaining.pop(0)
            if isinstance(response, dict) and "assessable" in response:
                self.responses[(identifier, "reference")] = deepcopy(response)
                response = remaining.pop(0)
            for voter in range(3):
                self.responses[(identifier, voter)] = deepcopy(response)
        if remaining:
            raise AssertionError("Synthetic responses need an explicit question mapping.")
        self.calls = []
        self.marking_calls = []
        self.lock = threading.Lock()

    def complete(self, messages, max_tokens=None):
        if is_marking(messages):
            self.marking_calls.append((deepcopy(messages), max_tokens))
            return Completion(json.dumps(neutral_marking(messages)), 20, 10, "stop")
        content = messages[1]["content"]
        texts = [content] if isinstance(content, str) else [part["text"] for part in content if part["type"] == "text"]
        question = None
        for text in texts:
            try:
                data = json.loads(text)
            except (TypeError, ValueError):
                continue
            if isinstance(data, dict) and "question" in data:
                question = data["question"]
                break
        identifier = next((item["question_id"] for item in question_document()["questions"]
                           if isinstance(question, str) and question.startswith(item["question"])), None)
        voter = next((index for index, direction in enumerate(_BallotClient.DIRECTIONS)
                      if messages[0]["content"].endswith(direction)), "reference")
        with self.lock:
            self.calls.append((deepcopy(messages), max_tokens))
            response = self.responses.pop((identifier, voter))
        if isinstance(response, Exception):
            raise response
        return Completion(json.dumps(response), 20, 10, "stop")


class StructuredGradingUITests(fixtures.UITestCase):
    request = fixtures.UIHTTPTests.request

    def setUp(self):
        super().setUp()
        self.output = self.root / "invented-extractor-output"
        self.bundle = self.output / "invented-bundle"
        self.bundle.mkdir(parents=True)
        self.write_document("questions.json", question_document())
        self.write_document("solutions.json", solution_document())
        self.write_document("rubric.json", rubric_document())
        # No manifest is needed to import explicitly shaped structured documents.
        with patch("eth_harness.ui_server.LocalServer", fixtures.MemoryServer):
            self.server = make_server(self.root, port=0, exam_output=self.output)
        self.app = self.server.app
        # Scenario sweeps exercise more than one API window. Advance synthetic
        # time without requiring the concurrently queued caller to be first.
        class Clock(VirtualClock):
            def wait(self, condition, timeout):
                if timeout is None:
                    condition.wait()
                else:
                    with self.monitor:
                        self.now += timeout
                    condition.notify_all()

        clock = Clock()
        self.app._request_limiter = RequestLimiter(clock=clock, wait=clock.wait)

    def write_document(self, filename, document):
        (self.bundle / filename).write_text(json.dumps(document))

    def solve(self, answers=None, *, legacy=False):
        client = solver_fixtures.FakeClient(content=json.dumps({"answers": ANSWERS if answers is None else answers}))
        exam_id = self.app.state()["exams"][0]["id"]
        if legacy:
            run_id = self.app.exam_store.run_exam(exam_id, client)
        else:
            with patch("eth_harness.__main__.make_client", return_value=client):
                run_id = self.finish(self.app, self.app.start_exam_run({"exam_id": exam_id, "model": client.model}))["run_id"]
        return run_id, client

    def assess(self, run_id, responses, **extra):
        client = ScriptedGrader(responses)
        payload = {"run_id": run_id, "model": client.model, **extra}
        with patch("eth_harness.__main__.make_client", return_value=client):
            job = self.finish(self.app, self.app.start_exam_assessment(payload))
        self.assertEqual(job["run_id"], run_id)
        assessment = self.app.exam_assessments(run_id)["assessments"][0]
        return assessment, client

    def test_catalog_and_baseline_read_questions_only_without_reference_material(self):
        reader = exams._read_text

        def read_questions_only(path, limit):
            if path.name in {"solutions.json", "rubric.json"}:
                raise AssertionError("Solver must not open reference documents")
            return reader(path, limit)

        with patch.object(exams, "_read_text", side_effect=read_questions_only):
            catalog = self.app.state()["exams"]
            self.assertEqual(len(catalog), 1)
            self.assertTrue(catalog[0]["structured"])
            detail = self.app.exam_detail(catalog[0]["id"])
            self.assertEqual(detail["structured_questions"], question_document())
            run_id, solver = self.solve()
            saved = self.app.exam_run_detail(run_id)
        self.assertEqual(len(solver.calls), 2)
        self.assertTrue(all(call[1] is None for call in solver.calls))
        sent = json.dumps(solver.calls)
        requests = [json.loads(messages[1]["content"]) for messages, _ in solver.calls]
        self.assertEqual([request["question_id"] for request in requests], ["q1", "q2"])
        self.assertEqual(requests[1]["choices"], [{"label": "A", "text": "5"}, {"label": "B", "text": "6"}])
        self.assertNotIn(question_document()["questions"][1]["question"], json.dumps(solver.calls[0]))
        self.assertNotIn(question_document()["questions"][0]["question"], json.dumps(solver.calls[1]))
        self.assertTrue(all("max_points" not in request for request in requests))
        for sentinel in ("SYNTHETIC-OFFICIAL", "SYNTHETIC-CRITERION"):
            self.assertNotIn(sentinel, sent)
            self.assertNotIn(sentinel, json.dumps(saved))
        self.assertEqual(saved["structured_questions"], question_document())
        self.assertEqual(saved["structured_bundle"], self.bundle.name)

    def test_api_prefills_mapped_references_and_returns_weighted_score_before_human_review(self):
        run_id, _ = self.solve()
        status, _, body = self.request("/api/exam-assessments/" + run_id)
        self.assertEqual(status, 200)
        initial = json.loads(body)
        self.assertTrue(initial["structured"]["available"])
        self.assertEqual([item["answer_id"] for item in initial["materials"]], ["q1", "q2"])
        self.assertIn("SYNTHETIC-OFFICIAL-ONE", initial["materials"][0]["reference_solution"])
        self.assertEqual(initial["materials"][0]["rubric"][0]["max_points"], 2)
        grader = ScriptedGrader([rubric_response(1), verdict()])
        with patch("eth_harness.__main__.make_client", return_value=grader) as make:
            status, _, body = self.request("/api/exam-assess", "POST", {"run_id": run_id, "model": grader.model})
            self.assertEqual(status, 200)
            self.assertEqual(self.finish(self.app, json.loads(body))["run_id"], run_id)
        make.assert_called_once_with(self.root, "grader", model=grader.model)
        status, _, body = self.request("/api/exam-assessments/" + run_id)
        self.assertEqual(status, 200)
        assessment = json.loads(body)["assessments"][0]
        score = assessment["exam_score"]
        self.assertEqual((score["points"], score["max_points"], score["percent"]), (7, 8, 87.5))
        self.assertEqual(score["status"], "complete")
        self.assertEqual(score["policy"], "provided_points")
        self.assertTrue(score["review_required"])
        self.assertEqual(len(grader.calls), 6)
        self.assertTrue(all(call[1] is None for call in grader.calls))
        saved = self.app.exam_run_detail(run_id)
        self.assertEqual(saved["grading"]["revision"], 0)
        self.assertFalse(saved["grading"]["finalized"])

    def test_equal_weights_score_partial_verdicts_with_or_without_references(self):
        questions = question_document()
        for question in questions["questions"]:
            question["max_points"] = None
        self.write_document("questions.json", questions)
        (self.bundle / "rubric.json").unlink()
        for references in (True, False):
            with self.subTest(references=references):
                if not references:
                    (self.bundle / "solutions.json").unlink()
                run_id, _ = self.solve()
                responses = [verdict(), verdict("partially_correct")] if references else [
                    generated_reference(), verdict(), generated_reference(), verdict("partially_correct")]
                assessment, grader = self.assess(run_id, responses)
                self.assertEqual(assessment["exam_score"]["policy"], "equal_weight")
                self.assertEqual(assessment["exam_score"]["percent"], 75)
                self.assertEqual(assessment["exam_score"]["status"], "complete")
                self.assertEqual(len(grader.calls), 6 if references else 8)
                self.assertTrue(all(item["review_required"] for item in assessment["results"]))

    def test_legacy_missing_canonical_question_is_zero_with_full_denominator_without_extra_call(self):
        run_id, _ = self.solve(ANSWERS[:1], legacy=True)
        assessment, grader = self.assess(run_id, [rubric_response(2)])
        score = assessment["exam_score"]
        self.assertEqual(score["percent"], 25)
        self.assertEqual(score["missing_count"], 1)
        self.assertEqual(score["total"], 2)
        self.assertEqual(score["graded_count"], 2)
        self.assertEqual(len(grader.calls), 3)
        self.assertEqual(score["items"][1]["basis"], "missing_answer")
        self.assertIsNone(score["items"][1]["answer_id"])

    def test_failed_question_solve_stays_unknown_instead_of_counting_as_wrong(self):
        run_id, solver = self.solve(ANSWERS[:1])
        record = self.app.exam_run_detail(run_id)
        self.assertEqual(len(solver.calls), 2)
        self.assertEqual(record["question_results"][1]["status"], "invalid_output")
        assessment, grader = self.assess(run_id, [rubric_response(2)])
        score = assessment["exam_score"]
        self.assertEqual(score["status"], "incomplete")
        self.assertEqual(score["failed_count"], 1)
        self.assertEqual(score["missing_count"], 0)
        self.assertEqual(score["points"], 2)
        self.assertIsNone(score["percent"])
        self.assertIsNone(score["items"][1]["points"])
        self.assertEqual(len(grader.calls), 3)

    def test_failed_and_unassessable_grades_do_not_become_zero_or_final_exam_percent(self):
        (self.bundle / "rubric.json").unlink()
        cases = ((ClientError("Synthetic request failure"), "failed_count"), (verdict("unassessable"), "unassessable_count"))
        for response, counter in cases:
            with self.subTest(counter=counter):
                run_id, _ = self.solve()
                assessment, _ = self.assess(run_id, [verdict(), response])
                score = assessment["exam_score"]
                self.assertEqual(score["status"], "incomplete")
                self.assertEqual(score[counter], 1)
                self.assertEqual(score["points"], 2)
                self.assertIsNone(score["percent"])
                self.assertIsNone(score["items"][1]["points"])

    def test_retry_uses_frozen_references_inventory_and_ignores_prior_manual_notes(self):
        run_id, solver = self.solve()
        saved = self.app.exam_run_detail(run_id)
        items = deepcopy(saved["grading"]["items"])
        items[0].update(points=0, notes="SYNTHETIC-MANUAL-NOTE")
        manual = self.app.manual_grade({"run_id": run_id, "revision": 0, "finalized": False, "items": items})
        parent, first_grader = self.assess(run_id, [rubric_response(2), ClientError("Synthetic request failure")])
        self.assertIsNone(parent["exam_score"]["percent"])
        parent = deepcopy(parent)
        (self.bundle / "solutions.json").unlink()
        (self.bundle / "rubric.json").unlink()
        grader = ScriptedGrader([verdict()], question_ids=("q2",))
        with patch.object(self.app.exam_store, "structured_bundle_for_run", side_effect=AssertionError("Retry must use frozen inputs")), \
                patch("eth_harness.__main__.make_client", return_value=grader):
            job = self.finish(self.app, self.app.retry_exam_assessment({"assessment_id": parent["id"]}))
        self.assertEqual(job["run_id"], run_id)
        records = self.app.exam_assessments(run_id)["assessments"]
        self.assertEqual(next(item for item in records if item["id"] == parent["id"]), parent)
        child = next(item for item in records if item["parent_id"] == parent["id"])
        self.assertEqual(child["exam_score"]["percent"], 100)
        self.assertEqual(child["grading_context"], parent["grading_context"])
        self.assertEqual(child["cases"], parent["cases"])
        self.assertEqual(child["materials"], parent["materials"])
        self.assertEqual(len(grader.calls), 3)
        self.assertIn("SYNTHETIC-OFFICIAL-TWO", json.dumps(grader.calls))
        for calls in (solver.calls, first_grader.calls, grader.calls):
            self.assertNotIn("SYNTHETIC-MANUAL-NOTE", json.dumps(calls))
        self.assertEqual(self.app.exam_run_detail(run_id), manual)

    def test_changed_question_or_mismatched_reference_rejects_before_credentials(self):
        run_id, _ = self.solve()
        changed = question_document()
        changed["questions"][0]["question"] = "A different invented problem."
        self.write_document("questions.json", changed)
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("Validate first")) as make, \
                self.assertRaises(HarnessError):
            self.app.start_exam_assessment({"run_id": run_id, "model": ScriptedGrader.model})
        make.assert_not_called()
        self.write_document("questions.json", question_document())
        changed_solution = solution_document()
        changed_solution["exam_id"] = "different-invented-exam"
        self.write_document("solutions.json", changed_solution)
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("Validate first")) as make, \
                self.assertRaises(HarnessError):
            self.app.start_exam_assessment({"run_id": run_id, "model": ScriptedGrader.model})
        make.assert_not_called()

    def test_saved_structured_run_and_score_reopen_after_source_files_are_removed(self):
        run_id, _ = self.solve()
        assessment, _ = self.assess(run_id, [rubric_response(1), verdict()])
        saved = self.app.exam_run_detail(run_id)
        for filename in ("questions.json", "solutions.json", "rubric.json"):
            (self.bundle / filename).unlink()
        reopened = UIApp(self.root, exam_output=self.output)
        self.assertEqual(reopened.exam_run_detail(run_id), saved)
        self.assertEqual(reopened.exam_run_detail(run_id)["structured_questions"], question_document())
        self.assertEqual(reopened.assessment_store.get(assessment["id"]), assessment)
        self.assertEqual(reopened.exam_assessments(run_id)["assessments"][0]["exam_score"]["percent"], 87.5)

    def test_grading_a_subset_does_not_report_a_complete_exam_percentage(self):
        run_id, _ = self.solve()
        materials = self.app.exam_assessments(run_id)["materials"][:1]
        assessment, grader = self.assess(run_id, [rubric_response(2)], materials=materials)
        self.assertEqual(len(grader.calls), 3)
        self.assertEqual(assessment["exam_score"]["total"], 2)
        self.assertEqual(assessment["exam_score"]["status"], "incomplete")
        self.assertIsNone(assessment["exam_score"]["percent"])

    def test_custom_wrong_answers_get_their_own_exam_score_without_changing_solver_results(self):
        run_id, _ = self.solve()
        original = self.app.exam_run_detail(run_id)
        materials = self.app.exam_assessments(run_id)["materials"]
        replacements = [
            {"answer_id": "q1", "text": "SYNTHETIC-WRONG: two plus two is five.", "selected_option": None},
            {"answer_id": "q2", "text": "SYNTHETIC-WRONG: three plus three is five, option A.", "selected_option": "A"},
        ]
        tested, grader = self.assess(run_id, [rubric_response(0), verdict("incorrect")],
                                      test_answers=replacements)
        self.assertEqual(tested["kind"], "test")
        self.assertEqual((tested["exam_score"]["points"], tested["exam_score"]["max_points"],
                          tested["exam_score"]["percent"]), (0, 8, 0))
        self.assertEqual(tested["exam_score"]["status"], "complete")
        self.assertEqual(len(grader.calls), 6)
        for result in tested["results"]:
            self.assertEqual(result["voting"]["winner"], "incorrect")
            self.assertEqual(result["voting"]["agreement_count"], 3)
        self.assertEqual(tested["cases"][1]["answer"]["selected_option"], "A")
        self.assertEqual(self.app.exam_assessments(run_id)["materials"], materials)
        self.assertEqual(self.app.exam_run_detail(run_id), original)
        self.assertEqual(original["grading"]["revision"], 0)

    def test_persisted_exam_score_is_recomputed_and_tampering_is_rejected(self):
        run_id, _ = self.solve()
        assessment, _ = self.assess(run_id, [rubric_response(1), verdict()])
        path = self.app.assessment_store._path(assessment["id"])
        damaged = json.loads(path.read_text())
        damaged["exam_score"]["percent"] = 99
        path.write_text(json.dumps(damaged))
        with self.assertRaises(HarnessError):
            self.app.assessment_store.get(assessment["id"])

    def test_existing_markdown_run_links_new_bundle_only_by_exact_source_hash(self):
        for filename in ("questions.json", "solutions.json", "rubric.json"):
            (self.bundle / filename).unlink()
        source = self.output / "legacy.paddle.md"
        source.write_text("# Invented legacy exam\n1. Two plus two?\n2. Choose 3+3: A. 5 B. 6\n")
        run_id, solver = self.solve(legacy=True)
        original = self.app.exam_run_detail(run_id)
        self.assertIsNone(original.get("structured_questions"))
        self.write_document("questions.json", question_document())
        self.write_document("solutions.json", solution_document())
        self.write_document("rubric.json", rubric_document())
        manifest = {"schema_version": 1, "exam_id": "invented-structured", "status": "needs_review",
                    "files": ["questions.json", "solutions.json", "rubric.json"],
                    "structuring": {"prompt_version": "structuring-v1", "model": "invented-structurer",
                        "usage": {"input_tokens": 20, "output_tokens": 10}, "api_calls": 2,
                        "latency_seconds": 0.0, "source_sha256": {"exam": "0" * 64}, "reference_warnings": []}}
        self.write_document("manifest.json", manifest)
        unrelated = self.app.exam_assessments(run_id)
        self.assertFalse(unrelated.get("structured", {}).get("available", False))
        manifest["structuring"]["source_sha256"]["exam"] = original["exam_sha256"]
        self.write_document("manifest.json", manifest)
        linked = self.app.exam_assessments(run_id)
        self.assertTrue(linked["structured"]["available"])
        self.assertIn("SYNTHETIC-OFFICIAL-ONE", linked["materials"][0]["reference_solution"])
        assessment, _ = self.assess(run_id, [rubric_response(1), verdict()])
        self.assertEqual(assessment["exam_score"]["percent"], 87.5)
        self.assertEqual(len(solver.calls), 1)
        self.assertEqual(self.app.exam_run_detail(run_id), original)
        self.assertEqual(len(assessment["grading_context"]["inventory"]), 2)
