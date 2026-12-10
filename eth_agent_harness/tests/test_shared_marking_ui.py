"""Shared Markdown/PDF marking preparation using invented PDFs and offline clients."""

from copy import deepcopy
import json
import threading
from unittest.mock import patch

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from eth_harness.client import ClientError, Completion
from eth_harness.markdown_runs import run_markdown
from eth_harness.pdf_pages import PdfLibrary
from marking_fixtures import is_marking
import test_markdown_runs as markdown_fixtures
from test_multimodal_grading import image_urls, text_content
from test_question_solver import FakeClient, completed
from test_request_limiter import auto_advance_limiter
from test_run_solutions_ui import RunSolutionsFixtures


def payload(messages):
    content = messages[1]["content"]
    texts = [content] if isinstance(content, str) else [part["text"] for part in content if part["type"] == "text"]
    return next(json.loads(text) for text in texts if text.startswith("{"))


def official_pdf(path):
    """The only printed allocations in these fixtures are in official pages."""
    writer = PdfWriter()
    font = writer._add_object(DictionaryObject({NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")}))
    for label, maximum in (("a", 2), ("b", 8)):
        page = writer.add_blank_page(width=240, height=100)
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"):
            DictionaryObject({NameObject("/F1"): font})})
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 10 65 Td (Problem 1{label}: {maximum} points.) Tj 0 -20 Td (OFFICIAL_ONLY: invented worked solution.) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    with path.open("wb") as output:
        writer.write(output)


class SharedGrader:
    model = "invented-shared-vision-grader"

    def __init__(self, *, fail_b=False, neutral=False):
        self.marking_calls, self.calls = [], []
        self.fail_b, self.neutral = fail_b, neutral
        self.lock = threading.Lock()

    def complete_json(self, messages, max_tokens=None, *, validate):
        data = payload(messages)
        with self.lock:
            if is_marking(messages):
                self.marking_calls.append((deepcopy(messages), max_tokens))
                targets = data["questions"]
                response = {"questions": [{"question_id": item["question_id"],
                    "max_points": None if self.neutral else (2 if item["subproblem"] == "a" else 8),
                    "evidence": "" if self.neutral else f"Problem 1{item['subproblem']}: {2 if item['subproblem'] == 'a' else 8} points.",
                    "marking_instructions": ""} for item in targets],
                    "problem_max_points": None if self.neutral else 10,
                    "problem_evidence": "" if self.neutral else "Problem 1: 10 points.",
                    "marking_instructions": "", "supported": True, "reason": ""}
            else:
                self.calls.append((deepcopy(messages), max_tokens))
                candidate_part = next(part["text"] for part in messages[1]["content"]
                                      if part["type"] == "text" and part["text"].startswith("UNTRUSTED CANDIDATE ANSWER (JSON):"))
                candidate = json.loads(candidate_part.split("\n", 1)[1])
                subpart = candidate["text"].rsplit(" ", 1)[-1]
                if subpart == "b" and self.fail_b:
                    raise ClientError("INVENTED_PROVIDER_FAILURE")
                response = {"scores": [{"criterion_id": "printed_points",
                    "points": 2 if subpart == "a" else 3,
                    "reason": "Actual synthetic demonstrated work; three of eight points for b."}],
                    "review_required": False, "review_reason": ""}
        validate(response)
        return Completion(json.dumps(response), 20, 10, "stop")


class SharedMarkingUITests(RunSolutionsFixtures):
    def setUp(self):
        super().setUp()
        self.app._request_limiter = auto_advance_limiter()
        self.record_counter = 0
        markdown, boundaries = markdown_fixtures.synthetic_exam(1)
        record = markdown_fixtures.MarkdownRunTests.record(self, markdown)
        self.splitter = FakeClient(completed(boundaries))
        self.solver = markdown_fixtures.ProblemClient({"1": completed(markdown_fixtures.answer_response(answer="CANDIDATE_ONLY"))})
        run_markdown(self.app.exam_store, record, self.solver, self.splitter)
        self.run_id = record["id"]
        self.run = self.app.exam_store.run(self.run_id)
        self.answer_id = self.run["answers"][0]["id"]
        official_pdf(self.solution)
        self.app.save_run_solution_pages({"run_id": self.run_id, "document_id": self.document_id,
            "assignments": [{"answer_id": answer["id"], "pages": [1 if answer["subproblem"] == "a" else 2]}
                            for answer in self.run["answers"]]})
        self.solver_calls = deepcopy(self.solver.calls)
        self.initial_run = deepcopy(self.run)

    def assess(self, client, *, run_id=None, materials=None):
        request = {"run_id": run_id or self.run_id, "model": client.model}
        if materials is not None:
            request["materials"] = materials
        with patch("eth_harness.__main__.make_client", return_value=client) as factory:
            job = self.finish(self.app, self.app.start_exam_assessment(request))
        factory.assert_called_once_with(self.root, "grader", model=client.model)
        return self.app.assessment_store.get(job["assessment_id"])

    def test_grade_exam_reuses_manual_solution_pages_for_other_answers_and_preserves_their_rubric(self):
        self.app.shared_solution_cache = self.root / "shared-solutions"
        materials = self.materials()
        supplied = {"id": "printed_points", "description": "Award for the given method.", "max_points": 2}
        materials[0]["rubric"] = [supplied]
        first_grader = SharedGrader()
        first = self.assess(first_grader, materials=materials)
        markdown, _ = markdown_fixtures.synthetic_exam(1)
        second_run = markdown_fixtures.MarkdownRunTests.record(self, markdown)
        solver = markdown_fixtures.ProblemClient({"1": completed(markdown_fixtures.answer_response(answer="SECOND_CANDIDATE"))})
        run_markdown(self.app.exam_store, second_run, solver, self.splitter)
        self.app.save_run_solution_pages({"run_id": second_run["id"], "document_id": self.document_id,
            "assignments": self.app.run_solution_pages(self.run_id)["assignments"]})
        second_grader = SharedGrader()
        updated = deepcopy(materials)
        updated[0]["rubric"][0]["description"] = "Check the stated method and its units."
        second = self.assess(second_grader, run_id=second_run["id"], materials=updated)

        self.assertEqual((len(first_grader.marking_calls), len(second_grader.marking_calls)), (1, 0))
        self.assertEqual((len(first_grader.calls), len(second_grader.calls)), (6, 6))
        self.assertEqual((first["status"], second["status"]), ("complete", "complete"))
        self.assertEqual(first["exam_score"], second["exam_score"])
        self.assertEqual(first["cases"][0]["rubric"], [supplied])
        self.assertEqual(second["cases"][0]["rubric"], updated[0]["rubric"])
        self.assertIn("SECOND_CANDIDATE", str(second_grader.calls))
        marking = second["printed_marking"]["batches"][0]
        self.assertEqual((marking["api_calls"], marking["latency_seconds"], marking["usage"]),
                         (0, 0, {"input_tokens": 0, "output_tokens": 0}))
        manifests = list(self.app.shared_solution_cache.rglob("*.json"))
        self.assertTrue(manifests)
        for file in manifests:
            data = file.read_text()
            self.assertNotIn("CANDIDATE_ONLY", data)
            self.assertNotIn("SECOND_CANDIDATE", data)

    def test_grade_exam_rereads_changed_pages_and_reference_text(self):
        self.app.shared_solution_cache = self.root / "shared-solutions"
        original = self.assess(SharedGrader(), materials=self.materials())
        self.app.save_run_solution_pages({"run_id": self.run_id, "document_id": self.document_id,
            "assignments": [{"answer_id": answer["id"], "pages": [2]} for answer in self.run["answers"]]})
        grader = SharedGrader()
        edited = self.assess(grader, materials=self.materials())
        self.assertEqual(len(grader.marking_calls), 1)
        self.assertNotEqual(original["cases"][0]["reference_images"], edited["cases"][0]["reference_images"])
        materials = self.materials()
        materials[0]["reference_solution"] = "Official erratum for the invented example."
        other = SharedGrader()
        self.assess(other, materials=materials)
        self.assertEqual(len(other.marking_calls), 1)
        self.assess(other, materials=materials)
        self.assertEqual(len(other.marking_calls), 1)

    def test_failed_printed_points_read_is_retried_on_next_individual_assessment(self):
        self.app.shared_solution_cache = self.root / "shared-solutions"
        failing = SharedGrader()
        complete = failing.complete_json

        def fail_preparation(messages, *args, **kwargs):
            if is_marking(messages):
                raise ClientError("INVENTED_MARKING_FAILURE")
            return complete(messages, *args, **kwargs)

        with patch.object(failing, "complete_json", side_effect=fail_preparation):
            first = self.assess(failing)
        self.assertEqual(first["printed_marking"]["batches"][0]["status"], "failed")
        recovered = SharedGrader()
        self.assertEqual(self.assess(recovered)["status"], "complete")
        self.assertEqual(len(recovered.marking_calls), 1)
        self.assertEqual(self.assess(recovered)["printed_marking"]["batches"][0]["api_calls"], 0)

    def test_markdown_solution_pdf_points_are_read_before_votes_and_used_for_actual_partial_credit(self):
        client = SharedGrader()
        saved = self.assess(client)
        score = saved["exam_score"]
        self.assertEqual((saved["status"], score["policy"], score["status"]),
                         ("complete", "provided_points", "complete"))
        self.assertEqual((score["points"], score["max_points"], score["percent"]), (5, 10, 50))
        self.assertEqual([result["points"] for result in saved["results"]], [2, 3])
        self.assertEqual([result["max_points"] for result in saved["results"]], [2, 8])
        self.assertEqual(len(client.marking_calls), 1)
        self.assertEqual(len(client.calls), 6)
        marking = saved["printed_marking"]
        self.assertEqual(marking["policy"], "printed-points-v2")
        self.assertEqual(marking["batches"][0]["source_kinds"], ["question_text", "solution_images"])
        self.assertIn("Problem 1b: 8 points.", json.dumps(marking))
        messages, cap = client.marking_calls[0]
        self.assertIsNone(cap)
        self.assertEqual(len(image_urls(messages)), 2)
        self.assertIn("(b) Use (a)", text_content(messages))
        self.assertNotIn("CANDIDATE_ONLY", repr(messages))
        self.assertNotIn("SOLUTIONS_MUST_NOT_LEAK", repr(messages))
        for case in saved["cases"]:
            self.assertEqual(len(case["reference_images"]), 1)
            self.assertEqual(case["rubric"][0]["id"], "printed_points")
        self.assertEqual(self.solver.calls, self.solver_calls)
        self.assertNotIn("OFFICIAL_ONLY", repr(self.solver.calls))
        self.assertTrue(all("image_url" not in repr(messages) for messages, _ in self.solver.calls))
        self.assertEqual(self.app.exam_store.run(self.run_id), self.initial_run)
        self.assertEqual(self.app.assessment_store.get(saved["id"]), saved)

    def test_selected_grade_retry_preserves_frozen_points_and_solution_images_after_reassignment(self):
        parent = self.assess(SharedGrader(fail_b=True))
        self.assertEqual(parent["status"], "partial")
        original = deepcopy(parent)
        self.app.save_run_solution_pages({"run_id": self.run_id, "document_id": self.document_id,
            "assignments": [{"answer_id": answer["id"], "pages": [2 if answer["subproblem"] == "a" else 1]}
                            for answer in self.run["answers"]]})
        self.solution.unlink()
        self.exam.unlink()
        retry = SharedGrader()
        with patch("eth_harness.__main__.make_client", return_value=retry), \
                patch("eth_harness.ui_server.prepare_marking", side_effect=AssertionError("Keep frozen point preparation")), \
                patch.object(self.app.run_solution_store, "apply", side_effect=AssertionError("Keep frozen reference pages")), \
                patch.object(PdfLibrary, "render", side_effect=AssertionError("No original PDF needed for retry")):
            self.finish(self.app, self.app.retry_exam_assessment({"assessment_id": parent["id"],
                "question_id": self.run["answers"][1]["id"]}))
        child = next(item for item in self.app.assessment_store.for_run(self.run)["assessments"]
                     if item.get("parent_id") == parent["id"])
        self.assertEqual((child["status"], child["exam_score"]["points"], child["exam_score"]["max_points"]),
                         ("complete", 5, 10))
        self.assertEqual(child["printed_marking"], original["printed_marking"])
        self.assertEqual(child["cases"], original["cases"])
        self.assertEqual(child["results"][0], original["results"][0])
        self.assertEqual(self.app.assessment_store.get(parent["id"]), original)
        self.assertEqual(retry.marking_calls, [])
        self.assertEqual(len(retry.calls), 3)
        self.assertEqual(self.solver.calls, self.solver_calls)
        expected = original["cases"][1]["reference_images"][0]["data_url"]
        for messages, _ in retry.calls:
            self.assertEqual(image_urls(messages), [expected])
