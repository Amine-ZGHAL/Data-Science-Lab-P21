"""Printed-point grading through the UI, using invented PDFs and offline models."""

from contextlib import ExitStack
from copy import deepcopy
import json
import threading
import time
import unittest
from unittest.mock import patch

from eth_harness.pdf_pages import PdfLibrary
from eth_harness.pdf_runs import run_pages
from eth_harness.client import Completion
from eth_harness.grading_pipeline import _BallotClient
from marking_fixtures import is_marking
from eth_harness.ui_server import UIApp
from test_multimodal_grading import StreamingClient, image_urls, text_content
from test_pdf_runs import PdfFixtures, response
from test_question_solver import FakeClient, completed
from test_request_limiter import auto_advance_limiter


def printed_points(run, batch_id, maximum):
    targets = [answer for answer in run["answers"]
               if run["pdf_answer_batches"][answer["id"]] == batch_id]
    assert len(targets) == 1
    answer = targets[0]
    evidence = f"Problem {answer['problem']} ({maximum} points)."
    return {"questions": [{"question_id": answer["id"], "max_points": maximum,
                            "evidence": evidence, "marking_instructions": ""}],
            "problem_max_points": maximum, "problem_evidence": evidence,
            "marking_instructions": "", "supported": True, "reason": ""}


def marks(points):
    return {"scores": [{"criterion_id": "printed_points", "points": points,
                         "reason": "Credit for the demonstrated synthetic work."}],
            "review_required": False, "review_reason": ""}


class PdfGrader(StreamingClient):
    """Route invented votes by frozen question pixels and voter, never arrival."""

    def __init__(self, *responses):
        super().__init__(*responses)
        self.lock = threading.Lock()
        self.targets = {}
        readings = [item for item in responses if isinstance(item, dict) and "questions" in item]
        self.readings = list(readings)
        ballots = responses[len(readings):]
        self.ballots = {reading["questions"][0]["question_id"]: ballots[index * 3:(index + 1) * 3]
                        for index, reading in enumerate(readings)}

    def complete_json(self, messages, max_tokens=None, *, validate):
        with self.lock:
            self.calls.append((deepcopy(messages), max_tokens))
            if is_marking(messages):
                response = self.readings.pop(0)
                self.targets[image_urls(messages)[0]] = response["questions"][0]["question_id"]
            elif self.ballots:
                target = self.targets[image_urls(messages)[0]]
                voter = next(index for index, direction in enumerate(_BallotClient.DIRECTIONS)
                             if direction in messages[0]["content"])
                response = self.ballots[target][voter]
            else:
                response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        validate(response)
        return Completion(json.dumps(response), None, None, "stop")


def grader(*responses):
    client = PdfGrader(*responses)
    client.model = "synthetic-vision-grader"
    return client


class PdfMarkingIntegrationTests(PdfFixtures, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.run, _, self.prepared_pages = self.solve(
            completed(response("1", ("",))), completed(response("2", ("",))))
        self.assertTrue(all(question["max_points"] is None
                            for question in self.run["solver_questions"]["questions"]))
        # An old run must remain gradable using its saved pixels alone.
        self.exam.unlink()
        self.solutions.unlink()
        self.app = UIApp(self.root, exam_output=self.base / "unused-extractor")
        self.app._request_limiter = auto_advance_limiter()
        self.guards = ExitStack()
        self.addCleanup(self.guards.close)
        self.guards.enter_context(patch.object(PdfLibrary, "render",
                                              side_effect=AssertionError("Do not rerender source PDFs")))
        self.guards.enter_context(patch.object(self.app.exam_store, "_sources",
                                              side_effect=AssertionError("Do not scan extractor outputs")))
        for target in ("eth_harness.__main__.load_env", "eth_harness.storage.load_env",
                       "eth_harness.client.http.client.HTTPSConnection"):
            self.guards.enter_context(patch(target,
                side_effect=AssertionError("No credentials or external provider in synthetic tests")))

    def finish(self, started):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            job = self.app.job(started["job_id"])
            if job["status"] != "running":
                self.assertEqual(job["status"], "done", job)
                return job
            time.sleep(.005)
        self.fail("Offline printed-points grading job did not finish")

    def assess(self, client, **options):
        with patch("eth_harness.__main__.make_client", return_value=client) as factory:
            job = self.finish(self.app.start_exam_assessment(
                {"run_id": self.run["id"], "model": client.model, **options}))
        self.assertEqual(job["run_id"], self.run["id"])
        factory.assert_called_once()
        self.assertEqual(factory.call_args.args[1], "grader")
        records = self.app.assessment_store.for_run(self.run)["assessments"]
        self.assertEqual(len(records), 1)
        return records[0]

    def readings(self):
        return [printed_points(self.run, "batch_1", 2), printed_points(self.run, "batch_2", 8)]

    def test_old_pdf_run_uses_saved_printed_points_and_actual_partial_credit(self):
        client = grader(*self.readings(), *[marks(2) for _ in range(3)],
                        *[marks(4) for _ in range(3)])
        saved = self.assess(client)
        score = saved["exam_score"]
        self.assertEqual((score["policy"], score["status"]), ("provided_points", "complete"))
        self.assertEqual((score["points"], score["max_points"], score["percent"]), (6, 10, 60))
        self.assertEqual([result["mode"] for result in saved["results"]], ["rubric", "rubric"])
        self.assertEqual([result["max_points"] for result in saved["results"]], [2, 8])
        self.assertEqual([item["max_points"] for item in saved["grading_context"]["inventory"]], [2, 8])
        self.assertEqual(self.app.assessment_store.get(saved["id"]), saved)
        self.assertEqual(saved["printed_marking"]["policy"], "printed-points-v2")
        self.assertTrue(all(batch["source_kinds"] == ["question_images", "solution_text", "solution_images"]
                            for batch in saved["printed_marking"]["batches"]))
        self.assertEqual([batch["status"] for batch in saved["printed_marking"]["batches"]], ["read", "read"])
        self.assertEqual(len(client.calls), 8)
        for index, (messages, budget) in enumerate(client.calls[:2]):
            batch_id = f"batch_{index + 1}"
            self.assertIsNone(budget)
            self.assertEqual(image_urls(messages), [image["data_url"]
                for image in self.run["pdf_batch_images"][batch_id] + self.run["pdf_solution_images"][batch_id]])
            payload = text_content(messages)
            self.assertNotIn("Synthetic worked answer", payload)
            self.assertNotIn("candidate_answer", payload)
            self.assertIn("reference_solutions", payload)
            self.assertIn("official solution PDF pages", payload)
            for image in self.run["pdf_solution_images"][batch_id]:
                self.assertIn(image["data_url"], repr(messages))
        self.assertTrue(all(budget is None for _, budget in client.calls))
        self.assertEqual(self.app.exam_store.run(self.run["id"]), self.run)

    def test_individual_pdf_runs_reuse_printed_points_for_selected_exam_and_solution_pages(self):
        self.app.shared_solution_cache = self.base / "shared-solutions"
        first = grader(*self.readings(), *[marks(0) for _ in range(6)])
        saved = self.assess(first)
        self.assertEqual(sum(is_marking(messages) for messages, _ in first.calls), 2)
        solver = FakeClient(completed(response("1", ("",))), completed(response("2", ("",))))
        other_id = run_pages(self.store, self.prepared_pages, solver, concurrency=1)
        self.assertNotEqual(other_id, self.run["id"])
        self.run = self.store.run(other_id)
        second = grader(*[marks(0) for _ in range(6)])
        repeated = self.assess(second)
        self.assertEqual(repeated["status"], "complete")
        self.assertEqual(saved["exam_score"], repeated["exam_score"])
        self.assertEqual([group["api_calls"] for group in repeated["printed_marking"]["batches"]], [0, 0])
        self.assertEqual(len(second.calls), 6)
        self.assertFalse(any(is_marking(messages) for messages, _ in second.calls))

    def test_browsing_does_not_read_points_and_wrong_answer_test_uses_same_marking(self):
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("No model while browsing")), \
                patch("eth_harness.ui_server.prepare_marking",
                      side_effect=AssertionError("No points reading before explicit assessment")):
            history = self.app.exam_assessments(self.run["id"])
            self.assertEqual(history["assessments"], [])
        replacements = [{"answer_id": answer["id"], "text": "DELIBERATELY_WRONG: zero.",
                         "selected_option": None} for answer in self.run["answers"]]
        client = grader(*self.readings(), *[marks(0) for _ in range(6)])
        saved = self.assess(client, test_answers=replacements)
        self.assertEqual(saved["kind"], "test")
        self.assertEqual((saved["exam_score"]["points"], saved["exam_score"]["max_points"]), (0, 10))
        self.assertTrue(all("DELIBERATELY_WRONG" not in text_content(messages)
                            for messages, _ in client.calls[:2]))
        self.assertTrue(all("DELIBERATELY_WRONG" in text_content(messages)
                            for messages, _ in client.calls[2:]))
        self.assertTrue(all(case["answer"]["text"] == "DELIBERATELY_WRONG: zero."
                            for case in saved["cases"]))
        self.assertEqual(self.app.exam_store.run(self.run["id"]), self.run)

    def test_retry_reuses_frozen_marking_and_only_regrades_failed_answer(self):
        client = grader(*self.readings(), *[marks(2) for _ in range(3)],
                        *[RuntimeError("SCRIPTED_PROVIDER_DETAIL") for _ in range(3)])
        parent = self.assess(client)
        self.assertEqual(parent["status"], "partial")
        self.assertEqual([item["status"] for item in parent["results"]], ["graded", "failed"])
        original_marking = deepcopy(parent["printed_marking"])
        retry_client = grader(*[marks(4) for _ in range(3)])
        with patch("eth_harness.__main__.make_client", return_value=retry_client), \
                patch("eth_harness.ui_server.prepare_marking",
                      side_effect=AssertionError("Retry must reuse saved marking")), \
                patch("eth_harness.pdf_marking.prepare_pdf_marking",
                      side_effect=AssertionError("Retry must reuse saved marking")):
            self.finish(self.app.retry_exam_assessment({"assessment_id": parent["id"]}))
        records = self.app.assessment_store.for_run(self.run)["assessments"]
        child = next(record for record in records if record["parent_id"] == parent["id"])
        self.assertEqual((child["status"], child["exam_score"]["points"], child["exam_score"]["max_points"]),
                         ("complete", 6, 10))
        self.assertEqual(child["printed_marking"], original_marking)
        self.assertEqual(child["cases"], parent["cases"])
        self.assertEqual(child["results"][0], parent["results"][0])
        self.assertEqual(len(retry_client.calls), 3)
        self.assertNotIn("SCRIPTED_PROVIDER_DETAIL", json.dumps(child))
        self.assertEqual(self.app.assessment_store.get(child["id"]), child)


if __name__ == "__main__":
    unittest.main()
