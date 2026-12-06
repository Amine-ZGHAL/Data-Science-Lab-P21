"""Majority grading and custom-answer tests with invented local fixtures only."""
from copy import deepcopy
import json
import threading
from unittest.mock import patch

from eth_harness.client import ClientError, Completion
from eth_harness.grading_pipeline import _BallotClient
from eth_harness.storage import HarnessError
from eth_harness.ui_server import UIApp, make_server
from test_assessment_ui import AssessmentFixtures, singleton_response
import test_ui as fixtures
from test_request_limiter import auto_advance_limiter
from marking_fixtures import is_marking, neutral_marking


def judgment(value, reason="Synthetic vote evidence."):
    return {"verdict": value, "reason": reason,
            "review_required": value == "unassessable",
            "review_reason": "Insufficient evidence." if value == "unassessable" else ""}


class BallotClient:
    model = "synthetic-majority-grader"

    def __init__(self, responses):
        self.responses = dict(enumerate(responses))
        self.calls = []
        self.marking_calls = []
        self.lock = threading.Lock()

    def complete(self, messages, max_tokens=None):
        if is_marking(messages):
            self.marking_calls.append((deepcopy(messages), max_tokens))
            return Completion(json.dumps(neutral_marking(messages)), 20, 10, "stop")
        voter = next((index for index, direction in enumerate(_BallotClient.DIRECTIONS)
                      if messages[0]["content"].endswith(direction)), None)
        with self.lock:
            self.calls.append((deepcopy(messages), max_tokens))
            if voter not in self.responses:
                raise AssertionError("Unexpected extra synthetic grader request")
            response = self.responses.pop(voter)
        if isinstance(response, Exception):
            raise response
        return Completion(json.dumps(singleton_response(messages, response)), 20, 10, "stop")


class MajorityUITests(AssessmentFixtures, fixtures.UITestCase):
    request = fixtures.UIHTTPTests.request

    def setUp(self):
        super().setUp()
        self.prepare_exam()
        with patch("eth_harness.ui_server.LocalServer", fixtures.MemoryServer):
            self.server = make_server(self.root, port=0, exam_output=self.output)
        self.app = self.server.app
        self.app._request_limiter = auto_advance_limiter()

    def mcq_material(self):
        return {"answer_id": self.answer_id("2"), "question": "Choose the value of two plus two: A. 3; B. 4.",
                "rubric": [], "reference_solution": "The correct answer is B, four."}

    def wrong_answer(self):
        return {"answer_id": self.answer_id("2"), "text": "SYNTHETIC-WRONG-CANDIDATE: two plus two is three, option A.",
                "selected_option": "A"}

    def start_assessment(self, run_id, responses, **extra):
        client = BallotClient(responses)
        payload = {"run_id": run_id, "model": client.model,
                   "materials": [self.mcq_material()], **extra}
        with patch("eth_harness.__main__.make_client", return_value=client):
            status, _, body = self.request("/api/exam-assess", "POST", payload)
            self.assertEqual(status, 200, body)
            job = self.finish(self.app, json.loads(body))
        self.assertEqual(job["run_id"], run_id)
        self.assertFalse(client.responses, "All three planned votes must be requested")
        return self.app.exam_assessments(run_id)["assessments"][0], client

    def test_wrong_mcq_is_a_separate_test_with_three_votes_and_unchanged_saved_answer(self):
        run_id = self.run_exam()
        original = self.app.exam_run_detail(run_id)
        items = deepcopy(original["grading"]["items"])
        items[0].update(points=0.5, notes="SYNTHETIC-MANUAL-NOTE")
        original = self.app.manual_grade({"run_id": run_id, "revision": 0,
                                         "finalized": False, "items": items})
        ballots = [judgment("incorrect", "FIRST-BALLOT-ONLY"), judgment("correct"), judgment("incorrect")]
        saved, client = self.start_assessment(run_id, ballots, test_answers=[self.wrong_answer()])
        self.assertEqual(saved["kind"], "test")
        self.assertEqual(saved["prompt_version"], "grading-majority-v1")
        self.assertEqual(saved["cases"][0]["answer"], {
            "text": self.wrong_answer()["text"], "selected_option": "A"})
        result = saved["results"][0]
        self.assertEqual(result["verdict"], "incorrect")
        self.assertEqual(result["voting"]["winner"], "incorrect")
        self.assertEqual(result["voting"]["agreement_count"], 2)
        self.assertEqual([item["verdict"] for item in result["voting"]["ballots"]],
                         ["incorrect", "correct", "incorrect"])
        self.assertEqual(result["api_calls"], 3)
        self.assertEqual(result["usage"], {"input_tokens": 60, "output_tokens": 30})
        self.assertEqual(len(client.calls), 3)
        for messages, budget in client.calls:
            candidate = json.loads(messages[1]["content"])["candidate_answer"]
            self.assertEqual(candidate, saved["cases"][0]["answer"])
            self.assertIsNone(budget)
            self.assertNotIn("FIRST-BALLOT-ONLY", json.dumps(messages))
            self.assertNotIn("SYNTHETIC-MANUAL-NOTE", json.dumps(messages))
            self.assertEqual([message["role"] for message in messages], ["system", "user"])
        self.assertEqual(self.app.exam_run_detail(run_id), original)
        reopened = UIApp(self.root, exam_output=self.output)
        self.assertEqual(reopened.assessment_store.get(saved["id"]), saved)
        self.assertEqual(reopened.exam_run_detail(run_id), original)

    def test_normal_grading_keeps_original_candidate_and_collects_third_vote_after_agreement(self):
        run_id = self.run_exam()
        original = self.app.exam_run_detail(run_id)
        saved, client = self.start_assessment(run_id, [judgment("correct")] * 3)
        self.assertEqual(saved["kind"], "grading")
        self.assertEqual(saved["results"][0]["voting"]["agreement_count"], 3)
        self.assertEqual(len(client.calls), 3)
        self.assertEqual(saved["cases"][0]["answer"], {"text": original["answers"][1]["answer"],
                                                      "selected_option": original["answers"][1]["selected_option"]})
        self.assertIn("Option B", saved["cases"][0]["answer"]["text"])
        self.assertEqual(self.app.exam_run_detail(run_id), original)

    def test_test_materials_never_replace_normal_defaults_or_cross_run_materials(self):
        run_id = self.run_exam()
        initial_materials = self.app.exam_assessments(run_id)["materials"]
        regular, _ = self.start_assessment(run_id, [judgment("correct")] * 3)
        normal_materials = self.app.exam_assessments(run_id)["materials"]
        changed = self.mcq_material()
        changed["question"] = "SYNTHETIC-TEST-QUESTION-ONLY: choose A or B."
        tested, _ = self.start_assessment(run_id, [judgment("incorrect")] * 3,
                                          materials=[changed], test_answers=[self.wrong_answer()])
        history = self.app.exam_assessments(run_id)
        self.assertEqual([record["kind"] for record in history["assessments"]], ["test", "grading"])
        self.assertEqual(history["materials"], normal_materials)
        self.assertIn(regular["materials"][0], normal_materials)
        self.assertEqual(tested["materials"], [changed])
        second_run = self.run_exam()
        self.assertEqual(self.app.exam_assessments(second_run)["materials"], initial_materials)

    def test_custom_answer_payload_requires_exact_ids_text_and_choice_before_client(self):
        run_id = self.run_exam()
        good = self.wrong_answer()
        invalid = [None, [], {}, [good, good], [{**good, "answer_id": "missing"}],
                   [{"answer_id": good["answer_id"], "text": good["text"]}],
                   [{"answer_id": good["answer_id"], "answer": good["text"], "selected_option": "A"}],
                   [{**good, "text": ""}], [{**good, "text": 7}],
                   [{**good, "selected_option": 2}], [{**good, "selected_option": "\x00"}],
                   [{**good, "api_key": "synthetic-unexpected-field"}],
                   [good, {**good, "answer_id": self.answer_id("1a")}]]
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("Validate before client")) as make:
            for answers in invalid:
                with self.subTest(answers=answers):
                    payload = {"run_id": run_id, "model": BallotClient.model,
                               "materials": [self.mcq_material()], "test_answers": answers}
                    self.assertEqual(self.request("/api/exam-assess", "POST", payload)[0], 400)
            # A replacement for only one of two selected questions is invalid too.
            with self.assertRaises(HarnessError):
                self.app.start_exam_assessment({"run_id": run_id, "model": BallotClient.model,
                                               "materials": self.materials(), "test_answers": [good]})
        make.assert_not_called()
        self.assertFalse(self.app.status()["busy"])
        self.assertEqual(self.app.exam_assessments(run_id)["assessments"], [])

    def test_retry_of_failed_test_keeps_frozen_wrong_answer_and_test_kind(self):
        run_id = self.run_exam()
        original = self.app.exam_run_detail(run_id)
        original_materials = self.app.exam_assessments(run_id)["materials"]
        parent, _ = self.start_assessment(run_id, [ClientError("Synthetic failure")] * 3,
                                          test_answers=[self.wrong_answer()])
        self.assertEqual(parent["status"], "failed")
        client = BallotClient([judgment("incorrect")] * 3)
        with patch("eth_harness.__main__.make_client", return_value=client):
            self.finish(self.app, self.app.retry_exam_assessment({"assessment_id": parent["id"]}))
        child = self.app.exam_assessments(run_id)["assessments"][0]
        self.assertEqual(child["kind"], "test")
        self.assertEqual(child["parent_id"], parent["id"])
        self.assertEqual(child["cases"], parent["cases"])
        self.assertEqual(child["materials"], parent["materials"])
        self.assertEqual(child["input_sha256"], parent["input_sha256"])
        self.assertEqual(child["results"][0]["verdict"], "incorrect")
        self.assertEqual(len(client.calls), 3)
        self.assertEqual(self.app.assessment_store.get(parent["id"]), parent)
        self.assertEqual(self.app.exam_run_detail(run_id), original)
        self.assertEqual(self.app.exam_assessments(run_id)["materials"], original_materials)

    def test_disagreement_and_failed_ballots_do_not_become_incorrect_majorities(self):
        run_id = self.run_exam()
        cases = ([judgment("correct"), judgment("partially_correct"), judgment("incorrect")],
                 [ClientError("Synthetic failure"), {"malformed": "Synthetic response"}, judgment("incorrect")])
        for responses in cases:
            with self.subTest(responses=responses):
                saved, client = self.start_assessment(run_id, responses)
                result = saved["results"][0]
                self.assertEqual(result["verdict"], "unassessable")
                self.assertIsNone(result["voting"]["winner"])
                self.assertEqual(result["voting"]["agreement_count"], 1)
                self.assertEqual(len(result["voting"]["ballots"]), 3)
                self.assertEqual(len(client.calls), 3)
                self.assertIsNone(result["points"])

    def test_rubric_majority_uses_median_marks_of_agreeing_ballots(self):
        run_id = self.run_exam()
        responses = [{"scores": [{"criterion_id": "correct", "points": points, "reason": "Synthetic marks."}],
                      "review_required": False, "review_reason": ""} for points in (2, 1, 1.5)]
        saved, _ = self.start_assessment(run_id, responses, materials=self.materials(("1a",)))
        result = saved["results"][0]
        self.assertEqual(result["verdict"], "partially_correct")
        self.assertEqual(result["voting"]["agreement_count"], 2)
        self.assertEqual((result["points"], result["max_points"]), (1.25, 2))
        self.assertEqual([ballot["points"] for ballot in result["voting"]["ballots"]], [2, 1, 1.5])

    def test_saved_majority_score_cannot_disagree_with_preserved_ballots(self):
        run_id = self.run_exam()
        saved, _ = self.start_assessment(run_id, [judgment("correct")] * 3)
        path = self.app.assessment_store._path(saved["id"])
        altered = json.loads(path.read_text())
        altered["results"][0]["verdict"] = "incorrect"
        path.write_text(json.dumps(altered))
        with self.assertRaises(HarnessError):
            self.app.assessment_store.get(saved["id"])
