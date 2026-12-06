"""Streaming grader workflows use invented exams and mock HTTPS exclusively."""

import io
import json
from unittest.mock import MagicMock, patch

from eth_harness.client import BASE_URL, Completion, SwissClient
from eth_harness.ui_server import UIApp
from test_assessment_ui import AssessmentFixtures
from marking_fixtures import neutral_marking
import test_ui as fixtures


def event(delta):
    return ("data: " + json.dumps({"choices": [{"index": 0, "delta": delta,
                                               "finish_reason": None}]}) + "\n\n").encode()


class OpenStream:
    """A server that would keep generating after its complete grading answer."""
    status = 200

    def __init__(self, answer):
        text = json.dumps(answer)
        self.data = io.BytesIO(event({"reasoning_content": '{"verdict":"incorrect"}'})
                               + event({"content": text[:30]})
                               + event({"content": text[30:]}))
        self.closed = False

    def getheader(self, name, default=None):
        return "text/event-stream; charset=utf-8" if name.lower() == "content-type" else default

    def readline(self, size=-1):
        result = self.data.readline(size)
        if not result:
            raise AssertionError("Read past the complete grading answer instead of cancelling")
        return result

    def read1(self, size=-1):
        result = self.data.read(size)
        if not result:
            raise AssertionError("Read past the complete grading answer instead of cancelling")
        return result

    read = read1

    def close(self):
        self.closed = True


class StreamingAssessmentUITests(AssessmentFixtures, fixtures.UITestCase):
    def setUp(self):
        super().setUp()
        self.prepare_exam()

    def test_real_client_streams_all_three_votes_and_stops_without_provider_end(self):
        run_id = self.run_exam()
        original = self.app.exam_run_detail(run_id)
        answer = {"verdict": "correct", "reason": "The invented sum is four.",
                  "review_required": False, "review_reason": ""}
        answer = {"results": [{"question_id": self.answer_id("1a"), **answer}]}
        marking = [neutral_marking([{"content": ""}, {"content": json.dumps({"questions": [{"question_id": self.answer_id(identifier)}]})}])
                   for identifier in ("1a", "2")]
        responses = [OpenStream(value) for value in marking] + [OpenStream(answer) for _ in range(3)]
        connections = [MagicMock() for _ in responses]
        for connection, response in zip(connections, responses):
            connection.getresponse.return_value = response
        client = SwissClient(BASE_URL, "synthetic-test-key", "synthetic-streaming-grader")
        material = {**self.materials(("1a",))[0], "rubric": []}
        with patch("eth_harness.__main__.make_client", return_value=client), \
                patch("eth_harness.client.http.client.HTTPSConnection", side_effect=connections) as factory:
            self.finish(self.app, self.app.start_exam_assessment({
                "run_id": run_id, "model": client.model, "materials": [material],
            }))
        self.assertEqual(factory.call_count, 5)
        saved = self.app.exam_assessments(run_id)["assessments"][0]
        self.assertEqual(saved["status"], "complete")
        self.assertEqual(len(saved["printed_marking"]["batches"]), 2)
        self.assertTrue(all(batch["api_calls"] == 1 for batch in saved["printed_marking"]["batches"]))
        result = saved["results"][0]
        self.assertEqual(result["verdict"], "correct")
        self.assertEqual(result["voting"]["agreement_count"], 3)
        self.assertEqual(result["api_calls"], 3)
        self.assertEqual(result["usage"], {"input_tokens": None, "output_tokens": None})
        self.assertEqual(len(result["voting"]["ballots"]), 3)
        self.assertEqual(self.app.exam_run_detail(run_id), original)
        for response, connection in zip(responses, connections):
            self.assertTrue(response.closed)
            connection.close.assert_called_once()
            payload = json.loads(connection.request.call_args.kwargs["body"])
            self.assertIs(payload["stream"], True)
            self.assertNotIn("max_tokens", payload)
            self.assertNotIn("max_completion_tokens", payload)
        reopened = UIApp(self.root, exam_output=self.output)
        self.assertEqual(reopened.assessment_store.get(saved["id"]), saved)

    def test_legacy_progress_wrapper_preserves_streaming_capability(self):
        calls = []

        class StreamingGrader:
            model = "synthetic-streaming-grader"
            temperature = 0

            def complete(self, *args, **kwargs):
                raise AssertionError("Streaming grading must not fall back to complete")

            def complete_json(self, messages, max_tokens=None, *, validate):
                value = {"verdict": "incorrect"}
                validate(value)
                calls.append((messages, max_tokens))
                return Completion(json.dumps(value), None, None, "stop")

        self.app._jobs["invented-job"] = {"stage": "Preparing"}
        wrapped = self.app._progress_client(StreamingGrader(), "invented-job")
        result = wrapped.complete_json([{"role": "user", "content": "Invented"}],
                                       validate=lambda value: self.assertEqual(value["verdict"], "incorrect"))
        self.assertEqual(result.finish_reason, "stop")
        self.assertEqual(len(calls), 1)
        self.assertIsNone(calls[0][1])
        self.assertEqual(self.app._jobs["invented-job"]["stage"], "Grading answers against the rubric")
