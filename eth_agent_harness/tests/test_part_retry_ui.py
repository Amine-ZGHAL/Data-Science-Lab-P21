"""Selected retry actions and route wiring, using invented metadata only."""

from copy import deepcopy
import json
import threading
from types import SimpleNamespace
from unittest.mock import patch

from eth_harness.grading_pipeline import MAJORITY_PROMPT_VERSION
from eth_harness.request_limiter import RateLimitedClient
from eth_harness.storage import HarnessError
from eth_harness.ui_server import make_server
import test_ui as ui_fixtures
from test_ui import MemoryServer, UITestCase


RUN = "run_" + "1" * 32
CHILD = "run_" + "2" * 32
EXAM = "exam_" + "3" * 32
ASSESSMENT = "assessment_" + "4" * 32


def parent():
    return {"id": RUN, "exam_id": EXAM, "model": "invented-model",
            "status": "failed", "reasoning_effort": None}


class PartRetryUITests(UITestCase):
    def test_solver_actions_use_original_model_and_request_only_the_selected_part(self):
        for field, value in (("question_id", "1a"), ("batch_id", "problem_1")):
            payload = {"run_id": RUN, field: value}
            with self.subTest(field=field), \
                    patch.object(self.app.exam_store, "retryable_run", return_value=parent()) as available, \
                    patch.object(self.app.exam_store, "retry_run", return_value=CHILD) as retry, \
                    patch("eth_harness.__main__.make_client", return_value=SimpleNamespace(model="invented-model")) as make:
                job = self.finish(self.app, self.app.retry_exam_run(payload))
            available.assert_called_once_with(RUN, **{field: value})
            self.assertEqual(retry.call_args.args[0], RUN)
            limited = retry.call_args.args[1]
            self.assertIsInstance(limited, RateLimitedClient)
            self.assertIs(limited._limiter, self.app._request_limiter)
            self.assertEqual(retry.call_args.kwargs[field], value)
            self.assertEqual(set(retry.call_args.kwargs), {field, "progress"})
            make.assert_called_once_with(self.root, "solver", model="invented-model")
            self.assertEqual((job["run_id"], job["source_run_id"]), (CHILD, RUN))
            self.assertEqual(job["retry_part"], {field: value})

    def test_invalid_and_successful_solver_selections_never_load_credentials(self):
        invalid = [None, {}, {"run_id": RUN}, {"run_id": RUN, "question_id": None},
                   {"run_id": RUN, "question_id": "1a", "batch_id": "problem_1"},
                   {"run_id": RUN, "question_id": "1a", "model": "different"}]
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("No client")) as make:
            for payload in invalid:
                with self.subTest(payload=payload), self.assertRaises(HarnessError):
                    self.app.retry_exam_run(payload)
            with patch.object(self.app.exam_store, "retryable_run", side_effect=HarnessError("Already complete")):
                with self.assertRaises(HarnessError):
                    self.app.retry_exam_run({"run_id": RUN, "question_id": "1a"})
        make.assert_not_called()
        self.assertFalse(self.app.status()["busy"])

    def test_active_duplicate_solver_part_is_rejected_without_a_second_call(self):
        entered, release = threading.Event(), threading.Event()

        def held(*args, **kwargs):
            entered.set()
            if not release.wait(5):
                raise AssertionError("Synthetic retry was not released")
            return CHILD

        with patch.object(self.app.exam_store, "retryable_run", return_value=parent()), \
                patch.object(self.app.exam_store, "retry_run", side_effect=held) as retry, \
                patch("eth_harness.__main__.make_client", return_value=SimpleNamespace(model="invented-model")) as make:
            started = self.app.retry_exam_run({"run_id": RUN, "question_id": "1a"})
            try:
                self.assertTrue(entered.wait(2))
                with self.assertRaisesRegex(HarnessError, "already has a retry"):
                    self.app.retry_exam_run({"run_id": RUN, "question_id": "1a"})
            finally:
                release.set()
                self.finish(self.app, started)
        self.assertEqual(retry.call_count, 1)
        self.assertEqual(make.call_count, 1)

    def test_interrupted_solver_recovery_is_blocked_only_by_same_exam_and_model(self):
        for active_model in ("different-invented-model", "invented-model"):
            with self.subTest(active_model=active_model):
                release = threading.Event()

                def hold(_job_id):
                    if not release.wait(5):
                        raise AssertionError("Synthetic solver was not released")
                    return CHILD

                active = self.app._start(hold, kind="exam", exam_id=EXAM, model=active_model)
                try:
                    with patch.object(self.app.exam_store, "retryable_run", return_value={**parent(), "status": "running"}), \
                            patch.object(self.app.exam_store, "retry_run", return_value=CHILD) as retry, \
                            patch("eth_harness.__main__.make_client", return_value=SimpleNamespace(model="invented-model")) as make:
                        if active_model == "invented-model":
                            with self.assertRaisesRegex(HarnessError, "current solver run"):
                                self.app.retry_exam_run({"run_id": RUN, "question_id": "1a"})
                            make.assert_not_called()
                            retry.assert_not_called()
                        else:
                            job = self.finish(self.app, self.app.retry_exam_run({"run_id": RUN, "question_id": "1a"}))
                            self.assertEqual(job["run_id"], CHILD)
                            self.assertEqual(retry.call_count, 1)
                finally:
                    release.set()
                    self.finish(self.app, active)

    def test_selected_grade_retry_reuses_saved_model_without_reading_marks_again(self):
        saved = {"id": ASSESSMENT, "run_id": RUN, "exam_id": EXAM,
                 "model": "invented-grader", "prompt_version": MAJORITY_PROMPT_VERSION}
        original = deepcopy(saved)
        with patch.object(self.app.assessment_store, "retryable", return_value=saved) as available, \
                patch.object(self.app.assessment_store, "retry", return_value={"id": "assessment_" + "2" * 32}) as retry, \
                patch.object(self.app.exam_store, "run", return_value=parent()), \
                patch("eth_harness.ui_server.prepare_marking", side_effect=AssertionError("No new marks reading")), \
                patch("eth_harness.__main__.make_client", return_value=SimpleNamespace(model="invented-grader")) as make:
            job = self.finish(self.app, self.app.retry_exam_assessment({"assessment_id": ASSESSMENT, "question_id": "1a"}))
        available.assert_called_once_with(ASSESSMENT, question_id="1a")
        self.assertEqual(retry.call_args.args[0], ASSESSMENT)
        self.assertEqual(retry.call_args.kwargs["question_id"], "1a")
        self.assertIsNone(retry.call_args.args[1].budget)
        make.assert_called_once_with(self.root, "grader", model="invented-grader")
        self.assertEqual(job["run_id"], RUN)
        self.assertEqual(job["retry_part"], {"question_id": "1a"})
        self.assertEqual(saved, original)

    def test_grade_selection_is_validated_before_credentials(self):
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("No client")) as make:
            for value in (None, [], 1):
                with self.subTest(value=value), self.assertRaises(HarnessError):
                    self.app.retry_exam_assessment({"assessment_id": ASSESSMENT, "question_id": value})
            with patch.object(self.app.assessment_store, "retryable", side_effect=HarnessError("Already graded")):
                with self.assertRaises(HarnessError):
                    self.app.retry_exam_assessment({"assessment_id": ASSESSMENT, "question_id": "1a"})
        make.assert_not_called()


class PartRetryHTTPTests(UITestCase):
    request = ui_fixtures.UIHTTPTests.request

    def setUp(self):
        super().setUp()
        with patch("eth_harness.ui_server.LocalServer", MemoryServer):
            self.server = make_server(self.root, port=0)
        self.app = self.server.app

    def test_selected_solver_and_grade_retry_routes_require_auth_and_forward_selection(self):
        for route, action, payload in (
                ("/api/exam-run-retry", "retry_exam_run", {"run_id": RUN, "question_id": "1a"}),
                ("/api/exam-run-retry", "retry_exam_run", {"run_id": RUN, "batch_id": "problem_1"}),
                ("/api/exam-assess-retry", "retry_exam_assessment", {"assessment_id": ASSESSMENT, "question_id": "1a"})):
            with self.subTest(route=route, payload=payload), patch.object(self.app, action, return_value={"job_id": "invented-job"}) as method:
                self.assertEqual(self.request(route, "POST", payload, authenticated=False)[0], 400)
                method.assert_not_called()
                status, _, raw = self.request(route, "POST", payload)
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(raw), {"job_id": "invented-job"})
                method.assert_called_once_with(payload)
