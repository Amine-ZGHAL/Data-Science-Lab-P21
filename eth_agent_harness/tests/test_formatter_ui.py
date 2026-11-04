"""Formatter role wiring with synthetic local metadata and no API requests."""

from unittest.mock import Mock, call, patch

from eth_harness.client import Completion
from eth_harness.request_limiter import RateLimitedClient
from eth_harness.ui_server import UIApp
import test_ui as fixtures


class FormatterFactoryTests(fixtures.UITestCase):
    def setUp(self):
        super().setUp()
        self.solver = Mock(model="invented-solver")
        self.formatter = Mock(model="invented-formatter")
        self.formatter.complete.return_value = Completion("invented response", 2, 1, "stop")
        self.payload = {"exam_id": "invented-exam", "model": self.solver.model}
        self.app.exam_store = Mock()
        self.app.exam_store.exam.return_value = {"id": "invented-exam", "available": True}

    def test_new_run_passes_lazy_formatter_on_the_same_request_limiter(self):
        def run_exam(exam_id, client, budget, **options):
            self.assertEqual(make.call_args_list, [call(self.root, "solver", model=self.solver.model)])
            formatter = options["formatter_factory"]()
            self.assertIsInstance(formatter, RateLimitedClient)
            self.assertIs(formatter._limiter, client._limiter)
            self.assertIs(formatter._limiter, self.app._request_limiter)
            formatter.complete([{"role": "user", "content": "invented answer"}])
            self.assertEqual(self.app.status()["rate_limit"]["requests_in_window"], 1)
            self.assertEqual(self.app.status()["rate_limit"]["requests_per_minute"], 10)
            return "invented-run"

        self.app.exam_store.run_exam.side_effect = run_exam
        with patch("eth_harness.__main__.make_client", side_effect=[self.solver, self.formatter]) as make:
            result = self.finish(self.app, self.app.start_exam_run(self.payload))
        self.assertEqual(result["run_id"], "invented-run")
        self.assertEqual(make.call_args_list, [call(self.root, "solver", model=self.solver.model),
                                               call(self.root, "formatter")])
        self.formatter.complete.assert_called_once_with(
            [{"role": "user", "content": "invented answer"}], max_tokens=None)

    def test_unused_factory_never_constructs_a_formatter(self):
        self.app.exam_store.exam.return_value["structured_questions"] = {"questions": []}
        self.app.exam_store.run_exam.return_value = "invented-structured-run"
        with patch("eth_harness.__main__.make_client", return_value=self.solver) as make:
            self.finish(self.app, self.app.start_exam_run(self.payload))
        make.assert_called_once_with(self.root, "solver", model=self.solver.model)

    def test_retry_uses_the_saved_formatter_model_lazily(self):
        parent = {"id": "invented-run", "model": self.solver.model,
                  "exam_id": "invented-exam", "status": "truncated",
                  "answer_formatting_policy": "verbatim-answer-format-v1",
                  "formatter_model": "invented-saved-formatter"}
        self.app.exam_store.retryable_run.return_value = parent

        def retry_run(identifier, client, **options):
            self.assertEqual(make.call_args_list, [call(self.root, "solver", model=self.solver.model)])
            formatter = options["formatter_factory"]()
            self.assertIs(formatter._limiter, client._limiter)
            return "invented-retry"

        self.app.exam_store.retry_run.side_effect = retry_run
        with patch("eth_harness.__main__.make_client", side_effect=[self.solver, self.formatter]) as make:
            self.finish(self.app, self.app.retry_exam_run({"run_id": parent["id"], "question_id": "q1"}))
        self.assertEqual(make.call_args_list, [call(self.root, "solver", model=self.solver.model),
            call(self.root, "formatter", model="invented-saved-formatter")])

    def test_legacy_and_pdf_retries_do_not_receive_a_formatter_factory(self):
        for part in ({"question_id": "q1"}, {"batch_id": "b1"}):
            with self.subTest(part=part):
                parent = {"id": "invented-run", "model": self.solver.model,
                          "exam_id": "invented-exam", "status": "truncated"}
                self.app.exam_store.retryable_run.return_value = parent
                self.app.exam_store.retry_run.return_value = "invented-retry"
                with patch("eth_harness.__main__.make_client", return_value=self.solver) as make:
                    self.finish(self.app, self.app.retry_exam_run({"run_id": parent["id"], **part}))
                make.assert_called_once_with(self.root, "solver", model=self.solver.model)
                self.assertNotIn("formatter_factory", self.app.exam_store.retry_run.call_args.kwargs)

    def test_status_exposes_formatting_capability_without_reading_configuration(self):
        self.assertEqual(self.app.status()["markdown_answer_formatting"], "verbatim-answer-format-v1")
