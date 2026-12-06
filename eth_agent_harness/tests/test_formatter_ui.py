"""Formatter role wiring with synthetic local metadata and no API requests."""

from unittest.mock import Mock, call, patch

from eth_harness.client import Completion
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

    def test_new_run_never_requests_a_formatter(self):
        self.app.exam_store.run_exam.return_value = "invented-run"
        with patch("eth_harness.__main__.make_client", return_value=self.solver) as make:
            self.finish(self.app, self.app.start_exam_run(self.payload))
        make.assert_called_once_with(self.root, "solver", model=self.solver.model)
        options = self.app.exam_store.run_exam.call_args.kwargs
        self.assertTrue(options["markdown_numbered_groups"])
        self.assertNotIn("formatter_factory", options)
        self.assertNotIn("formatter_client", options)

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
        self.assertEqual(self.app.status()["markdown_answer_formatting"], "full-response-v1")
