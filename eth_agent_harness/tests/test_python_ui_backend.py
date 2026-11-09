"""Python opt-in wiring using synthetic metadata, no credentials or network."""

from unittest.mock import Mock, patch

from eth_harness.python_solver import QWEN_SOLVER_MODEL
from eth_harness.storage import HarnessError
from eth_harness.ui_server import PYTHON_GRADER_MODEL
import test_ui as fixtures


class PythonUIBackendTests(fixtures.UITestCase):
    def setUp(self):
        super().setUp()
        self.app.exam_store = Mock()
        self.app.exam_store.exam.return_value = {"id": "invented-exam", "available": True}
        self.request = {"exam_id": "invented-exam", "model": "",
                        "solver_pipeline": "qwen_python"}

    def test_python_selection_keeps_existing_split_and_formatter(self):
        client = Mock(model=QWEN_SOLVER_MODEL)
        formatter = Mock(model=QWEN_SOLVER_MODEL)

        def run_exam(identifier, received_client, budget, **options):
            self.assertIs(received_client, client)
            self.assertEqual(options["solver_pipeline"], "qwen_python")
            self.assertEqual(options["python_settings"], {"max_model_calls": 8, "max_python_calls": 6})
            for flag in ("per_question", "markdown_groups", "markdown_subquestions", "markdown_numbered_groups"):
                self.assertTrue(options[flag])
            selected = options["formatter_factory"]()
            self.assertIs(selected._limiter, self.app._request_limiter)
            return "invented-run"

        self.app.exam_store.run_exam.side_effect = run_exam
        with patch.object(self.app, "_python_solver_client", return_value=client) as solver, \
                patch("eth_harness.__main__.make_client", return_value=formatter) as make:
            job = self.finish(self.app, self.app.start_exam_run(self.request))
        self.assertEqual(job["model"], QWEN_SOLVER_MODEL)
        solver.assert_called_once_with(job["id"], {"max_model_calls": 8, "max_python_calls": 6})
        make.assert_called_once_with(self.root, "formatter", model=QWEN_SOLVER_MODEL)

    def test_incompatible_configuration_rejected_before_start(self):
        invalid = ({"model": "different-model"}, {"reasoning_effort": "high"},
                   {"python_settings": {"max_model_calls": 0, "max_python_calls": 6}},
                   {"solver_pipeline": "baseline", "python_settings": {}},
                   {"solver_pipeline": []})
        with patch.object(self.app, "_start") as start:
            for changes in invalid:
                with self.subTest(changes=changes), self.assertRaises(HarnessError):
                    self.app.start_exam_run({**self.request, **changes})
            self.app.exam_store.exam.return_value["structured_questions"] = {"questions": []}
            with self.assertRaises(HarnessError):
                self.app.start_exam_run(self.request)
        start.assert_not_called()

    def test_sandbox_preflight_precedes_credentials(self):
        with patch("eth_harness.python_tool.PythonTool") as tool, \
                patch("eth_harness.__main__.make_client") as make:
            tool.return_value.check_available.return_value = {"status": "unavailable"}
            with self.assertRaisesRegex(HarnessError, "no model request"):
                self.app._python_solver_client("invented-job", None)
        make.assert_not_called()

    def test_python_client_keeps_standard_solver_transport_defaults(self):
        transport = Mock(model=QWEN_SOLVER_MODEL)
        with patch("eth_harness.python_tool.PythonTool") as tool, \
                patch("eth_harness.__main__.make_client", return_value=transport) as make:
            tool.return_value.check_available.return_value = {"status": "ok"}
            client = self.app._python_solver_client("invented-job", None)
        make.assert_called_once_with(self.root, "solver", model=QWEN_SOLVER_MODEL)
        self.assertEqual(client.model, QWEN_SOLVER_MODEL)

    def test_live_counts_aggregate_groups_without_recounting_updates(self):
        self.app._jobs["invented-job"] = {}
        first = {"question_id": "invented-q1", "model_calls": 1, "http_attempts": 2,
                 "python_calls": 0, "python_failures": 0}
        self.app._python_counts("invented-job", first)
        self.app._python_counts("invented-job", {**first, "model_calls": 2, "python_calls": 1})
        self.app._python_counts("invented-job", {**first, "question_id": "invented-q2"})
        self.assertEqual(self.app._jobs["invented-job"]["python_metrics"],
                         {"model_calls": 3, "http_attempts": 4, "python_calls": 1, "python_failures": 0})

    def test_retry_keeps_python_and_frozen_formatter(self):
        settings = {"max_model_calls": 4, "max_python_calls": 2}
        parent = {"id": "invented-run", "model": QWEN_SOLVER_MODEL,
                  "exam_id": "invented-exam", "status": "truncated",
                  "solver_pipeline": "qwen_python", "python_settings": settings,
                  "answer_formatting_policy": "verbatim-answer-format-v1",
                  "formatter_model": QWEN_SOLVER_MODEL}
        self.app.exam_store.retryable_run.return_value = parent
        self.app.exam_store.retry_run.return_value = "invented-child"
        with patch.object(self.app, "_python_solver_client", return_value=Mock()) as solver, \
                patch("eth_harness.__main__.make_client") as make:
            job = self.finish(self.app, self.app.retry_exam_run({"run_id": parent["id"], "question_id": "q1"}))
        solver.assert_called_once_with(job["id"], settings)
        make.assert_not_called()
        self.assertIn("formatter_factory", self.app.exam_store.retry_run.call_args.kwargs)

    def test_grading_requires_deepseek_and_official_references(self):
        self.app.exam_store.run.return_value = {"solver_pipeline": "qwen_python", "status": "completed"}
        for changes in ({"model": "different-grader"}, {"solution_pdf": False}):
            with self.subTest(changes=changes), self.assertRaises(HarnessError):
                self.app.start_exam_assessment({"run_id": "invented-run", "model": "", **changes})

    def test_formatter_only_retry_does_not_require_python_isolation(self):
        parent = {"id": "invented-run", "model": QWEN_SOLVER_MODEL,
                  "exam_id": "invented-exam", "status": "truncated",
                  "solver_pipeline": "qwen_python", "python_settings": None,
                  "answer_formatting_policy": "verbatim-answer-format-v1",
                  "formatter_model": QWEN_SOLVER_MODEL,
                  "markdown_results": [{"question_id": "q1", "solver_request": {
                      "status": "ok", "finish_reason": "stop", "raw_response": "Invented answer"}}]}
        self.app.exam_store.retryable_run.return_value = parent
        self.app.exam_store.retry_run.return_value = "invented-child"
        with patch("eth_harness.python_tool.PythonTool") as tool, \
                patch("eth_harness.__main__.make_client", return_value=Mock(model=QWEN_SOLVER_MODEL)), \
                patch("eth_harness.markdown_subquestion_runs.retry_affected_ids", return_value={"q1"}):
            tool.return_value.check_available.side_effect = AssertionError("No Python execution required")
            self.finish(self.app, self.app.retry_exam_run({"run_id": parent["id"], "question_id": "q1"}))
        tool.return_value.check_available.assert_not_called()
        tool.return_value.execute.assert_not_called()

    def test_formatter_retry_with_dependent_solving_still_probes_isolation(self):
        parent = {"id": "invented-run", "model": QWEN_SOLVER_MODEL,
                  "exam_id": "invented-exam", "status": "truncated",
                  "solver_pipeline": "qwen_python", "python_settings": None,
                  "answer_formatting_policy": "verbatim-answer-format-v1",
                  "formatter_model": QWEN_SOLVER_MODEL,
                  "markdown_results": [{"question_id": "q1", "solver_request": {
                      "status": "ok", "finish_reason": "stop", "raw_response": "Invented answer"}}]}
        self.app.exam_store.retryable_run.return_value = parent
        with patch("eth_harness.python_tool.PythonTool") as tool, \
                patch("eth_harness.__main__.make_client") as make, \
                patch("eth_harness.markdown_subquestion_runs.retry_affected_ids", return_value={"q1", "q2"}):
            tool.return_value.check_available.return_value = {"status": "unavailable"}
            self.finish(self.app, self.app.retry_exam_run({"run_id": parent["id"], "question_id": "q1"}), status="failed")
        make.assert_not_called()
        self.app.exam_store.retry_run.assert_not_called()

    def test_grading_uses_existing_majority_flow_with_official_crops(self):
        run = {"id": "invented-run", "exam_id": "invented-exam", "status": "completed",
               "solver_pipeline": "qwen_python"}
        self.app.exam_store.run.return_value = run
        self.app.exam_store.structured_bundle_for_run.return_value = None
        self.app.run_solution_store = Mock()
        self.app.run_solution_store.apply.return_value = [{"id": "synthetic-case"}]
        self.app.assessment_store = Mock()
        self.app.assessment_store.assess.return_value = {"id": "invented-assessment"}
        prepared = {"materials": [], "cases": [{"id": "synthetic-official-case"}],
                    "inventory": None, "marking": None}
        with patch("eth_harness.ui_server.validate_materials", return_value=[]), \
                patch("eth_harness.ui_server.build_cases", return_value=[]), \
                patch("eth_harness.ui_server.prepare_marking", return_value=prepared), \
                patch("eth_harness.solution_pdf_preparation.prepare_run_solution_pdf") as prepare, \
                patch("eth_harness.solution_pdf_preparation.apply_run_solution_pdf", return_value=prepared["cases"]) as apply, \
                patch("eth_harness.__main__.make_client", return_value=Mock(model=PYTHON_GRADER_MODEL)) as make:
            job = self.finish(self.app, self.app.start_exam_assessment({"run_id": run["id"], "model": ""}))
        self.assertEqual(job["model"], PYTHON_GRADER_MODEL)
        make.assert_called_once_with(self.root, "grader", model=PYTHON_GRADER_MODEL)
        prepare.assert_called_once()
        apply.assert_called_once()
        assessment_call = self.app.assessment_store.assess.call_args
        self.assertEqual(type(assessment_call.args[2]).__name__, "MajorityGradingPipeline")
        self.assertEqual(assessment_call.kwargs["cases"], prepared["cases"])
