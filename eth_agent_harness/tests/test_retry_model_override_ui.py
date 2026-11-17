"""Targeted endpoint retry dispatch uses invented metadata and no network."""
from copy import deepcopy
import json
import unittest
from unittest.mock import Mock, patch

from eth_harness.retry_models import BASE_QWEN_MODEL, QWEN_FP8_MODEL
from eth_harness.storage import HarnessError
from eth_harness.ui_server import make_server
import test_ui as fixtures
import test_assessment_continuation as grading_fixtures


class RetryModelOverrideHTTPTests(fixtures.UITestCase):
    request = fixtures.UIHTTPTests.request

    def setUp(self):
        super().setUp()
        with patch("eth_harness.ui_server.LocalServer", fixtures.MemoryServer):
            self.server = make_server(self.root, port=0, demo_only=True)
        self.app = self.server.app
        self.manager = Mock()
        self.app._batch_manager = self.manager
        self.manager.authorize_diagnostic_solving.return_value = {"id": "batch_invented", "status": "running"}
        self.payload = {"batch_id": "batch_invented", "item_id": "invented-item", "question_ids": ["q1"],
                        "request_id": "368f67e1-4999-4b51-b7c1-e936769757f8", "model_override": QWEN_FP8_MODEL}

    def test_exact_override_payload_is_authenticated_and_forwarded(self):
        path = "/api/exam-batches-solver-diagnostics"
        for authenticated, headers in ((False, {}), (True, {"Origin": "https://example.invalid"}),
                                        (True, {"Sec-Fetch-Site": "cross-site"})):
            status, _, body = self.request(path, "POST", self.payload, authenticated=authenticated, headers=headers)
            self.assertEqual(status, 400)
            self.assertNotIn(self.app.token.encode(), body)
        self.manager.authorize_diagnostic_solving.assert_not_called()
        status, headers, body = self.request(path, "POST", self.payload)
        self.assertEqual(status, 200)
        self.assertEqual(headers["cache-control"], "no-store")
        self.assertEqual(json.loads(body)["id"], "batch_invented")
        self.manager.authorize_diagnostic_solving.assert_called_once_with(self.payload)

    def test_arbitrary_models_and_extra_control_fields_are_rejected(self):
        for change in ({"model_override": "unapproved-model"}, {"model_override": None},
                       {"model_override": []}, {"formatter_model": QWEN_FP8_MODEL}, {"reset_attempts": True}):
            with self.subTest(change=change):
                status, _, _ = self.request("/api/exam-batches-solver-diagnostics", "POST", {**self.payload, **change})
                self.assertEqual(status, 400)
        self.manager.authorize_diagnostic_solving.assert_not_called()

    def test_explicit_return_to_base_endpoint_is_authenticated_and_forwarded(self):
        payload = {**self.payload, "model_override": BASE_QWEN_MODEL}
        status, _, _ = self.request("/api/exam-batches-solver-diagnostics", "POST", payload, authenticated=False)
        self.assertEqual(status, 400)
        self.manager.authorize_diagnostic_solving.assert_not_called()
        status, _, _ = self.request("/api/exam-batches-solver-diagnostics", "POST", payload)
        self.assertEqual(status, 200)
        self.manager.authorize_diagnostic_solving.assert_called_once_with(payload)


class RetryModelOverrideDispatchTests(fixtures.UITestCase):
    def setUp(self):
        super().setUp()
        self.app.exam_store = Mock()
        self.parent = {
            "id": "invented-parent", "exam_id": "invented-exam", "model": BASE_QWEN_MODEL,
            "status": "truncated", "solver_pipeline": "qwen_python", "python_policy": "qwen-python-persistent-v3",
            "python_settings": {"max_model_calls": 8, "max_python_calls": 6},
            "execution_mode": "markdown_subquestions", "answer_formatting_policy": "verbatim-answer-format-v1",
            "formatter_model": BASE_QWEN_MODEL,
            "subquestion_plan": {"policy": "markdown-numbered-groups-v1", "questions": [{"id": "q1"}, {"id": "q2"}]},
        }
        self.app.exam_store.retryable_run.return_value = self.parent

    def dispatch(self, payload):
        solver_client = Mock(model=QWEN_FP8_MODEL)

        def retry(run_id, client, **options):
            self.assertIs(client, solver_client)
            self.assertEqual(options["formatter_factory"]().model, QWEN_FP8_MODEL)
            return "invented-child"

        self.app.exam_store.retry_run.side_effect = retry
        with patch.object(self.app, "_python_solver_client", return_value=solver_client) as solver, \
                patch("eth_harness.__main__.make_client", return_value=Mock(model=QWEN_FP8_MODEL)) as make:
            job = self.finish(self.app, self.app.retry_exam_run(payload))
        return job, solver, make

    def test_selected_retry_dispatches_both_roles_and_records_actual_job_model(self):
        frozen = deepcopy(self.parent)
        job, solver, make = self.dispatch({"run_id": self.parent["id"], "question_id": "q1", "model_override": QWEN_FP8_MODEL})
        self.app.exam_store.retryable_run.assert_called_once_with(self.parent["id"], question_id="q1", model_override=QWEN_FP8_MODEL)
        solver.assert_called_once_with(job["id"], self.parent["python_settings"], model_override=QWEN_FP8_MODEL)
        make.assert_called_once_with(self.root, "formatter", model=QWEN_FP8_MODEL)
        options = self.app.exam_store.retry_run.call_args.kwargs
        self.assertEqual(options["question_id"], "q1")
        self.assertEqual(options["model_override"], QWEN_FP8_MODEL)
        self.assertEqual(job["model"], QWEN_FP8_MODEL)
        self.assertEqual(job["source_run_id"], self.parent["id"])
        self.assertEqual(job["retry_part"], {"question_id": "q1"})
        self.assertEqual(self.parent, frozen)

    def test_saved_endpoint_override_is_reused_without_new_authorization(self):
        self.parent.update(parent_id="invented-original", question_model_overrides={
            "q1": {"solver_model": QWEN_FP8_MODEL, "formatter_model": QWEN_FP8_MODEL}})
        job, solver, make = self.dispatch({"run_id": self.parent["id"], "question_id": "q1"})
        self.assertNotIn("model_override", self.app.exam_store.retry_run.call_args.kwargs)
        solver.assert_called_once_with(job["id"], self.parent["python_settings"], model_override=QWEN_FP8_MODEL)
        make.assert_called_once_with(self.root, "formatter", model=QWEN_FP8_MODEL)
        self.assertEqual(job["model"], QWEN_FP8_MODEL)

    def test_an_unselected_question_keeps_original_endpoints(self):
        self.parent.update(parent_id="invented-original", question_model_overrides={
            "q1": {"solver_model": QWEN_FP8_MODEL, "formatter_model": QWEN_FP8_MODEL}})
        self.app.exam_store.retry_run.side_effect = lambda *args, **options: (options["formatter_factory"](), "invented-child")[1]
        with patch.object(self.app, "_python_solver_client", return_value=Mock(model=BASE_QWEN_MODEL)) as solver, \
                patch("eth_harness.__main__.make_client", return_value=Mock(model=BASE_QWEN_MODEL)) as make:
            job = self.finish(self.app, self.app.retry_exam_run({"run_id": self.parent["id"], "question_id": "q2"}))
        solver.assert_called_once_with(job["id"], self.parent["python_settings"])
        make.assert_called_once_with(self.root, "formatter", model=BASE_QWEN_MODEL)
        self.assertEqual(job["model"], BASE_QWEN_MODEL)

    def test_explicit_return_to_base_dispatches_both_roles_without_removing_parent_history(self):
        self.parent.update(parent_id="invented-original", question_model_overrides={
            "q1": {"solver_model": QWEN_FP8_MODEL, "formatter_model": QWEN_FP8_MODEL}})
        saved = deepcopy(self.parent)
        self.app.exam_store.retry_run.side_effect = lambda *args, **options: (options["formatter_factory"](), "invented-child")[1]
        with patch.object(self.app, "_python_solver_client", return_value=Mock(model=BASE_QWEN_MODEL)) as solver, \
                patch("eth_harness.__main__.make_client", return_value=Mock(model=BASE_QWEN_MODEL)) as make:
            job = self.finish(self.app, self.app.retry_exam_run({
                "run_id": self.parent["id"], "question_id": "q1", "model_override": BASE_QWEN_MODEL}))
        self.app.exam_store.retryable_run.assert_called_once_with(
            self.parent["id"], question_id="q1", model_override=BASE_QWEN_MODEL)
        solver.assert_called_once_with(job["id"], self.parent["python_settings"])
        make.assert_called_once_with(self.root, "formatter", model=BASE_QWEN_MODEL)
        self.assertEqual(self.app.exam_store.retry_run.call_args.kwargs["model_override"], BASE_QWEN_MODEL)
        self.assertEqual(job["model"], BASE_QWEN_MODEL)
        self.assertEqual(job["source_run_id"], self.parent["id"])
        self.assertEqual(job["retry_part"], {"question_id": "q1"})
        self.assertEqual(self.parent, saved)

    def test_unsafe_store_scope_rejects_before_start_or_credentials(self):
        self.app.exam_store.retryable_run.side_effect = HarnessError("Synthetic failed-leaf guard")
        with patch.object(self.app, "_start") as start, patch("eth_harness.__main__.make_client") as make:
            with self.assertRaisesRegex(HarnessError, "failed-leaf"):
                self.app.retry_exam_run({"run_id": self.parent["id"], "question_id": "q1", "model_override": QWEN_FP8_MODEL})
        start.assert_not_called()
        make.assert_not_called()

    def test_invalid_or_page_batch_override_rejected_before_store(self):
        for payload in ({"run_id": "invented-parent", "question_id": "q1", "model_override": "unapproved-model"},
                        {"run_id": "invented-parent", "batch_id": "b1", "model_override": QWEN_FP8_MODEL}):
            with self.subTest(payload=payload), self.assertRaises(HarnessError):
                self.app.retry_exam_run(payload)
        self.app.exam_store.retryable_run.assert_not_called()

    def test_factory_rejects_unapproved_endpoint_before_credentials(self):
        with patch("eth_harness.python_tool.PythonTool") as tool, patch("eth_harness.__main__.make_client") as make:
            for model, pipeline in (("unapproved-model", "qwen_python"), (QWEN_FP8_MODEL, "deepseek_python")):
                with self.subTest(model=model, pipeline=pipeline), self.assertRaises(HarnessError):
                    self.app._python_solver_client("invented-job", None, solver_pipeline=pipeline, model_override=model)
        tool.assert_not_called()
        make.assert_not_called()

    def test_factory_preflights_before_using_explicit_fp8_adapter(self):
        with patch("eth_harness.python_tool.PythonTool") as tool, \
                patch("eth_harness.__main__.make_client", return_value=Mock(model=QWEN_FP8_MODEL)) as make, \
                patch("eth_harness.python_exam.make_python_exam_client") as adapter:
            tool.return_value.check_available.return_value = {"status": "unavailable"}
            with self.assertRaises(HarnessError):
                self.app._python_solver_client("invented-job", None, model_override=QWEN_FP8_MODEL)
            make.assert_not_called()
            tool.return_value.check_available.return_value = {"status": "ok"}
            self.app._python_solver_client("invented-job", None, model_override=QWEN_FP8_MODEL)
        make.assert_called_once_with(self.root, "solver", model=QWEN_FP8_MODEL)
        self.assertEqual(adapter.call_args.kwargs["model_override"], QWEN_FP8_MODEL)


class RetryModelOverrideGradingTests(unittest.TestCase):
    continue_assessment = grading_fixtures.AssessmentContinuationTests.continue_assessment

    def setUp(self):
        grading_fixtures.AssessmentContinuationTests.setUp(self)
        common = {"model": BASE_QWEN_MODEL, "formatter_model": BASE_QWEN_MODEL,
                  "solver_pipeline": "qwen_python", "python_policy": "qwen-python-persistent-v3",
                  "python_settings": {"max_model_calls": 8, "max_python_calls": 6},
                  "answer_formatting_policy": "verbatim-answer-format-v1",
                  "subquestion_plan": {"policy": "markdown-numbered-groups-v1", "questions": [
                      {"id": identifier, "depends_on": []} for identifier in ("1a", "1b", "2a")]}}
        self.source.update(deepcopy(common))
        self.run.update(deepcopy(common))
        for row, identifier in zip(self.source["markdown_results"], ("1a", "1b")):
            row["question_id"] = identifier
        self.source["markdown_results"].append({"question_id": "2a", "status": "failed", "api_calls": 1,
                                                "answers": [], "error": "API request failed (HTTP 503); no retry was attempted."})
        self.run["markdown_results"] = deepcopy(self.source["markdown_results"][:2]) + [{
            "question_id": "2a", "status": "ok", "answers": deepcopy(self.run["answers"][2:]),
            "python_metrics": {"solver_model": QWEN_FP8_MODEL}}]
        self.run.update(retried_part={"question_id": "2a"}, question_model_overrides={
            "2a": {"solver_model": QWEN_FP8_MODEL, "formatter_model": QWEN_FP8_MODEL}})

    def test_mixed_child_grades_only_new_answer_using_original_frozen_solution_crops(self):
        original_runs = deepcopy(self.runs)
        self.pdf.unlink()  # The mutable synthetic PDF must not be needed for continuation.
        with patch.object(self.library, "catalog", side_effect=AssertionError("no mutable PDF lookup")):
            result, pipeline = self.continue_assessment()
        self.assertEqual([case["question_id"] for case in pipeline.calls], ["2a"])
        self.assertEqual(result["new_result_ids"], ["2a"])
        self.assertEqual(result["results"][:2], self.parent["results"])
        self.assertEqual(result["cases"][:2], self.parent["cases"])
        self.assertEqual(result["materials"][:2], self.parent["materials"])
        self.assertTrue(result["cases"][2]["reference_images"])
        self.assertNotEqual(result["cases"][0]["reference_images"], result["cases"][2]["reference_images"])
        self.assertEqual(result["model"], self.parent["model"])
        self.assertEqual(self.store.get(self.parent["id"]), self.parent)
        self.assertEqual(self.runs, original_runs)

    def test_unselected_result_or_endpoint_provenance_changes_block_grading_before_credentials(self):
        saved = deepcopy(self.run)
        changes = [
            lambda: self.run["markdown_results"][0].update(api_calls=99),
            lambda: self.run["question_model_overrides"].update({"1a": {
                "solver_model": QWEN_FP8_MODEL, "formatter_model": QWEN_FP8_MODEL}}),
            lambda: self.run["question_model_overrides"]["2a"].update(formatter_model=BASE_QWEN_MODEL),
        ]
        for change in changes:
            self.run.clear()
            self.run.update(deepcopy(saved))
            change()
            with self.subTest(change=change), patch("eth_harness.__main__.make_client") as make, self.assertRaises(HarnessError):
                self.app.continue_exam_assessment({"run_id": self.run["id"], "assessment_id": self.parent["id"]})
            make.assert_not_called()
        self.assertFalse(self.jobs)

    def test_returned_base_child_continues_through_failed_fp8_ancestor_with_frozen_grades(self):
        middle = deepcopy(self.run)
        middle.update(id="run_" + "3" * 32, status="truncated", answers=deepcopy(self.source["answers"]))
        middle["markdown_results"][-1] = {"question_id": "2a", "status": "failed", "api_calls": 1,
                                           "answers": [], "python_metrics": {"solver_model": QWEN_FP8_MODEL}}
        self.runs[middle["id"]] = middle
        self.run["parent_id"] = middle["id"]
        self.run["question_model_overrides"]["2a"] = {"solver_model": BASE_QWEN_MODEL, "formatter_model": BASE_QWEN_MODEL}
        self.run["markdown_results"][-1]["python_metrics"]["solver_model"] = BASE_QWEN_MODEL
        original_runs = deepcopy(self.runs)
        self.pdf.unlink()
        result, pipeline = self.continue_assessment()
        self.assertEqual([case["question_id"] for case in pipeline.calls], ["2a"])
        self.assertEqual(result["new_result_ids"], ["2a"])
        self.assertEqual(result["results"][:2], self.parent["results"])
        self.assertEqual(result["cases"][:2], self.parent["cases"])
        self.assertTrue(result["cases"][2]["reference_images"])
        self.assertEqual(self.runs, original_runs)
        self.assertEqual(self.store.get(self.parent["id"]), self.parent)
