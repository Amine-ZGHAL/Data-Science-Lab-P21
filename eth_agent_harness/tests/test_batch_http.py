"""Batch result routes use the same local-only session boundary as exams."""
import json
from unittest.mock import Mock, call

from eth_harness.storage import HarnessError
from test_ui import UIHTTPTests


class BatchHTTPTests(UIHTTPTests):
    def test_parent_point_diagnostics_require_authentication(self):
        diagnostic = {"eligible": False, "reasons": ["inventory_answer_mismatch"], "group_counts": {}}
        self.app.point_resolution_diagnostics = Mock(return_value=diagnostic)
        path = "/api/assessment-point-resolution-candidates/assessment_fixture"
        for authenticated, headers in ((False, {}), (True, {"Origin": "https://example.invalid"})):
            status, _, body = self.request(path, authenticated=authenticated, headers=headers)
            self.assertEqual(status, 400)
            self.assertNotIn(self.app.token.encode(), body)
        self.app.point_resolution_diagnostics.assert_not_called()
        status, _, body = self.request(path)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), diagnostic)
        self.app.point_resolution_diagnostics.assert_called_once_with("assessment_fixture")

    def test_parent_point_resolution_is_authenticated_and_content_free(self):
        payload = {"batch_id": "batch_fixture", "item_ids": ["entry"]}
        path = "/api/exam-batches-point-resolution"
        self.manager.resolve_points.return_value = {"id": "batch_fixture", "status": "running"}
        for authenticated, headers, data in (
            (False, {}, payload), (True, {"Origin": "https://example.invalid"}, payload),
            (True, {}, {**payload, "answer": "SYNTHETIC_PRIVATE_ANSWER"}),
        ):
            status, _, body = self.request(path, "POST", data, authenticated=authenticated, headers=headers)
            self.assertEqual(status, 400)
            self.assertNotIn(b"SYNTHETIC_PRIVATE_ANSWER", body)
        self.manager.resolve_points.assert_not_called()
        status, _, body = self.request(path, "POST", payload)
        self.assertEqual(status, 200)
        self.manager.resolve_points.assert_called_once_with(payload)
        self.assertEqual(json.loads(body), self.manager.resolve_points.return_value)

    def test_manual_parent_point_resolution_uses_authenticated_job_route(self):
        self.app.resolve_exam_points = Mock(return_value={"job_id": "point_job"})
        payload = {"assessment_id": "assessment_fixture"}
        path = "/api/assessment-point-resolution"
        status, _, _ = self.request(path, "POST", payload, authenticated=False)
        self.assertEqual(status, 400)
        self.app.resolve_exam_points.assert_not_called()
        status, _, body = self.request(path, "POST", payload)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"job_id": "point_job"})

    def setUp(self):
        super().setUp()
        self.manager = Mock()
        self.app._batch_manager = self.manager
        self.manager.list.return_value = [{"id": "batch_fixture", "status": "queued"}]
        self.manager.get.return_value = {"id": "batch_fixture", "rows": []}
        self.manager.create.return_value = {"id": "batch_fixture"}
        self.manager.resume.return_value = {"id": "batch_fixture", "status": "queued"}
        self.manager.use_solution_pdfs.return_value = {"id": "batch_fixture", "reference_policy": "solution_pdf"}
        self.manager.retry_unfinished_grading.return_value = {"id": "batch_fixture", "status": "running"}
        self.manager.retry_unfinished_solving.return_value = {"id": "batch_fixture", "status": "running"}
        self.manager.retry_failed_grading.return_value = {"id": "batch_fixture", "status": "running"}
        self.manager.enable_continuous_grading.return_value = {"id": "batch_fixture", "grading_retry_policy": "until_graded"}
        self.manager.enable_continuous_solving.return_value = {
            "id": "batch_fixture", "solver_retry_policy": "until_solved_except_504",
        }
        self.manager.solver_retry_candidates.return_value = {
            "batch_id": "batch_fixture", "eligible_count": 1, "excluded_504_count": 1,
        }
        self.manager.authorize_solver_retries.return_value = {
            "batch_id": "batch_fixture", "request_id": "368f67e1-4999-4b51-b7c1-e936769757f8",
            "accepted_count": 1,
        }
        self.manager.authorize_missing_solving.return_value = {"id": "batch_fixture", "status": "running"}
        self.manager.authorize_diagnostic_solving.return_value = {"id": "batch_fixture", "status": "running"}

    def test_continuous_solver_policy_requires_local_session_and_exact_opt_in(self):
        path = "/api/exam-batches-solver-retry-policy"
        payload = {"batch_id": "batch_fixture", "solver_retry_policy": "until_solved_except_504"}
        for authenticated, headers, data in (
            (False, {}, payload),
            (True, {"Origin": "https://example.invalid"}, payload),
            (True, {"Sec-Fetch-Site": "cross-site"}, payload),
            (True, {"Host": "localhost:8765"}, payload),
            (True, {}, {"batch_id": "batch_fixture"}),
            (True, {}, {**payload, "solver_retry_policy": "bounded"}),
            (True, {}, {**payload, "reset_attempts": True}),
            (True, {}, {**payload, "answer": "SYNTHETIC-PRIVATE-ANSWER"}),
        ):
            status, _, body = self.request(path, "POST", data, authenticated=authenticated, headers=headers)
            self.assertEqual(status, 400)
            self.assertNotIn(self.app.token.encode(), body)
            self.assertNotIn(b"SYNTHETIC-PRIVATE-ANSWER", body)
        self.manager.enable_continuous_solving.assert_not_called()
        for _ in range(2):
            status, headers, body = self.request(path, "POST", payload)
            self.assertEqual(status, 200)
            self.assertEqual(headers["cache-control"], "no-store")
            self.assertEqual(json.loads(body), self.manager.enable_continuous_solving.return_value)
        self.assertEqual(self.manager.enable_continuous_solving.call_args_list, [call(payload), call(payload)])

    def test_continuous_solver_policy_does_not_expose_private_errors(self):
        self.manager.enable_continuous_solving.side_effect = RuntimeError("SYNTHETIC-PRIVATE-ERROR")
        payload = {"batch_id": "batch_fixture", "solver_retry_policy": "until_solved_except_504"}
        status, _, body = self.request("/api/exam-batches-solver-retry-policy", "POST", payload)
        self.assertEqual(status, 400)
        self.assertNotIn(b"SYNTHETIC-PRIVATE-ERROR", body)

    def test_solver_retry_limit_requires_session_and_uses_selected_batch(self):
        path = "/api/exam-batches-solver-retry-limit"
        payload = {"batch_id": "batch_fixture", "solver_retry_limit": 4}
        self.manager.set_solver_retry_limit.return_value = {"id": "batch_fixture", "solver_retry_limit": 4}
        self.assertEqual(self.request(path, "POST", payload, authenticated=False)[0], 400)
        self.manager.set_solver_retry_limit.assert_not_called()
        status, _, body = self.request(path, "POST", payload)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), self.manager.set_solver_retry_limit.return_value)
        self.manager.set_solver_retry_limit.assert_called_once_with(payload)

        self.manager.set_solver_retry_limit.reset_mock()
        prospective = {"batch_id": "batch_fixture", "solver_retry_limit": 2, "from_now": True}
        self.assertEqual(self.request(path, "POST", prospective, authenticated=False)[0], 400)
        self.manager.set_solver_retry_limit.assert_not_called()
        self.assertEqual(self.request(path, "POST", prospective)[0], 200)
        self.manager.set_solver_retry_limit.assert_called_once_with(prospective)

    def test_diagnostic_solver_retry_requires_local_session_and_exact_selection(self):
        path = "/api/exam-batches-solver-diagnostics"
        payload = {"batch_id": "batch_fixture", "item_id": "selected_entry", "question_ids": ["A"],
                   "request_id": "368f67e1-4999-4b51-b7c1-e936769757f8"}
        for authenticated, headers, data in (
            (False, {}, payload), (True, {"Origin": "https://example.invalid"}, payload),
            (True, {"Sec-Fetch-Site": "cross-site"}, payload),
            (True, {"Host": "localhost:8765"}, payload),
            (True, {}, {key: value for key, value in payload.items() if key != "question_ids"}),
            (True, {}, {**payload, "reset_attempts": True}),
            (True, {}, {**payload, "question": "SYNTHETIC-PRIVATE-QUESTION"}),
        ):
            status, _, body = self.request(path, "POST", data, authenticated=authenticated, headers=headers)
            self.assertEqual(status, 400)
            self.assertNotIn(self.app.token.encode(), body)
            self.assertNotIn(b"SYNTHETIC-PRIVATE-QUESTION", body)
        self.manager.authorize_diagnostic_solving.assert_not_called()
        for _ in range(2):
            status, headers, body = self.request(path, "POST", payload)
            self.assertEqual(status, 200)
            self.assertEqual(headers["cache-control"], "no-store")
            self.assertEqual(json.loads(body), self.manager.authorize_diagnostic_solving.return_value)
        self.assertEqual(self.manager.authorize_diagnostic_solving.call_args_list, [call(payload), call(payload)])

    def test_diagnostic_solver_retry_errors_do_not_expose_private_details(self):
        payload = {"batch_id": "batch_fixture", "item_id": "selected_entry", "question_ids": ["A"],
                   "request_id": "368f67e1-4999-4b51-b7c1-e936769757f8"}
        self.manager.authorize_diagnostic_solving.side_effect = RuntimeError("SYNTHETIC-PRIVATE-ERROR")
        status, _, body = self.request("/api/exam-batches-solver-diagnostics", "POST", payload)
        self.assertEqual(status, 400)
        self.assertNotIn(b"SYNTHETIC-PRIVATE-ERROR", body)

    def test_missing_solver_resume_requires_local_session_and_exact_selection(self):
        path = "/api/exam-batches-solver-missing"
        payload = {"batch_id": "batch_fixture", "item_id": "selected_entry", "question_ids": ["A", "B"],
                   "request_id": "368f67e1-4999-4b51-b7c1-e936769757f8"}
        for authenticated, headers, data in (
            (False, {}, payload), (True, {"Origin": "https://example.invalid"}, payload),
            (True, {"Sec-Fetch-Site": "cross-site"}, payload),
            (True, {"Host": "localhost:8765"}, payload),
            (True, {}, {key: value for key, value in payload.items() if key != "question_ids"}),
            (True, {}, {**payload, "reset_attempts": True}),
            (True, {}, {**payload, "question": "SYNTHETIC-PRIVATE-QUESTION"}),
        ):
            status, _, body = self.request(path, "POST", data, authenticated=authenticated, headers=headers)
            self.assertEqual(status, 400)
            self.assertNotIn(self.app.token.encode(), body)
            self.assertNotIn(b"SYNTHETIC-PRIVATE-QUESTION", body)
        self.manager.authorize_missing_solving.assert_not_called()
        for _ in range(2):
            status, headers, body = self.request(path, "POST", payload)
            self.assertEqual(status, 200)
            self.assertEqual(headers["cache-control"], "no-store")
            self.assertEqual(json.loads(body), self.manager.authorize_missing_solving.return_value)
        self.assertEqual(self.manager.authorize_missing_solving.call_args_list, [call(payload), call(payload)])

    def test_missing_solver_resume_errors_do_not_expose_private_details(self):
        payload = {"batch_id": "batch_fixture", "item_id": "selected_entry", "question_ids": ["A"],
                   "request_id": "368f67e1-4999-4b51-b7c1-e936769757f8"}
        self.manager.authorize_missing_solving.side_effect = RuntimeError("SYNTHETIC-PRIVATE-ERROR")
        status, _, body = self.request("/api/exam-batches-solver-missing", "POST", payload)
        self.assertEqual(status, 400)
        self.assertNotIn(b"SYNTHETIC-PRIVATE-ERROR", body)

    def test_non_504_solver_retry_routes_require_local_session(self):
        payload = {"batch_id": "batch_fixture", "request_id": "368f67e1-4999-4b51-b7c1-e936769757f8"}
        routes = (("GET", "/api/exam-batches-solver-retry-candidates/batch_fixture"),
                  ("POST", "/api/exam-batches-solver-retries"))
        for method, path in routes:
            for authenticated, headers in (
                (False, {}), (True, {"Origin": "https://example.invalid"}),
                (True, {"Sec-Fetch-Site": "cross-site"}), (True, {"Host": "localhost:8765"}),
            ):
                with self.subTest(method=method, authenticated=authenticated, headers=headers):
                    status, _, body = self.request(path, method, payload, authenticated=authenticated, headers=headers)
                    self.assertEqual(status, 400)
                    self.assertNotIn(self.app.token.encode(), body)
        self.manager.solver_retry_candidates.assert_not_called()
        self.manager.authorize_solver_retries.assert_not_called()

    def test_non_504_solver_retry_candidates_dispatch_read_only_metadata(self):
        status, headers, body = self.request("/api/exam-batches-solver-retry-candidates/batch_fixture")
        self.assertEqual(status, 200)
        self.assertEqual(headers["cache-control"], "no-store")
        self.assertEqual(json.loads(body), self.manager.solver_retry_candidates.return_value)
        self.manager.solver_retry_candidates.assert_called_once_with("batch_fixture")
        self.manager.authorize_solver_retries.assert_not_called()
        self.assertEqual(self.request("/api/exam-batches-solver-retry-candidates/batch_fixture?raw=true")[0], 400)
        self.manager.solver_retry_candidates.assert_called_once()

    def test_non_504_solver_retry_requires_exact_envelope_before_dispatch(self):
        payload = {"batch_id": "batch_fixture", "request_id": "368f67e1-4999-4b51-b7c1-e936769757f8"}
        for bad in ([], {}, {"batch_id": "batch_fixture"}, {"request_id": payload["request_id"]},
                    {**payload, "item_ids": ["selected_entry"]}, {**payload, "reset_attempts": True},
                    {**payload, "include_504": True}, {**payload, "question": "SYNTHETIC-PRIVATE-QUESTION"}):
            with self.subTest(payload=bad):
                status, _, body = self.request("/api/exam-batches-solver-retries", "POST", bad)
                self.assertEqual(status, 400)
                self.assertNotIn(b"SYNTHETIC-PRIVATE-QUESTION", body)
        self.manager.authorize_solver_retries.assert_not_called()

    def test_non_504_solver_retry_preserves_idempotency_key_on_repeated_requests(self):
        payload = {"batch_id": "batch_fixture", "request_id": "368f67e1-4999-4b51-b7c1-e936769757f8"}
        responses = [self.request("/api/exam-batches-solver-retries", "POST", payload) for _ in range(2)]
        for status, headers, body in responses:
            self.assertEqual(status, 200)
            self.assertEqual(headers["cache-control"], "no-store")
            self.assertEqual(json.loads(body), self.manager.authorize_solver_retries.return_value)
        self.assertEqual(self.manager.authorize_solver_retries.call_args_list, [call(payload), call(payload)])

    def test_non_504_solver_retry_manager_validation_is_returned_as_safe_error(self):
        self.manager.solver_retry_candidates.side_effect = HarnessError("Select a saved exam campaign.")
        status, _, body = self.request("/api/exam-batches-solver-retry-candidates/batch_unknown")
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(body), {"error": "Select a saved exam campaign."})
        self.manager.solver_retry_candidates.assert_called_once_with("batch_unknown")
        payload = {"batch_id": "batch_unknown", "request_id": "368f67e1-4999-4b51-b7c1-e936769757f8"}
        self.manager.authorize_solver_retries.side_effect = HarnessError("Select a saved exam campaign.")
        self.assertEqual(self.request("/api/exam-batches-solver-retries", "POST", payload)[0], 400)
        self.manager.authorize_solver_retries.assert_called_once_with(payload)

    def test_non_504_solver_retry_unexpected_errors_never_expose_provider_details(self):
        self.manager.solver_retry_candidates.side_effect = RuntimeError("SYNTHETIC-PRIVATE-ERROR")
        self.manager.authorize_solver_retries.side_effect = RuntimeError("SYNTHETIC-PRIVATE-ERROR")
        payload = {"batch_id": "batch_fixture", "request_id": "368f67e1-4999-4b51-b7c1-e936769757f8"}
        for method, path in (("GET", "/api/exam-batches-solver-retry-candidates/batch_fixture"),
                             ("POST", "/api/exam-batches-solver-retries")):
            status, _, body = self.request(path, method, payload)
            self.assertEqual(status, 400)
            self.assertNotIn(b"SYNTHETIC-PRIVATE-ERROR", body)

    def test_continuous_grading_requires_local_authentication_and_exact_batch_selection(self):
        path, payload = "/api/exam-batches-grading-retries", {"batch_id": "batch_fixture"}
        for authenticated, headers, data in (
            (False, {}, payload), (True, {"Origin": "https://example.invalid"}, payload),
            (True, {}, {}), (True, {}, {**payload, "reset_attempts": True}),
        ):
            self.assertEqual(self.request(path, "POST", data, authenticated=authenticated, headers=headers)[0], 400)
        self.manager.enable_continuous_grading.assert_not_called()
        status, _, body = self.request(path, "POST", payload)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["grading_retry_policy"], "until_graded")
        self.manager.enable_continuous_grading.assert_called_once_with("batch_fixture")

    def test_batch_page_and_assets_are_explicitly_served(self):
        status, headers, body = self.request("/batch-results", authenticated=False)
        self.assertEqual(status, 200)
        self.assertIn(self.app.token.encode(), body)
        self.assertNotIn(b"__UI_TOKEN__", body)
        self.assertEqual(headers["cache-control"], "no-store")
        for path in ("/batch-results.js", "/batch-results.css"):
            self.assertEqual(self.request(path, authenticated=False)[0], 200)

    def test_batch_metadata_requires_local_authentication(self):
        for path in ("/api/exam-batches", "/api/exam-batches/batch_fixture"):
            self.assertEqual(self.request(path, authenticated=False)[0], 400)
        self.manager.list.assert_not_called()
        self.manager.get.assert_not_called()
        status, _, body = self.request("/api/exam-batches")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"batches": self.manager.list.return_value})
        self.assertEqual(self.request("/api/exam-batches/batch_fixture")[0], 200)
        self.manager.get.assert_called_once_with("batch_fixture")

    def test_batch_creation_and_resume_dispatch(self):
        payload = {"name": "Invented comparison", "exam_ids": ["exam_fixture"],
                   "models": ["synthetic-model"], "grader_model": "synthetic-grader"}
        self.assertEqual(self.request("/api/exam-batches", "POST", payload)[0], 200)
        self.manager.create.assert_called_once_with(payload)
        self.assertEqual(self.request("/api/exam-batches-resume", "POST", {"batch_id": "batch_fixture"})[0], 200)
        self.manager.resume.assert_called_once_with("batch_fixture")
        self.assertEqual(self.request("/api/exam-batches-resume", "POST", {"batch_id": "batch_fixture", "extra": 1})[0], 400)

    def test_batch_creation_cannot_be_called_cross_origin(self):
        for headers in ({"Origin": "https://example.invalid"}, {"Sec-Fetch-Site": "cross-site"}):
            self.assertEqual(self.request("/api/exam-batches", "POST", {}, headers=headers)[0], 400)
        self.manager.create.assert_not_called()

    def test_batch_creation_accepts_explicit_solution_policy_with_local_authentication(self):
        payload = {"name": "Invented official comparison", "exam_ids": ["exam_fixture"],
                   "models": ["synthetic-model"], "grader_model": "synthetic-grader",
                   "reference_policy": "solution_pdf"}
        self.assertEqual(self.request("/api/exam-batches", "POST", payload, authenticated=False)[0], 400)
        self.assertEqual(self.request("/api/exam-batches", "POST", payload,
                                      headers={"Origin": "https://example.invalid"})[0], 400)
        self.manager.create.assert_not_called()
        self.assertEqual(self.request("/api/exam-batches", "POST", payload)[0], 200)
        self.manager.create.assert_called_once_with(payload)

    def test_batch_creation_rejects_unknown_policy_and_extra_fields_before_dispatch(self):
        payload = {"name": "Invented official comparison", "exam_ids": ["exam_fixture"],
                   "models": ["synthetic-model"], "grader_model": "synthetic-grader"}
        for bad in ({**payload, "reference_policy": "unknown"},
                    {**payload, "reference_policy": {}},
                    {**payload, "reference_policy": "solution_pdf", "solutions": "unrequested"},
                    {"reference_policy": "solution_pdf"}):
            with self.subTest(payload=bad):
                self.assertEqual(self.request("/api/exam-batches", "POST", bad)[0], 400)
        self.manager.create.assert_not_called()

    def test_solution_upgrade_is_authenticated_and_rejects_extra_fields(self):
        payload = {"batch_id": "batch_fixture"}
        self.assertEqual(self.request("/api/exam-batches-solutions", "POST", payload, authenticated=False)[0], 400)
        self.manager.use_solution_pdfs.assert_not_called()
        self.assertEqual(self.request("/api/exam-batches-solutions", "POST", {**payload, "solution": "unrequested"})[0], 400)
        self.assertEqual(self.request("/api/exam-batches-solutions", "POST", payload)[0], 200)
        self.manager.use_solution_pdfs.assert_called_once_with("batch_fixture")

    def test_solver_recovery_requires_authentication_and_explicit_selection(self):
        path = "/api/exam-batches-solver-recovery"
        payload = {"batch_id": "batch_fixture", "item_ids": ["selected_entry"]}
        for authenticated, headers, data in (
            (False, {}, payload), (True, {"Origin": "https://example.invalid"}, payload),
            (True, {}, {"batch_id": "batch_fixture"}), (True, {}, {**payload, "reset_attempts": True}),
        ):
            self.assertEqual(self.request(path, "POST", data, authenticated=authenticated, headers=headers)[0], 400)
        self.manager.retry_unfinished_solving.assert_not_called()
        status, _, body = self.request(path, "POST", payload)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), self.manager.retry_unfinished_solving.return_value)
        self.manager.retry_unfinished_solving.assert_called_once_with(payload)

    def test_unfinished_grade_recovery_requires_authentication_and_explicit_selection(self):
        path = "/api/exam-batches-retry-unfinished"
        payload = {"batch_id": "batch_fixture", "item_ids": ["selected_entry"]}
        self.assertEqual(self.request(path, "POST", payload, authenticated=False)[0], 400)
        self.assertEqual(self.request(path, "POST", payload,
                                      headers={"Origin": "https://example.invalid"})[0], 400)
        self.assertEqual(self.request(path, "POST", {"batch_id": "batch_fixture"})[0], 400)
        self.assertEqual(self.request(path, "POST", {**payload, "reset_attempts": True})[0], 400)
        self.manager.retry_unfinished_grading.assert_not_called()
        status, _, body = self.request(path, "POST", payload)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), self.manager.retry_unfinished_grading.return_value)
        self.manager.retry_unfinished_grading.assert_called_once_with(payload)

    def test_failed_grade_recovery_requires_authentication_and_explicit_selection(self):
        path = "/api/exam-batches-retry-failed"
        payload = {"batch_id": "batch_fixture", "item_ids": ["selected_entry"]}
        self.assertEqual(self.request(path, "POST", payload, authenticated=False)[0], 400)
        self.assertEqual(self.request(path, "POST", payload,
                                      headers={"Origin": "https://example.invalid"})[0], 400)
        self.assertEqual(self.request(path, "POST", {"batch_id": "batch_fixture"})[0], 400)
        self.assertEqual(self.request(path, "POST", {**payload, "reset_attempts": True})[0], 400)
        self.manager.retry_failed_grading.assert_not_called()
        status, _, body = self.request(path, "POST", payload)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), self.manager.retry_failed_grading.return_value)
        self.manager.retry_failed_grading.assert_called_once_with(payload)
