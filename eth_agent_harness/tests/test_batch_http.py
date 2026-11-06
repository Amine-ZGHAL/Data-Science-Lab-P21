"""Batch result routes use the same local-only session boundary as exams."""
import json
from unittest.mock import Mock

from test_ui import UIHTTPTests


class BatchHTTPTests(UIHTTPTests):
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
