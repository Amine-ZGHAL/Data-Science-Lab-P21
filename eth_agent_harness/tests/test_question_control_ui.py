"""Content-free runtime question actions, using synthetic jobs only."""
import json
from unittest.mock import patch

from eth_harness.question_controls import job_scope, question_scope
from eth_harness.ui_server import make_server
import test_ui as fixtures


class QuestionControlHTTPTests(fixtures.UITestCase):
    request = fixtures.UIHTTPTests.request

    def setUp(self):
        super().setUp()
        with patch("eth_harness.ui_server.LocalServer", fixtures.MemoryServer):
            self.server = make_server(self.root, port=0, demo_only=True)
        self.app = self.server.app
        self.job_id = "a" * 32
        self.app._jobs[self.job_id] = {"id": self.job_id, "status": "running", "kind": "exam"}
        self.app._active[self.job_id] = None

    def test_authenticated_stop_restart_preserves_job_and_reads_no_saved_content(self):
        with job_scope(self.app._question_controls, self.job_id), question_scope("md_1_q_2", "solving"), \
                patch.object(self.app.exam_store, "catalog", side_effect=AssertionError("No catalog read")), \
                patch.object(self.app.exam_store, "run", side_effect=AssertionError("No saved run read")):
            status, _, body = self.request("/api/status")
            data = json.loads(body)
            self.assertEqual(status, 200)
            self.assertTrue(data["can_control_questions"])
            control = data["active_jobs"][0]["question_controls"][0]
            payload = {"job_id": self.job_id, "control_id": control["control_id"],
                       "action": "stop", "revision": control["revision"]}
            status, _, body = self.request("/api/question-control", "POST", payload)
            self.assertEqual(status, 200, body)
            stopped = json.loads(body)["question_controls"][0]
            self.assertEqual(stopped["state"], "stopped")
            self.assertEqual(self.request("/api/question-control", "POST", payload)[0], 400)
            status, _, body = self.request("/api/question-control", "POST", {
                **payload, "action": "restart", "revision": stopped["revision"]})
            self.assertEqual(status, 200, body)
            self.assertEqual(json.loads(body)["question_controls"][0]["manual_restarts"], 1)
            self.assertTrue(self.app.status()["busy"])
            self.assertEqual(self.app.job(self.job_id)["status"], "running")
        self.assertEqual(self.app.job(self.job_id)["question_controls"], [])

    def test_authentication_origin_and_exact_envelope_guard_actions(self):
        payload = {"job_id": self.job_id, "control_id": "b" * 32, "action": "stop", "revision": 0}
        with patch.object(self.app._question_controls, "action") as action:
            self.assertEqual(self.request("/api/question-control", "POST", payload, authenticated=False)[0], 400)
            self.assertEqual(self.request("/api/question-control", "POST", payload,
                                          headers={"Origin": "https://untrusted.example"})[0], 400)
            for invalid in ([], {}, {**payload, "all": True}, {**payload, "revision": True},
                            {**payload, "revision": -1}, {**payload, "job_id": "../x"},
                            {**payload, "control_id": []}, {**payload, "action": "kill-server"}):
                with self.subTest(invalid=invalid):
                    self.assertEqual(self.request("/api/question-control", "POST", invalid)[0], 400)
            action.assert_not_called()

    def test_finished_job_rejected_without_mutation(self):
        self.app._active.clear()
        with patch.object(self.app._question_controls, "action") as action:
            self.assertEqual(self.request("/api/question-control", "POST", {
                "job_id": self.job_id, "control_id": "b" * 32, "action": "restart", "revision": 0})[0], 400)
        action.assert_not_called()

    def test_accept_received_requires_an_authenticated_request_scoped_action(self):
        payload = {"job_id": self.job_id, "control_id": "b" * 32, "action": "accept_received",
                   "request_id": "c" * 32, "revision": 1}
        with patch.object(self.app._question_controls, "action") as action:
            for invalid in ({k: v for k, v in payload.items() if k != "request_id"},
                            {**payload, "request_id": "untrusted/path"}, {**payload, "action": "stop"}):
                self.assertEqual(self.request("/api/question-control", "POST", invalid)[0], 400)
            self.assertEqual(self.request("/api/question-control", "POST", payload, authenticated=False)[0], 400)
            action.assert_not_called()
            self.assertEqual(self.request("/api/question-control", "POST", payload)[0], 200)
            action.assert_called_once()
            args, kwargs = action.call_args
            self.assertEqual(args[:4], (self.job_id, payload["control_id"], "accept_received", 1))
            self.assertEqual(args[4] if len(args) == 5 else kwargs["request_id"], payload["request_id"])

    def test_unexpected_exception_returns_no_private_diagnostic(self):
        with patch.object(self.app._question_controls, "action", side_effect=RuntimeError("invented-private-sentinel")):
            status, _, body = self.request("/api/question-control", "POST", {
                "job_id": self.job_id, "control_id": "b" * 32, "action": "stop", "revision": 0})
        self.assertEqual(status, 400)
        self.assertNotIn(b"invented-private-sentinel", body)

    def test_question_assets_are_explicit_and_both_pages_load_controls(self):
        status, headers, body = self.request("/question-controls.js", authenticated=False)
        self.assertEqual(status, 200)
        self.assertIn("javascript", headers["content-type"])
        self.assertIn(b"/api/question-control", body)
        for path in ("/", "/batch-results"):
            status, _, body = self.request(path, authenticated=False)
            self.assertEqual(status, 200)
            self.assertIn(b'src="/question-controls.js"', body)

    def test_worker_scope_does_not_escape_after_job_completes(self):
        def worker(job_id):
            with question_scope("synthetic_question", "solving"):
                self.assertEqual(len(self.app.job(job_id)["question_controls"]), 1)
            return "synthetic-run"
        completed = self.finish(self.app, self.app._start(worker, kind="exam"))
        self.assertEqual(completed["question_controls"], [])
