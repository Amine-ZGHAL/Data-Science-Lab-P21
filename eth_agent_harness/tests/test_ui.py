"""Synthetic UI workflows and actual HTTP handler checks; no provider access."""
from copy import deepcopy
from email.message import Message
import base64
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from eth_harness.__main__ import DemoClient, dispatch, parser
from eth_harness.client import Completion
from eth_harness.experiment import run_experiment
from eth_harness.storage import HarnessError, load_questions
from eth_harness.ui_server import UIApp, make_server, serve
from test_request_limiter import auto_advance_limiter


SOURCE = Path(__file__).resolve().parents[1]
PNG = b"\x89PNG\r\n\x1a\nsynthetic-image-fixture"
IMAGE = "data:image/png;base64," + base64.b64encode(PNG).decode()
QUESTION = "Invented question: mass 12 kg, acceleration 3 m/s^2. Find force in N."


class RecordingClient(DemoClient):
    model = "synthetic-ui-solver"

    def __init__(self):
        self.calls = []

    def complete(self, messages, max_tokens):
        self.calls.append(deepcopy(messages))
        return super().complete(messages, max_tokens)


class RecordingGrader(RecordingClient):
    model = "synthetic-ui-grader"

    def complete(self, messages, max_tokens):
        self.calls.append(deepcopy(messages))
        response = {"scores": [{"criterion_id": "law", "points": 1, "reason": "Synthetic correct law."}],
                    "review_required": False, "review_reason": ""}
        return Completion(json.dumps(response), 10, 5, "stop")


class UITestCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.app = UIApp(self.root)
        self.app._request_limiter = auto_advance_limiter()
        for target in ("eth_harness.__main__.load_env", "eth_harness.storage.load_env",
                       "eth_harness.client.http.client.HTTPSConnection"):
            guard = patch(target, side_effect=AssertionError("No credentials or provider access in UI tests"))
            guard.start()
            self.addCleanup(guard.stop)

    def finish(self, app, started, status="done"):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            job = app.job(started["job_id"])
            if job["status"] != "running":
                self.assertEqual(job["status"], status, job)
                return job
            time.sleep(0.005)
        self.fail("Synthetic UI job did not finish within five seconds")

    def demo(self, app=None):
        app = app or self.app
        return self.finish(app, app.start_demo())["run_id"]

    def payload(self, **changes):
        value = {"question": QUESTION, "mode": "baseline", "model": "invented-model", "budget": 1024,
                 "vision": False, "images": []}
        value.update(changes)
        return value


class UIWorkflowTests(UITestCase):
    def test_startup_state_and_demo_never_read_credentials_or_connect(self):
        (self.root / ".env").write_text("invalid synthetic credentials: never read this file")
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("Demo is offline")):
            self.assertEqual(self.app.legacy_state()["runs"], [])
            identifier = self.demo()
            detail = self.app.detail(identifier)
            self.assertEqual(detail["manifest"]["kind"], "synthetic_offline")
            self.assertEqual(len(detail["records"]), 1)
            self.assertEqual(detail["manifest"]["modes"], ["baseline"])
            paired = detail["evaluations"][0]["report"]["summary"]["paired"]
            self.assertIsNone(paired)
            self.assertEqual(self.app.legacy_state()["runs"][0]["id"], identifier)
            self.assertNotIn("invalid synthetic credentials", json.dumps(detail))

    def test_reference_bearing_solver_payload_is_rejected_before_any_work(self):
        for field in ("solution", "reference_answer", "rubric", "numeric", "api_key"):
            with self.subTest(field=field), self.assertRaises(HarnessError):
                self.app.start_run(self.payload(**{field: "SYNTHETIC-REFERENCE-SENTINEL"}))
        self.assertFalse((self.root / "private").exists())
        self.assertFalse(self.app.state()["busy"])

    def test_live_baseline_preserves_figures_and_has_no_references(self):
        client = RecordingClient()
        with patch("eth_harness.__main__.make_client", return_value=client) as make, \
                patch("eth_harness.ui_server.load_answers", side_effect=AssertionError("The solver cannot load grading data")):
            job = self.finish(self.app, self.app.start_run(self.payload(images=[{"data": IMAGE}], vision=True)))
        make.assert_called_once_with(self.root, "solver", model="invented-model")
        self.assertEqual(len(client.calls), 1)
        for call in client.calls:
            text = json.dumps(call)
            self.assertIn(IMAGE, text)
            self.assertNotIn(str(self.root), text)
            self.assertNotIn('"reference_answer":', text)
            self.assertNotIn('"rubric":', text)
        detail = self.app.detail(job["run_id"])
        self.assertEqual(detail["question"], QUESTION)
        self.assertEqual(detail["images"], [IMAGE])
        self.assertEqual(detail["evaluations"], [])
        self.assertEqual([r["status"] for r in detail["records"]], ["ok"])
        self.assertEqual(detail["manifest"]["modes"], ["baseline"])

    def test_placeholder_modes_rejected_before_credentials_jobs_or_output(self):
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("No credentials")):
            for mode in ("harness", "both"):
                with self.subTest(mode=mode), self.assertRaisesRegex(HarnessError, "placeholders"):
                    self.app.start_run(self.payload(mode=mode))
        self.assertFalse(self.app.state()["busy"])
        self.assertFalse((self.root / "private").exists())
        self.assertFalse((self.root / "results").exists())

    def test_rubric_grading_is_separate_and_uses_grader_only(self):
        client, grader = RecordingClient(), RecordingGrader()
        with patch("eth_harness.__main__.make_client", return_value=client):
            identifier = self.finish(self.app, self.app.start_run(self.payload()))["run_id"]
        solver_calls = deepcopy(client.calls)
        payload = {"run_id": identifier, "method": "rubric", "reference_answer": "SYNTHETIC-OFFICIAL-REFERENCE",
                   "rubric": [{"id": "law", "description": "SYNTHETIC-GRADING-CRITERION", "max_points": 1}],
                   "grader_model": "invented-grader", "vision": False}
        with patch("eth_harness.__main__.make_client", return_value=grader) as make:
            self.finish(self.app, self.app.start_grade(payload))
        make.assert_called_once_with(self.root, "grader", model="invented-grader")
        self.assertEqual(client.calls, solver_calls)
        self.assertEqual(len(grader.calls), 1)
        for sentinel in ("SYNTHETIC-OFFICIAL-REFERENCE", "SYNTHETIC-GRADING-CRITERION"):
            self.assertNotIn(sentinel, json.dumps(solver_calls))
            self.assertIn(sentinel, json.dumps(grader.calls))
        self.assertEqual(len(self.app.detail(identifier)["evaluations"]), 1)
        question_file = next((self.root / "private/ui").glob("*/questions.jsonl"))
        self.assertNotIn("SYNTHETIC-OFFICIAL-REFERENCE", question_file.read_text())

    def test_demo_only_forbids_live_models_rubrics_and_live_history(self):
        app = UIApp(self.root, demo_only=True)
        identifier = self.demo(app)
        with self.assertRaises(HarnessError):
            app.start_run(self.payload())
        with self.assertRaises(HarnessError):
            app.models()
        with self.assertRaises(HarnessError):
            app.start_grade({"run_id": identifier, "method": "rubric"})
        with patch("eth_harness.__main__.make_client", return_value=RecordingClient()):
            live = self.finish(self.app, self.app.start_run(self.payload()))["run_id"]
        self.assertNotIn(live, [r["id"] for r in app.legacy_state()["runs"]])
        with self.assertRaises(HarnessError):
            app.detail(live)

    def test_numeric_grading_is_local_and_does_not_replace_previous_evaluation(self):
        app = UIApp(self.root, demo_only=True)
        identifier = self.demo(app)
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("Numeric grading stays local")):
            self.finish(app, app.start_grade({"run_id": identifier, "method": "numeric",
                                             "numeric": {"value": 37, "unit": "N", "atol": 0, "rtol": 0}}))
        evaluations = app.detail(identifier)["evaluations"]
        self.assertEqual(len(evaluations), 2)
        scores = [e["report"]["summary"]["modes"]["baseline"]["micro_point_percent"] for e in evaluations]
        self.assertEqual(sorted(scores), [0, 100])

    def test_concurrent_capacity_rejection_and_failure_messages_are_safe(self):
        entered, release = threading.Event(), threading.Event()

        def worker(_):
            entered.set()
            release.wait(3)
            raise ValueError("SYNTHETIC-PRIVATE-ERROR")

        started = [self.app._start(worker) for _ in range(4)]
        self.assertTrue(entered.wait(1))
        try:
            self.assertTrue(self.app.state()["busy"])
            with self.assertRaisesRegex(HarnessError, "already running"):
                self.app.start_demo()
        finally:
            release.set()
        for pending in started:
            job = self.finish(self.app, pending, status="failed")
            self.assertNotIn("SYNTHETIC-PRIVATE-ERROR", json.dumps(job))
        self.assertFalse(self.app.state()["busy"])
        self.demo()

    def test_explicit_model_discovery_has_no_inference(self):
        client = RecordingClient()
        with patch.object(client, "list_models", create=True, return_value=["synthetic-model"]), \
                patch("eth_harness.__main__.make_client", return_value=client) as make:
            self.assertEqual(self.app.models(), {"models": ["synthetic-model"]})
        make.assert_called_once_with(self.root, "solver", model="model-list-only")
        self.assertEqual(client.calls, [])

    def test_invalid_figures_and_nonvision_model_rejected_before_work(self):
        invalid = ["https://example.invalid/figure.png", "data:image/svg+xml;base64,AAAA",
                   "data:image/png;base64,bm90LWEtcG5n", "data:image/png;base64,="]
        for image in invalid:
            with self.subTest(image=image), self.assertRaises(HarnessError):
                self.app.start_run(self.payload(images=[{"data": image}], vision=True))
        with self.assertRaises(HarnessError):
            self.app.start_run(self.payload(images=[{"data": IMAGE}]))
        self.assertFalse((self.root / "private").exists())

    def test_cli_history_opens_but_batch_grading_stays_in_cli(self):
        examples = self.root / "examples"
        shutil.copytree(SOURCE / "examples", examples)
        questions = load_questions(examples / "questions.jsonl", examples)
        run_experiment(DemoClient(), questions, self.root / "results/cli-run", ["baseline", "harness"], 1024,
                       "synthetic_offline")
        detail = self.app.detail("cli-run")
        self.assertEqual(len(detail["records"]), 2)
        self.assertFalse(detail["can_grade"])
        self.assertEqual(self.app.legacy_state()["runs"][0]["id"], "cli-run")
        with self.assertRaisesRegex(HarnessError, "command-line"):
            self.app.start_grade({"run_id": "cli-run", "method": "numeric"})

    def test_private_outputs_are_ignored_and_have_restrictive_file_permissions(self):
        self.demo()
        files = [p for area in (self.root / "private", self.root / "results") for p in area.rglob("*") if p.is_file()]
        self.assertTrue(files)
        for file in files:
            self.assertEqual(file.stat().st_mode & 0o077, 0)
        shutil.copy(SOURCE / ".gitignore", self.root)
        subprocess.run(["git", "init", "-q", str(self.root)], check=True, capture_output=True)
        checked = subprocess.run(["git", "check-ignore", "--stdin"], input="\n".join(str(p.relative_to(self.root)) for p in files),
                                 cwd=self.root, text=True, capture_output=True, check=True)
        self.assertEqual(len(checked.stdout.splitlines()), len(files))

    def test_new_questions_do_not_include_previous_dialogue(self):
        client = RecordingClient()
        with patch("eth_harness.__main__.make_client", return_value=client):
            self.finish(self.app, self.app.start_run(self.payload(question="SYNTHETIC-FIRST-QUESTION", mode="baseline")))
            self.finish(self.app, self.app.start_run(self.payload(question="SYNTHETIC-SECOND-QUESTION", mode="baseline")))
        self.assertEqual(len(client.calls), 2)
        self.assertNotIn("SYNTHETIC-FIRST-QUESTION", json.dumps(client.calls[1]))
        self.assertIn("SYNTHETIC-SECOND-QUESTION", json.dumps(client.calls[1]))
        self.assertEqual([message["role"] for message in client.calls[1]], ["system", "user"])

    def test_web_asset_allowlist_does_not_admit_data_or_unreviewed_files(self):
        spec = importlib.util.spec_from_file_location("ui_commit_guard", SOURCE / "scripts/check_staged.py")
        guard = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(guard)
        for filename in ("index.html", "app.js", "style.css", "question-controls.js"):
            self.assertTrue(guard.allowed("eth_harness/web/" + filename))
        for filename in ("test_python_ui.js", "test_question_controls_web.js", "test_retry_model_override_web.js",
                         "test_shared_diagram_web.js", "test_grouped_scoring_web.js"):
            self.assertTrue(guard.allowed("tests/" + filename))
        self.assertFalse(guard.allowed("tests/other.js"))
        for filename in ("questions.jsonl", "answers.jsonl", ".env", "results.json", "other.js", "nested/app.js"):
            self.assertFalse(guard.allowed("eth_harness/web/" + filename))

    def test_ui_cli_startup_is_lazy_and_validates_port(self):
        with patch("eth_harness.ui_server.serve") as server:
            dispatch(parser().parse_args(["ui", "--demo-only", "--port", "8766"]), self.root)
            server.assert_called_once_with(self.root, port=8766, demo_only=True, exam_output=None)
        for port in (0, 1023, 65536):
            with self.subTest(port=port), self.assertRaises(HarnessError):
                dispatch(parser().parse_args(["ui", "--port", str(port)]), self.root)
        with self.assertRaises(HarnessError):
            serve(self.root, port=0)


class MemoryServer:
    """Capture the production Handler without needing a sandbox socket bind."""
    def __init__(self, address, handler):
        if address[0] != "127.0.0.1":
            raise AssertionError("The UI must bind only to loopback")
        self.server_port = address[1] or 8765
        self.handler = handler


class UIHTTPTests(UITestCase):
    def setUp(self):
        super().setUp()
        with patch("eth_harness.ui_server.LocalServer", MemoryServer):
            self.server = make_server(self.root, port=0, demo_only=True)
        self.app = self.server.app
        self.app._request_limiter = auto_advance_limiter()

    def request(self, path, method="GET", payload=None, headers=None, authenticated=True, body=None):
        handler = self.server.handler.__new__(self.server.handler)
        handler.server = self.server
        handler.path = path
        handler.command = method
        handler.request_version = "HTTP/1.1"
        handler.requestline = method + " " + path + " HTTP/1.1"
        handler.headers = Message()
        base = {"Host": "127.0.0.1:8765"}
        if authenticated:
            base["X-UI-Token"] = self.app.token
        if body is None:
            body = json.dumps(payload if payload is not None else {}).encode()
        if method == "POST":
            base.update({"Content-Type": "application/json", "Content-Length": str(len(body))})
        base.update(headers or {})
        for key, value in base.items():
            handler.headers[key] = value
        handler.rfile, handler.wfile = io.BytesIO(body), io.BytesIO()
        getattr(handler, "do_" + method)()
        head, data = handler.wfile.getvalue().split(b"\r\n\r\n", 1)
        lines = head.decode().split("\r\n")
        status = int(lines[0].split()[1])
        response_headers = {line.split(":", 1)[0].lower(): line.split(":", 1)[1].strip() for line in lines[1:]}
        return status, response_headers, data

    def test_index_injects_session_token_and_security_headers(self):
        status, headers, body = self.request("/", authenticated=False)
        self.assertEqual(status, 200)
        self.assertIn(self.app.token.encode(), body)
        self.assertNotIn(b"__UI_TOKEN__", body)
        self.assertEqual(headers["cache-control"], "no-store")
        self.assertEqual(headers["x-content-type-options"], "nosniff")
        self.assertIn("frame-ancestors 'none'", headers["content-security-policy"])
        self.assertNotIn("access-control-allow-origin", headers)

    def test_api_requires_session_token_for_read_and_write(self):
        for method, path in (("GET", "/api/state"), ("POST", "/api/demo")):
            for headers in ({}, {"X-UI-Token": "wrong-token"}):
                with self.subTest(method=method, headers=headers):
                    status, _, body = self.request(path, method, headers=headers, authenticated=False)
                    self.assertEqual(status, 400)
                    self.assertNotIn(self.app.token.encode(), body)
        self.assertEqual(self.request("/api/state")[0], 200)

    def test_host_origin_and_fetch_site_checks_reject_cross_site(self):
        invalid = [{"Host": "attacker.invalid:8765"}, {"Host": "localhost:8765"},
                   {"Origin": "https://attacker.invalid"}, {"Origin": "null"},
                   {"Sec-Fetch-Site": "cross-site"}]
        for headers in invalid:
            for method, path in (("GET", "/"), ("POST", "/api/demo")):
                with self.subTest(headers=headers, method=method):
                    self.assertEqual(self.request(path, method, headers=headers)[0], 400)
        self.assertEqual(self.request("/api/state", headers={"Origin": "http://127.0.0.1:8765"})[0], 200)

    def test_routes_never_serve_arbitrary_files_or_query_strings(self):
        (self.root / ".env").write_text("SYNTHETIC-PRIVATE-FILE")
        for path in ("/.env", "/../.env", "/%2e%2e/.env", "/private/questions.jsonl", "/api/runs/../../.env",
                     "/app.js?anything=1", "http://attacker.invalid/", "//attacker.invalid/.env"):
            with self.subTest(path=path):
                status, _, body = self.request(path)
                self.assertGreaterEqual(status, 400)
                self.assertNotIn(b"SYNTHETIC-PRIVATE-FILE", body)

    def test_post_body_protocol_and_duplicate_json_are_rejected(self):
        cases = [({"Content-Type": "text/plain"}, b"{}"), ({"Content-Length": "0"}, b"{}"),
                 ({"Content-Length": "-1"}, b"{}"), ({"Transfer-Encoding": "chunked"}, b"{}"),
                 ({"Content-Encoding": "gzip"}, b"{}"), ({"Content-Length": "20"}, b"{}"),
                 ({}, b'{"question":1,"question":2}'), ({}, b'{"number":NaN}')]
        for headers, body in cases:
            with self.subTest(headers=headers, body=body):
                self.assertEqual(self.request("/api/demo", "POST", headers=headers, body=body)[0], 400)

    def test_question_payload_can_exceed_former_twenty_four_mib_body_limit(self):
        payload = self.payload(question="Synthetic question. " * (24 * 1024 * 1024 // 20 + 1))
        body = json.dumps(payload).encode()
        self.assertGreater(len(body), 24 * 1024 * 1024)
        with patch.object(self.app, "start_run", return_value={"job_id": "synthetic-job"}) as start:
            status, _, response = self.request("/api/run", "POST", body=body)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(response), {"job_id": "synthetic-job"})
        start.assert_called_once_with(payload)

    def test_http_demo_job_detail_and_xss_remain_json_data(self):
        status, _, body = self.request("/api/demo", "POST")
        self.assertEqual(status, 200)
        started = json.loads(body)
        identifier = self.finish(self.app, started)["run_id"]
        status, _, body = self.request("/api/jobs/" + started["job_id"])
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["status"], "done")
        injected = "<script>syntheticAttack()</script><img src=x onerror=syntheticAttack()>"
        self.server.app.demo_only = False
        with patch("eth_harness.__main__.make_client", return_value=RecordingClient()):
            identifier = self.finish(self.app, self.app.start_run(self.payload(question=injected)))["run_id"]
        status, headers, body = self.request("/api/runs/" + identifier)
        self.assertEqual(status, 200)
        self.assertEqual(headers["content-type"], "application/json; charset=utf-8")
        self.assertEqual(json.loads(body)["question"], injected)
        self.assertEqual(headers["x-content-type-options"], "nosniff")


if __name__ == "__main__":
    unittest.main()
