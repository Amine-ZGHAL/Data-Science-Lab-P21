"""Real loopback HTTP checks with invented PDFs and offline scripted clients."""

import base64
import builtins
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import http.client
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from PIL import Image

from eth_harness.exams import ExamStore
from eth_harness.pdf_pages import PdfLibrary
from eth_harness.ui_server import make_server
from test_pdf_pages import invented_pdf
from test_pdf_runs import LabelledClient
from test_question_solver import FakeClient, completed
from test_request_limiter import auto_advance_limiter


def answers(problem, parts):
    return {"answers": [{"id": problem + part, "problem": problem, "subproblem": part,
                         "answer": "Invented answer for " + problem + part, "selected_option": None}
                        for part in parts]}


def urls(messages):
    return [part["image_url"]["url"] for message in messages
            if isinstance(message["content"], list) for part in message["content"]
            if part["type"] == "image_url"]


class PdfHTTPTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root = self.base / "app"
        self.root.mkdir()
        self.folder = self.base / "invented-pdfs"
        self.folder.mkdir()
        self.exam = self.folder / "Invented exam.pdf"
        self.solution = self.folder / "Invented solutions.pdf"
        self.exam_bytes = invented_pdf(self.exam, count=3, annotation=True)
        invented_pdf(self.solution, count=4)
        self.guards = ExitStack()
        self.addCleanup(self.guards.close)
        for target in ("eth_harness.__main__.load_env", "eth_harness.storage.load_env",
                       "eth_harness.client.http.client.HTTPSConnection"):
            self.guards.enter_context(patch(target, side_effect=AssertionError("No credentials or external provider in HTTP tests")))
        self.factory = self.guards.enter_context(patch("eth_harness.__main__.make_client",
                                                      side_effect=AssertionError("No credential loading")))
        with patch.object(PdfLibrary, "_directory", side_effect=AssertionError("Startup PDF scan")), \
                patch.object(ExamStore, "_sources", side_effect=AssertionError("Startup extractor scan")):
            self.server = self.new_server()

    def new_server(self, *, configured=False):
        server = make_server(self.root, port=0, exam_output=self.base / "absent-extractor",
                             pdf_folder=self.folder if configured else None)
        server.app._request_limiter = auto_advance_limiter()
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
        thread.start()
        def close():
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
        self.addCleanup(close)
        return server

    def request(self, path, method="GET", payload=None, *, headers=None, authenticated=True,
                body=None, server=None):
        server = server or self.server
        request_headers = {"Host": f"127.0.0.1:{server.server_port}"}
        if authenticated:
            request_headers["X-UI-Token"] = server.app.token
        if method == "POST":
            request_headers["Content-Type"] = "application/json"
            if body is None:
                body = json.dumps(payload if payload is not None else {}).encode()
        request_headers.update(headers or {})
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            connection.request(method, path, body=body, headers=request_headers)
            response = connection.getresponse()
            data = response.read()
            return response.status, dict(response.getheaders()), json.loads(data) if data else None
        finally:
            connection.close()

    def configure(self):
        status, _, state = self.request("/api/pdf-folder", "POST", {"folder": str(self.folder)})
        self.assertEqual(status, 200, state)
        entries = {item["filename"]: item["id"] for item in state["documents"]}
        return {"document_id": entries[self.exam.name], "solution_document_id": entries[self.solution.name],
                "batches": [{"id": "problem_1", "label": "Problem 1", "pages": [2, 1], "solution_pages": [4]},
                            {"id": "problem_2", "label": "Problem 2", "pages": [3], "solution_pages": [4]}]}

    def finish(self, started, *, expected="done"):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            status, _, job = self.request("/api/jobs/" + started["job_id"])
            self.assertEqual(status, 200, job)
            if job["status"] != "running":
                self.assertEqual(job["status"], expected, job)
                return job
            time.sleep(.005)
        self.fail("Synthetic HTTP PDF job did not finish")

    def test_unconfigured_startup_and_status_do_not_scan_sources(self):
        self.assertIsNone(self.server.app.pdf_library.root)
        with patch.object(PdfLibrary, "_directory", side_effect=AssertionError("PDF discovery")), \
                patch.object(ExamStore, "_sources", side_effect=AssertionError("Extractor discovery")):
            status, _, data = self.request("/api/pdf-library")
            self.assertEqual((status, data), (200, {"folder": "", "documents": []}))
            self.assertEqual(self.request("/api/status")[0], 200)
        self.factory.assert_not_called()

    def test_all_pdf_routes_require_token_and_reject_other_origins_before_dispatch(self):
        routes = [("GET", "/api/pdf-library"), ("GET", "/api/pdf-documents/pdf_" + "a" * 32),
                  ("POST", "/api/pdf-folder"), ("POST", "/api/pdf-preview"),
                  ("POST", "/api/pdf-plan"), ("POST", "/api/pdf-run")]
        methods = ("pdf_state", "pdf_document", "set_pdf_folder", "pdf_preview", "save_pdf_plan", "start_pdf_run")
        with ExitStack() as stack:
            calls = [stack.enter_context(patch.object(self.server.app, method,
                      side_effect=AssertionError("Dispatch before authorization"))) for method in methods]
            for method, route in routes:
                for kwargs in ({"authenticated": False}, {"headers": {"X-UI-Token": "incorrect"}},
                               {"headers": {"Origin": "https://foreign.example"}},
                               {"headers": {"Sec-Fetch-Site": "cross-site"}},
                               {"headers": {"Host": "foreign.example"}}):
                    with self.subTest(route=route, kwargs=kwargs):
                        self.assertEqual(self.request(route, method, **kwargs)[0], 400)
            for call in calls:
                call.assert_not_called()
        self.factory.assert_not_called()

    def test_folder_and_catalog_return_names_without_reading_pdf_content(self):
        with patch.object(PdfLibrary, "_read", side_effect=AssertionError("Catalog read PDF bytes")):
            self.configure()
            status, headers, data = self.request("/api/pdf-library", headers={
                "Origin": f"http://127.0.0.1:{self.server.server_port}"})
        self.assertEqual(status, 200)
        self.assertEqual(data["folder"], str(self.folder))
        self.assertEqual([item["filename"] for item in data["documents"]], [self.exam.name, self.solution.name])
        self.assertTrue(all(set(item) == {"id", "filename", "title"} for item in data["documents"]))
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(headers["Cross-Origin-Resource-Policy"], "same-origin")
        self.assertNotIn("UNREQUESTED_INTERNAL_METADATA", json.dumps(data))
        self.factory.assert_not_called()

    def test_document_metadata_and_preview_render_exact_requested_pages(self):
        plan = self.configure()
        status, _, document = self.request("/api/pdf-documents/" + plan["document_id"])
        self.assertEqual(status, 200, document)
        self.assertEqual(document["page_count"], 3)
        self.assertEqual(document["sha256"], hashlib.sha256(self.exam_bytes).hexdigest())
        self.assertIsNone(document["plan"])
        with patch.object(ExamStore, "_sources", side_effect=AssertionError("Extractor dependency")):
            status, headers, preview = self.request("/api/pdf-preview", "POST", {
                "document_id": plan["document_id"], "pages": [3, 1]})
        self.assertEqual(status, 200, preview)
        self.assertEqual(headers["Content-Type"], "application/json; charset=utf-8")
        self.assertEqual([item["path"].rsplit("/", 1)[-1] for item in preview["images"]],
                         ["page_0003.png", "page_0001.png"])
        for item, expected in zip(preview["images"], [(240, 200), (200, 160)]):
            raw = base64.b64decode(item["data_url"].split(",", 1)[1])
            self.assertEqual(hashlib.sha256(raw).hexdigest(), item["sha256"])
            with Image.open(io.BytesIO(raw)) as image:
                self.assertEqual(image.size, expected)
        self.factory.assert_not_called()

    def test_saved_plan_reloads_through_new_server_and_warns_if_exam_changed(self):
        plan = self.configure()
        self.assertEqual(self.request("/api/pdf-plan", "POST", plan)[2], {"plan": plan})
        reopened = self.new_server(configured=True)
        status, _, document = self.request("/api/pdf-documents/" + plan["document_id"], server=reopened)
        self.assertEqual(status, 200, document)
        self.assertEqual(document["plan"], plan)
        self.assertEqual(document["warnings"], [])
        invented_pdf(self.exam, count=2)
        status, _, changed = self.request("/api/pdf-documents/" + plan["document_id"], server=reopened)
        self.assertEqual(status, 200, changed)
        self.assertEqual(changed["plan"], plan)
        self.assertTrue(changed["warnings"])
        self.factory.assert_not_called()

    def test_pdf_run_returns_job_run_exam_ids_and_separate_answers_without_ocr(self):
        plan = self.configure()
        client = LabelledClient({"Problem 1": completed(answers("1", ("a", "b"))),
                                 "Problem 2": completed(answers("2", ("",)))})
        client.model = "invented-vision-model"
        original_import = builtins.__import__
        def no_extractor(name, *args, **kwargs):
            if name.split(".", 1)[0] in {"paddle", "paddleocr", "paddlex", "pdf_text_extractor", "extract_paddle", "structuring"}:
                raise AssertionError("OCR/extractor dependency")
            return original_import(name, *args, **kwargs)
        with patch("eth_harness.__main__.make_client", return_value=client) as factory, \
                patch.object(ExamStore, "_sources", side_effect=AssertionError("Extractor discovery")), \
                patch("builtins.__import__", side_effect=no_extractor):
            status, _, started = self.request("/api/pdf-run", "POST", {**plan, "model": client.model})
            self.assertEqual(status, 200, started)
            self.assertEqual(set(started), {"job_id"})
            job = self.finish(started)
            status, _, run = self.request("/api/exam-runs/" + job["run_id"])
        factory.assert_called_once_with(self.root, "solver", model=client.model)
        self.assertEqual(status, 200, run)
        self.assertRegex(job["run_id"], r"^run_[a-f0-9]{32}$")
        self.assertRegex(job["exam_id"], r"^exam_[a-f0-9]{32}$")
        self.assertEqual(run["exam_id"], job["exam_id"])
        self.assertEqual(run["status"], "ok")
        self.assertEqual(run["solver_concurrency"], 2)
        self.assertEqual([answer["subproblem"] for answer in run["answers"]], ["a", "b", ""])
        self.assertEqual(len(client.calls), 2)
        batches_by_label = {batch["label"]: batch for batch in plan["batches"]}
        for messages, budget in client.calls:
            batch = batches_by_label[json.loads(messages[1]["content"][0]["text"])["page_group"]]
            self.assertIsNone(budget)
            self.assertEqual(urls(messages), [item["data_url"] for item in run["pdf_batch_images"][batch["id"]]])
            for image in run["pdf_solution_images"][batch["id"]]:
                self.assertNotIn(image["data_url"], repr(messages))
            self.assertNotIn(self.solution.name, repr(messages))
        self.assertFalse(self.request("/api/status")[2]["busy"])

    def test_reasoning_effort_is_forwarded_only_when_explicit(self):
        plan = self.configure()
        plan["batches"] = plan["batches"][:1]
        client = FakeClient(completed(answers("1", ("a",))))
        client.model = "CSCS-Inference/zai-org/GLM-5.3"
        client.reasoning_effort = "low"
        with patch("eth_harness.__main__.make_client", return_value=client) as factory:
            status, _, started = self.request("/api/pdf-run", "POST", {**plan, "model": client.model, "reasoning_effort": "low"})
            self.assertEqual(status, 200, started)
            job = self.finish(started)
        factory.assert_called_once_with(self.root, "solver", model=client.model, reasoning_effort="low")
        self.assertEqual(self.request("/api/exam-runs/" + job["run_id"])[2]["reasoning_effort"], "low")

    def test_bad_previews_document_ids_and_routes_are_rejected_without_credentials(self):
        plan = self.configure()
        for pages in ([], [0], [True], [1, 1], [4], list(range(1, 10)), "1"):
            with self.subTest(pages=pages):
                self.assertEqual(self.request("/api/pdf-preview", "POST", {"document_id": plan["document_id"], "pages": pages})[0], 400)
        for identifier in ("../.env", "pdf_invalid", "pdf_" + "0" * 32):
            with self.subTest(identifier=identifier):
                self.assertEqual(self.request("/api/pdf-documents/" + identifier)[0], 400)
                self.assertEqual(self.request("/api/pdf-preview", "POST", {"document_id": identifier, "pages": [1]})[0], 400)
        self.assertEqual(self.request("/api/pdf-library?extra=1")[0], 400)
        self.assertEqual(self.request("/api/pdf-missing")[0], 404)
        self.assertEqual(self.request("/api/pdf-run?extra=1", "POST", {**plan, "model": "invented"})[0], 400)
        self.assertEqual(self.request("/api/pdf-missing", "POST")[0], 400)
        self.factory.assert_not_called()

    def test_invalid_plans_and_out_of_range_jobs_fail_before_credentials(self):
        plan = self.configure()
        invalid = []
        for pages in ([], [True], [0], [1, 1], list(range(1, 10))):
            value = deepcopy(plan)
            value["batches"][0]["pages"] = pages
            invalid.append(value)
        value = deepcopy(plan)
        value["solution_document_id"] = None
        invalid.append(value)
        value = deepcopy(plan)
        value["document_id"] = "../.env"
        invalid.append(value)
        for value in invalid:
            with self.subTest(value=value):
                self.assertEqual(self.request("/api/pdf-plan", "POST", value)[0], 400)
                self.assertEqual(self.request("/api/pdf-run", "POST", {**value, "model": "invented"})[0], 400)
        for field in ("document_id", "solution_document_id", "pages", "solution_pages"):
            value = deepcopy(plan)
            if field.endswith("document_id"):
                value[field] = "pdf_" + "0" * 32
            else:
                value["batches"][0][field] = [999]
            with self.subTest(field=field):
                self.assertEqual(self.request("/api/pdf-plan", "POST", value)[0], 400)
                status, _, started = self.request("/api/pdf-run", "POST", {**value, "model": "invented"})
                self.assertEqual(status, 200, started)
                self.finish(started, expected="failed")
        self.factory.assert_not_called()

    def test_strict_json_extra_fields_and_wrong_content_type_fail_before_credentials(self):
        plan = self.configure()
        for body in (b'{"folder":"a","folder":"b"}', b'{"folder":NaN}', b'null', b'[]'):
            self.assertEqual(self.request("/api/pdf-folder", "POST", body=body)[0], 400)
        for route, value in (("/api/pdf-preview", {"document_id": plan["document_id"], "pages": [1], "solution": "unrequested"}),
                             ("/api/pdf-plan", {**plan, "rubric": "unrequested"}),
                             ("/api/pdf-run", {**plan, "model": "invented", "budget": 500}),
                             ("/api/pdf-run", {**plan, "model": "invented", "reasoning_effort": "none"})):
            with self.subTest(route=route, value=value):
                self.assertEqual(self.request(route, "POST", value)[0], 400)
        self.assertEqual(self.request("/api/pdf-folder", "POST", {"folder": str(self.folder)},
                                      headers={"Content-Type": "text/plain"})[0], 400)
        self.factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
