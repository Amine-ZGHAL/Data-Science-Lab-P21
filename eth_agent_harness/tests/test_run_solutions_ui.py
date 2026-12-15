"""Attach official PDF pages after solving, using invented local fixtures only."""

from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import patch

from eth_harness.grading_adapters import build_cases
from eth_harness.grading_pipeline import MajorityGradingPipeline
from eth_harness.pdf_pages import PdfLibrary
from eth_harness.pdf_runs import prepare_pages, run_pages
from eth_harness.storage import HarnessError
from eth_harness.ui_server import UIApp, make_server
from test_multimodal_grading import StreamingClient, image_snapshot, image_urls, reference, verdict
from test_pdf_pages import invented_pdf
from test_pdf_runs import response
from test_question_solver import FakeClient, completed
from test_request_limiter import auto_advance_limiter
import test_ui as fixtures


class RunSolutionsFixtures(fixtures.UITestCase):
    def setUp(self):
        super().setUp()
        self.folder = self.root / "invented-pdfs"
        self.folder.mkdir()
        self.exam = self.folder / "Invented questions.pdf"
        self.solution = self.folder / "Invented official pages.pdf"
        invented_pdf(self.exam, count=3)
        invented_pdf(self.solution, count=4)
        self.app = UIApp(self.root, exam_output=self.root / "unused-extractor", pdf_folder=self.folder)
        self.app._request_limiter = auto_advance_limiter()
        documents = {item["filename"]: item["id"] for item in self.app.pdf_library.catalog()}
        self.document_id = documents[self.solution.name]
        self.plan = {"document_id": documents[self.exam.name], "solution_document_id": None,
                     "batches": [
                         {"id": "batch_1", "label": "Problem 1", "pages": [1, 2], "solution_pages": []},
                         {"id": "batch_2", "label": "Problem 2", "pages": [3], "solution_pages": []}]}
        self.client = FakeClient(completed(response()), completed(response("2", ("",))))
        self.run_id = run_pages(self.app.exam_store, prepare_pages(self.app.pdf_library, self.plan),
                                self.client, concurrency=1)
        self.run = self.app.exam_store.run(self.run_id)
        self.answer_id = self.run["answers"][0]["id"]

    def payload(self, **changes):
        return {"run_id": self.run_id, "document_id": self.document_id,
                "assignments": [{"answer_id": self.answer_id, "pages": [4, 2]}], **changes}

    def materials(self):
        return [{"answer_id": answer["id"], "question": "Invented mechanics problem.",
                 "reference_solution": "", "rubric": []} for answer in self.run["answers"]]

    def active(self, **metadata):
        identifier = "invented-active-job"
        self.app._jobs[identifier] = {"id": identifier, "status": "running", "kind": "assessment",
                                      "exam_id": self.run["exam_id"], "run_id": None, **metadata}
        self.app._active[identifier] = None


class RunSolutionsWorkflowTests(RunSolutionsFixtures):
    def test_initial_selection_lists_saved_subparts_without_reading_any_pdf_or_loading_client(self):
        with patch.object(PdfLibrary, "_read", side_effect=AssertionError("Do not open PDFs to list saved groups")), \
                patch("eth_harness.__main__.make_client", side_effect=AssertionError("Attachment is offline")):
            selection = self.app.run_solution_pages(self.run_id)
        self.assertEqual(set(selection), {"run_id", "document", "assignments", "groups", "saved"})
        self.assertEqual(selection["run_id"], self.run_id)
        self.assertIsNone(selection["document"])
        self.assertEqual(selection["assignments"], [])
        self.assertFalse(selection["saved"])
        self.assertEqual([group["id"] for group in selection["groups"]], ["batch_1", "batch_2"])
        self.assertEqual(selection["groups"][0]["answer_ids"], [answer["id"] for answer in self.run["answers"][:2]])
        self.assertEqual(selection["groups"][1]["answer_ids"], [self.run["answers"][2]["id"]])

    def test_attachment_is_offline_and_preserves_solver_run_source_and_requests(self):
        before_run = self.app.exam_store._record_path(self.run_id).read_bytes()
        before_exam = self.exam.read_bytes()
        before_solution = self.solution.read_bytes()
        before_calls = deepcopy(self.client.calls)
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("Attachment is offline")):
            saved = self.app.save_run_solution_pages(self.payload())
        self.assertTrue(saved["saved"])
        self.assertEqual(saved["assignments"], self.payload()["assignments"])
        self.assertEqual(saved["document"]["id"], self.document_id)
        self.assertEqual(self.app.run_solution_pages(self.run_id), saved)
        self.assertEqual(self.app.exam_store._record_path(self.run_id).read_bytes(), before_run)
        self.assertEqual(self.exam.read_bytes(), before_exam)
        self.assertEqual(self.solution.read_bytes(), before_solution)
        self.assertEqual(self.client.calls, before_calls)
        self.assertNotIn(self.solution.name, json.dumps(self.client.calls))

    def test_saved_pixels_are_used_only_for_assigned_answer_and_survive_removed_sources(self):
        self.app.save_run_solution_pages(self.payload())
        cases = build_cases(self.run, self.materials())
        original = deepcopy(cases)
        attached = self.app.run_solution_store.apply(self.run, cases)
        references = attached[0]["reference_images"]
        self.assertEqual([item["path"].rsplit("/", 1)[-1] for item in references], ["page_0004.png", "page_0002.png"])
        self.assertTrue(all(not item.get("reference_images") for item in attached[1:]))
        self.assertEqual(cases, original)
        self.assertEqual(self.app.exam_store.run(self.run_id), self.run)
        saved_selection = self.app.run_solution_pages(self.run_id)
        self.solution.unlink()
        self.exam.unlink()
        reopened = UIApp(self.root, exam_output=self.root / "unused-extractor", pdf_folder=self.folder)
        with patch.object(PdfLibrary, "_read", side_effect=AssertionError("Use frozen solution pages")):
            self.assertEqual(reopened.run_solution_pages(self.run_id), saved_selection)
            frozen = reopened.run_solution_store.apply(self.run, cases)
        self.assertEqual(frozen, attached)
        grader = StreamingClient(verdict(), verdict(), verdict())
        grader.model = "invented-vision-grader"
        result = MajorityGradingPipeline(grader).grade(frozen[0])
        self.assertEqual((result["mode"], result["api_calls"]), ("solution", 3))
        expected = [item["data_url"] for item in frozen[0].get("images", []) + references]
        for messages, _ in grader.calls:
            self.assertEqual(image_urls(messages), expected)

    def test_new_assessment_attaches_saved_pages_before_grading_or_printed_mark_reading(self):
        self.app.save_run_solution_pages(self.payload())
        captured = {}

        def prepare(run, materials, cases, inventory, client, **kwargs):
            captured["marking_cases"] = deepcopy(cases)
            return {"materials": materials, "cases": cases, "inventory": inventory, "marking": {}}

        def assess(run, materials, pipeline, **kwargs):
            captured["grading_cases"] = deepcopy(kwargs["cases"])
            return {"id": "assessment_" + "1" * 32}

        with patch("eth_harness.__main__.make_client", return_value=SimpleNamespace(model="invented-grader")), \
                patch("eth_harness.ui_server.prepare_marking", side_effect=prepare), \
                patch.object(self.app.assessment_store, "assess", side_effect=assess):
            job = self.finish(self.app, self.app.start_exam_assessment({"run_id": self.run_id, "model": "invented-grader"}))
            self.assertEqual(job["assessment_id"], "assessment_" + "1" * 32)
        for key in ("marking_cases", "grading_cases"):
            self.assertTrue(captured[key][0]["reference_images"])
            self.assertTrue(all(not case.get("reference_images") for case in captured[key][1:]))

    def test_matching_solution_preparation_uses_structuring_role_before_marking_and_grading(self):
        captured = {}
        filename_map = {"Synthetic_Custom.llm.md": "Synthetic_Custom_Solutions.pdf"}
        self.app.solution_filename_map = filename_map
        materials = [{**material, "reference_solution": "OLD_REFERENCE_SENTINEL"}
                     for material in self.materials()]
        original_materials = deepcopy(materials)
        crop = image_snapshot("solution_pdf_maps/invented/problem_1/region_0001.png")
        grader = StreamingClient(*(verdict() for _ in range(3 * len(materials))))
        grader.model = "invented-grader"

        def map_solution(root, run, library, client_factory, **kwargs):
            captured["mapper_model"] = client_factory().model
            captured["filename_map"] = kwargs.get("filename_map")
            return {"assigned_answers": len(run["answers"])}

        def attach(root, run, cases):
            captured["original_cases"] = deepcopy(cases)
            return [{**deepcopy(case), "reference_solution": "", "reference_images": [deepcopy(crop)]}
                    for case in cases]

        def prepare(run, materials, cases, inventory, client, **kwargs):
            captured["marking_materials"] = deepcopy(materials)
            captured["marking_cases"] = deepcopy(cases)
            return {"materials": materials, "cases": cases, "inventory": inventory, "marking": None}

        with patch("eth_harness.__main__.make_client", side_effect=lambda root, role, **kwargs:
                   grader if role == "grader" else SimpleNamespace(model="invented-" + role)) as make, \
                patch("eth_harness.solution_pdf_preparation.prepare_run_solution_pdf", side_effect=map_solution), \
                patch("eth_harness.solution_pdf_preparation.apply_run_solution_pdf", side_effect=attach), \
                patch("eth_harness.ui_server.prepare_marking", side_effect=prepare):
            job = self.finish(self.app, self.app.start_exam_assessment(
                {"run_id": self.run_id, "model": "invented-grader", "solution_pdf": True,
                 "materials": materials}))
        saved = self.app.assessment_store.get(job["assessment_id"])
        self.assertEqual(saved["status"], "complete")
        self.assertEqual(captured["mapper_model"], "invented-structuring")
        self.assertEqual(captured["filename_map"], filename_map)
        self.assertEqual([call.args[1] for call in make.call_args_list], ["grader", "structuring"])
        self.assertTrue(all(case["reference_solution"] == "OLD_REFERENCE_SENTINEL"
                            for case in captured["original_cases"]))
        for values in (captured["marking_materials"], captured["marking_cases"], saved["materials"], saved["cases"]):
            self.assertTrue(all(item["reference_solution"] == "" for item in values))
        for cases in (captured["marking_cases"], saved["cases"]):
            self.assertTrue(all(case["reference_images"] == [crop] for case in cases))
        self.assertEqual(len(grader.calls), 3 * len(materials))
        self.assertNotIn("OLD_REFERENCE_SENTINEL", json.dumps(grader.calls))
        for messages, _ in grader.calls:
            self.assertIn(crop["data_url"], image_urls(messages))
        self.assertEqual(materials, original_materials)
        self.assertEqual(self.app.exam_store.run(self.run_id), self.run)

    def test_invalid_matching_solution_option_is_rejected_before_live_work(self):
        for value in (None, "yes", 1, []):
            with self.subTest(value=value), self.assertRaises(HarnessError):
                self.app.start_exam_assessment({"run_id": self.run_id, "model": "invented-grader", "solution_pdf": value})

    def test_old_assessment_retry_keeps_original_reference_free_cases_after_attachment(self):
        selected = self.materials()[:1]
        original_case = build_cases(self.run, selected)
        grader = StreamingClient(reference(), verdict(), verdict(), verdict())
        grader.model = "invented-grader"
        parent = self.app.assessment_store.assess(self.run, selected, MajorityGradingPipeline(grader),
                                                 cases=original_case, concurrency=1)
        frozen_parent = deepcopy(parent)
        self.app.save_run_solution_pages(self.payload())
        retried = StreamingClient(verdict(), verdict(), verdict())
        retried.model = grader.model
        with patch("eth_harness.__main__.make_client", return_value=retried), \
                patch.object(self.app.run_solution_store, "apply", side_effect=AssertionError("Retry must use its saved materials")), \
                patch("eth_harness.ui_server.prepare_marking", side_effect=AssertionError("Retry must use saved marking")):
            self.finish(self.app, self.app.retry_exam_assessment({"assessment_id": parent["id"], "question_id": self.answer_id}))
        history = self.app.assessment_store.for_run(self.run)["assessments"]
        child = next(item for item in history if item.get("parent_id") == parent["id"])
        self.assertEqual(child["cases"], parent["cases"])
        self.assertEqual(child["cases"], original_case)
        self.assertEqual(self.app.assessment_store.get(parent["id"]), frozen_parent)
        expected = [item["data_url"] for item in original_case[0].get("images", [])]
        self.assertEqual(len(retried.calls), 3)
        for messages, _ in retried.calls:
            urls = image_urls(messages) if isinstance(messages[1]["content"], list) else []
            self.assertEqual(urls, expected)

    def test_invalid_payloads_leave_solver_and_existing_selection_unchanged_without_model_calls(self):
        saved = self.app.save_run_solution_pages(self.payload())
        before = self.app.exam_store._record_path(self.run_id).read_bytes()
        invalid = [None, [], {}, {"run_id": self.run_id}, self.payload(unexpected=True),
                   self.payload(run_id="../outside"), self.payload(document_id="../outside"),
                   self.payload(assignments=[]), self.payload(assignments="1:2"),
                   self.payload(assignments=[{"answer_id": "unknown", "pages": [1]}]),
                   self.payload(assignments=[{"answer_id": self.answer_id, "pages": []}]),
                   self.payload(assignments=[{"answer_id": self.answer_id, "pages": [0]}]),
                   self.payload(assignments=[{"answer_id": self.answer_id, "pages": [True]}]),
                   self.payload(assignments=[{"answer_id": self.answer_id, "pages": [5]}]),
                   self.payload(assignments=[{"answer_id": self.answer_id, "pages": [1, 1]}]),
                   self.payload(assignments=[{"answer_id": self.answer_id, "pages": [1]}] * 2)]
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("No model calls")):
            for payload in invalid:
                with self.subTest(payload=payload), self.assertRaises(HarnessError):
                    self.app.save_run_solution_pages(payload)
                self.assertEqual(self.app.exam_store._record_path(self.run_id).read_bytes(), before)
                self.assertEqual(self.app.run_solution_pages(self.run_id), saved)

    def test_same_run_grading_and_solver_retry_block_attachment_but_unrelated_jobs_allow_it(self):
        for metadata in ({"run_id": self.run_id}, {"kind": "pdf", "source_run_id": self.run_id}):
            with self.subTest(metadata=metadata):
                self.active(**metadata)
                try:
                    with self.assertRaises(HarnessError):
                        self.app.save_run_solution_pages(self.payload())
                finally:
                    self.app._active.clear()
                    self.app._jobs.clear()
                self.assertFalse(self.app.run_solution_pages(self.run_id)["saved"])
        self.active(run_id="run_" + "e" * 32)
        self.assertTrue(self.app.save_run_solution_pages(self.payload())["saved"])

    def test_running_solver_snapshot_rejects_attachment(self):
        record = deepcopy(self.run)
        record["status"] = "running"
        self.app.exam_store._write(record)
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("No model calls")):
            with self.assertRaises(HarnessError):
                self.app.save_run_solution_pages(self.payload())

    def test_deleting_run_also_removes_its_solution_sidecar_but_preserves_original_pdfs(self):
        self.app.save_run_solution_pages(self.payload())
        snapshot = self.root / "results" / "solution_pages" / (self.run_id + ".json")
        self.assertTrue(snapshot.exists())
        self.app.delete_exam_runs({"run_ids": [self.run_id]})
        self.assertFalse(snapshot.exists())
        self.assertTrue(self.exam.is_file())
        self.assertTrue(self.solution.is_file())


class RunSolutionsHTTPTests(RunSolutionsFixtures):
    request = fixtures.UIHTTPTests.request

    def setUp(self):
        super().setUp()
        with patch("eth_harness.ui_server.LocalServer", fixtures.MemoryServer):
            self.server = make_server(self.root, port=0, exam_output=self.root / "unused-extractor", pdf_folder=self.folder)
        self.app = self.server.app

    def test_routes_require_authentication_same_origin_and_local_host_before_dispatch(self):
        for method, route, name in (("GET", "/api/run-solution-pages/" + self.run_id, "run_solution_pages"),
                                    ("POST", "/api/run-solution-pages", "save_run_solution_pages")):
            with self.subTest(method=method), patch.object(self.app, name, side_effect=AssertionError("Not authorized")) as action:
                for kwargs in ({"authenticated": False}, {"headers": {"X-UI-Token": "wrong"}},
                               {"headers": {"Origin": "https://foreign.example"}},
                               {"headers": {"Sec-Fetch-Site": "cross-site"}},
                               {"headers": {"Host": "foreign.example"}}):
                    with self.subTest(kwargs=kwargs):
                        self.assertEqual(self.request(route, method, self.payload(), **kwargs)[0], 400)
                action.assert_not_called()

    def test_get_and_post_routes_return_selection_and_no_store_headers(self):
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("No model calls")):
            status, headers, raw = self.request("/api/run-solution-pages/" + self.run_id)
            self.assertEqual(status, 200)
            self.assertFalse(json.loads(raw)["saved"])
            self.assertEqual(headers["cache-control"], "no-store")
            status, headers, raw = self.request("/api/run-solution-pages", "POST", self.payload())
            self.assertEqual(status, 200)
            saved = json.loads(raw)
            self.assertTrue(saved["saved"])
            self.assertEqual(saved["assignments"], self.payload()["assignments"])
            self.assertEqual(headers["cross-origin-resource-policy"], "same-origin")
            self.assertEqual(json.loads(self.request("/api/run-solution-pages/" + self.run_id)[2]), saved)

    def test_loads_compatible_page_ranges_to_save_on_another_run(self):
        source = self.app.save_run_solution_pages(self.payload(assignments=[
            {"answer_id": answer["id"], "pages": [2, 4]} for answer in self.run["answers"][:2]
        ]))
        plan = deepcopy(self.plan)
        plan["batches"][0]["id"] = "another_batch"
        client = FakeClient(completed(response()), completed(response("2", ("",))))
        target = run_pages(self.app.exam_store, prepare_pages(self.app.pdf_library, plan),
                           client, concurrency=1)
        target_run = self.app.exam_store.run(target)
        route = "/api/run-solution-page-setups/" + target
        with patch.object(PdfLibrary, "_read", side_effect=AssertionError("Load only saved page numbers")), \
                patch("eth_harness.__main__.make_client", side_effect=AssertionError("Reuse is offline")):
            self.assertEqual(self.request(route, authenticated=False)[0], 400)
            status, _, raw = self.request(route)
            self.assertEqual(status, 200)
            setup, = json.loads(raw)["setups"]
            self.assertEqual(setup["source_run_id"], self.run_id)
            self.assertEqual(setup["document"], source["document"])
            self.assertEqual(setup["assignments"], [
                {"answer_id": answer["id"], "pages": [2, 4]} for answer in target_run["answers"][:2]
            ])
            self.assertEqual(setup["group_count"], 1)
            self.assertFalse(self.app.run_solution_pages(target)["saved"])

        payload = {"run_id": target, "document_id": setup["document"]["id"],
                   "document_sha256": setup["document"]["sha256"], "assignments": setup["assignments"]}
        pdf = self.solution.read_bytes()
        invented_pdf(self.solution, count=5)
        self.assertEqual(self.request("/api/run-solution-pages", "POST", payload)[0], 400)
        self.assertFalse(self.app.run_solution_pages(target)["saved"])
        self.solution.write_bytes(pdf)
        status, _, raw = self.request("/api/run-solution-pages", "POST", payload)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["assignments"], setup["assignments"])
        self.assertEqual(self.app.run_solution_pages(self.run_id), source)

        plan["batches"][0]["pages"] = [1]
        changed = run_pages(self.app.exam_store, prepare_pages(self.app.pdf_library, plan),
                            FakeClient(completed(response()), completed(response("2", ("",)))), concurrency=1)
        self.assertEqual(json.loads(self.request("/api/run-solution-page-setups/" + changed)[2]), {"setups": []})

    def test_invalid_route_ids_query_strings_and_payloads_return_safe_errors(self):
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("No model calls")):
            for route in ("/api/run-solution-pages/../outside", "/api/run-solution-pages/run_invalid",
                          "/api/run-solution-pages/run_" + "f" * 32,
                          "/api/run-solution-pages/" + self.run_id + "?extra=1"):
                with self.subTest(route=route):
                    self.assertIn(self.request(route)[0], {400, 404})
            for payload in (None, [], {}, {"run_id": self.run_id}, self.payload(document_id="unknown")):
                with self.subTest(payload=payload):
                    self.assertEqual(self.request("/api/run-solution-pages", "POST", payload)[0], 400)
            self.assertEqual(self.request("/api/run-solution-pages?extra=1", "POST", self.payload())[0], 400)

    def test_status_advertises_attachment_without_scanning_pdf_or_exam_sources(self):
        with patch.object(PdfLibrary, "_read", side_effect=AssertionError("Status must not open documents")), \
                patch.object(self.app.exam_store, "catalog", side_effect=AssertionError("Status must not scan exams")):
            status, _, raw = self.request("/api/status")
        self.assertEqual(status, 200)
        self.assertIs(json.loads(raw)["can_attach_solution_pages"], True)
