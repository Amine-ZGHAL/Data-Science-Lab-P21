"""Direct-page integration using invented PDFs and scripted offline models."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from eth_harness.assessment_store import AssessmentStore
from eth_harness.client import Completion
from eth_harness.exams import ExamStore
from eth_harness.grading_pipeline import MajorityGradingPipeline
from eth_harness.pdf_pages import PdfLibrary
from eth_harness.pdf_runs import prepare_pages, run_pages, validate_plan
from eth_harness.storage import HarnessError
from eth_harness.structured_exams import prepare_grading
from eth_harness.ui_server import UIApp
from test_pdf_pages import invented_pdf
from test_question_solver import FakeClient, completed
from test_request_limiter import auto_advance_limiter
from test_multimodal_grading import StreamingClient, image_urls, text_content, verdict


def response(problem="1", subparts=("a", "b")):
    return {"answers": [{"id": problem + subpart, "problem": problem, "subproblem": subpart,
                         "answer": "Synthetic worked answer " + subpart, "selected_option": None}
                        for subpart in subparts]}


class LabelledClient:
    """Return each synthetic reply by group label, regardless of thread order."""

    model = "synthetic-model"

    def __init__(self, responses):
        self.responses = dict(responses)
        self.calls = []
        self.lock = threading.Lock()

    def complete(self, messages, max_tokens=None):
        label = json.loads(messages[1]["content"][0]["text"])["page_group"]
        with self.lock:
            self.calls.append((deepcopy(messages), max_tokens))
            result = self.responses.pop(label)
        if isinstance(result, Exception):
            raise result
        return result


class PdfFixtures:
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.folder = self.base / "invented-pdfs"
        self.folder.mkdir()
        self.exam = self.folder / "Invented exam.pdf"
        self.solutions = self.folder / "Invented solutions.pdf"
        invented_pdf(self.exam, count=3)
        invented_pdf(self.solutions, count=4)
        self.root = self.base / "app"
        self.root.mkdir()
        self.store = ExamStore(self.root, self.base / "unused-extractor")
        self.library = PdfLibrary(self.folder)
        entries = {item["filename"]: item["id"] for item in self.library.catalog()}
        self.plan = {"document_id": entries[self.exam.name], "solution_document_id": entries[self.solutions.name],
                     "batches": [{"id": "batch_1", "label": "Problem 1", "pages": [2, 1], "solution_pages": [4]},
                                 {"id": "batch_2", "label": "Problem 2", "pages": [3], "solution_pages": [4]}]}

    def prepared(self):
        return prepare_pages(self.library, self.plan)

    def solve(self, *responses):
        prepared = self.prepared()
        client = FakeClient(*(responses or (completed(response()), completed(response("2", ("",))))))
        identifier = run_pages(self.store, prepared, client, concurrency=1)
        return self.store.run(identifier), client, prepared


class PdfRunTests(PdfFixtures, unittest.TestCase):
    def test_one_fresh_request_per_batch_and_separate_subpart_answers(self):
        run, client, prepared = self.solve()
        self.assertEqual((run["source_mode"], run["execution_mode"], run["status"]), ("pdf_pages", "page_batches", "ok"))
        self.assertEqual(len(client.calls), 2)
        self.assertEqual([answer["id"] for answer in run["answers"]], ["batch_1_q_1", "batch_1_q_2", "batch_2_q_1"])
        self.assertEqual(image_urls(client.calls[0][0]), [image["data_url"] for image in prepared["images"]["batch_1"]])
        self.assertEqual(image_urls(client.calls[1][0]), [image["data_url"] for image in prepared["images"]["batch_2"]])
        for messages, budget in client.calls:
            self.assertIsNone(budget)
            for refs in prepared["references"].values():
                for image in refs:
                    self.assertNotIn(image["data_url"], repr(messages))
            self.assertNotIn(prepared["solution"]["filename"], repr(messages))
        self.assertNotIn("Synthetic worked answer a", repr(client.calls[1][0]))

    def test_bare_answer_arrays_are_saved_verbatim_and_remain_separately_gradable(self):
        first = response()["answers"]
        first[0]["answer"] = "Synthetic calculation: v = √(2gh)."
        second = response("2", ("",))["answers"]
        raw = ["```json\n" + json.dumps(first, ensure_ascii=False) + "\n```",
               json.dumps(second)]
        run, client, _ = self.solve(*(Completion(text, 20, 10, "stop") for text in raw))

        self.assertEqual(run["status"], "ok")
        self.assertEqual(len(client.calls), 2)
        self.assertTrue(all(item["status"] == "ok" for item in run["batch_results"]))
        self.assertEqual([item["raw_response"] for item in run["batch_results"]], raw)
        self.assertEqual([item["id"] for item in run["answers"]],
                         ["batch_1_q_1", "batch_1_q_2", "batch_2_q_1"])
        self.assertEqual([item["answer"] for item in run["answers"]],
                         [item["answer"] for item in first + second])

        reopened = ExamStore(self.root, self.base / "unused-extractor").run(run["id"])
        self.assertEqual(reopened, run)
        plan = prepare_grading(reopened, self.store.structured_bundle_for_run(reopened))
        self.assertEqual([case["question_id"] for case in plan["cases"]],
                         [item["id"] for item in run["answers"]])
        self.assertEqual([case["answer"]["text"] for case in plan["cases"]],
                         [item["answer"] for item in first + second])
        self.assertTrue(all(case["reference_images"] for case in plan["cases"]))

    def test_grading_uses_frozen_exam_and_official_solution_pages_for_every_subpart(self):
        run, _, prepared = self.solve()
        self.exam.unlink()
        self.solutions.unlink()
        with patch.object(self.store, "_sources", side_effect=AssertionError("Extractor discovery is forbidden for PDF grading")):
            plan = prepare_grading(run, self.store.structured_bundle_for_run(run))
        self.assertEqual(len(plan["cases"]), 3)
        self.assertTrue(all(case["reference_images"] for case in plan["cases"]))
        self.assertTrue(all("official solution PDF" in material["reference_solution"] for material in plan["materials"]))
        grader = StreamingClient(*[verdict() for _ in range(9)])
        grader.model = "invented-vision-grader"
        saved = AssessmentStore(self.root).assess(run, plan["materials"], MajorityGradingPipeline(grader),
                                                cases=plan["cases"], inventory=plan["inventory"])
        self.assertEqual(saved["status"], "complete")
        self.assertEqual(len(grader.calls), 9)
        for messages, _ in grader.calls:
            matched = [case for case in plan["cases"] if json.dumps(case["question"]) in text_content(messages)]
            self.assertEqual(len(matched), 1)
            expected = matched[0]["images"] + matched[0]["reference_images"]
            self.assertEqual(image_urls(messages), [item["data_url"] for item in expected])

    def test_pages_are_stored_once_per_batch_and_rehydrated_for_answer_views(self):
        run, _, _ = self.solve()
        raw = json.loads(self.store._record_path(run["id"]).read_text())
        self.assertNotIn("question_images", raw)
        self.assertIn("pdf_batch_images", raw)
        self.assertEqual(run["question_images"]["batch_1_q_1"], run["question_images"]["batch_1_q_2"])
        self.assertEqual(ExamStore(self.root, self.base / "unused-extractor").run(run["id"]), run)
        detail = self.store.exam(run["exam_id"])
        self.assertEqual(detail["source_mode"], "pdf_pages")
        self.assertEqual(detail["runs"][0]["execution_mode"], "page_batches")

    def test_failed_batch_keeps_answers_and_leaves_exam_percentage_unavailable(self):
        run, _, _ = self.solve(completed(response()), RuntimeError("PRIVATE_PROVIDER_DETAIL"))
        self.assertEqual(run["status"], "truncated")
        self.assertEqual(len(run["answers"]), 2)
        self.assertNotIn("PRIVATE_PROVIDER_DETAIL", json.dumps(run))
        plan = prepare_grading(run, self.store.structured_bundle_for_run(run))
        self.assertEqual(len(plan["inventory"]), 3)
        self.assertEqual(plan["inventory"][-1]["solver_status"], "failed")
        from eth_harness.exam_scoring import build_exam_score
        self.assertIsNone(build_exam_score(plan["inventory"], [])["percent"])

    def test_checkpoint_is_saved_before_each_call_and_new_run_has_no_old_answers(self):
        prepared = self.prepared()
        client = FakeClient(completed(response()), completed(response("2", ("",))))
        original = client.complete

        def complete(messages, max_tokens=None):
            history = self.store._history()
            self.assertEqual(len(history), 1)
            checkpoint = history[0]
            self.assertEqual(len(checkpoint["batch_results"]), len(client.calls))
            self.assertEqual(checkpoint["status"], "running")
            return original(messages, max_tokens)

        client.complete = complete
        run_pages(self.store, prepared, client, concurrency=1)
        new = FakeClient(completed(response()), completed(response("2", ("",))))
        run_pages(self.store, prepared, new, concurrency=1)
        self.assertEqual(new.calls[0][0], client.calls[0][0])

    def test_invalid_or_truncated_json_does_not_discard_other_batches(self):
        for first in (completed({"unexpected": []}), completed(response(), finish="length")):
            with self.subTest(first=first.finish_reason):
                run, _, _ = self.solve(first, completed(response("2", ("",))))
                self.assertEqual(run["status"], "truncated")
                self.assertNotEqual(run["batch_results"][0]["status"], "ok")
                self.assertEqual(run["batch_results"][1]["status"], "ok")

    def test_optional_solutions_need_no_reference_pdf_and_use_blind_grading(self):
        self.plan["solution_document_id"] = None
        for batch in self.plan["batches"]:
            batch["solution_pages"] = []
        run, _, _ = self.solve()
        plan = prepare_grading(run, self.store.structured_bundle_for_run(run))
        self.assertTrue(all("reference_images" not in case for case in plan["cases"]))
        self.assertTrue(all(not case["reference_solution"] for case in plan["cases"]))

    def test_overlapping_page_groups_cannot_count_the_same_subpart_twice(self):
        self.plan["batches"][1]["pages"] = [2]
        run, _, _ = self.solve(completed(response()), completed(response("01", ("(a)",))))
        self.assertEqual(len(run["answers"]), 2)
        self.assertEqual(run["batch_results"][1]["status"], "invalid_output")

    def test_bare_answer_arrays_still_reject_repeated_labels_across_groups(self):
        first, duplicate = response()["answers"], response("01", ("(a)",))["answers"]
        run, _, _ = self.solve(completed(first), completed(duplicate))
        self.assertEqual(run["status"], "truncated")
        self.assertEqual(len(run["answers"]), 2)
        self.assertEqual(run["batch_results"][0]["status"], "ok")
        self.assertEqual(run["batch_results"][1]["status"], "invalid_output")
        self.assertEqual(run["batch_results"][1]["answers"], [])

    def test_inventory_limit_counts_failed_group_placeholders_without_aborting_later_batches(self):
        self.plan["batches"].append({"id": "batch_3", "label": "Problem 3", "pages": [3], "solution_pages": []})
        large = response("2", tuple(str(index) for index in range(499)))
        run, client, _ = self.solve(RuntimeError("scripted first failure"), completed(large), completed(response("3", ("",))))
        self.assertEqual(len(client.calls), 3)
        self.assertEqual(run["batch_results"][1]["status"], "invalid_output")
        self.assertEqual(run["batch_results"][2]["status"], "ok")
        self.assertEqual(len(run["solver_questions"]["questions"]), 3)

    def test_bad_plans_and_page_ranges_fail_before_rendering_or_model(self):
        for change in ({"pages": []}, {"pages": [0]}, {"pages": [1, 1]}, {"solution_pages": [5]}, {"pages": [4]}):
            plan = deepcopy(self.plan)
            plan["batches"][0].update(change)
            with self.subTest(change=change), patch.object(self.library, "render", side_effect=AssertionError("render")), self.assertRaises(HarnessError):
                prepare_pages(self.library, plan)
        plan = deepcopy(self.plan)
        plan["solution_document_id"] = None
        with self.assertRaises(HarnessError):
            validate_plan(plan)

    def test_source_change_during_rendering_is_rejected_before_model(self):
        original = self.library.render
        called = False

        def render(identifier, pages, **options):
            nonlocal called
            if not called:
                called = True
                invented_pdf(self.exam, count=4)
            return original(identifier, pages, **options)

        with patch.object(self.library, "render", side_effect=render), self.assertRaises(HarnessError):
            self.prepared()

    def test_missing_or_misrouted_saved_page_images_are_rejected(self):
        run, _, _ = self.solve()
        for mutate in (lambda item: item.pop("pdf_batch_images"),
                       lambda item: item["pdf_solution_images"].pop("batch_1"),
                       lambda item: item["pdf_batch_images"].update(batch_1=item["pdf_solution_images"]["batch_1"])):
            broken = deepcopy(run)
            mutate(broken)
            self.store._write(broken)
            with self.assertRaises(HarnessError):
                self.store.run(run["id"])


class PdfUIWorkflowTests(PdfFixtures, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.app = UIApp(self.root, exam_output=self.base / "unused-extractor")
        self.app._request_limiter = auto_advance_limiter()

    def await_job(self, identifier):
        for _ in range(200):
            job = self.app.job(identifier)
            if job["status"] != "running":
                return job
            time.sleep(.005)
        self.fail("Scripted PDF job did not finish")

    def test_folder_preview_and_saved_plan_are_local_and_do_not_load_credentials(self):
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("credentials")):
            state = self.app.set_pdf_folder({"folder": str(self.folder)})
            self.assertEqual(len(state["documents"]), 2)
            self.assertEqual(self.app.save_pdf_plan(self.plan), {"plan": self.plan})
            document = self.app.pdf_document(self.plan["document_id"])
            self.assertEqual(document["plan"], self.plan)
            preview = self.app.pdf_preview({"document_id": self.plan["document_id"], "pages": [3, 1]})
            self.assertEqual(len(preview["images"]), 2)
            self.assertTrue(preview["images"][0]["path"].endswith("page_0003.png"))

    def test_pdf_job_returns_run_and_exam_ids_and_uses_only_solver_for_solving(self):
        self.app.set_pdf_folder({"folder": str(self.folder)})
        client = LabelledClient({"Problem 1": completed(response()), "Problem 2": completed(response("2", ("",)))})
        with patch("eth_harness.__main__.make_client", return_value=client) as factory:
            started = self.app.start_pdf_run({**self.plan, "model": "invented-vision-model"})
            job = self.await_job(started["job_id"])
        self.assertEqual(job["status"], "done", job)
        self.assertIn("exam_id", job)
        self.assertEqual(factory.call_args.args[1], "solver")
        run = self.app.exam_run_detail(job["run_id"])
        self.assertEqual(len(run["answers"]), 3)
        self.assertEqual(run["solver_concurrency"], 2)

    def test_out_of_range_selection_fails_before_client_construction(self):
        self.app.set_pdf_folder({"folder": str(self.folder)})
        bad = deepcopy(self.plan)
        bad["batches"][0]["pages"] = [999]
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("credentials")) as factory:
            job = self.await_job(self.app.start_pdf_run({**bad, "model": "invented-model"})["job_id"])
        self.assertEqual(job["status"], "failed")
        factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
