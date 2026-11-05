"""Concurrent local jobs using event-controlled workers and invented PDFs only."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from eth_harness.pdf_pages import PdfLibrary
from eth_harness.pdf_runs import prepare_pages
from eth_harness.storage import HarnessError
from eth_harness.ui_server import UIApp
from test_pdf_pages import invented_pdf
from test_pdf_runs import PdfFixtures, response
from test_question_solver import completed
from test_request_limiter import auto_advance_limiter


class HeldWorker:
    """A worker cannot finish until the test explicitly releases its event."""

    def __init__(self, result="invented-run", error=None):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.result = result
        self.error = error

    def __call__(self, job_id):
        self.entered.set()
        if not self.release.wait(10):
            raise RuntimeError("Synthetic worker was not released")
        if self.error is not None:
            raise self.error
        return self.result


class JobsFixture:
    def setup_jobs(self):
        self.app = UIApp(self.root, exam_output=self.root / "unused-extractor")
        self.app._request_limiter = auto_advance_limiter()
        self.started_jobs = []
        self.workers = []
        for target in ("eth_harness.__main__.load_env", "eth_harness.storage.load_env",
                       "eth_harness.client.http.client.HTTPSConnection"):
            guard = patch(target, side_effect=AssertionError("Synthetic jobs cannot read keys or contact providers"))
            guard.start()
            self.addCleanup(guard.stop)
        self.addCleanup(self.release_jobs)

    def release_jobs(self):
        for worker in self.workers:
            worker.release.set()
        for identifier in self.started_jobs:
            self.await_job(identifier)

    def await_job(self, identifier):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            job = self.app.job(identifier)
            if job["status"] != "running":
                return job
            time.sleep(.002)
        self.fail("Invented local job did not finish")

    def held(self, *, result="invented-run", error=None, **metadata):
        worker = HeldWorker(result=result, error=error)
        self.workers.append(worker)
        identifier = self.app._start(worker, **metadata)["job_id"]
        self.started_jobs.append(identifier)
        self.assertTrue(worker.entered.wait(5), "Invented worker never started")
        return identifier, worker


class ConcurrentJobsTests(JobsFixture, unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.setup_jobs()

    def test_four_jobs_overlap_and_a_finished_slot_can_be_reused_while_others_continue(self):
        jobs = [self.held(kind="pdf_solver", exam_id=f"invented-exam-{index}", model=f"model-{index}")
                for index in range(4)]
        status = self.app.status()
        self.assertTrue(status["busy"])
        self.assertEqual(status["max_active_jobs"], 4)
        self.assertEqual({item["id"] for item in status["active_jobs"]}, {identifier for identifier, _ in jobs})
        self.assertIn(status["active_job"], {identifier for identifier, _ in jobs})
        self.assertTrue(all(item["status"] == "running" for item in status["active_jobs"]))
        rejected = HeldWorker()
        with self.assertRaisesRegex(HarnessError, r"(?i)4|four|simultaneous|at once"):
            self.app._start(rejected, kind="pdf_solver", model="fifth-model")
        self.assertFalse(rejected.entered.is_set())

        jobs[0][1].release.set()
        finished = self.await_job(jobs[0][0])
        self.assertEqual(finished["status"], "done")
        status = self.app.status()
        self.assertTrue(status["busy"], "One completion must not hide three running jobs")
        self.assertEqual(len(status["active_jobs"]), 3)
        self.assertNotEqual(status["active_job"], jobs[0][0])
        replacement, _ = self.held(kind="pdf_solver", exam_id="replacement-exam", model="fifth-model")
        self.assertIn(replacement, {item["id"] for item in self.app.status()["active_jobs"]})
        self.assertEqual(len(self.app.status()["active_jobs"]), 4)
        self.release_jobs()
        self.assertFalse(self.app.status()["busy"])
        self.assertIsNone(self.app.status()["active_job"])
        self.assertEqual(self.app.status()["active_jobs"], [])

    def test_racing_starts_reserve_exactly_four_slots_atomically(self):
        barrier = threading.Barrier(6)
        outcome_lock = threading.Lock()
        outcomes = []
        workers = [HeldWorker(result=f"result-{index}") for index in range(5)]
        self.workers.extend(workers)

        def launch(index):
            barrier.wait(5)
            try:
                result = self.app._start(workers[index], kind="pdf_solver", model=f"model-{index}")
            except Exception as exc:
                result = exc
            with outcome_lock:
                outcomes.append(result)

        launchers = [threading.Thread(target=launch, args=(index,)) for index in range(5)]
        for launcher in launchers:
            launcher.start()
        barrier.wait(5)
        for launcher in launchers:
            launcher.join(5)
            self.assertFalse(launcher.is_alive())
        successes = [result for result in outcomes if isinstance(result, dict)]
        failures = [result for result in outcomes if isinstance(result, Exception)]
        self.started_jobs.extend(result["job_id"] for result in successes)
        self.assertEqual(len(successes), 4)
        self.assertEqual(len(failures), 1)
        self.assertIsInstance(failures[0], HarnessError)
        self.assertEqual(len(self.app.status()["active_jobs"]), 4)

    def test_job_metadata_and_errors_are_isolated_and_other_jobs_stay_visible(self):
        public_id, public = self.held(error=HarnessError("Synthetic input needs correction"),
                                      kind="grading", exam_id="exam-public", run_id="saved-run", model="grader-a")
        private_id, private = self.held(error=ValueError("PRIVATE_SYNTHETIC_PROVIDER_DETAIL"),
                                       kind="pdf_solver", exam_id="exam-private", model="solver-b")
        successful_id, successful = self.held(result={"run_id": "finished-run", "exam_id": "canonical-exam"},
                                             kind="pdf_solver", exam_id="selected-exam", model="solver-c")
        self.app._stage(successful_id, "Synthetic pages are in progress")
        running = {item["id"]: item for item in self.app.status()["active_jobs"]}
        self.assertEqual(running[successful_id]["stage"], "Synthetic pages are in progress")
        self.assertEqual(running[public_id]["run_id"], "saved-run")
        public.release.set()
        public_job = self.await_job(public_id)
        self.assertEqual(public_job["status"], "failed")
        self.assertEqual(public_job["error"], "Synthetic input needs correction")
        self.assertEqual((public_job["kind"], public_job["exam_id"], public_job["model"]),
                         ("grading", "exam-public", "grader-a"))
        self.assertEqual({item["id"] for item in self.app.status()["active_jobs"]}, {private_id, successful_id})
        private.release.set()
        private_job = self.await_job(private_id)
        self.assertEqual(private_job["status"], "failed")
        self.assertNotIn("PRIVATE_SYNTHETIC_PROVIDER_DETAIL", json.dumps(private_job))
        self.assertEqual(private_job["model"], "solver-b")
        self.assertTrue(self.app.status()["busy"])
        successful.release.set()
        done = self.await_job(successful_id)
        self.assertEqual((done["status"], done["kind"], done["exam_id"], done["run_id"], done["model"]),
                         ("done", "pdf_solver", "canonical-exam", "finished-run", "solver-c"))
        self.assertFalse(self.app.status()["busy"])

    def test_status_and_job_snapshots_read_no_catalog_results_credentials_or_documents(self):
        identifier, _ = self.held(kind="pdf_solver", exam_id="invented-exam", model="invented-model")
        with patch.object(self.app.exam_store, "catalog", side_effect=AssertionError("No exam discovery")), \
                patch.object(self.app.exam_store, "run", side_effect=AssertionError("No saved result reads")), \
                patch.object(self.app.pdf_library, "catalog", side_effect=AssertionError("No PDF discovery")), \
                patch.object(self.app.pdf_library, "document", side_effect=AssertionError("No PDF reads")), \
                patch.object(Path, "read_text", side_effect=AssertionError("No file reads")):
            status = self.app.status()
            job = self.app.job(identifier)
            self.assertEqual(status["active_jobs"][0]["id"], identifier)
            self.assertEqual(status["rate_limit"]["requests_per_minute"], 10)
            status["active_jobs"][0]["model"] = "mutated browser snapshot"
            job["stage"] = "mutated job snapshot"
            current = self.app.job(identifier)
            self.assertEqual(current["model"], "invented-model")
            self.assertNotEqual(current["stage"], "mutated job snapshot")

    def test_pruning_finished_metadata_never_discards_an_older_running_job(self):
        old_id, old = self.held(kind="pdf_solver", model="old-running-model")
        template = self.app.job(old_id)
        with self.app._lock:
            for index in range(49):
                self.app._jobs[f"invented-finished-{index}"] = {
                    **deepcopy(template), "status": "done", "stage": "Complete", "run_id": f"finished-{index}"}
        new_id, _ = self.held(kind="pdf_solver", model="new-running-model")
        self.assertEqual(len(self.app._jobs), 50)
        self.assertEqual(self.app.job(old_id)["status"], "running")
        self.assertFalse(old.release.is_set())
        self.assertEqual({item["id"] for item in self.app.status()["active_jobs"]}, {old_id, new_id})
        with self.assertRaises(HarnessError):
            self.app.job("invented-finished-0")


class HeldPdfClient:
    def __init__(self, model, problem):
        self.model = model
        self.problem = problem
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = []

    def complete(self, messages, max_tokens=None):
        self.calls.append((deepcopy(messages), max_tokens))
        self.entered.set()
        if not self.release.wait(10):
            raise RuntimeError("Synthetic PDF client was not released")
        return completed(response(self.problem))


class ConcurrentPdfJobsTests(PdfFixtures, JobsFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.setup_jobs()

    def test_two_pdf_exams_finish_independently_and_capture_their_selected_folders(self):
        other_folder = self.base / "other-invented-pdfs"
        other_folder.mkdir()
        other_pdf = other_folder / "Second invented exam.pdf"
        invented_pdf(other_pdf, count=1)
        other_document = PdfLibrary(other_folder).catalog()[0]["id"]
        first_plan = {**deepcopy(self.plan), "batches": [deepcopy(self.plan["batches"][0])]}
        second_plan = {"document_id": other_document, "solution_document_id": None,
                       "batches": [{"id": "batch_1", "label": "Problem 2", "pages": [1], "solution_pages": []}]}
        clients = {"invented-first-model": HeldPdfClient("invented-first-model", "1"),
                   "invented-second-model": HeldPdfClient("invented-second-model", "2")}
        self.workers.extend(clients.values())
        captured = {}
        entered = {plan["document_id"]: threading.Event() for plan in (first_plan, second_plan)}
        allow_render = threading.Event()

        def prepare(library, plan, **options):
            captured[plan["document_id"]] = library.root
            entered[plan["document_id"]].set()
            if not allow_render.wait(10):
                raise RuntimeError("Synthetic rendering was not released")
            return prepare_pages(library, plan, **options)

        def make_client(root, role, *, model=None, **options):
            self.assertEqual((root, role), (self.root, "solver"))
            return clients[model]

        # Cleanup releases and joins jobs before the mock factories are removed.
        factory = patch("eth_harness.__main__.make_client", side_effect=make_client)
        factory.start()
        self.addCleanup(factory.stop)
        preparer = patch("eth_harness.ui_server.prepare_pages", side_effect=prepare)
        preparer.start()
        self.addCleanup(preparer.stop)

        def release_everything():
            allow_render.set()
            self.release_jobs()

        self.addCleanup(release_everything)
        self.app.set_pdf_folder({"folder": str(self.folder)})
        first = self.app.start_pdf_run({**first_plan, "model": "invented-first-model"})["job_id"]
        self.started_jobs.append(first)
        self.assertTrue(entered[first_plan["document_id"]].wait(5))
        # A running job uses its captured library even if the UI selects a new folder.
        self.app.set_pdf_folder({"folder": str(other_folder)})
        second = self.app.start_pdf_run({**second_plan, "model": "invented-second-model"})["job_id"]
        self.started_jobs.append(second)
        self.assertTrue(entered[second_plan["document_id"]].wait(5))
        self.assertEqual(captured, {first_plan["document_id"]: self.folder,
                                    second_plan["document_id"]: other_folder})
        allow_render.set()
        for client in clients.values():
            self.assertTrue(client.entered.wait(5), "Both exams must reach their own solver concurrently")
        self.assertEqual(len(self.app.status()["active_jobs"]), 2)
        clients["invented-second-model"].release.set()
        second_job = self.await_job(second)
        self.assertEqual(second_job["status"], "done", second_job)
        self.assertTrue(self.app.status()["busy"])
        self.assertEqual([item["id"] for item in self.app.status()["active_jobs"]], [first])
        second_run = self.app.exam_run_detail(second_job["run_id"])
        self.assertEqual(second_run["pdf_document"]["id"], other_document)
        self.assertEqual(second_run["model"], "invented-second-model")
        self.assertTrue(all(answer["problem"] == "2" for answer in second_run["answers"]))
        clients["invented-first-model"].release.set()
        first_job = self.await_job(first)
        self.assertEqual(first_job["status"], "done", first_job)
        first_run = self.app.exam_run_detail(first_job["run_id"])
        self.assertEqual(first_run["pdf_document"]["id"], first_plan["document_id"])
        self.assertEqual(first_run["model"], "invented-first-model")
        self.assertNotEqual(first_job["run_id"], second_job["run_id"])
        self.assertNotEqual(first_job["exam_id"], second_job["exam_id"])
        self.assertEqual(len(clients["invented-first-model"].calls), 1)
        self.assertEqual(len(clients["invented-second-model"].calls), 1)
        self.assertTrue(all(budget is None for client in clients.values() for _, budget in client.calls))


if __name__ == "__main__":
    unittest.main()
