"""Deterministic, offline concurrency tests using invented page snapshots."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import threading
import unittest

from eth_harness.client import Completion
from eth_harness.exam_scoring import build_exam_score
from eth_harness.exams import ExamStore
from eth_harness.pdf_runs import run_pages
from eth_harness.storage import HarnessError
from eth_harness.structured_exams import prepare_grading
from test_multimodal_grading import image_snapshot, image_urls


def prepared_pages(count=6):
    """Already-rendered invented pixels: no PDF discovery, extraction or APIs."""
    document = {"id": "pdf_" + "a" * 32, "filename": "Invented parallel exam.pdf",
                "title": "Invented parallel exam", "sha256": "b" * 64, "page_count": count}
    batches = [{"id": f"batch_{number}", "label": f"Problem {number}",
                "pages": [number], "solution_pages": []} for number in range(1, count + 1)]
    return {"plan": {"document_id": document["id"], "solution_document_id": None, "batches": batches},
            "document": document, "solution": None, "dpi": 144,
            "images": {batch["id"]: [image_snapshot(
                f"pdf_pages/{document['sha256']}/page_{number:04d}.png", (number, 80, 160))]
                       for number, batch in enumerate(batches, 1)},
            "references": {batch["id"]: [] for batch in batches}}


def answer_response(number, *, problem=None, subparts=("a", "b"), finish="stop"):
    answers = [{"id": f"provider_{number}_{index}", "problem": problem or str(number),
                "subproblem": subpart, "answer": f"Invented answer from group {number}: {subpart}.",
                "selected_option": None} for index, subpart in enumerate(subparts, 1)]
    return Completion(json.dumps({"answers": answers}), number * 10, number, finish)


class ControlledClient:
    """Each labelled request waits for its own event, independent of call order."""

    model = "invented-parallel-vision-model"

    def __init__(self, count, responses=None):
        self.events = {number: threading.Event() for number in range(1, count + 1)}
        self.responses = responses or {}
        self.condition = threading.Condition()
        self.calls = []
        self.started = []
        self.active = set()
        self.peak_active = 0
        self.timeouts = []

    def complete(self, messages, max_tokens=None):
        payload = json.loads(messages[1]["content"][0]["text"])
        number = payload["exam_pages"][0]
        with self.condition:
            self.calls.append((number, deepcopy(messages), max_tokens))
            self.started.append(number)
            self.active.add(number)
            self.peak_active = max(self.peak_active, len(self.active))
            self.condition.notify_all()
        try:
            if not self.events[number].wait(10):
                with self.condition:
                    self.timeouts.append(number)
                raise RuntimeError("Synthetic request was never released")
            result = self.responses.get(number)
            if isinstance(result, Exception):
                raise result
            return result if result is not None else answer_response(number)
        finally:
            with self.condition:
                self.active.discard(number)
                self.condition.notify_all()

    def release(self, *numbers):
        for number in numbers:
            self.events[number].set()

    def release_all(self):
        self.release(*self.events)

    def wait_started(self, numbers):
        with self.condition:
            if not self.condition.wait_for(lambda: set(numbers) <= set(self.started), timeout=5):
                raise AssertionError(f"Expected started groups {numbers}; observed {self.started}")


class CheckpointStore(ExamStore):
    """Read each atomic write through the public validator before accepting it."""

    def __init__(self, root, output_dir):
        super().__init__(root, output_dir)
        self.checkpoints = []
        self.writers = set()
        self.condition = threading.Condition()

    def _write(self, record):
        super()._write(record)
        checked = self.run(record["id"])
        with self.condition:
            self.writers.add(threading.get_ident())
            self.checkpoints.append(checked)
            self.condition.notify_all()

    def wait_completed(self, numbers):
        expected = {f"batch_{number}" for number in numbers}
        with self.condition:
            def found():
                return next((record for record in reversed(self.checkpoints)
                             if expected <= {item["batch_id"] for item in record["batch_results"]}), None)
            if not self.condition.wait_for(lambda: found() is not None, timeout=5):
                raise AssertionError(f"No validated checkpoint for {sorted(expected)}")
            return deepcopy(found())


class PdfParallelTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.root = self.base / "app"
        self.root.mkdir()
        self.store = CheckpointStore(self.root, self.base / "unused-extractor")

    def start_run(self, prepared, client, **options):
        outcome = {}

        def solve():
            try:
                outcome["id"] = run_pages(self.store, prepared, client, **options)
            except BaseException as exc:
                outcome["error"] = exc

        thread = threading.Thread(target=solve, name="invented-run-coordinator")
        thread.start()

        def clean_up():
            client.release_all()
            thread.join(10)
            self.assertFalse(thread.is_alive(), "Synthetic solver threads did not stop")

        self.addCleanup(clean_up)
        return thread, outcome

    def finish_run(self, thread, outcome, client):
        client.release_all()
        thread.join(10)
        self.assertFalse(thread.is_alive(), "Synthetic solver did not finish")
        if "error" in outcome:
            raise outcome["error"]
        self.assertEqual(client.timeouts, [])
        return self.store.run(outcome["id"])

    def test_four_requests_overlap_and_each_free_slot_is_reused_before_slow_group_finishes(self):
        prepared = prepared_pages()
        client = ControlledClient(6)
        thread, outcome = self.start_run(prepared, client)
        client.wait_started([1, 2, 3, 4])
        with client.condition:
            self.assertEqual(set(client.started), {1, 2, 3, 4})
            self.assertEqual(client.active, {1, 2, 3, 4})
            self.assertEqual(client.peak_active, 4)

        client.release(2)
        client.wait_started([5])
        first_gap = self.store.wait_completed([2])
        self.assertEqual(first_gap["status"], "running")
        self.assertEqual([item["batch_id"] for item in first_gap["batch_results"]], ["batch_2"])
        self.assertEqual(first_gap["pdf_question_statuses"]["batch_1_unanswered"], "pending")
        self.assertEqual(first_gap["answers"][0]["id"], "batch_2_q_1")

        client.release(5)
        client.wait_started([6])
        second_gap = self.store.wait_completed([2, 5])
        self.assertEqual([item["batch_id"] for item in second_gap["batch_results"]], ["batch_2", "batch_5"])
        with client.condition:
            self.assertTrue({1, 3, 4, 6} <= client.active)
            self.assertEqual(client.peak_active, 4)

        # Finish out of order while group 1 remains blocked until the very end.
        for number in (6, 4, 3):
            client.release(number)
            self.store.wait_completed([number])
        run = self.finish_run(thread, outcome, client)
        self.assertEqual(run["status"], "ok")
        self.assertEqual(run["solver_concurrency"], 4)
        self.assertEqual([item["batch_id"] for item in run["batch_results"]], [f"batch_{n}" for n in range(1, 7)])
        self.assertEqual([item["id"] for item in run["answers"]],
                         [f"batch_{n}_q_{part}" for n in range(1, 7) for part in (1, 2)])
        self.assertEqual(run["usage"], {"input_tokens": 210, "output_tokens": 21})
        self.assertEqual(run["api_calls"], 6)
        self.assertEqual(sorted(client.started), list(range(1, 7)))
        self.assertEqual(self.store.writers, {thread.ident})
        self.assertEqual(len(self.store.checkpoints), 8)  # initial, six completions, final
        for number, messages, budget in client.calls:
            self.assertIsNone(budget)
            self.assertEqual(len(messages), 2)
            self.assertEqual(image_urls(messages), [prepared["images"][f"batch_{number}"][0]["data_url"]])
            self.assertNotIn("Invented answer from group", repr(messages))

    def test_duplicate_labels_have_same_plan_order_winner_for_both_completion_orders(self):
        comparable = []
        for order in ((2, 1), (1, 2)):
            with self.subTest(order=order):
                prepared = prepared_pages(2)
                client = ControlledClient(2, {1: answer_response(1, subparts=("a",)),
                                             2: answer_response(2, problem="01", subparts=("(a)",))})
                thread, outcome = self.start_run(prepared, client)
                client.wait_started([1, 2])
                client.release(order[0])
                first = self.store.wait_completed([order[0]])
                self.assertEqual(first["batch_results"][0]["batch_id"], f"batch_{order[0]}")
                client.release(order[1])
                run = self.finish_run(thread, outcome, client)
                self.assertEqual([item["status"] for item in run["batch_results"]], ["ok", "invalid_output"])
                self.assertEqual([item["id"] for item in run["answers"]], ["batch_1_q_1"])
                self.assertEqual(run["status"], "truncated")
                self.assertEqual(sorted(client.started), [1, 2])
                comparable.append((run["answers"], [(item["batch_id"], item["status"], item["answers"])
                                                     for item in run["batch_results"]]))
                # This test creates two histories; each wait observes only this run.
                self.store.checkpoints.clear()
        self.assertEqual(comparable[0], comparable[1])

    def test_failed_and_invalid_requests_are_isolated_without_retries(self):
        client = ControlledClient(6, {2: RuntimeError("PRIVATE_PROVIDER_SENTINEL"),
                                     3: Completion('{"unexpected":[]}', 30, 3, "stop"),
                                     5: answer_response(5, finish="length")})
        thread, outcome = self.start_run(prepared_pages(), client)
        client.wait_started([1, 2, 3, 4])
        client.release(2)
        client.wait_started([5])
        failed = self.store.wait_completed([2])
        self.assertEqual(failed["batch_results"][0]["status"], "failed")
        self.assertEqual(failed["answers"], [])
        client.release(3)
        client.wait_started([6])
        run = self.finish_run(thread, outcome, client)
        self.assertEqual([item["status"] for item in run["batch_results"]],
                         ["ok", "failed", "invalid_output", "ok", "truncated", "ok"])
        self.assertEqual(run["status"], "truncated")
        self.assertEqual(run["api_calls"], 6)
        self.assertEqual(sorted(client.started), list(range(1, 7)))
        self.assertNotIn("PRIVATE_PROVIDER_SENTINEL", json.dumps(run))
        self.assertEqual(run["usage"], {"input_tokens": None, "output_tokens": None})
        plan = prepare_grading(run, self.store.structured_bundle_for_run(run))
        self.assertEqual(len(plan["cases"]), 8)
        failed_questions = [item for item in plan["inventory"] if item["solver_status"] in ("failed", "invalid_output")]
        self.assertEqual(len(failed_questions), 2)
        self.assertTrue(all(item["answer_id"] is None for item in failed_questions))
        self.assertIsNone(build_exam_score(plan["inventory"], [])["percent"])

    def test_smaller_plan_uses_only_needed_workers_and_old_missing_metadata_remains_readable(self):
        client = ControlledClient(2)
        thread, outcome = self.start_run(prepared_pages(2), client)
        client.wait_started([1, 2])
        run = self.finish_run(thread, outcome, client)
        self.assertEqual(run["solver_concurrency"], 2)
        self.assertEqual(client.peak_active, 2)
        legacy = deepcopy(run)
        legacy.pop("solver_concurrency")
        self.store._write(legacy)
        self.assertEqual(self.store.run(run["id"]), legacy)

    def test_invalid_structured_label_is_isolated_before_building_inventory(self):
        client = ControlledClient(2, {1: answer_response(1, problem="1\x7f")})
        thread, outcome = self.start_run(prepared_pages(2), client)
        client.wait_started([1, 2])
        run = self.finish_run(thread, outcome, client)
        self.assertEqual(run["status"], "truncated")
        self.assertEqual([item["status"] for item in run["batch_results"]], ["invalid_output", "ok"])
        self.assertEqual([answer["id"] for answer in run["answers"]], ["batch_2_q_1", "batch_2_q_2"])
        self.assertEqual(run["api_calls"], 2)
        self.assertEqual(len(run["solver_questions"]["questions"]), 3)
        self.assertIn("\\u007f", run["batch_results"][0]["raw_response"])

    def test_explicit_serial_option_starts_next_group_only_after_completion(self):
        client = ControlledClient(2)
        thread, outcome = self.start_run(prepared_pages(2), client, concurrency=1)
        client.wait_started([1])
        with client.condition:
            self.assertEqual(client.started, [1])
        client.release(1)
        client.wait_started([2])
        run = self.finish_run(thread, outcome, client)
        self.assertEqual(run["solver_concurrency"], 1)
        self.assertEqual(client.peak_active, 1)

    def test_invalid_concurrency_fails_before_any_request_or_saved_run(self):
        for invalid in (0, 5, -1, True, 1.5, "4", None):
            with self.subTest(invalid=invalid):
                client = ControlledClient(2)
                with self.assertRaises(HarnessError):
                    run_pages(self.store, prepared_pages(2), client, concurrency=invalid)
                self.assertEqual(client.calls, [])
                self.assertEqual(self.store.checkpoints, [])


if __name__ == "__main__":
    unittest.main()
