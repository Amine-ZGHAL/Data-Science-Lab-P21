"""Persistent split reuse tests using only invented temporary Markdown."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import stat
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock

from eth_harness.client import Completion
from eth_harness.markdown_split_store import MarkdownSplitStore, POLICY, SCHEMA_VERSION
from eth_harness.markdown_splitter import split_markdown
from eth_harness.storage import HarnessError


MARKDOWN = ("# Invented exam\nUse SI units.\n## Problem 1\n"
            "(a) Compute 2 + 3.\n(b) Double the preceding result.\n"
            "## Problem 2\nCompute 9 - 4.\n")


def created(markdown=MARKDOWN, *, model="invented/structurer", run_id="run_" + "a" * 32):
    metadata = {"questions": [{"problem": "1", "start_line": 3, "end_line": 5},
                              {"problem": "2", "start_line": 6, "end_line": 7}],
                "context_ranges": [{"start_line": 1, "end_line": 2}], "warnings": []}

    class FakeClient:
        def complete(self, messages, max_tokens=None):
            return Completion(json.dumps(metadata), 70, 20, "stop")

    split, preparation = split_markdown(FakeClient(), markdown)
    return {"split": split, "preparation": preparation,
            "structuring_model": model, "origin_run_id": run_id}


def _resolve_in_process(root, start, results):
    start.wait(timeout=10)

    def factory():
        descriptor = os.open(Path(root) / "invented-factory-calls", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(descriptor, "w") as stream:
            stream.write("factory called\n")
        time.sleep(0.05)
        return created()

    entry, hit = MarkdownSplitStore(root).resolve(MARKDOWN, factory)
    results.put((entry["source_sha256"], hit))


class MarkdownSplitStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.store = MarkdownSplitStore(self.root)
        self.path = self.store.area / (hashlib.sha256(MARKDOWN.encode()).hexdigest() + ".json")

    def seed(self):
        return self.store.resolve(MARKDOWN, created)[0]

    def test_identical_source_reuses_split_independently_of_models(self):
        first, hit = self.store.resolve(MARKDOWN, created)
        self.assertFalse(hit)
        factory = Mock(side_effect=AssertionError("No second structuring call"))
        second, hit = self.store.resolve(MARKDOWN, factory)
        self.assertTrue(hit)
        self.assertEqual(first, second)
        self.assertEqual(second["structuring_model"], "invented/structurer")
        self.assertEqual(second["origin_run_id"], "run_" + "a" * 32)
        factory.assert_not_called()

    def test_cache_entry_contains_only_boundaries_and_original_preparation_provenance(self):
        entry = self.seed()
        self.assertEqual(set(entry), {"split", "preparation", "structuring_model", "origin_run_id",
                                     "schema_version", "policy", "source_sha256", "created_at"})
        self.assertEqual(entry["schema_version"], SCHEMA_VERSION)
        self.assertEqual(entry["policy"], POLICY)
        self.assertEqual(entry["source_sha256"], hashlib.sha256(MARKDOWN.encode()).hexdigest())
        self.assertEqual(entry["preparation"]["source"], "model")
        self.assertEqual(entry["preparation"]["api_calls"], 1)
        self.assertNotIn("answers", entry)
        self.assertNotIn("solutions", entry)
        self.assertNotIn("rubric", entry)

    def test_restart_and_absent_source_run_do_not_need_another_factory(self):
        original = self.seed()
        self.assertFalse((self.root / "results" / "exams").exists())
        restarted = MarkdownSplitStore(self.root)
        entry, hit = restarted.resolve(MARKDOWN, lambda: self.fail("Persisted split should survive restart"))
        self.assertTrue(hit)
        self.assertEqual(entry, original)

    def test_every_exact_source_change_creates_an_independent_split(self):
        self.seed()
        for changed in (MARKDOWN + "\n", MARKDOWN.replace("2 + 3", "2 + 4"),
                        MARKDOWN.replace("\n", "\r\n")):
            with self.subTest(changed=repr(changed[-5:])):
                entry, hit = self.store.resolve(changed, lambda: created(changed))
                self.assertFalse(hit)
                self.assertEqual(entry["source_sha256"], hashlib.sha256(changed.encode()).hexdigest())
                self.assertEqual(entry["split"]["questions"][0]["markdown"],
                                 "".join(changed.splitlines(keepends=True)[2:5]))
        self.assertEqual(len(list(self.store.area.glob("*.json"))), 4)

    def test_returned_and_factory_objects_cannot_mutate_saved_cache(self):
        source = created()
        original = deepcopy(source)
        first, _ = self.store.resolve(MARKDOWN, lambda: source)
        source["split"]["questions"][0]["markdown"] = "Not an exam"
        first["split"]["questions"][0]["markdown"] = "Not a question"
        reused, hit = self.store.resolve(MARKDOWN, lambda: self.fail("Unexpected split"))
        self.assertTrue(hit)
        self.assertEqual(reused["split"], original["split"])

    def test_simultaneous_instances_call_exactly_one_factory(self):
        started = threading.Barrier(2)
        calls = []

        def run(model):
            started.wait(timeout=5)

            def factory():
                calls.append(model)
                time.sleep(0.05)
                return created(model=model)

            return MarkdownSplitStore(self.root).resolve(MARKDOWN, factory)

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(run, model) for model in ("invented/A", "invented/B")]
            values = [future.result(timeout=10) for future in futures]
        self.assertEqual(len(calls), 1)
        self.assertEqual(sorted(hit for _, hit in values), [False, True])
        self.assertEqual(values[0][0], values[1][0])

    def test_different_source_factories_can_run_concurrently(self):
        both_inside = threading.Barrier(2)

        def run(markdown):
            def factory():
                both_inside.wait(timeout=5)
                return created(markdown)

            return self.store.resolve(markdown, factory)

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(run, markdown) for markdown in (MARKDOWN, MARKDOWN + "\n")]
            self.assertEqual([future.result(timeout=10)[1] for future in futures], [False, False])

    def test_separate_processes_share_the_per_source_file_lock(self):
        context = multiprocessing.get_context("spawn")
        start, results = context.Event(), context.Queue()
        processes = [context.Process(target=_resolve_in_process, args=(str(self.root), start, results))
                     for _ in range(2)]
        try:
            for process in processes:
                process.start()
            start.set()
            entries = [results.get(timeout=15) for _ in processes]
            for process in processes:
                process.join(timeout=10)
                self.assertEqual(process.exitcode, 0)
            self.assertEqual(sorted(hit for _, hit in entries), [False, True])
            self.assertEqual(entries[0][0], entries[1][0])
            self.assertEqual((self.root / "invented-factory-calls").read_text(), "factory called\n")
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5)
            results.close()
            results.join_thread()

    def test_failed_split_is_returned_but_never_cached(self):
        failed = created()
        failed["split"] = None
        failed["preparation"].update(status="failed", error="Invented provider failure",
                                     raw_response="", finish_reason=None)
        entry, hit = self.store.resolve(MARKDOWN, lambda: failed)
        self.assertFalse(hit)
        self.assertIsNone(entry["split"])
        self.assertFalse(self.path.exists())
        succeeding, hit = self.store.resolve(MARKDOWN, created)
        self.assertFalse(hit)
        self.assertIsNotNone(succeeding["split"])
        self.assertTrue(self.path.exists())

    def test_factory_exception_does_not_leave_partial_entry(self):
        def fail():
            raise HarnessError("Invented failure")

        with self.assertRaisesRegex(HarnessError, "Invented failure"):
            self.store.resolve(MARKDOWN, fail)
        self.assertFalse(self.path.exists())
        self.assertFalse(list(self.store.area.glob("*.tmp")))
        self.assertFalse(self.store.resolve(MARKDOWN, created)[1])

    def test_corrupt_json_is_regenerated_and_then_reused(self):
        self.seed()
        for corrupt in (b"{not JSON", b"\xff", b'{"split":1,"split":2}'):
            with self.subTest(corrupt=corrupt):
                self.path.write_bytes(corrupt)
                self.assertFalse(self.store.resolve(MARKDOWN, created)[1])
                self.assertTrue(self.store.resolve(MARKDOWN, lambda: self.fail("Must reuse repaired split"))[1])

    def test_stale_or_tampered_entries_are_regenerated(self):
        original = self.seed()
        mutations = {
            "version": lambda value: value.update(schema_version=SCHEMA_VERSION + 1),
            "boolean version": lambda value: value.update(schema_version=True),
            "policy": lambda value: value.update(policy="obsolete-policy"),
            "source hash": lambda value: value.update(source_sha256="0" * 64),
            "question text": lambda value: value["split"]["questions"][0].update(markdown="Changed text"),
            "context": lambda value: value["split"].update(context="Invented changed context"),
            "pages": lambda value: value["split"]["questions"][0].update(source_pages=[4]),
            "origin": lambda value: value.update(origin_run_id="../unsafe"),
            "request provenance": lambda value: value["preparation"].update(source="cached", api_calls=0),
            "request metadata": lambda value: value["preparation"].update(raw_response='{"answers":[]}'),
            "timestamp": lambda value: value.update(created_at="not a date"),
            "extra fields": lambda value: value.update(answers=[]),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                damaged = deepcopy(original)
                mutate(damaged)
                self.path.write_text(json.dumps(damaged), encoding="utf-8")
                entry, hit = self.store.resolve(MARKDOWN, created)
                self.assertFalse(hit)
                self.assertEqual(entry["split"], original["split"])
                self.assertEqual(json.loads(self.path.read_text())["policy"], POLICY)

    def test_invalid_factory_data_is_rejected_without_persisting(self):
        for mutation in (
            lambda value: value.update(answers=[]),
            lambda value: value.update(split=None),
            lambda value: value["split"]["questions"][0].update(markdown="Changed snapshot"),
            lambda value: value["preparation"].update(source="cached", api_calls=0),
            lambda value: value["preparation"].update(finish_reason="length"),
            lambda value: value.update(structuring_model="invented\nmodel"),
        ):
            with self.subTest(mutation=mutation):
                data = created()
                mutation(data)
                with self.assertRaises(HarnessError):
                    self.store.resolve(MARKDOWN, lambda: data)
                self.assertFalse(self.path.exists())

    def test_invalid_source_fails_before_factory(self):
        for invalid in (None, "", " \n", "bad\x00text", "\ud800"):
            with self.subTest(source=repr(invalid)):
                with self.assertRaises(HarnessError):
                    self.store.resolve(invalid, lambda: self.fail("Invalid Markdown reached factory"))

    def test_private_permissions_and_atomic_output(self):
        self.seed()
        self.assertEqual(stat.S_IMODE(self.store.area.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
        lock = self.store.area / ("." + self.path.stem + ".lock")
        self.assertEqual(stat.S_IMODE(lock.stat().st_mode), 0o600)
        self.assertFalse(list(self.store.area.glob("*.tmp")))
        self.path.chmod(0o644)
        self.store.area.chmod(0o755)
        self.assertTrue(self.store.resolve(MARKDOWN, lambda: self.fail("Expected cached value"))[1])
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.store.area.stat().st_mode), 0o700)

    def test_symlinked_results_directory_is_rejected(self):
        outside = self.root / "outside"
        outside.mkdir()
        (self.root / "results").symlink_to(outside, target_is_directory=True)
        with self.assertRaises(HarnessError):
            self.store.resolve(MARKDOWN, lambda: self.fail("Unsafe path reached factory"))
        self.assertFalse(list(outside.iterdir()))

    def test_symlinked_cache_directory_is_rejected(self):
        outside = self.root / "outside"
        outside.mkdir()
        self.store.area.parent.mkdir()
        self.store.area.symlink_to(outside, target_is_directory=True)
        with self.assertRaises(HarnessError):
            self.store.resolve(MARKDOWN, lambda: self.fail("Unsafe path reached factory"))
        self.assertFalse(list(outside.iterdir()))

    def test_symlinked_cache_file_is_rejected_and_target_is_untouched(self):
        self.seed()
        outside = self.root / "outside.json"
        outside.write_text("Invented outside data", encoding="utf-8")
        self.path.unlink()
        self.path.symlink_to(outside)
        with self.assertRaises(HarnessError):
            self.store.resolve(MARKDOWN, lambda: self.fail("Unsafe file reached factory"))
        self.assertEqual(outside.read_text(), "Invented outside data")

    def test_symlinked_lock_is_rejected_and_target_is_untouched(self):
        self.seed()
        outside = self.root / "outside.lock"
        outside.write_text("Invented outside lock", encoding="utf-8")
        lock = self.store.area / ("." + self.path.stem + ".lock")
        lock.unlink()
        lock.symlink_to(outside)
        with self.assertRaises(HarnessError):
            self.store.resolve(MARKDOWN, lambda: self.fail("Unsafe lock reached factory"))
        self.assertEqual(outside.read_text(), "Invented outside lock")


if __name__ == "__main__":
    unittest.main()
