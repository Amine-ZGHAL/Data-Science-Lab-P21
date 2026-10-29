"""Disk-only image deduplication using invented snapshots and temporary stores."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eth_harness.assessment_store import AssessmentStore, _inflate_images, _pack_images
from eth_harness.storage import HarnessError

from test_assessment_store import FakePipeline, invented_run
from test_multimodal_grading import image_snapshot


def invented_inputs(count=2, *, images=True):
    run = invented_run()
    run["answers"] = [{"id": f"q{i}", "problem": "1", "subproblem": str(i),
                       "answer": "Invented candidate answer.", "selected_option": None}
                      for i in range(1, count + 1)]
    question = image_snapshot("exam/page-1.png")
    official = image_snapshot("official/page-1.png", (200, 100, 30))
    materials = [{"answer_id": answer["id"], "question": "Explain the labelled subpart.",
                  "rubric": [], "reference_solution": "Official solution text."}
                 for answer in run["answers"]]
    cases = [{"question_id": answer["id"], "question": material["question"], "context": "Invented shared context.",
              "answer": {"text": answer["answer"], "selected_option": None}, "rubric": [],
              "reference_solution": material["reference_solution"],
              **({"images": [question], "reference_images": [official]} if images else {})}
             for answer, material in zip(run["answers"], materials)]
    return run, materials, cases


class AssessmentImageStorageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.store = AssessmentStore(self.root)

    def assess(self, count=2, *, failed=(), images=True):
        run, materials, cases = invented_inputs(count, images=images)
        pipeline = FakePipeline(failed=failed)
        pipeline.budget = None
        record = self.store.assess(run, materials, pipeline, cases=cases)
        return record, pipeline

    def disk(self, record):
        return json.loads(self.store._path(record["id"]).read_text())

    def test_one_shared_solution_page_for_100_parts_is_stored_once_and_rehydrates_identically(self):
        run, materials, cases = invented_inputs(100)
        originals = deepcopy((run, materials, cases))
        pipeline = FakePipeline()
        pipeline.budget = None
        record = self.store.assess(run, materials, pipeline, cases=cases)
        packed = self.disk(record)
        self.assertEqual(len(packed["image_assets"]), 2)
        raw = self.store._path(record["id"]).read_text()
        for field in ("images", "reference_images"):
            snapshot = record["cases"][0][field][0]
            self.assertEqual(raw.count(snapshot["data_url"]), 1)
            self.assertEqual(packed["image_assets"][snapshot["sha256"]], snapshot["data_url"])
            for item in packed["cases"]:
                self.assertEqual(set(item[field][0]), {"path", "sha256", "mime_type"})
        self.assertNotIn("image_assets", record)
        self.assertEqual((run, materials, cases), originals)
        self.assertEqual(self.store.get(record["id"]), record)
        self.assertEqual(len(pipeline.calls), 100)
        self.assertTrue(all(item["reference_images"] == cases[0]["reference_images"] for item in pipeline.calls))

    def test_canonical_hash_matches_previous_hydrated_json_encoding(self):
        _, _, cases = invented_inputs()
        cases[0]["context"] = "Invented Unicode: é ∂ 水"
        expected = hashlib.sha256(json.dumps(cases, ensure_ascii=True, sort_keys=True, allow_nan=False).encode()).hexdigest()
        self.assertEqual(self.store._input_hash(cases), expected)
        record, _ = self.assess()
        self.assertEqual(self.store.get(record["id"])["input_sha256"], record["input_sha256"])

    def test_disk_size_limit_is_applied_after_deduplication(self):
        record, _ = self.assess(10)
        packed_size = len((json.dumps(_pack_images(record), ensure_ascii=True, allow_nan=False, indent=2) + "\n").encode())
        inline_size = len((json.dumps(record, ensure_ascii=True, allow_nan=False, indent=2) + "\n").encode())
        self.assertGreater(inline_size, packed_size)
        with patch("eth_harness.assessment_store.MAX_RECORD_BYTES", packed_size):
            self.store._write(record)
            self.assertEqual(self.store.get(record["id"]), record)
        with patch("eth_harness.assessment_store.MAX_RECORD_BYTES", 2):
            with self.assertRaises(HarnessError):
                self.store._write(record)

    def test_helpers_do_not_mutate_records_or_shared_snapshot_objects(self):
        record, _ = self.assess()
        record["cases"][1]["images"] = record["cases"][0]["images"]
        original = deepcopy(record)
        packed = _pack_images(record)
        packed_original = deepcopy(packed)
        inflated = _inflate_images(packed)
        self.assertEqual(record, original)
        self.assertEqual(packed, packed_original)
        self.assertEqual(inflated, original)
        inflated["cases"][0]["reference_images"][0]["path"] = "changed.png"
        self.assertEqual(record, original)
        self.assertEqual(packed, packed_original)

    def test_old_inline_image_records_remain_readable_and_can_be_rewritten(self):
        record, _ = self.assess()
        path = self.store._path(record["id"])
        path.write_text(json.dumps(record))
        self.assertNotIn("image_assets", self.disk(record))
        self.assertEqual(self.store.get(record["id"]), record)
        self.store._write(record)
        self.assertIn("image_assets", self.disk(record))
        self.assertEqual(self.store.get(record["id"]), record)

    def test_text_only_records_keep_existing_disk_and_public_shapes(self):
        record, _ = self.assess(images=False)
        self.assertNotIn("image_assets", self.disk(record))
        self.assertEqual(self.disk(record), record)
        self.assertEqual(self.store.get(record["id"]), record)

    def test_corrupt_missing_unused_and_malformed_assets_are_rejected(self):
        record, _ = self.assess()
        original = self.disk(record)
        digest = record["cases"][0]["reference_images"][0]["sha256"]
        other = image_snapshot("unused.png", (1, 2, 3))
        mutations = [
            lambda value: value["image_assets"].__setitem__(digest, "data:image/png;base64,invalid!"),
            lambda value: value["image_assets"].__setitem__(digest, other["data_url"]),
            lambda value: value["image_assets"].pop(digest),
            lambda value: value["image_assets"].__setitem__(other["sha256"], other["data_url"]),
            lambda value: value["cases"][0]["reference_images"][0].__setitem__("sha256", "0" * 64),
            lambda value: value["cases"][0]["images"][0].__setitem__("data_url", other["data_url"]),
            lambda value: value["cases"][0].__setitem__("reference_images", "invalid"),
            lambda value: value.__setitem__("image_assets", []),
            lambda value: value["image_assets"].__setitem__("not-a-digest", other["data_url"]),
        ]
        path = self.store._path(record["id"])
        for index, mutate in enumerate(mutations):
            corrupt = deepcopy(original)
            mutate(corrupt)
            path.write_text(json.dumps(corrupt))
            with self.subTest(index=index), self.assertRaises(HarnessError):
                self.store.get(record["id"])
            self.assertEqual(json.loads(path.read_text()), corrupt)

    def test_swapping_valid_reference_assets_still_fails_original_input_hash(self):
        record, _ = self.assess()
        packed = self.disk(record)
        packed["cases"][0]["reference_images"][0]["sha256"] = record["cases"][0]["images"][0]["sha256"]
        self.store._path(record["id"]).write_text(json.dumps(packed))
        with self.assertRaises(HarnessError):
            self.store.get(record["id"])

    def test_retry_receives_full_frozen_pixels_and_preserves_parent(self):
        first, _ = self.assess(failed={"q2"})
        original_disk = self.store._path(first["id"]).read_bytes()
        retry_pipeline = FakePipeline()
        retry_pipeline.budget = None
        second = self.store.retry(first["id"], retry_pipeline)
        self.assertEqual(second["status"], "complete")
        self.assertEqual(second["parent_id"], first["id"])
        self.assertEqual(second["cases"], first["cases"])
        self.assertEqual(second["input_sha256"], first["input_sha256"])
        self.assertEqual(retry_pipeline.calls, [first["cases"][1]])
        self.assertEqual(self.store.get(first["id"]), first)
        self.assertEqual(self.store._path(first["id"]).read_bytes(), original_disk)
        self.assertEqual(self.store.get(second["id"]), second)
        self.assertIn("image_assets", self.disk(second))

    def test_conflicting_data_urls_for_one_digest_are_never_rewritten(self):
        record, _ = self.assess()
        original = self.store._path(record["id"]).read_bytes()
        # Packing itself must not silently replace conflicting content, even
        # if its caller accidentally bypasses the normal case validation.
        snapshot = record["cases"][0]["images"][0]
        different = image_snapshot("exam/page-1.png", (1, 2, 3))
        record["cases"][1]["images"][0] = {**snapshot, "data_url": different["data_url"]}
        with self.assertRaisesRegex(HarnessError, "conflicts"):
            _pack_images(record)
        self.assertEqual(self.store._path(record["id"]).read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
