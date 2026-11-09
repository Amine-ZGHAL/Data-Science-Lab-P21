"""Synthetic export checks; never discover or read real saved assessments."""
import copy
import json
import unittest
from unittest.mock import Mock, patch

from eth_harness.exam_accuracy_export import export_snapshot
from eth_harness.storage import HarnessError


class AccuracyExportTests(unittest.TestCase):
    def fixture(self):
        assessment_id = "assessment_" + "a" * 32
        score = {"points": 4, "max_points": 10}
        item = {"id": "synthetic", "exam_id": "synthetic_exam", "exam_label": "Synthetic",
                "model": "SYNTHETIC", "run_id": "run_" + "b" * 32,
                "assessment_id": assessment_id, "score": score}
        record = {"run_id": item["run_id"], "exam_id": item["exam_id"],
                  "exam_score": {**score, "items": [{"private": "PRIVATE_SENTINEL"}]},
                  "cases": ["PRIVATE_SENTINEL"], "materials": "PRIVATE_SENTINEL"}
        manifest = {"batch_id": "batch_" + "c" * 32, "items": [item]}
        return manifest, record

    def test_exports_only_fixed_projection_and_does_not_modify_records(self):
        manifest, record = self.fixture()
        before = copy.deepcopy(record)
        store = Mock()
        store.get.return_value = record
        with patch("eth_harness.exam_accuracy_export.aggregate_exam_accuracy", return_value={"overall_percent": 40}):
            result = export_snapshot(manifest, store)
        self.assertNotIn("PRIVATE_SENTINEL", json.dumps(result))
        self.assertEqual(record, before)
        self.assertEqual(result["items"][0]["accuracy"], {"overall_percent": 40})
        self.assertEqual(store.method_calls, [("get", (manifest["items"][0]["assessment_id"],), {})])

    def test_stale_score_is_rejected(self):
        manifest, record = self.fixture()
        record["exam_score"]["points"] = 5
        store = Mock()
        store.get.return_value = record
        with self.assertRaises(HarnessError):
            export_snapshot(manifest, store)

    def test_duplicate_selections_rejected_before_read(self):
        manifest, _ = self.fixture()
        manifest["items"] *= 2
        store = Mock()
        with self.assertRaises(HarnessError):
            export_snapshot(manifest, store)
        store.get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
