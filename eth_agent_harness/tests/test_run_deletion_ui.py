"""Run deletion uses invented local records only; no credentials or providers."""
from copy import deepcopy
import json
from unittest.mock import patch

from eth_harness.storage import HarnessError
from eth_harness.ui_server import ExamDemoClient, UIApp, make_server
import test_assessment_store as assessment_fixtures
import test_ui as fixtures


class RunDeletionWorkflowTests(fixtures.UITestCase):
    def setUp(self):
        super().setUp()
        self.app = UIApp(self.root, demo_only=True)
        self.exam_id = self.app.exam_store.catalog()[0]["id"]

    def saved_run(self):
        return self.app.exam_store.run_exam(self.exam_id, ExamDemoClient())

    def assessment(self, run_id):
        run = self.app.exam_store.run(run_id)
        materials = [{"answer_id": answer["id"], "question": "Invented mechanics question.",
                      "reference_solution": "", "rubric": [
                          {"id": "correct", "description": "Correct result.", "max_points": 1}]}
                     for answer in run["answers"]]
        return self.app.assessment_store.assess(run, materials, assessment_fixtures.FakePipeline(), concurrency=1)

    def active(self, **metadata):
        identifier = "invented-active-job"
        self.app._jobs[identifier] = {"id": identifier, "status": "running", "kind": "assessment",
                                      "exam_id": self.exam_id, "run_id": None, **metadata}
        self.app._active[identifier] = None

    def test_selected_run_and_its_assessments_deleted_without_other_data(self):
        selected, preserved = self.saved_run(), self.saved_run()
        selected_grade = self.assessment(selected)
        preserved_grade = self.assessment(preserved)
        source = self.app.exam_store.output_dir / "synthetic-mechanics.paddle.md"
        source_before = source.read_bytes()
        pdf = self.root / "invented-pdf-source.pdf"
        pdf.write_bytes(b"%PDF-1.4 invented untouched source")
        private = self.root / "private" / "invented-snapshot.txt"
        private.write_text("Invented unrelated private snapshot.")
        kept_record = deepcopy(self.app.exam_store.run(preserved))
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("Deletion is offline")):
            result = self.app.delete_exam_runs({"run_ids": [selected]})
        self.assertEqual(result["deleted_run_ids"], [selected])
        self.assertEqual(result["deleted_assessments"], 1)
        self.assertFalse(self.app.exam_store._record_path(selected).exists())
        self.assertFalse(self.app.assessment_store._path(selected_grade["id"]).exists())
        self.assertEqual(self.app.exam_store.run(preserved), kept_record)
        self.assertEqual(self.app.assessment_store.get(preserved_grade["id"]), preserved_grade)
        self.assertEqual(source.read_bytes(), source_before)
        self.assertEqual(pdf.read_bytes(), b"%PDF-1.4 invented untouched source")
        self.assertEqual(private.read_text(), "Invented unrelated private snapshot.")
        self.assertEqual([item["id"] for item in self.app.exam_detail(self.exam_id)["runs"]], [preserved])

    def test_multiple_selected_runs_deleted_together_and_source_stays_available(self):
        selected = [self.saved_run(), self.saved_run()]
        result = self.app.delete_exam_runs({"run_ids": selected})
        self.assertEqual(set(result["deleted_run_ids"]), set(selected))
        self.assertEqual(result["deleted_assessments"], 0)
        detail = self.app.exam_detail(self.exam_id)
        self.assertEqual(detail["runs"], [])
        self.assertTrue(detail["available"])

    def test_invalid_payloads_rejected_without_mutating_saved_run(self):
        run_id = self.saved_run()
        before = self.app.exam_store._record_path(run_id).read_bytes()
        invalid = [None, [], {}, {"run_id": run_id}, {"run_ids": []}, {"run_ids": run_id},
                   {"run_ids": [run_id, run_id]}, {"run_ids": [None]}, {"run_ids": [True]},
                   {"run_ids": ["../outside"]}, {"run_ids": [run_id], "all": True}]
        for payload in invalid:
            with self.subTest(payload=payload), self.assertRaises(HarnessError):
                self.app.delete_exam_runs(payload)
            self.assertEqual(self.app.exam_store._record_path(run_id).read_bytes(), before)

    def test_unknown_run_in_batch_rejects_entire_selection(self):
        run_id = self.saved_run()
        before = self.app.exam_store._record_path(run_id).read_bytes()
        with self.assertRaises(HarnessError):
            self.app.delete_exam_runs({"run_ids": [run_id, "run_" + "f" * 32]})
        self.assertEqual(self.app.exam_store._record_path(run_id).read_bytes(), before)

    def test_running_assessment_or_retry_protects_its_source_run(self):
        run_id = self.saved_run()
        for metadata in ({"run_id": run_id}, {"kind": "exam", "source_run_id": run_id},
                         {"kind": "pdf", "source_run_id": run_id}):
            with self.subTest(metadata=metadata):
                self.active(**metadata)
                with self.assertRaises(HarnessError):
                    self.app.delete_exam_runs({"run_ids": [run_id]})
                self.assertTrue(self.app.exam_store._record_path(run_id).exists())
                self.app._active.clear()
                self.app._jobs.clear()

    def test_unknown_running_solver_id_protects_running_same_exam_snapshot(self):
        run_id = self.saved_run()
        record = self.app.exam_store.run(run_id)
        record["status"] = "running"
        self.app.exam_store._write(record)
        self.active(kind="exam")
        with self.assertRaises(HarnessError):
            self.app.delete_exam_runs({"run_ids": [run_id]})
        self.assertTrue(self.app.exam_store._record_path(run_id).exists())

    def test_completed_history_can_be_deleted_while_another_same_exam_run_is_active(self):
        run_id = self.saved_run()
        self.active(kind="exam")
        result = self.app.delete_exam_runs({"run_ids": [run_id]})
        self.assertEqual(result["deleted_run_ids"], [run_id])
        self.assertTrue(self.app.status()["busy"])

    def test_active_selection_blocks_batch_before_deleting_other_selected_run(self):
        completed, busy = self.saved_run(), self.saved_run()
        self.active(run_id=busy)
        with self.assertRaises(HarnessError):
            self.app.delete_exam_runs({"run_ids": [completed, busy]})
        self.assertTrue(self.app.exam_store._record_path(completed).exists())
        self.assertTrue(self.app.exam_store._record_path(busy).exists())

    def test_stale_loaded_run_cannot_start_assessment_or_retry_after_deletion(self):
        run_id = self.saved_run()
        self.app.delete_exam_runs({"run_ids": [run_id]})
        for options in ({"kind": "assessment", "run_id": run_id},
                        {"kind": "exam", "source_run_id": run_id, "retry_part": {"question_id": "1a"}}):
            with self.subTest(options=options), \
                    patch("eth_harness.ui_server.threading.Thread", side_effect=AssertionError("No stale worker")), \
                    self.assertRaises(HarnessError):
                self.app._start(lambda job_id: run_id, exam_id=self.exam_id, **options)
        self.assertFalse(self.app.status()["busy"])


class RunDeletionHTTPTests(fixtures.UITestCase):
    request = fixtures.UIHTTPTests.request

    def setUp(self):
        super().setUp()
        with patch("eth_harness.ui_server.LocalServer", fixtures.MemoryServer):
            self.server = make_server(self.root, port=0, demo_only=True)
        self.app = self.server.app

    def test_post_route_forwards_exact_payload_and_returns_result(self):
        payload = {"run_ids": ["run_" + "a" * 32, "run_" + "b" * 32]}
        result = {"deleted_run_ids": payload["run_ids"], "deleted_assessments": 2, "warnings": []}
        with patch.object(self.app, "delete_exam_runs", return_value=result) as delete:
            status, headers, body = self.request("/api/exam-runs-delete", "POST", payload)
        self.assertEqual(status, 200)
        self.assertEqual(headers["content-type"], "application/json; charset=utf-8")
        self.assertEqual(json.loads(body), result)
        delete.assert_called_once_with(payload)

    def test_route_checks_authentication_host_and_origin_before_deletion(self):
        cases = [({}, False), ({"X-UI-Token": "invented-wrong-token"}, False),
                 ({"Host": "attacker.invalid:8765"}, True),
                 ({"Origin": "https://attacker.invalid"}, True),
                 ({"Sec-Fetch-Site": "cross-site"}, True)]
        with patch.object(self.app, "delete_exam_runs", side_effect=AssertionError("No unauthorized deletion")) as delete:
            for headers, authenticated in cases:
                with self.subTest(headers=headers, authenticated=authenticated):
                    status, _, _ = self.request("/api/exam-runs-delete", "POST",
                                                {"run_ids": ["run_" + "a" * 32]}, headers=headers,
                                                authenticated=authenticated)
                    self.assertEqual(status, 400)
            delete.assert_not_called()

    def test_get_request_cannot_delete_runs(self):
        with patch.object(self.app, "delete_exam_runs", side_effect=AssertionError("GET cannot delete")) as delete:
            self.assertGreaterEqual(self.request("/api/exam-runs-delete")[0], 400)
            delete.assert_not_called()

    def test_demo_run_can_be_deleted_through_authenticated_post(self):
        run_id = self.finish(self.app, self.app.start_exam_demo())["run_id"]
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("Deletion is offline")):
            status, _, body = self.request("/api/exam-runs-delete", "POST", {"run_ids": [run_id]})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["deleted_run_ids"], [run_id])
        self.assertFalse(self.app.exam_store._record_path(run_id).exists())

    def test_invalid_selection_returns_error_and_keeps_saved_run(self):
        run_id = self.finish(self.app, self.app.start_exam_demo())["run_id"]
        status, _, body = self.request("/api/exam-runs-delete", "POST", {"run_ids": [run_id, "../outside"]})
        self.assertEqual(status, 400)
        self.assertIn("error", json.loads(body))
        self.assertTrue(self.app.exam_store._record_path(run_id).exists())
