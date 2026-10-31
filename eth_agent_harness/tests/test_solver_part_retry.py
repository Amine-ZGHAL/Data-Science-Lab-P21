"""Selected solver retries use invented snapshots only and no live inference."""

import base64
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eth_harness.exams import ExamStore
from eth_harness.question_solver import request_totals
from eth_harness.storage import HarnessError
from eth_harness.structured_exams import prepare_grading
from test_multimodal_grading import image_snapshot, image_urls
from test_pdf_runs import PdfFixtures, response
from test_question_solver import FakeClient, completed, prepared_response, questions


class QuestionRetryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.root = self.base / "app"
        self.root.mkdir()
        self.output = self.base / "invented-extractions"
        self.bundle = self.output / "invented"
        self.bundle.mkdir(parents=True)
        document = questions()
        third = deepcopy(document["questions"][1])
        third.update(question_id="2", problem="2", subproblem="", question="THIRD_QUESTION: 4+4.")
        document["questions"].append(third)
        self.image = image_snapshot("assets/first.png")
        document["questions"][0]["images"] = [self.image["path"]]
        image_path = self.bundle / self.image["path"]
        image_path.parent.mkdir()
        image_path.write_bytes(base64.b64decode(self.image["data_url"].split(",", 1)[1]))
        (self.bundle / "questions.json").write_text(json.dumps(document))
        (self.bundle / "solutions.json").write_text("FORBIDDEN_SOLVER_REFERENCE")
        self.store = ExamStore(self.root, self.output)
        self.exam_id = self.store.catalog()[0]["id"]

    def solve(self, *replies):
        client = FakeClient(*(replies or (RuntimeError("synthetic first failure"), completed(), RuntimeError("synthetic third failure"))))
        return self.store.run(self.store.run_exam(self.exam_id, client, per_question=True))

    def test_one_failed_question_retried_parent_and_other_results_unchanged(self):
        parent = self.solve()
        items = deepcopy(parent["grading"]["items"])
        items[0].update(points=1, notes="Human mark on original answer")
        parent = self.store.save_grades(parent["id"], {"revision": 0, "finalized": False, "items": items})
        before = self.store._record_path(parent["id"]).read_bytes()
        client = FakeClient(completed({"answer": "New synthetic five.", "selected_option": "B"}, usage=(7, 9)))
        self.store._sources = lambda: self.fail("A retry must not discover extractor sources")
        identifier = self.store.retry_run(parent["id"], client, question_id="1a")
        child = self.store.run(identifier)
        self.assertEqual(len(client.calls), 1)
        self.assertIsNone(client.calls[0][1])
        self.assertEqual(image_urls(client.calls[0][0]), [self.image["data_url"]])
        self.assertNotIn("FORBIDDEN_SOLVER_REFERENCE", repr(client.calls))
        self.assertNotIn("SECOND_QUESTION", repr(client.calls))
        self.assertEqual(child["question_results"][1:], parent["question_results"][1:])
        self.assertEqual(child["question_preparation"], parent["question_preparation"])
        self.assertEqual(child["question_images"], parent["question_images"])
        self.assertEqual(child["parent_id"], parent["id"])
        self.assertEqual(child["retried_part"], {"question_id": "1a"})
        self.assertEqual(child["status"], "truncated")
        self.assertEqual(child["api_calls"], 3)
        self.assertEqual(child["usage"], request_totals(child["question_preparation"], child["question_results"])["usage"])
        self.assertEqual(child["grading"]["revision"], 0)
        by_id = {item["id"]: item for item in child["grading"]["items"]}
        self.assertIsNone(by_id["1a"]["points"])
        self.assertEqual(by_id["1a"]["notes"], "")
        self.assertEqual(by_id["1b"], items[0])
        self.assertEqual(child["grade_history"], [])
        self.assertEqual(self.store._record_path(parent["id"]).read_bytes(), before)
        self.assertEqual(self.store.run(parent["id"]), parent)

    def test_retrying_last_failed_question_recomputes_complete_status_and_totals(self):
        parent = self.solve(completed(), completed(), RuntimeError("synthetic failure"))
        client = FakeClient(completed(usage=(6, 4)))
        child = self.store.run(self.store.retry_run(parent["id"], client, question_id="2"))
        self.assertEqual((child["status"], child["error"], len(child["answers"])), ("ok", None, 3))
        self.assertEqual(child["usage"], {"input_tokens": 46, "output_tokens": 24})
        self.assertEqual(child["answers"][:2], parent["answers"])

    def test_interrupted_snapshot_can_retry_only_later_unattempted_question(self):
        parent = self.solve(completed(), completed(), completed())
        parent.update(status="running", error=None, question_results=parent["question_results"][:1], answers=parent["answers"][:1])
        parent.update(request_totals(parent["question_preparation"], parent["question_results"]))
        self.store._reset_retry_grades(parent)
        self.store._write(parent)
        client = FakeClient(completed())
        child = self.store.run(self.store.retry_run(parent["id"], client, question_id="2"))
        self.assertEqual(len(client.calls), 1)
        self.assertEqual([item["question_id"] for item in child["question_results"]], ["1a", "2"])
        self.assertEqual(child["status"], "truncated")
        plan = prepare_grading(child, {"questions": child["structured_questions"], "solutions": None, "rubric": None})
        self.assertEqual([item["solver_status"] for item in plan["inventory"]], ["ok", "pending", "ok"])
        self.assertEqual(self.store.run(parent["id"])["status"], "running")

    def test_failed_retry_keeps_original_failure_available_and_can_be_retried_again(self):
        parent = self.solve(completed(), RuntimeError("old failure"), completed())
        first = self.store.run(self.store.retry_run(parent["id"], FakeClient(RuntimeError("new failure")), question_id="1b"))
        second = self.store.run(self.store.retry_run(first["id"], FakeClient(completed()), question_id="1b"))
        self.assertEqual((first["status"], second["status"]), ("truncated", "ok"))
        self.assertEqual(second["parent_id"], first["id"])
        self.assertEqual(self.store.run(parent["id"]), parent)

    def test_validation_rejects_successful_unknown_or_wrong_kind_targets_before_calls(self):
        parent = self.solve()
        client = FakeClient()
        selectors = ({}, {"question_id": "1a", "batch_id": "batch_1"}, {"question_id": "1b"},
                     {"question_id": "missing"}, {"question_id": True}, {"batch_id": "batch_1"})
        for selector in selectors:
            with self.subTest(selector=selector), self.assertRaises(HarnessError):
                self.store.retry_run(parent["id"], client, **selector)
        self.assertEqual(client.calls, [])
        other = FakeClient()
        other.model = "different-model"
        with self.assertRaisesRegex(HarnessError, "original saved solver model"):
            self.store.retry_run(parent["id"], other, question_id="1a")
        self.assertEqual(other.calls, [])
        client.reasoning_effort = "high"
        with self.assertRaisesRegex(HarnessError, "reasoning"):
            self.store.retry_run(parent["id"], client, question_id="1a")

    def test_legacy_output_budget_does_not_cap_retry(self):
        parent = self.solve()
        parent["budget"] = 512
        self.store._write(parent)
        client = FakeClient(completed())
        child = self.store.run(self.store.retry_run(parent["id"], client, question_id="1a"))
        self.assertIsNone(client.calls[0][1])
        self.assertIsNone(child["budget"])

    def test_changed_truncated_answer_loses_its_mark_but_other_manual_marks_remain(self):
        parent = self.solve(completed(finish="length"), completed(), completed())
        items = deepcopy(parent["grading"]["items"])
        for item in items:
            item.update(points=2, max_points=3, notes="Original manual annotation")
        parent = self.store.save_grades(parent["id"], {"revision": 0, "finalized": True, "items": items})
        child = self.store.run(self.store.retry_run(parent["id"], FakeClient(completed()), question_id="1a"))
        self.assertEqual(child["grading"]["items"][0],
                         {"id": "1a", "problem": "1", "subproblem": "a", "points": None, "max_points": 3, "notes": ""})
        self.assertEqual(child["grading"]["items"][1:], parent["grading"]["items"][1:])
        self.assertFalse(child["grading"]["finalized"])
        self.assertEqual(child["grading"]["revision"], 0)

    def test_preparation_failure_and_legacy_whole_exam_fail_clearly(self):
        markdown = self.output / "synthetic.md"
        markdown.write_text("Invented markdown.")
        identifier = next(item["id"] for item in self.store.catalog() if item["filename"] == markdown.name)
        failed = self.store.run(self.store.run_exam(identifier, FakeClient(RuntimeError("synthetic preparation failure")), per_question=True))
        with self.assertRaisesRegex(HarnessError, "preparation failed"):
            self.store.retryable_run(failed["id"], question_id="1a")
        whole = self.store.run(self.store.run_exam(identifier, FakeClient(RuntimeError("synthetic whole failure"))))
        with self.assertRaisesRegex(HarnessError, "solved separately"):
            self.store.retryable_run(whole["id"], question_id="1a")

    def test_saved_markdown_inventory_is_not_prepared_again(self):
        markdown = self.output / "synthetic.md"
        markdown.write_text("Synthetic question-only markdown.")
        identifier = next(item["id"] for item in self.store.catalog() if item["filename"] == markdown.name)
        client = FakeClient(completed(prepared_response()), RuntimeError("synthetic first failure"), completed())
        parent = self.store.run(self.store.run_exam(identifier, client, per_question=True))
        markdown.unlink()
        retry = FakeClient(completed())
        with patch("eth_harness.exams.prepare_questions", side_effect=AssertionError("Must reuse saved inventory")):
            child = self.store.run(self.store.retry_run(parent["id"], retry, question_id="1a"))
        self.assertEqual(child["status"], "ok")
        self.assertEqual(child["solver_questions"], parent["solver_questions"])
        self.assertEqual(child["question_preparation"], parent["question_preparation"])
        self.assertEqual(len(retry.calls), 1)

    def test_retry_metadata_tampering_is_rejected(self):
        parent = self.solve()
        child = self.store.run(self.store.retry_run(parent["id"], FakeClient(completed()), question_id="1a"))
        for changes in ({"parent_id": child["id"]}, {"parent_id": "invalid"},
                        {"retried_part": {"question_id": "missing"}}, {"retried_part": {"batch_id": "x"}},
                        {"retried_part": {"question_id": "1a", "extra": True}}):
            with self.subTest(changes=changes):
                bad = deepcopy(child)
                bad.update(changes)
                self.store._write(bad)
                with self.assertRaises(HarnessError):
                    self.store.run(child["id"])


class PdfPageRetryTests(PdfFixtures, unittest.TestCase):
    def test_failed_group_retries_saved_exam_pixels_without_solution_or_source_access(self):
        parent, _, prepared = self.solve(RuntimeError("synthetic failure"), completed(response("2", ("",))))
        before = self.store._record_path(parent["id"]).read_bytes()
        self.exam.unlink()
        self.solutions.unlink()
        client = FakeClient(completed(response("1", ("a", "b", "c"))))
        with patch.object(self.library, "render", side_effect=AssertionError("No PDF re-render")), \
                patch.object(self.store, "_sources", side_effect=AssertionError("No source discovery")):
            child = self.store.run(self.store.retry_run(parent["id"], client, batch_id="batch_1"))
        self.assertEqual(len(client.calls), 1)
        self.assertIsNone(client.calls[0][1])
        self.assertEqual(image_urls(client.calls[0][0]), [item["data_url"] for item in prepared["images"]["batch_1"]])
        self.assertTrue(all(item["data_url"] not in repr(client.calls) for images in prepared["references"].values() for item in images))
        self.assertEqual(child["batch_results"][1], parent["batch_results"][1])
        self.assertEqual(child["pdf_solution_images"], parent["pdf_solution_images"])
        self.assertEqual(child["status"], "ok")
        self.assertEqual(len(child["answers"]), 4)
        self.assertEqual(child["retried_part"], {"batch_id": "batch_1"})
        self.assertEqual(child["api_calls"], 2)
        self.assertEqual(child["usage"], {"input_tokens": 40, "output_tokens": 20})
        self.assertEqual(self.store._record_path(parent["id"]).read_bytes(), before)
        self.assertNotIn("question_images", json.loads(self.store._record_path(child["id"]).read_text()))
        self.assertEqual(child["question_images"]["batch_1_q_1"], prepared["images"]["batch_1"])

    def test_retry_duplicate_labels_fails_only_replacement_and_preserves_success(self):
        parent, _, _ = self.solve(RuntimeError("synthetic failure"), completed(response("2", ("a",))))
        child = self.store.run(self.store.retry_run(parent["id"], FakeClient(completed(response("02", ("(a)",)))), batch_id="batch_1"))
        self.assertEqual(child["batch_results"][0]["status"], "invalid_output")
        self.assertEqual(child["batch_results"][1], parent["batch_results"][1])
        self.assertEqual(child["answers"], parent["answers"])

    def test_changed_pdf_subparts_reset_marks_without_removing_other_groups_manual_grades(self):
        parent, _, _ = self.solve(completed(response(), finish="length"), completed(response("2", ("",))))
        items = deepcopy(parent["grading"]["items"])
        for item in items:
            item.update(points=1, max_points=2, notes="Saved manual mark")
        parent = self.store.save_grades(parent["id"], {"revision": 0, "finalized": False, "items": items})
        child = self.store.run(self.store.retry_run(parent["id"], FakeClient(completed(response("1", ("c",)))), batch_id="batch_1"))
        self.assertEqual(len(child["grading"]["items"]), 2)
        self.assertIsNone(child["grading"]["items"][0]["points"])
        self.assertEqual(child["grading"]["items"][0]["notes"], "")
        self.assertEqual(child["grading"]["items"][1], parent["grading"]["items"][-1])

    def test_missing_interrupted_group_retry_preserves_other_unattempted_groups(self):
        parent, _, _ = self.solve()
        parent.update(status="running", error=None, batch_results=[], answers=[])
        parent.update(request_totals(None, []))
        from eth_harness.pdf_runs import refresh_inventory
        refresh_inventory(parent)
        self.store._reset_retry_grades(parent)
        self.store._write(parent)
        client = FakeClient(completed(response("2", ("a",))))
        child = self.store.run(self.store.retry_run(parent["id"], client, batch_id="batch_2"))
        self.assertEqual(len(client.calls), 1)
        self.assertEqual([item["batch_id"] for item in child["batch_results"]], ["batch_2"])
        self.assertEqual(child["status"], "truncated")
        self.assertEqual(child["pdf_question_statuses"]["batch_1_unanswered"], "pending")
        self.assertEqual(child["api_calls"], 1)

    def test_successful_or_unknown_pdf_group_is_rejected(self):
        parent, _, _ = self.solve(RuntimeError("synthetic failure"), completed(response("2", ("",))))
        client = FakeClient()
        for batch_id in ("batch_2", "unknown", "../batch_1", True):
            with self.subTest(batch_id=batch_id), self.assertRaises(HarnessError):
                self.store.retry_run(parent["id"], client, batch_id=batch_id)
        self.assertEqual(client.calls, [])


if __name__ == "__main__":
    unittest.main()
