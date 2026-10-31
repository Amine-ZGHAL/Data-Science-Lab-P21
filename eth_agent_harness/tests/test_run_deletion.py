"""Deletion tests use invented files confined to temporary directories only."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eth_harness.assessment_store import AssessmentStore
from eth_harness.exams import ExamStore
from eth_harness.run_deletion import (CLEANUP_WARNING, DAMAGED_ASSESSMENT_WARNING,
                                      delete_runs, validate_run_ids)
from eth_harness.storage import HarnessError


def run_id(number):
    return "run_" + f"{number:032x}"


def assessment_id(number):
    return "assessment_" + f"{number:032x}"


class RunDeletionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve() / "application"
        self.root.mkdir()
        self.exams = ExamStore(self.root)
        self.assessments = AssessmentStore(self.root)
        self.exams.area.mkdir(parents=True)

    def save_run(self, number, *, content=None):
        identifier = run_id(number)
        path = self.exams.area / (identifier + ".json")
        path.write_text(json.dumps({"id": identifier} if content is None else content))
        return path

    def save_assessment(self, number, owner, *, content=None):
        self.assessments.area.mkdir(parents=True, exist_ok=True)
        path = self.assessments.area / (assessment_id(number) + ".json")
        path.write_text(json.dumps({"id": assessment_id(number), "run_id": owner}
                                   if content is None else content))
        return path

    def assert_no_staging(self):
        for area in (self.exams.area, self.assessments.area):
            if area.exists():
                self.assertEqual(list(area.glob(".deleting-*")), [])

    def test_selected_runs_and_all_direct_assessments_are_removed(self):
        first = self.save_run(1)
        second = self.save_run(2)
        third = self.save_run(3)
        attached = [self.save_assessment(1, run_id(1)),
                    self.save_assessment(2, run_id(1)),
                    self.save_assessment(3, run_id(2))]
        other_assessment = self.save_assessment(4, run_id(3))

        result = delete_runs(self.exams, self.assessments, [run_id(2), run_id(1)])

        self.assertEqual(result, {"deleted_ids": [run_id(2), run_id(1)],
                                  "assessment_count": 3, "warnings": []})
        self.assertFalse(first.exists())
        self.assertFalse(second.exists())
        self.assertTrue(third.exists())
        self.assertTrue(other_assessment.exists())
        self.assertTrue(all(not path.exists() for path in attached))
        self.assert_no_staging()

    def test_sources_plans_other_results_and_retry_children_are_untouched(self):
        selected = self.save_run(1, content={"id": run_id(1), "grading": {"points": 3}})
        child = self.save_run(2, content={"id": run_id(2), "parent_id": run_id(1)})
        child_assessment = self.save_assessment(1, run_id(2))
        source = self.root / "exams" / "invented.pdf"
        source.parent.mkdir()
        source.write_bytes(b"invented source PDF")
        markdown = self.root / "output" / "invented.md"
        markdown.parent.mkdir()
        markdown.write_text("Invented question")
        plan = self.exams.area / "plan_invented.json"
        plan.write_text("{\"plan\": \"invented\"}")
        unrelated = self.root / "results" / "notes.json"
        unrelated.write_text("{\"notes\": \"keep\"}")
        keep = [child, child_assessment, source, markdown, plan, unrelated]
        before = {path: path.read_bytes() for path in keep}

        delete_runs(self.exams, self.assessments, [run_id(1)])

        self.assertFalse(selected.exists())
        self.assertEqual({path: path.read_bytes() for path in keep}, before)

    def test_selected_run_solution_pages_are_removed_with_its_history(self):
        selected = self.save_run(1)
        other = self.save_run(2)
        area = self.root / "results" / "solution_pages"
        area.mkdir()
        attached = area / (run_id(1) + ".json")
        attached.write_text('{"invented": "solution page snapshots"}')
        keep = area / (run_id(2) + ".json")
        keep.write_text('{"invented": "another run"}')

        delete_runs(self.exams, self.assessments, [run_id(1)])

        self.assertFalse(selected.exists())
        self.assertFalse(attached.exists())
        self.assertTrue(other.exists())
        self.assertTrue(keep.exists())
        self.assertEqual(list(area.glob(".deleting-*")), [])

    def test_missing_assessment_directory_is_allowed(self):
        path = self.save_run(1)
        self.assertFalse(self.assessments.area.exists())
        result = delete_runs(self.exams, self.assessments, [run_id(1)])
        self.assertEqual(result["assessment_count"], 0)
        self.assertFalse(path.exists())
        self.assertFalse(self.assessments.area.exists())

    def test_damaged_solver_json_is_removable_without_reading_it(self):
        path = self.save_run(1)
        path.write_bytes(b"\xffnot valid JSON")
        with patch("eth_harness.run_deletion._read_text", side_effect=AssertionError("No solver reads")):
            delete_runs(self.exams, self.assessments, [run_id(1)])
        self.assertFalse(path.exists())

    def test_assessment_with_identifiable_run_is_deleted_without_full_schema(self):
        self.save_run(1)
        path = self.save_assessment(1, run_id(1), content={"run_id": run_id(1),
                                                        "invalid_result": "invented"})
        result = delete_runs(self.exams, self.assessments, [run_id(1)])
        self.assertEqual(result["assessment_count"], 1)
        self.assertFalse(path.exists())

    def test_unknown_or_damaged_assessments_are_preserved_with_safe_warning(self):
        self.save_run(1)
        malformed = self.save_assessment(1, run_id(1))
        malformed.write_text("not JSON: invented private canary")
        invalid_owner = self.save_assessment(2, "../arbitrary")
        scalar = self.save_assessment(3, None, content=[])
        duplicate = self.save_assessment(4, run_id(1))
        duplicate.write_text(json.dumps({"run_id": run_id(1)})[:-1]
                             + ', "run_id": "' + run_id(2) + '"}')
        before = {path: path.read_bytes() for path in (malformed, invalid_owner, scalar, duplicate)}

        result = delete_runs(self.exams, self.assessments, [run_id(1)])

        self.assertEqual(result["assessment_count"], 0)
        self.assertEqual(result["warnings"], [DAMAGED_ASSESSMENT_WARNING])
        self.assertEqual({path: path.read_bytes() for path in before}, before)
        self.assertNotIn("canary", json.dumps(result))

    def test_id_validation_requires_unique_nonempty_list_of_ids(self):
        invalid = [None, "all", (), [], {}, True, [run_id(1), run_id(1)],
                   [run_id(1), None], [run_id(1), []], ["../" + run_id(1)],
                   [run_id(1) + ".json"], [run_id(1) + "/child"],
                   ["run_" + "A" * 32], ["*"], [self.root.as_posix()]]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(HarnessError):
                validate_run_ids(value)
        value = [run_id(1)]
        validated = validate_run_ids(value)
        self.assertEqual(validated, value)
        self.assertIsNot(validated, value)

    def test_invalid_or_missing_member_keeps_entire_selection(self):
        path = self.save_run(1)
        associated = self.save_assessment(1, run_id(1))
        for selection in ([run_id(1), "../bad"], [run_id(1), run_id(2)],
                          [run_id(1), run_id(1)]):
            with self.subTest(selection=selection), self.assertRaises(HarnessError):
                delete_runs(self.exams, self.assessments, selection)
            self.assertTrue(path.exists())
            self.assertTrue(associated.exists())
            self.assert_no_staging()

    def test_run_symlink_is_rejected_without_touching_its_target(self):
        first = self.save_run(1)
        outside = self.root / "outside.json"
        outside.write_text("invented external data")
        link = self.exams.area / (run_id(2) + ".json")
        link.symlink_to(outside)

        with self.assertRaises(HarnessError):
            delete_runs(self.exams, self.assessments, [run_id(1), run_id(2)])

        self.assertTrue(first.exists())
        self.assertTrue(link.is_symlink())
        self.assertEqual(outside.read_text(), "invented external data")
        self.assert_no_staging()

    def test_directory_or_fifo_cannot_be_used_as_saved_run(self):
        for kind in ("directory", "fifo"):
            with self.subTest(kind=kind):
                path = self.exams.area / (run_id(1 if kind == "directory" else 2) + ".json")
                if kind == "directory":
                    path.mkdir()
                else:
                    os.mkfifo(path)
                with self.assertRaises(HarnessError):
                    delete_runs(self.exams, self.assessments, [path.stem])
                self.assertTrue(path.exists())
                self.assert_no_staging()

    def test_assessment_symlink_is_preserved_without_following_it(self):
        self.save_run(1)
        self.assessments.area.mkdir()
        outside = self.root / "outside.json"
        outside.write_text(json.dumps({"run_id": run_id(1)}))
        link = self.assessments.area / (assessment_id(1) + ".json")
        link.symlink_to(outside)

        result = delete_runs(self.exams, self.assessments, [run_id(1)])

        self.assertTrue(link.is_symlink())
        self.assertTrue(outside.exists())
        self.assertEqual(result["assessment_count"], 0)
        self.assertEqual(result["warnings"], [DAMAGED_ASSESSMENT_WARNING])

    def test_symlinked_assessment_area_is_rejected_before_any_write(self):
        path = self.save_run(1)
        outside = self.root / "elsewhere"
        outside.mkdir()
        self.assessments.area.symlink_to(outside, target_is_directory=True)

        with self.assertRaises(HarnessError):
            delete_runs(self.exams, self.assessments, [run_id(1)])

        self.assertTrue(path.exists())
        self.assertEqual(list(outside.iterdir()), [])
        self.assert_no_staging()

    def test_arbitrary_store_locations_are_rejected(self):
        path = self.save_run(1)
        outside = self.root / "other-results"
        outside.mkdir()
        for store in (self.exams, self.assessments):
            original = store.area
            store.area = outside
            try:
                with self.subTest(store=type(store).__name__), self.assertRaises(HarnessError):
                    delete_runs(self.exams, self.assessments, [run_id(1)])
            finally:
                store.area = original
        self.assertTrue(path.exists())
        self.assertEqual(list(outside.iterdir()), [])

    def test_rename_failure_rolls_back_previously_staged_records(self):
        first = self.save_run(1)
        second = self.save_run(2)
        attached = self.save_assessment(1, run_id(1))
        before = {path: path.read_bytes() for path in (first, second, attached)}
        rename = os.rename
        calls = 0

        def fail_second(source, destination):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("invented staging failure")
            return rename(source, destination)

        with patch("eth_harness.run_deletion.os.rename", side_effect=fail_second):
            with self.assertRaisesRegex(HarnessError, "restored"):
                delete_runs(self.exams, self.assessments, [run_id(1), run_id(2)])

        self.assertEqual({path: path.read_bytes() for path in before}, before)
        self.assert_no_staging()

    def test_cross_store_staging_failure_restores_solver_record(self):
        first = self.save_run(1)
        attached = self.save_assessment(1, run_id(1))
        before = {path: path.read_bytes() for path in (first, attached)}
        make_directory = tempfile.mkdtemp
        calls = 0

        def fail_second_directory(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("invented second-store failure")
            return make_directory(*args, **kwargs)

        with patch("eth_harness.run_deletion.tempfile.mkdtemp", side_effect=fail_second_directory):
            with self.assertRaisesRegex(HarnessError, "restored"):
                delete_runs(self.exams, self.assessments, [run_id(1)])

        self.assertEqual({path: path.read_bytes() for path in before}, before)
        self.assert_no_staging()

    def test_cleanup_failure_keeps_hidden_record_and_reports_committed_deletion(self):
        path = self.save_run(1)
        unlink = Path.unlink

        def fail_staged_unlink(target, *args, **kwargs):
            if target.parent.name.startswith(".deleting-"):
                raise OSError("invented cleanup failure")
            return unlink(target, *args, **kwargs)

        with patch("eth_harness.run_deletion.Path.unlink", new=fail_staged_unlink):
            result = delete_runs(self.exams, self.assessments, [run_id(1)])

        self.assertFalse(path.exists())
        self.assertEqual(result["deleted_ids"], [run_id(1)])
        self.assertEqual(result["warnings"], [CLEANUP_WARNING])
        staged = list(self.exams.area.glob(".deleting-*/*"))
        self.assertEqual(len(staged), 1)
        self.assertEqual(json.loads(staged[0].read_text()), {"id": run_id(1)})


if __name__ == "__main__":
    unittest.main()
