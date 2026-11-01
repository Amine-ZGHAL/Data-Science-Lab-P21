"""Upgrade saved invented Markdown runs to reusable source-version splits."""

from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
import unittest

from eth_harness.exams import ExamStore, _summary
from test_markdown_runs import ProblemClient, synthetic_exam
from test_question_solver import FakeClient, completed


class SavedMarkdownSplitReuseTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.output = self.root / "invented-source"
        self.output.mkdir()
        self.markdown, self.boundaries = synthetic_exam()
        self.source = self.output / "invented.md"
        self.source.write_text(self.markdown)
        self.store = ExamStore(self.root, self.output)
        self.exam_id = self.store.catalog()[0]["id"]

    def split_client(self, boundaries=None):
        client = FakeClient(completed(boundaries or self.boundaries))
        client.model = "invented-structuring-model"
        return client

    def solve(self, *, splitter=None, factory=None):
        solver = ProblemClient()
        identifier = self.store.run_exam(self.exam_id, solver, per_question=True,
                                         markdown_groups=True, preparation_client=splitter,
                                         preparation_factory=factory)
        return self.store.run(identifier), solver

    def cache_path(self):
        digest = hashlib.sha256(self.markdown.encode()).hexdigest()
        return self.root / "results" / "markdown_splits" / (digest + ".json")

    @staticmethod
    def no_structuring_client():
        raise AssertionError("Existing questions must not construct a structuring client")

    def test_saved_run_before_cache_upgrade_seeds_cache_without_model_or_feedback(self):
        original, _ = self.solve(splitter=self.split_client())
        items = deepcopy(original["grading"]["items"])
        for item in items:
            item.update(points=1, notes="INVENTED_PRIVATE_GRADING_FEEDBACK")
        self.store.save_grades(original["id"], {"revision": 0, "finalized": True, "items": items})
        # Simulate a pre-cache installation: the original saved run is available.
        self.cache_path().unlink()
        before = self.store.run(original["id"])

        self.store = ExamStore(self.root, self.output)
        reused, solver = self.solve(factory=self.no_structuring_client)

        self.assertEqual(reused["markdown_split"], before["markdown_split"])
        self.assertEqual(reused["split_reused_from"], original["id"])
        self.assertEqual(reused["question_preparation"]["source"], "cached")
        self.assertEqual(reused["question_preparation"]["api_calls"], 0)
        self.assertEqual(reused["api_calls"], len(self.boundaries["questions"]))
        self.assertTrue(self.cache_path().is_file())
        self.assertEqual(self.store.run(original["id"]), before)
        self.assertEqual(reused["grading"]["revision"], 0)
        self.assertTrue(all(item["points"] is None and item["notes"] == ""
                            for item in reused["grading"]["items"]))
        self.assertNotIn("INVENTED_PRIVATE_GRADING_FEEDBACK", repr(solver.calls))

    def test_legacy_seed_selects_earliest_matching_source_split(self):
        first, _ = self.solve(splitter=self.split_client())
        self.cache_path().unlink()
        # A later historical run used different, still valid shared-context ranges.
        alternative = deepcopy(self.boundaries)
        alternative["context_ranges"] = [{"start_line": 1, "end_line": 1}]
        from eth_harness.markdown_runs import run_markdown
        record = deepcopy(first)
        record.update(id="run_" + "e" * 32, created_at="2099-01-01T00:00:00+00:00",
                      status="running", error=None, answers=[], raw_response="",
                      grading={"revision": 0, "finalized": False, "items": [],
                               "summary": _summary([], False)},
                      grade_history=[])
        # Direct module invocation simulates that older version's independent split.
        run_markdown(self.store, record, ProblemClient(), self.split_client(alternative))
        self.cache_path().unlink()

        reused, _ = self.solve(factory=self.no_structuring_client)

        self.assertEqual(reused["markdown_split"], first["markdown_split"])
        self.assertEqual(reused["split_reused_from"], first["id"])

    def test_changed_markdown_does_not_seed_old_split(self):
        original, _ = self.solve(splitter=self.split_client())
        self.markdown = self.markdown.replace("body mass is 1 kg", "body mass is 17 kg")
        self.source.write_text(self.markdown)
        splitter = self.split_client()

        changed, _ = self.solve(splitter=splitter)

        self.assertEqual(len(splitter.calls), 1)
        self.assertNotEqual(changed["exam_sha256"], original["exam_sha256"])
        self.assertNotIn("split_reused_from", changed)
        self.assertIn("17 kg", changed["markdown_split"]["questions"][0]["markdown"])
