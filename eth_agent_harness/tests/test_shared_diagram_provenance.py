"""Synthetic policy compatibility for diagram-aware numbered preparations."""
from copy import deepcopy
import json
import unittest

from eth_harness.exam_batches import BatchManager, _solver_summary, _validate_python_summary
from eth_harness.markdown_subquestions import NUMBERED_POLICIES, NUMBERED_POLICY, SEPARATED_DIAGRAM_POLICY
from eth_harness.python_exam import validate_python_configuration
from eth_harness.solver_mode_comparison import _public
from eth_harness.storage import HarnessError
import test_python_batches as batch_fixtures
import test_solver_mode_comparison as probe_fixtures


def diagram_policy():
    assert SEPARATED_DIAGRAM_POLICY in NUMBERED_POLICIES
    return SEPARATED_DIAGRAM_POLICY


class SharedDiagramBatchProvenanceTests(unittest.TestCase):
    setUp = batch_fixtures.PythonBatchTests.setUp
    create = batch_fixtures.PythonBatchTests.create
    finish_python_solver = batch_fixtures.PythonBatchTests.finish_python_solver

    def test_new_numbered_policy_survives_campaign_summary_reload(self):
        batch = self.create()
        self.manager.tick()
        run = self.finish_python_solver("1")
        run["subquestion_plan"]["policy"] = diagram_policy()
        self.manager.tick()
        saved = self.manager.get(batch["id"])
        self.assertEqual(saved["items"][0]["solver"]["subquestion_policy"], diagram_policy())
        restarted = BatchManager(self.app, autostart=False)
        self.addCleanup(restarted.close)
        self.assertEqual(restarted.get(batch["id"])["items"][0]["solver"], saved["items"][0]["solver"])
        invalid = deepcopy(saved["items"][0]["solver"])
        invalid["subquestion_policy"] = "unknown-diagram-policy"
        with self.assertRaises(HarnessError):
            _validate_python_summary(invalid, invalid["python_settings"])

    def test_numbered_summaries_count_child_answers_including_missing_and_blocked(self):
        run = {"status": "truncated", "execution_mode": "markdown_subquestions",
               "subquestion_plan": {"policy": diagram_policy(), "questions": [
                   {"id": "A", "answer_labels": ["a", "b", "c"]},
                   {"id": "B", "answer_labels": ["a", "b"]}]},
               "solver_questions": {"questions": [{"id": key} for key in ("Aa", "Ab", "Ac", "Ba", "Bb")]},
               "markdown_results": [{"question_id": "A", "status": "ok", "blocked_by": [],
                                     "formatting": {"missing_answer_ids": ["Ac"]}},
                                    {"question_id": "B", "status": "failed", "blocked_by": ["prerequisite"]}],
               "markdown_question_statuses": {"Aa": "ok", "Ab": "ok", "Ac": "ok", "Ba": "failed", "Bb": "failed"},
               "answers": [{"id": key} for key in ("Aa", "Ab", "Ac")]}
        for policy in NUMBERED_POLICIES:
            with self.subTest(policy=policy):
                run["subquestion_plan"]["policy"] = policy
                summary = _solver_summary(run)
                self.assertEqual(summary["question_count"], 5)
                self.assertEqual(summary["answer_count"], 2)
                self.assertEqual(summary["completed_count"], 2)
                self.assertEqual(summary["failed_count"], 3)
                self.assertEqual(summary["blocked_count"], 2)


class SharedDiagramProbeProvenanceTests(unittest.TestCase):
    setUp = probe_fixtures.ComparisonTests.setUp
    factory = probe_fixtures.ComparisonTests.factory
    run_pair = probe_fixtures.ComparisonTests.run_pair

    def test_python_configuration_accepts_both_saved_policy_generations(self):
        for policy in NUMBERED_POLICIES:
            with self.subTest(policy=policy):
                self.record["subquestion_plan"]["policy"] = policy
                self.assertTrue(validate_python_configuration(self.record))
        self.record["subquestion_plan"]["policy"] = "unknown-diagram-policy"
        with self.assertRaises(HarnessError):
            validate_python_configuration(self.record)

    def test_probe_public_policy_preserves_new_and_legacy_receipts(self):
        self.run_pair()
        receipt = next(self.root.glob("private/solver-mode-comparisons/*/receipt.json"))
        state = json.loads(receipt.read_text())
        self.assertEqual(state["subquestion_policy"], NUMBERED_POLICY)
        state.update(scope="python_solver_probe", source_pipeline="baseline", subquestion_policy=diagram_policy())
        state["modes"] = {"python": state["modes"]["python"]}
        self.assertEqual(_public(state)["subquestion_policy"], diagram_policy())
        del state["subquestion_policy"]
        self.assertEqual(_public(state)["subquestion_policy"], NUMBERED_POLICY)
        state["subquestion_policy"] = "unknown-diagram-policy"
        with self.assertRaises(HarnessError):
            _public(state)


if __name__ == "__main__":
    unittest.main()
