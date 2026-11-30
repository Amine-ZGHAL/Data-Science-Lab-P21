"""Invented shared-diagram context through candidates, judge and grading."""
from copy import deepcopy
import json
import unittest

from eth_harness.client import Completion
from eth_harness.diagram_descriptions import description_inventory
from eth_harness.markdown_splitter import MARKDOWN_SPLIT_SYSTEM, _materialize as split_metadata, _lines
from eth_harness.markdown_subquestions import DIAGRAM_POLICY, NUMBERED_POLICY
from eth_harness.markdown_subquestion_runs import (
    MARKDOWN_NUMBERED_GROUP_FREEFORM_SYSTEM, _solver_prompt, run_subquestions, validate_subquestion_run)
from eth_harness.python_exam import DEFAULT_SETTINGS, make_python_exam_client
from eth_harness.python_solver import PYTHON_SOLVER_POLICY, QWEN_SOLVER_MODEL
from eth_harness.storage import HarnessError
from eth_harness.structured_exams import build_structured_cases, prepare_grading
from test_answer_selection_integration import CONFIG, Judge, Solver
import test_markdown_subquestion_runs as legacy_fixtures
from test_markdown_subquestion_runs import data
from test_python_exam import Formatter, Solver as PythonSolver, Tool


FIGURE = "> **Figure description:** SHARED_DIAGRAM: an invented rectangle has sides x and y.\n> The north edge is marked N.\n"
SOLUTION = "PRIVATE_SOLUTION_FIGURE: the worked answer is forty-two."


def fixture():
    # The first occurrence is inside 1.1 and the second follows 1.2. Both are
    # explicitly shared with both targets, independent of answer dependencies.
    markdown = ("# Invented diagram exam\nUse SI units.\n## Problem 1\n"
                "### 1.1 Compute the area.\n" + FIGURE +
                "### 1.2 Compute the perimeter.\nUse the preceding result if needed.\n" + FIGURE +
                "## Solutions\n> **Figure description:** " + SOLUTION + "\n")
    whole = {"questions": [{"problem": "1", "start_line": 3, "end_line": 10}],
             "context_ranges": [{"start_line": 1, "end_line": 2}], "warnings": []}
    split = split_metadata(_lines(markdown), whole)
    refs = [item["id"] for item in description_inventory(markdown, split)["descriptions"]]
    targets = {"questions": [
        {"parent_id": "md_1", "subproblem": "1.1", "start_line": 4, "end_line": 6,
         "context_ranges": [{"start_line": 3, "end_line": 3}], "depends_on": [],
         "answer_labels": [""], "diagram_refs": refs},
        {"parent_id": "md_1", "subproblem": "1.2", "start_line": 7, "end_line": 10,
         "context_ranges": [{"start_line": 3, "end_line": 3}], "depends_on": ["1.1"],
         "answer_labels": [""], "diagram_refs": refs},
    ], "warnings": []}
    return markdown, whole, targets


class DiagramStructurer:
    model = "invented-diagram-structurer"

    def __init__(self, whole, targets):
        self.whole, self.targets, self.calls = whole, targets, []

    def complete(self, messages, max_tokens=None):
        self.calls.append(deepcopy(messages))
        if messages[0]["content"] == MARKDOWN_SPLIT_SYSTEM:
            value = self.whole
        else:
            self.assert_safe_mapping_prompt(messages)
            value = self.targets
        return Completion(json.dumps(value), 20, 10, "stop")

    @staticmethod
    def assert_safe_mapping_prompt(messages):
        assert "diagram_refs" in messages[0]["content"]
        assert SOLUTION not in repr(messages)


class SharedDiagramRuntimeTests(unittest.TestCase):
    setUp = legacy_fixtures.MarkdownSubquestionRunTests.setUp
    record = legacy_fixtures.MarkdownSubquestionRunTests.record

    def solve(self, *, python=False, blocked=False, formatter_failures=()):
        markdown, whole, targets = fixture()
        if blocked:
            for target in targets["questions"]:
                target["diagram_refs"] = []
        record = self.record(markdown)
        record.update(model=QWEN_SOLVER_MODEL, requested_subquestion_policy=DIAGRAM_POLICY,
                      answer_selection=deepcopy(CONFIG), answer_selection_results={})
        transport = PythonSolver() if python else Solver()
        transport.temperature = 0.7
        tool = Tool()
        if python:
            record.update(solver_pipeline="qwen_python", python_settings=dict(DEFAULT_SETTINGS),
                          python_policy=PYTHON_SOLVER_POLICY,
                          python_counts=dict.fromkeys(("model_calls", "http_attempts", "python_calls", "python_failures"), 0))
            client = make_python_exam_client(transport, tool)
        else:
            client = transport
        structurer, judge = DiagramStructurer(whole, targets), Judge()
        formatter = Formatter(failures=formatter_failures)
        run_subquestions(self.store, record, client, structurer, numbered_groups=True,
                         formatter_client=formatter, judge_client=judge, concurrency=1)
        return self.store.run(record["id"]), transport, structurer, judge, formatter, tool

    def test_same_verbatim_diagram_once_per_candidate_judge_and_grade(self):
        for python in (False, True):
            with self.subTest(python=python):
                run, solver, structurer, judge, formatter, tool = self.solve(python=python)
                self.assertEqual(run["status"], "ok")
                self.assertEqual(run["subquestion_plan"]["policy"], DIAGRAM_POLICY)
                self.assertEqual(run["subquestion_plan"]["diagram_coverage"]["status"], "complete")
                # The standard run prepares once; Python reuses the identical
                # frozen source preparation without another model call.
                self.assertEqual(len(structurer.calls), 0 if python else 2)
                self.assertEqual(len(judge.calls), 2)
                self.assertEqual(len(formatter.calls), 2)
                initial = [messages for messages in solver.calls if len(messages) == 2]
                self.assertEqual(len(initial), 6)
                for messages in initial:
                    payload = data(messages)
                    self.assertEqual(len(payload["diagram_descriptions"]), 1)
                    self.assertEqual(payload["diagram_descriptions"][0]["text"], FIGURE)
                    self.assertEqual(json.dumps(payload).count("SHARED_DIAGRAM"), 1)
                    self.assertNotIn(SOLUTION, repr(messages))
                for messages in judge.calls:
                    self.assertEqual(repr(messages).count("SHARED_DIAGRAM"), 1)
                    self.assertNotIn(SOLUTION, repr(messages))
                for messages in formatter.calls:
                    self.assertNotIn("SHARED_DIAGRAM", repr(messages))
                plan = prepare_grading(run, {"questions": run["solver_questions"]})
                cases = build_structured_cases(run, plan["materials"], run["solver_questions"])
                for case in cases:
                    source = case["question"] + case["context"]
                    self.assertEqual(source.count(FIGURE), 1)
                    self.assertNotIn(SOLUTION, source)
                self.assertEqual(len(tool.codes), 6 if python else 0)
                validate_subquestion_run(run)

    def test_unmapped_descriptions_keep_plan_and_block_all_solver_roles(self):
        run, solver, structurer, judge, formatter, _ = self.solve(blocked=True)
        self.assertEqual(run["status"], "failed")
        self.assertEqual(run["subquestion_plan"]["diagram_coverage"]["status"], "blocked")
        self.assertTrue(run["subquestion_plan"]["diagram_coverage"]["unmapped_refs"])
        self.assertEqual(len(structurer.calls), 2)
        self.assertEqual((solver.calls, judge.calls, formatter.calls), ([], [], []))
        self.assertEqual(run["answers"], [])
        validate_subquestion_run(run)

    def test_saved_description_or_reference_tampering_is_rejected(self):
        run, *_ = self.solve()
        tampered = deepcopy(run)
        tampered["subquestion_plan"]["diagram_descriptions"][0]["text"] += "Changed source"
        with self.assertRaises(HarnessError):
            validate_subquestion_run(tampered)
        tampered = deepcopy(run)
        tampered["subquestion_plan"]["questions"][0]["diagram_refs"] = []
        with self.assertRaises(HarnessError):
            validate_subquestion_run(tampered)

    def test_formatter_retry_keeps_original_plan_candidates_and_parent_bytes(self):
        parent, *_ = self.solve(formatter_failures=("md_1_q_1",))
        self.assertEqual(parent["status"], "failed")
        before = self.store._record_path(parent["id"]).read_bytes()
        selected = deepcopy(parent["answer_selection_results"]["md_1_q_1"])
        solver, judge, formatter = Solver(), Judge(), Formatter()
        child = self.store.run(self.store.retry_run(
            parent["id"], solver, question_id="md_1_q_1",
            formatter_client=formatter, judge_client=judge))
        self.assertEqual(child["status"], "ok")
        self.assertEqual(child["requested_subquestion_policy"], DIAGRAM_POLICY)
        self.assertEqual(child["subquestion_plan"], parent["subquestion_plan"])
        self.assertEqual(child["answer_selection_results"]["md_1_q_1"], selected)
        self.assertEqual(self.store._record_path(parent["id"]).read_bytes(), before)
        # Only the previously blocked dependent question needs new candidates;
        # the successful answer and judge decision are reused for formatting.
        self.assertEqual(len(solver.calls), 3)
        self.assertEqual(len(judge.calls), 1)
        for messages in solver.calls:
            payload = data(messages)
            self.assertEqual(payload["question_id"], "md_1_q_2")
            self.assertEqual(json.dumps(payload).count("SHARED_DIAGRAM"), 1)
            self.assertNotIn(SOLUTION, repr(messages))
        validate_subquestion_run(child)

    def test_legacy_solver_payload_keeps_existing_diagram_text_unchanged(self):
        question = {"id": "md_1_q_1", "parent_id": "md_1", "problem": "1", "subproblem": "1.1",
                    "context": FIGURE, "markdown": "Compute the area.\n", "depends_on": [], "answer_labels": [""]}
        record = {"subquestion_plan": {"policy": NUMBERED_POLICY, "questions": [question]},
                  "markdown_split": {"context": "Use SI units.\n"}, "markdown_question_images": {"md_1": []},
                  "answer_formatting_policy": "verbatim-answer-format-v1"}
        system, content = _solver_prompt(record, question, [])
        expected = {"question_id": question["id"], "problem": "1", "subproblem": "1.1",
                    "shared_context": "Use SI units.\n", "context": FIGURE,
                    "subquestion_markdown": question["markdown"], "previous_answers": [], "answer_labels": [""]}
        self.assertEqual(system, MARKDOWN_NUMBERED_GROUP_FREEFORM_SYSTEM)
        self.assertEqual(content, json.dumps(expected, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    unittest.main()
