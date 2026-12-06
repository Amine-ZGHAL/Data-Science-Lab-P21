"""Synthetic grouped requests retain child grading and related prior results."""

from copy import deepcopy
import json
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

from eth_harness.client import ClientError, Completion
from eth_harness.exams import _run_summary
from eth_harness.markdown_splitter import MARKDOWN_SPLIT_SYSTEM
from eth_harness.inherited_planning import INHERITED_SYSTEM
from eth_harness.markdown_subquestions import MARKDOWN_NUMBERED_GROUP_SYSTEM, MARKDOWN_DIAGRAM_GROUP_SYSTEM, MARKDOWN_SEPARATED_DIAGRAM_GROUP_SYSTEM, NUMBERED_POLICY
from eth_harness.markdown_subquestion_runs import (
    MARKDOWN_NUMBERED_GROUP_SOLVER_SYSTEM, hydrate_subquestion_run,
    retry_affected_answer_ids, run_subquestions, validate_subquestion_run)
from eth_harness.storage import HarnessError
from eth_harness.structured_exams import prepare_grading
import test_markdown_subquestion_runs as legacy
from test_markdown_subquestion_runs import data
from test_multimodal_grading import image_snapshot


def numbered_exam(count=2, *, diagrams=False):
    lines = ["# Invented numbered exam\n", "SHARED_GIVENS: SI units.\n"]
    whole, targets = [], []
    for problem in range(1, count + 1):
        start = len(lines) + 1
        lines.extend([f"## Problem {problem}\n", f"PARENT_{problem}: an invented block.\n"])
        context_end = len(lines)
        for group, children, dependencies in (
                (1, ["a", "b"], []), (2, ["a", "b"], [f"{problem}.1"]),
                (3, [""], []), (4, ["a/i", "a/ii", "b"], [f"{problem}.2"])):
            group_start = len(lines) + 1
            lines.append(f"### {problem}.{group} TARGET_{problem}_{group}: solve these invented parts.\n")
            if diagrams:
                lines.append(f"![invented](figures/problem_{problem}_group_{group}.png)\n")
            for child in children:
                lines.append(f"({child}) Calculate invented value {group} + {problem}.\n")
            targets.append({"parent_id": f"md_{problem}", "subproblem": f"{problem}.{group}",
                            "start_line": group_start, "end_line": len(lines),
                            "context_ranges": [{"start_line": start, "end_line": context_end}],
                            "depends_on": dependencies, "answer_labels": children})
        whole.append({"problem": str(problem), "start_line": start, "end_line": len(lines)})
    lines.append("EXCLUDED_REFERENCE_SENTINEL\n")
    return "".join(lines), {"questions": whole, "context_ranges": [{"start_line": 1, "end_line": 2}],
                            "warnings": []}, {"questions": targets, "warnings": []}


class NumberedStructurer:
    model = "invented-numbered-structurer"

    def __init__(self, whole, targets):
        self.whole, self.targets, self.calls = whole, targets, []

    def complete(self, messages, max_tokens=None):
        self.calls.append((deepcopy(messages), max_tokens))
        if messages[0]["content"] == MARKDOWN_SPLIT_SYSTEM:
            response = self.whole
        elif messages[0]["content"] in (MARKDOWN_NUMBERED_GROUP_SYSTEM, MARKDOWN_DIAGRAM_GROUP_SYSTEM, MARKDOWN_SEPARATED_DIAGRAM_GROUP_SYSTEM, INHERITED_SYSTEM):
            response = self.targets
        else:
            raise AssertionError("Unexpected structuring prompt")
        return Completion(json.dumps(response), 30, 15, "stop")


class GroupSolver:
    model = "invented-solver"

    def __init__(self, callback=None, failures=None):
        self.callback, self.failures = callback, failures or {}
        self.calls, self.active, self.maximum = [], 0, 0
        self.lock = threading.Lock()

    def complete(self, messages, max_tokens=None):
        payload = data(messages)
        with self.lock:
            self.calls.append((deepcopy(messages), max_tokens))
            self.active += 1
            self.maximum = max(self.active, self.maximum)
        try:
            if self.callback:
                self.callback(payload)
            value = self.failures.get(payload["question_id"])
            if isinstance(value, Exception):
                raise value
            if value is None:
                value = {"answers": [{**target, "answer": "VALUE_" + target["id"], "selected_option": None}
                                     for target in payload["expected_answers"]]}
            elif callable(value):
                value = value(payload)
            return value if isinstance(value, Completion) else Completion(json.dumps(value), 20, 10, "stop")
        finally:
            with self.lock:
                self.active -= 1


class MarkdownNumberedGroupRunTests(unittest.TestCase):
    # Reuse only fixture setup helpers, not the legacy test methods.
    setUp = legacy.MarkdownSubquestionRunTests.setUp
    def record(self, markdown):
        # Explicitly exercise the historical JSON-answer path.
        return {**legacy.MarkdownSubquestionRunTests.record(self, markdown), "answer_formatting_policy": None}

    def solve(self, count=2, *, diagrams=False, solver=None):
        markdown, whole, targets = numbered_exam(count, diagrams=diagrams)
        record, structurer = self.record(markdown), NumberedStructurer(whole, targets)
        solver = solver or GroupSolver()
        images = [image_snapshot(f"figures/problem_{problem}_group_{group}.png", color=(problem, group, 20))
                  for problem in range(1, count + 1) for group in range(1, 5)] if diagrams else []
        run_subquestions(self.store, record, solver, structurer, numbered_groups=True, image_inventory=images)
        return self.store.run(record["id"]), solver, structurer

    def test_whole_numbered_groups_are_requested_once_with_separate_child_inventory(self):
        inspected = []

        def inspect(payload):
            saved = self.store.run("run_" + f"{1:032x}")
            self.assertEqual(len(saved["solver_questions"]["questions"]), 16)
            self.assertEqual(saved["status"], "running")
            inspected.append(payload["question_id"])

        run, solver, structurer = self.solve(diagrams=True, solver=GroupSolver(callback=inspect))
        self.assertEqual(run["subquestion_plan"]["policy"], NUMBERED_POLICY)
        self.assertEqual((run["status"], len(solver.calls), len(run["answers"])), ("ok", 8, 16))
        self.assertEqual(len(inspected), 8)
        self.assertEqual(len(structurer.calls), 2)
        self.assertTrue(all(cap is None for _, cap in solver.calls + structurer.calls))
        for messages, _ in solver.calls:
            self.assertEqual(messages[0]["content"], MARKDOWN_NUMBERED_GROUP_SOLVER_SYSTEM)
            self.assertNotIn("EXCLUDED_REFERENCE_SENTINEL", repr(messages))
            payload = data(messages)
            self.assertEqual(len(payload["expected_answers"]), len(payload["answer_labels"]))
            self.assertNotIn("TARGET_" + ("2" if payload["problem"] == "1" else "1"), repr(messages))
        first = next(data(messages) for messages, _ in solver.calls if data(messages)["subproblem"] == "1.1")
        self.assertEqual(first["answer_labels"], ["a", "b"])
        self.assertIn("(a)", first["subquestion_markdown"])
        self.assertIn("(b)", first["subquestion_markdown"])
        self.assertNotIn("TARGET_1_2", repr(first))
        expected_ids = [f"md_{problem}_q_{group}_part_{child}" for problem in (1, 2)
                        for group, size in ((1, 2), (2, 2), (3, 1), (4, 3)) for child in range(1, size + 1)]
        self.assertEqual([answer["id"] for answer in run["answers"]], expected_ids)
        self.assertEqual([answer["subproblem"] for answer in run["answers"][:8]],
                         ["1.1(a)", "1.1(b)", "1.2(a)", "1.2(b)", "1.3", "1.4(a)(i)", "1.4(a)(ii)", "1.4(b)"])
        inventory = run["solver_questions"]["questions"]
        self.assertIn("Assess only problem 1, subpart 1.1(a)", inventory[0]["question"])
        self.assertEqual(inventory[0]["images"], ["figures/problem_1_group_1.png"])
        self.assertEqual(run["markdown_answer_questions"][expected_ids[0]], "md_1")
        self.assertEqual(len(prepare_grading(run, {"questions": run["solver_questions"]})["inventory"]), 16)
        self.assertEqual((_run_summary(run)["question_count"], _run_summary(run)["completed_count"]), (16, 16))

    def test_ready_groups_run_four_concurrently_and_related_context_contains_every_child(self):
        barrier = threading.Barrier(4)

        def inspect(payload):
            if payload["subproblem"].endswith((".1", ".3")):
                barrier.wait(timeout=5)

        run, solver, _ = self.solve(solver=GroupSolver(callback=inspect))
        self.assertEqual(solver.maximum, 4)
        self.assertEqual(run["status"], "ok")
        requests = {data(messages)["subproblem"]: data(messages) for messages, _ in solver.calls}
        prior = requests["1.4"]["previous_answers"]
        self.assertEqual([item["subproblem"] for item in prior], ["1.1", "1.2"])
        self.assertEqual([len(item["answers"]) for item in prior], [2, 2])
        self.assertIn("VALUE_md_1_q_1_part_2", repr(prior))
        self.assertIn("TARGET_1_1", prior[0]["question"])
        self.assertNotIn("VALUE_md_1_q_3_part_1", repr(prior))
        self.assertEqual(requests["1.3"]["previous_answers"], [])

    def test_failed_group_preserves_every_missing_child_and_blocks_only_related_groups(self):
        run, solver, _ = self.solve(count=1, solver=GroupSolver(failures={"md_1_q_1": ClientError("Invented timeout")}))
        self.assertEqual(run["status"], "truncated")
        self.assertEqual([result["api_calls"] for result in run["markdown_results"]], [1, 0, 1, 0])
        self.assertEqual(len(solver.calls), 2)
        self.assertEqual(len(run["solver_questions"]["questions"]), 8)
        prepared = prepare_grading(run, {"questions": run["solver_questions"]})
        self.assertEqual([item["solver_status"] for item in prepared["inventory"]],
                         ["failed", "failed", "failed", "failed", "ok", "failed", "failed", "failed"])

    def test_bare_array_shuffled_children_and_original_child_labels_are_canonicalized(self):
        def response(payload):
            return [{"id": "response_" + str(index), "problem": "Problem 1", "subproblem": label,
                     "answer": "CORRECT_CHILD_" + label, "selected_option": None}
                    for index, label in reversed(list(enumerate(payload["answer_labels"])))]

        run, _, _ = self.solve(count=1, solver=GroupSolver(failures={f"md_1_q_{n}": response for n in range(1, 5)}))
        self.assertEqual(run["status"], "ok")
        self.assertEqual(run["answers"][0]["id"], "md_1_q_1_part_1")
        self.assertEqual(run["answers"][0]["answer"], "CORRECT_CHILD_a")

    def test_missing_extra_duplicate_and_wrong_group_child_labels_fail_without_grading_partial_output(self):
        def output(labels, problem="1"):
            return {"answers": [{"id": "answer_" + str(index), "problem": problem, "subproblem": label,
                                 "answer": "Invented response", "selected_option": None}
                                for index, label in enumerate(labels)]}

        for bad in (output(["a"]), output(["a", "b", "c"]), output(["a", "a"]),
                    output(["1.2(a)", "1.2(b)"]), output(["a", "b"], "2")):
            with self.subTest(response=bad):
                run, _, _ = self.solve(count=1, solver=GroupSolver(failures={"md_1_q_1": bad}))
                self.assertEqual(run["markdown_results"][0]["status"], "invalid_output")
                self.assertEqual(run["markdown_results"][0]["answers"], [])
                self.assertEqual(run["markdown_results"][1]["api_calls"], 0)
                self.assertEqual(len(run["solver_questions"]["questions"]), 8)

    def test_retry_resets_all_group_child_marks_preserving_independent_child_and_parent(self):
        def truncated(payload):
            return Completion(json.dumps({"answers": [{**target, "answer": "OLD_VALUE", "selected_option": None}
                                                       for target in payload["expected_answers"]]}), 20, 10, "length")

        parent, _, _ = self.solve(count=1, solver=GroupSolver(failures={"md_1_q_1": truncated}))
        marks = deepcopy(parent["grading"]["items"])
        for mark in marks:
            mark.update(points=.5, notes="Old manual mark")
        self.store.save_grades(parent["id"], {"revision": 0, "finalized": False, "items": marks})
        before = self.store._record_path(parent["id"]).read_bytes()
        solver = GroupSolver()
        child = self.store.run(self.store.retry_run(parent["id"], solver, question_id="md_1_q_1"))
        self.assertEqual([data(messages)["subproblem"] for messages, _ in solver.calls], ["1.1", "1.2", "1.4"])
        self.assertEqual(child["status"], "ok")
        self.assertEqual(self.store._record_path(parent["id"]).read_bytes(), before)
        self.assertEqual(retry_affected_answer_ids(parent, "md_1_q_1"),
                         {f"md_1_q_{group}_part_{part}" for group, size in ((1, 2), (2, 2), (4, 3))
                          for part in range(1, size + 1)})
        retained = next(mark for mark in child["grading"]["items"] if mark["id"] == "md_1_q_3_part_1")
        self.assertEqual(retained["points"], .5)
        self.assertTrue(all(mark["points"] is None and mark["notes"] == "" for mark in child["grading"]["items"]
                            if mark["id"] != retained["id"]))
        self.assertNotIn("OLD_VALUE", repr(solver.calls))

    def test_new_model_reuses_numbered_plan_without_planning_and_hydrates_frozen_diagrams(self):
        parent, _, _ = self.solve(count=1, diagrams=True)
        self.store._record_path(parent["id"]).unlink()
        record, solver = self.record(parent["exam_markdown"]), GroupSolver()
        run_subquestions(self.store, record, solver, numbered_groups=True,
                         preparation_factory=lambda: self.fail("Reuse must not construct a structuring client"),
                         image_inventory=[image_snapshot(f"figures/problem_1_group_{group}.png", color=(1, group, 20))
                                          for group in range(1, 5)])
        saved = self.store.run(record["id"])
        self.assertEqual(saved["api_calls"], 4)
        self.assertEqual(saved["subquestion_preparation"]["source"], "cached")
        stored = json.loads(self.store._record_path(saved["id"]).read_text())
        self.assertNotIn("question_images", stored)
        with patch.object(Path, "read_bytes", side_effect=AssertionError("Use saved pixels")):
            self.assertEqual(hydrate_subquestion_run(stored), saved)

    def test_modified_child_ids_inventory_or_prior_second_answer_are_rejected(self):
        run, _, _ = self.solve(count=1)
        changes = [lambda value: value["markdown_results"][1]["dependency_context"][0]["answers"][1].update(answer="Changed"),
                   lambda value: value["markdown_results"][0]["answers"][1].update(id="wrong"),
                   lambda value: value["solver_questions"]["questions"][0].update(question="Assess everything"),
                   lambda value: value["markdown_question_statuses"].update(md_1_q_1_part_1="failed")]
        for change in changes:
            altered = deepcopy(run)
            change(altered)
            with self.assertRaises(HarnessError):
                validate_subquestion_run(altered)

    def test_parent_without_numbered_children_is_one_request_with_separate_lettered_answers(self):
        markdown = "# Invented exam\n## Problem 1\n(a) Add 1 + 1.\n(b) Add 2 + 2.\n"
        whole = {"questions": [{"problem": "1", "start_line": 2, "end_line": 4}],
                 "context_ranges": [{"start_line": 1, "end_line": 1}], "warnings": []}
        targets = {"questions": [{"parent_id": "md_1", "subproblem": "", "start_line": 2, "end_line": 4,
                                   "context_ranges": [], "depends_on": [], "answer_labels": ["a", "b"]}], "warnings": []}
        record, solver = self.record(markdown), GroupSolver()
        run_subquestions(self.store, record, solver, NumberedStructurer(whole, targets), numbered_groups=True)
        saved = self.store.run(record["id"])
        self.assertEqual(len(solver.calls), 1)
        self.assertEqual([answer["subproblem"] for answer in saved["answers"]], ["a", "b"])
        self.assertEqual(saved["status"], "ok")

    def test_nested_child_paths_do_not_collapse_into_unrelated_letter_labels(self):
        from eth_harness.markdown_subquestion_runs import _parse_answers
        target = {"id": "md_1_q_1", "problem": "1", "subproblem": "1.1", "answer_labels": ["a/i", "ai"]}
        response = {"answers": [{"id": "one", "problem": "1", "subproblem": "ai",
                                  "answer": "LETTER_VALUE", "selected_option": None},
                                 {"id": "two", "problem": "1", "subproblem": "(A)/(I)",
                                  "answer": "NESTED_VALUE", "selected_option": None}]}
        answers = _parse_answers(target, json.dumps(response))
        self.assertEqual([answer["answer"] for answer in answers], ["NESTED_VALUE", "LETTER_VALUE"])
        self.assertEqual([answer["subproblem"] for answer in answers], ["1.1(a)(i)", "1.1(ai)"])

    def test_numbered_mode_requires_all_its_parent_execution_flags_before_reading_exam(self):
        for flags in ({"markdown_numbered_groups": True},
                      {"per_question": True, "markdown_groups": True, "markdown_numbered_groups": True},
                      {"per_question": True, "markdown_groups": True, "markdown_subquestions": True,
                       "markdown_numbered_groups": 1}):
            with self.subTest(flags=flags), patch.object(self.store, "exam", side_effect=AssertionError("No source read")):
                with self.assertRaises(HarnessError):
                    self.store.run_exam("unused", GroupSolver(), **flags)


if __name__ == "__main__":
    unittest.main()
