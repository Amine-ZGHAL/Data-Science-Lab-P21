"""Invented prompts only: compact wire content and frozen retry compatibility."""

from copy import deepcopy
import hashlib
import json
import unittest
from unittest.mock import patch

from eth_harness.answer_selection import digest
from eth_harness.client import ClientError
from eth_harness.exams import _run_summary
from eth_harness.image_assets import multimodal_content
from eth_harness.markdown_subquestion_runs import (
    MARKDOWN_NUMBERED_GROUP_FREEFORM_SYSTEM, MARKDOWN_NUMBERED_GROUP_SOLVER_SYSTEM,
    MARKDOWN_SUBQUESTION_SOLVER_SYSTEM, _answer_targets, _solver_prompt, run_subquestions,
    validate_subquestion_run,
)
from eth_harness.solver_inputs import (
    COMPACT_SOLVER_INPUT_POLICY, COMPACT_NUMBERED_GROUP_FREEFORM_SYSTEM,
    COMPACT_NUMBERED_GROUP_SOLVER_SYSTEM, COMPACT_SUBQUESTION_SOLVER_SYSTEM,
    CONCISE_SOLVER_INPUT_POLICY, DEFAULT_SOLVER_INPUT_POLICY, CONCISE_SOLUTION_INSTRUCTIONS,
    CONCISE_NUMBERED_GROUP_FREEFORM_SYSTEM, CONCISE_NUMBERED_GROUP_SOLVER_SYSTEM,
    CONCISE_SUBQUESTION_SOLVER_SYSTEM,
    validate_solver_input_policy,
)
from eth_harness.storage import HarnessError
from test_markdown_freeform_runs import Formatter, FreeSolver
from test_markdown_numbered_group_runs import NumberedStructurer, numbered_exam
import test_markdown_subquestion_runs as legacy_tests
from test_multimodal_grading import image_snapshot


def prompt_fixture(*, grouped=True, formatted=True, diagrams=False):
    first = {"id": "md_1_q_1", "parent_id": "md_1", "problem": "1", "subproblem": "1.1",
             "context": "PRIOR_GIVENS: x=2.\n", "markdown": "Compute x².\n", "depends_on": []}
    target = {"id": "md_1_q_2", "parent_id": "md_1", "problem": "1", "subproblem": "1.2",
              "context": "TARGET_GIVENS: y=3.\n", "markdown": "(a) Add y to 1.1(a).\n(b) Choose A or B.\n",
              "depends_on": [first["id"]]}
    if grouped:
        first["answer_labels"], target["answer_labels"] = ["a", "b/i"], ["a", "b"]
    images = [image_snapshot("figures/invented.png")] if diagrams else []
    if diagrams:
        first["markdown"] += "![invented](figures/invented.png)\n"
    record = {"markdown_split": {"context": "GLOBAL_GIVENS: exact arithmetic.\n"},
              "markdown_question_images": {"md_1": images},
              "subquestion_plan": {"questions": [first, target]}}
    if formatted and grouped:
        record["answer_formatting_policy"] = "verbatim-answer-format-v1"
    context = [{"question_id": first["id"], "problem": "1", "subproblem": "1.1", "question": first["markdown"]}]
    if grouped:
        context[0]["answers"] = [
            {"id": first["id"] + "_part_1", "problem": "1", "subproblem": "1.1(a)",
             "answer": "EXACT_PRIOR_WORK: x² = 2² = 4.\n", "selected_option": None},
            {"id": first["id"] + "_part_2", "problem": "1", "subproblem": "1.1(b)(i)",
             "answer": "EXACT_PRIOR_CHOICE: B, since \\frac{1}{2}<1.\n", "selected_option": "B"},
        ]
    else:
        context[0]["answer"] = {"text": "EXACT_PRIOR_WORK: x² = 4.\n", "selected_option": None}
    return record, target, context, images


def legacy_expected(record, target, context, images):
    """Independent copy of the pre-policy wire contract, not the new builder."""
    data = {"question_id": target["id"], "problem": target["problem"], "subproblem": target["subproblem"],
            "shared_context": record["markdown_split"]["context"], "context": target["context"],
            "subquestion_markdown": target["markdown"], "previous_answers": deepcopy(context)}
    if "answer_labels" in target:
        data["answer_labels"] = list(target["answer_labels"])
        if not record.get("answer_formatting_policy"):
            data["expected_answers"] = _answer_targets(target)
    return multimodal_content(json.dumps(data, ensure_ascii=False, allow_nan=False), images)


class CompactPromptTests(unittest.TestCase):
    def test_policy_accepts_only_frozen_versions_or_absence(self):
        self.assertIsNone(validate_solver_input_policy(None))
        for policy in (COMPACT_SOLVER_INPUT_POLICY, CONCISE_SOLVER_INPUT_POLICY):
            self.assertEqual(validate_solver_input_policy(policy), policy)
        for invalid in ("", "compact-v3", True, 0, [], {}):
            with self.subTest(invalid=invalid), self.assertRaises(HarnessError):
                validate_solver_input_policy(invalid)

    def test_saved_v1_system_messages_remain_byte_identical(self):
        # Pin the prior released messages independently of the active defaults.
        for system, expected in (
            (COMPACT_SUBQUESTION_SOLVER_SYSTEM, "8f1ef646d5ee6b4cff3c316cba743ff68c04144eeb57b35f46d646cc98aa20da"),
            (COMPACT_NUMBERED_GROUP_SOLVER_SYSTEM, "c7147b6b2cbeb9e4a136a0ad78493b6ea422818a25fe742ef4f9f45a288519cb"),
            (COMPACT_NUMBERED_GROUP_FREEFORM_SYSTEM, "36ef7117a7d4e5744d2dc27fcc8885381c9d45009c46add4b5f5f27ccca6ef83"),
        ):
            self.assertEqual(hashlib.sha256(system.encode()).hexdigest(), expected)

    def test_concise_output_policy_preserves_complete_task_payload(self):
        for grouped, formatted, expected_system in (
            (False, False, CONCISE_SUBQUESTION_SOLVER_SYSTEM),
            (True, False, CONCISE_NUMBERED_GROUP_SOLVER_SYSTEM),
            (True, True, CONCISE_NUMBERED_GROUP_FREEFORM_SYSTEM),
        ):
            record, target, context, _ = prompt_fixture(grouped=grouped, formatted=formatted, diagrams=True)
            record["solver_input_policy"] = COMPACT_SOLVER_INPUT_POLICY
            old_system, expected_content = _solver_prompt(record, target, context)
            record["solver_input_policy"] = CONCISE_SOLVER_INPUT_POLICY
            frozen = deepcopy((record, target, context))
            system, content = _solver_prompt(record, target, context)
            self.assertEqual(system, expected_system)
            self.assertNotEqual(system, old_system)
            self.assertEqual(content, expected_content)
            self.assertEqual((record, target, context), frozen)
            self.assertIn(CONCISE_SOLUTION_INSTRUCTIONS, system)
            self.assertIn("necessary proof steps", system)
            self.assertIn("unless multiple methods are requested", system)

    def test_legacy_prompts_and_selection_hashes_are_exact(self):
        for grouped, formatted, system in (
            (False, False, MARKDOWN_SUBQUESTION_SOLVER_SYSTEM),
            (True, False, MARKDOWN_NUMBERED_GROUP_SOLVER_SYSTEM),
            (True, True, MARKDOWN_NUMBERED_GROUP_FREEFORM_SYSTEM),
        ):
            for diagrams in (False, True):
                record, target, context, images = prompt_fixture(grouped=grouped, formatted=formatted, diagrams=diagrams)
                expected = legacy_expected(record, target, context, images)
                for explicit_none in (False, True):
                    if explicit_none:
                        record["solver_input_policy"] = None
                    actual_system, actual = _solver_prompt(record, target, context)
                    self.assertEqual(actual_system, system)
                    self.assertEqual(actual, expected)
                    self.assertEqual(digest(actual), digest(expected))

    def test_compact_preserves_all_math_labels_images_and_saved_dependencies(self):
        record, target, context, _ = prompt_fixture(diagrams=True)
        original = deepcopy((record, target, context))
        legacy_system, legacy = _solver_prompt(record, target, context)
        record["solver_input_policy"] = COMPACT_SOLVER_INPUT_POLICY
        system, content = _solver_prompt(record, target, context)
        self.assertEqual(system, COMPACT_NUMBERED_GROUP_FREEFORM_SYSTEM)
        self.assertEqual(content[1:], legacy[1:])
        self.assertLess(len(system) + len(content[0]["text"]), len(legacy_system) + len(legacy[0]["text"]))
        data = json.loads(content[0]["text"])
        for key, value in (("subquestion_markdown", target["markdown"]), ("context", target["context"]),
                           ("shared_context", record["markdown_split"]["context"]),
                           ("answer_labels", target["answer_labels"])):
            self.assertEqual(data[key], value)
        previous = data["previous_answers"][0]
        self.assertEqual(previous["question"], context[0]["question"])
        self.assertEqual(previous["problem"], context[0]["problem"])
        for compact, saved in zip(previous["answers"], context[0]["answers"]):
            self.assertEqual(compact["subproblem"], saved["subproblem"])
            self.assertEqual(compact["answer"], saved["answer"])
            self.assertEqual(compact.get("selected_option"), saved["selected_option"])
            self.assertNotIn("id", compact)
            self.assertNotIn("problem", compact)
        del record["solver_input_policy"]
        self.assertEqual((record, target, context), original)

    def test_empty_optional_fields_are_omitted_but_expected_identities_remain(self):
        for grouped, system in ((False, COMPACT_SUBQUESTION_SOLVER_SYSTEM), (True, COMPACT_NUMBERED_GROUP_SOLVER_SYSTEM)):
            record, target, _, _ = prompt_fixture(grouped=grouped, formatted=False)
            record.update(solver_input_policy=COMPACT_SOLVER_INPUT_POLICY)
            record["markdown_split"]["context"] = ""
            target["context"] = ""
            actual_system, content = _solver_prompt(record, target, [])
            self.assertEqual(actual_system, system)
            data = json.loads(content)
            self.assertTrue({"shared_context", "context", "previous_answers"}.isdisjoint(data))
            self.assertEqual(data["question_id"], target["id"])
            if grouped:
                self.assertEqual(data["expected_answers"], _answer_targets(target))
            self.assertEqual(content, json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")))


class CompactRunPolicyTests(unittest.TestCase):
    setUp = legacy_tests.MarkdownSubquestionRunTests.setUp
    record = legacy_tests.MarkdownSubquestionRunTests.record

    def synthetic_run(self, policy=COMPACT_SOLVER_INPUT_POLICY):
        markdown, whole, targets = numbered_exam(1)
        record = self.record(markdown)
        if policy is not None:
            record["solver_input_policy"] = policy
        formatter = Formatter(failures={"md_1_q_1": ClientError("Invented formatter failure")})
        run_subquestions(self.store, record, FreeSolver(), NumberedStructurer(whole, targets),
                         numbered_groups=True, formatter_client=formatter, concurrency=1)
        return self.store.run(record["id"])

    def test_new_markdown_defaults_compact_and_explicit_none_remains_legacy(self):
        exam = {"available": True, "title": "Invented", "filename": "invented.md", "sha256": "a" * 64,
                "markdown": "Invented question", "question_images": {}, "image_inventory": []}
        for extra, expected in (({}, DEFAULT_SOLVER_INPUT_POLICY), ({"solver_input_policy": None}, None),
                                ({"solver_input_policy": COMPACT_SOLVER_INPUT_POLICY}, COMPACT_SOLVER_INPUT_POLICY)):
            with patch.object(self.store, "exam", return_value=exam), patch(
                "eth_harness.markdown_subquestion_runs.run_subquestions", return_value="synthetic-run"
            ) as run:
                result = self.store.run_exam("synthetic-exam", FreeSolver(), per_question=True,
                    markdown_groups=True, markdown_subquestions=True, markdown_numbered_groups=True,
                    formatter_client=Formatter(), **extra)
            self.assertEqual(result, "synthetic-run")
            record = run.call_args.args[1]
            self.assertEqual(record.get("solver_input_policy"), expected)
            if expected is None:
                self.assertNotIn("solver_input_policy", record)
        with patch.object(self.store, "exam", return_value={**exam, "structured_questions": {}, "structured_bundle": "invented"}), patch.object(
            self.store, "_run_questions", return_value="synthetic-structured"
        ) as run:
            self.store.run_exam("synthetic-exam", FreeSolver(), per_question=True, markdown_groups=True,
                                markdown_subquestions=True, markdown_numbered_groups=True)
        self.assertNotIn("solver_input_policy", run.call_args.args[0])

    def test_retry_retains_policy_and_verbatim_saved_dependencies(self):
        parent = self.synthetic_run()
        self.assertEqual(_run_summary(parent)["solver_input_policy"], COMPACT_SOLVER_INPUT_POLICY)
        child_id = self.store.retry_run(parent["id"], FreeSolver(), question_id="md_1_q_1", formatter_client=Formatter())
        child = self.store.run(child_id)
        self.assertEqual(child["solver_input_policy"], COMPACT_SOLVER_INPUT_POLICY)
        validate_subquestion_run(child)
        independent = "md_1_q_3"
        self.assertEqual(next(x for x in child["markdown_results"] if x["question_id"] == independent),
                         next(x for x in parent["markdown_results"] if x["question_id"] == independent))
        child.pop("solver_input_policy")
        self.store._write(child)
        with self.assertRaises(HarnessError):
            self.store.run(child_id)

    def test_saved_selection_checkpoints_keep_their_original_wire_hash(self):
        from test_answer_selection_integration import CONFIG, Judge, Solver
        from eth_harness.markdown_subquestion_runs import _dependencies
        for policy in (None, COMPACT_SOLVER_INPUT_POLICY, CONCISE_SOLVER_INPUT_POLICY):
            markdown, whole, targets = numbered_exam(1)
            record = self.record(markdown)
            record.update(model=Solver.model, answer_selection=deepcopy(CONFIG), answer_selection_results={})
            if policy is not None:
                record["solver_input_policy"] = policy
            run_subquestions(self.store, record, Solver(), NumberedStructurer(whole, targets),
                             numbered_groups=True, formatter_client=Formatter(), judge_client=Judge(), concurrency=1)
            saved = self.store.run(record["id"])
            by_id = {item["question_id"]: item for item in saved["markdown_results"]}
            for target in saved["subquestion_plan"]["questions"]:
                context, blocked = _dependencies(saved["subquestion_plan"]["questions"], target["id"], by_id)
                self.assertFalse(blocked)
                _, content = _solver_prompt(saved, target, context)
                self.assertEqual(saved["answer_selection_results"][target["id"]]["input_sha256"], digest(content))
            if policy is not None:
                saved.pop("solver_input_policy")
                with self.assertRaises(HarnessError):
                    validate_subquestion_run(saved)

    def test_nonselection_retry_still_loads_after_parent_deletion(self):
        for policy in (None, COMPACT_SOLVER_INPUT_POLICY, CONCISE_SOLVER_INPUT_POLICY):
            parent = self.synthetic_run(policy)
            child_id = self.store.retry_run(parent["id"], FreeSolver(), question_id="md_1_q_1", formatter_client=Formatter())
            self.store._record_path(parent["id"]).unlink()
            self.assertEqual(self.store.run(child_id).get("solver_input_policy"), policy)

    def test_unknown_policy_and_compact_legacy_python_rejected_before_input_read(self):
        with patch.object(self.store, "exam") as exam:
            with self.assertRaises(HarnessError):
                self.store.run_exam("invented", FreeSolver(), solver_input_policy="unsupported")
            exam.assert_not_called()
        from eth_harness.python_solver import QWEN_SOLVER_MODEL, LEGACY_PYTHON_SOLVER_POLICY
        from eth_harness.python_exam import make_python_exam_client
        from test_python_exam import Solver, Tool
        solver = make_python_exam_client(Solver(), Tool(), None)
        with patch.object(self.store, "exam") as exam:
            with self.assertRaisesRegex(HarnessError, "Compact Python"):
                self.store.run_exam("invented", solver, per_question=True, markdown_groups=True,
                    markdown_subquestions=True, markdown_numbered_groups=True,
                    solver_pipeline="qwen_python", python_policy=LEGACY_PYTHON_SOLVER_POLICY,
                    formatter_client=Formatter())
            exam.assert_not_called()
