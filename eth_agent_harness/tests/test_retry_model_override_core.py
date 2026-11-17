"""Invented exam coverage for one explicit FP8 endpoint substitution."""
from copy import deepcopy
import unittest

from eth_harness.exams import _validate_record
from eth_harness.markdown_subquestion_runs import validate_subquestion_run
from eth_harness.python_exam import make_python_exam_client, require_python_client
from eth_harness.python_solver import QWEN_SOLVER_MODEL, PERSISTENT_PYTHON_SOLVER_POLICY
from eth_harness.retry_models import BASE_QWEN_MODEL, QWEN_FP8_MODEL
from eth_harness.storage import HarnessError
import test_python_exam as fixtures
from test_markdown_subquestion_runs import data


TARGET = "md_1_q_3"


class FP8Transport(fixtures.Solver):
    model = QWEN_FP8_MODEL

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.streaming_calls = 0

    def complete_stream(self, messages, max_tokens=None):
        self.streaming_calls += 1
        return super().complete(messages, max_tokens=max_tokens)


class RetryModelOverrideCoreTests(unittest.TestCase):
    setUp = fixtures.PythonExamTests.setUp
    record = fixtures.PythonExamTests.record
    solve = fixtures.PythonExamTests.solve

    def failed_parent(self, *, target=TARGET, **kwargs):
        return self.solve(solver=fixtures.Solver(failures={target}), **kwargs)[0]

    def fp8(self, *, formatter_failures=(), solver_failures=()):
        transport, tool = FP8Transport(failures=solver_failures), fixtures.Tool()
        client = make_python_exam_client(transport, tool, model_override=QWEN_FP8_MODEL)
        formatter = fixtures.Formatter(failures=formatter_failures)
        formatter.model = QWEN_FP8_MODEL
        return client, formatter, transport, tool

    def retry(self, parent, *, formatter_failures=(), solver_failures=(), explicit=True):
        client, formatter, transport, tool = self.fp8(
            formatter_failures=formatter_failures, solver_failures=solver_failures)
        options = {"model_override": QWEN_FP8_MODEL} if explicit else {}
        identifier = self.store.retry_run(parent["id"], client, question_id=TARGET,
                                         formatter_client=formatter, **options)
        return self.store.run(identifier), transport, formatter, tool

    def return_to_base(self, parent, *, explicit=True, solver_failures=(), formatter_failures=()):
        solver, tool = fixtures.Solver(failures=solver_failures), fixtures.Tool()
        formatter = fixtures.Formatter(failures=formatter_failures)
        client = make_python_exam_client(solver, tool)
        options = {"model_override": BASE_QWEN_MODEL} if explicit else {}
        identifier = self.store.retry_run(parent["id"], client, question_id=TARGET,
                                         formatter_client=formatter, **options)
        return self.store.run(identifier), solver, formatter, tool

    def test_one_failed_leaf_uses_fp8_and_preserves_all_other_saved_work(self):
        parent = self.failed_parent(diagrams=True)
        child, transport, formatter, tool = self.retry(parent)
        self.assertEqual(child["status"], "ok")
        self.assertEqual((child["model"], child["formatter_model"]), (QWEN_SOLVER_MODEL, QWEN_SOLVER_MODEL))
        self.assertEqual(child["question_model_overrides"], {
            TARGET: {"solver_model": QWEN_FP8_MODEL, "formatter_model": QWEN_FP8_MODEL}})
        self.assertEqual({data(call)["question_id"] for call in transport.calls}, {TARGET})
        self.assertEqual((transport.streaming_calls, len(tool.codes), len(formatter.calls)), (2, 1, 1))
        old = {row["question_id"]: row for row in parent["markdown_results"]}
        for row in child["markdown_results"]:
            if row["question_id"] == TARGET:
                self.assertEqual(row["python_metrics"]["solver_model"], QWEN_FP8_MODEL)
                self.assertEqual(row["solver_request"]["python_metrics"]["solver_model"], QWEN_FP8_MODEL)
                self.assertEqual(row["formatting"]["model"], QWEN_FP8_MODEL)
            else:
                self.assertEqual(row, old[row["question_id"]])
        for key in ("exam_markdown", "exam_sha256", "subquestion_plan", "markdown_split",
                    "markdown_question_images", "python_settings", "python_policy"):
            self.assertEqual(child[key], parent[key])
        self.assertEqual(self.store.run(parent["id"]), parent)
        self.assertFalse(any("EXCLUDED_REFERENCE_SENTINEL" in str(call) for call in transport.calls))
        _validate_record(child, child["id"])

    def test_fp8_requires_explicit_adapter_and_saved_retry_selection(self):
        with self.assertRaises(HarnessError):
            make_python_exam_client(FP8Transport(), fixtures.Tool())
        client, formatter, *_ = self.fp8()
        require_python_client(client, pipeline="qwen_python", model_override=QWEN_FP8_MODEL)
        with self.assertRaises(HarnessError):
            require_python_client(client, pipeline="qwen_python")
        with self.assertRaises(HarnessError):
            require_python_client(client, pipeline="deepseek_python", model_override=QWEN_FP8_MODEL)
        parent = self.failed_parent()
        with self.assertRaises(HarnessError):
            self.store.retry_run(parent["id"], client, question_id=TARGET, formatter_client=formatter)

    def test_successful_ancestor_blocked_formatter_only_and_old_policy_are_excluded(self):
        successful = self.solve()[0]
        ancestor = self.failed_parent(target="md_1_q_1")
        formatter_only = self.solve(formatter=fixtures.Formatter(failures={TARGET}))[0]
        old_policy = self.failed_parent(python_policy=PERSISTENT_PYTHON_SOLVER_POLICY)
        for parent, target in ((successful, TARGET), (ancestor, "md_1_q_1"),
                               (ancestor, "md_1_q_2"), (formatter_only, TARGET), (old_policy, TARGET)):
            with self.subTest(target=target, policy=parent["python_policy"]), self.assertRaises(HarnessError):
                self.store.retryable_run(parent["id"], question_id=target, model_override=QWEN_FP8_MODEL)

    def test_saved_override_retries_formatter_without_repeating_solver(self):
        parent = self.failed_parent()
        first, *_ = self.retry(parent, formatter_failures={TARGET})
        self.assertEqual(first["status"], "truncated")
        second, solver, formatter, tool = self.retry(first, explicit=False)
        self.assertEqual(second["status"], "ok")
        self.assertEqual((solver.calls, tool.codes), ([], []))
        self.assertEqual(len(formatter.calls), 1)
        self.assertEqual(second["question_model_overrides"], first["question_model_overrides"])
        self.assertEqual(second["python_counts"], first["python_counts"])

    def test_failed_fp8_request_keeps_actual_model_and_cannot_lose_mapping(self):
        child, *_ = self.retry(self.failed_parent(), solver_failures={TARGET})
        self.assertEqual(child["status"], "truncated")
        damaged = deepcopy(child)
        damaged.pop("question_model_overrides")
        with self.assertRaises(HarnessError):
            validate_subquestion_run(damaged)
        damaged = deepcopy(child)
        damaged["question_model_overrides"][TARGET]["solver_model"] = QWEN_SOLVER_MODEL
        with self.assertRaises(HarnessError):
            validate_subquestion_run(damaged)

    def test_interrupted_override_before_response_resumes_inherited_endpoint(self):
        parent = self.failed_parent()
        child, *_ = self.retry(parent)
        pending = next(deepcopy(row) for row in self.store.snapshots
                       if row["id"] == child["id"] and not any(
                           result["question_id"] == TARGET for result in row["markdown_results"]))
        self.store._write(pending)
        recovered, solver, formatter, tool = self.retry(pending, explicit=False)
        self.assertEqual(recovered["status"], "ok")
        self.assertEqual(recovered["question_model_overrides"], pending["question_model_overrides"])
        self.assertEqual((solver.streaming_calls, len(tool.codes), len(formatter.calls)), (2, 1, 1))
        self.assertEqual(self.store.run(parent["id"]), parent)

    def test_saved_child_rejects_changed_unselected_result_on_reload(self):
        child, *_ = self.retry(self.failed_parent())
        unselected = next(row for row in child["markdown_results"] if row["question_id"] != TARGET)
        # A fully consistent unrelated request mutation would also change its
        # parent comparison; use harmless timing metadata to isolate ancestry.
        unselected["latency_seconds"] += 1
        unselected["solver_request"]["latency_seconds"] += 1
        self.store._write(child)
        with self.assertRaises(HarnessError):
            self.store.run(child["id"])

    def test_failed_fp8_can_return_to_base_preserving_successes_and_history(self):
        original = self.failed_parent(diagrams=True)
        fp8, *_ = self.retry(original, solver_failures={TARGET})
        returned, solver, formatter, tool = self.return_to_base(fp8)
        self.assertEqual(returned["status"], "ok")
        self.assertEqual(returned["question_model_overrides"], {
            TARGET: {"solver_model": BASE_QWEN_MODEL, "formatter_model": BASE_QWEN_MODEL}})
        self.assertEqual((len(solver.calls), len(tool.codes), len(formatter.calls)), (2, 1, 1))
        previous = {row["question_id"]: row for row in fp8["markdown_results"]}
        for row in returned["markdown_results"]:
            if row["question_id"] == TARGET:
                self.assertEqual(row["solver_request"]["python_metrics"]["solver_model"], BASE_QWEN_MODEL)
                self.assertEqual(row["formatting"]["model"], BASE_QWEN_MODEL)
            else:
                self.assertEqual(row, previous[row["question_id"]])
        for key in ("exam_markdown", "subquestion_plan", "markdown_split", "markdown_question_images",
                    "model", "formatter_model", "python_settings", "python_policy"):
            self.assertEqual(returned[key], original[key])
        self.assertEqual(self.store.run(fp8["id"]), fp8)
        self.assertEqual(self.store.run(original["id"]), original)

    def test_base_override_requires_current_failed_fp8_solver(self):
        original = self.failed_parent()
        successful, *_ = self.retry(original)
        formatter_only, *_ = self.retry(original, formatter_failures={TARGET})
        failed_fp8, *_ = self.retry(original, solver_failures={TARGET})
        failed_base, *_ = self.return_to_base(failed_fp8, solver_failures={TARGET})
        for parent in (original, successful, formatter_only, failed_base):
            with self.subTest(parent=parent["id"]), self.assertRaises(HarnessError):
                self.store.retryable_run(parent["id"], question_id=TARGET, model_override=BASE_QWEN_MODEL)

    def test_base_return_requires_fp8_ancestor_and_cannot_drop_mapping(self):
        original = self.failed_parent()
        fp8, *_ = self.retry(original, solver_failures={TARGET})
        returned, *_ = self.return_to_base(fp8)
        damaged = deepcopy(returned)
        damaged.pop("question_model_overrides")
        with self.assertRaises(HarnessError):
            validate_subquestion_run(damaged)
        damaged = deepcopy(returned)
        damaged["parent_id"] = original["id"]
        self.store._write(damaged)
        with self.assertRaises(HarnessError):
            self.store.run(damaged["id"])

    def test_base_return_preserves_unrelated_fp8_mapping(self):
        other = "md_1_q_4"
        original = self.solve(solver=fixtures.Solver(failures={TARGET, other}))[0]
        first, *_ = self.retry(original, solver_failures={TARGET})
        client, formatter, *_ = self.fp8(solver_failures={other})
        second = self.store.run(self.store.retry_run(first["id"], client, question_id=other,
                                formatter_client=formatter, model_override=QWEN_FP8_MODEL))
        returned, *_ = self.return_to_base(second)
        self.assertEqual(returned["question_model_overrides"][other], second["question_model_overrides"][other])
        self.assertEqual(next(row for row in returned["markdown_results"] if row["question_id"] == other),
                         next(row for row in second["markdown_results"] if row["question_id"] == other))

    def test_interrupted_base_return_resumes_without_another_override(self):
        original = self.failed_parent()
        fp8, *_ = self.retry(original, solver_failures={TARGET})
        returned, *_ = self.return_to_base(fp8)
        pending = next(deepcopy(row) for row in self.store.snapshots
                       if row["id"] == returned["id"] and not any(
                           result["question_id"] == TARGET for result in row["markdown_results"]))
        self.store._write(pending)
        recovered, solver, formatter, tool = self.return_to_base(pending, explicit=False)
        self.assertEqual(recovered["status"], "ok")
        self.assertEqual(recovered["question_model_overrides"], pending["question_model_overrides"])
        self.assertEqual((len(solver.calls), len(tool.codes), len(formatter.calls)), (2, 1, 1))

    def test_base_formatter_recovery_reuses_returned_solver(self):
        fp8, *_ = self.retry(self.failed_parent(), solver_failures={TARGET})
        returned, *_ = self.return_to_base(fp8, formatter_failures={TARGET})
        recovered, solver, formatter, tool = self.return_to_base(returned, explicit=False)
        self.assertEqual(recovered["status"], "ok")
        self.assertEqual((solver.calls, tool.codes, len(formatter.calls)), ([], [], 1))
        self.assertEqual(recovered["python_counts"], returned["python_counts"])


if __name__ == "__main__":
    unittest.main()
