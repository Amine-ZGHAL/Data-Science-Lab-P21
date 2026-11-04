"""Synthetic free-text solving, durable formatter checkpoints and isolated retry."""

from copy import deepcopy
import json
import threading
import unittest
from unittest.mock import patch

from eth_harness.answer_formatter import (ANSWER_FORMATTER_SYSTEM, MISSING_ANSWER,
                                          POLICY)
from eth_harness.client import ClientError, Completion
from eth_harness.markdown_subquestion_runs import (
    FORMATTING_PENDING, MARKDOWN_NUMBERED_GROUP_FREEFORM_SYSTEM, run_subquestions,
    validate_subquestion_run)
from eth_harness.storage import HarnessError
from eth_harness.structured_exams import prepare_grading
import test_markdown_numbered_group_runs as numbered
import test_markdown_subquestion_runs as legacy
from test_markdown_subquestion_runs import data
from test_multimodal_grading import image_snapshot


class FreeSolver(numbered.GroupSolver):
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
            if isinstance(value, BaseException):
                raise value
            if value is None:
                value = "".join(f"{label or 'answer'}: VALUE_{payload['question_id']}_{index}; \\frac{{1}}{{2}}\r\n"
                                for index, label in enumerate(payload["answer_labels"], 1))
            return value if isinstance(value, Completion) else Completion(value, 20, 10, "stop")
        finally:
            with self.lock:
                self.active -= 1


class Formatter:
    model = "invented-qwen-formatter"

    def __init__(self, callback=None, failures=None, missing=False):
        self.callback, self.failures, self.missing = callback, failures or {}, missing
        self.calls, self.active, self.maximum = [], 0, 0
        self.lock = threading.Lock()

    def complete(self, messages, max_tokens=None):
        payload = data(messages)
        group = payload["expected_answers"][0]["id"].split("_part_", 1)[0]
        with self.lock:
            self.calls.append((deepcopy(messages), max_tokens))
            self.active += 1
            self.maximum = max(self.maximum, self.active)
        try:
            if self.callback:
                self.callback(group, payload)
            response = self.failures.get(group)
            if isinstance(response, BaseException):
                raise response
            if response is None:
                response = {"answers": [{"id": answer["id"],
                    "ranges": [] if self.missing and index == 1 else [{"start_line": index, "end_line": index}]}
                    for index, answer in enumerate(payload["expected_answers"], 1)]}
            return Completion(json.dumps(response), 7, 3, "stop")
        finally:
            with self.lock:
                self.active -= 1


class MarkdownFreeformRunTests(unittest.TestCase):
    setUp = legacy.MarkdownSubquestionRunTests.setUp
    record = legacy.MarkdownSubquestionRunTests.record

    def solve(self, *, count=1, solver=None, formatter=None, diagrams=False):
        markdown, whole, targets = numbered.numbered_exam(count, diagrams=diagrams)
        record = self.record(markdown)
        solver, formatter = solver or FreeSolver(), formatter or Formatter()
        structurer = numbered.NumberedStructurer(whole, targets)
        images = [image_snapshot(f"figures/problem_{problem}_group_{group}.png", color=(problem, group, 20))
                  for problem in range(1, count + 1) for group in range(1, 5)] if diagrams else []
        run_subquestions(self.store, record, solver, structurer, numbered_groups=True,
                         formatter_client=formatter, image_inventory=images)
        return self.store.run(record["id"]), solver, formatter

    def test_solver_text_saved_before_formatter_without_json_contract_and_stages_counted_once(self):
        checkpoints = []

        def inspect(group, payload):
            saved = self.store.run("run_" + f"{1:032x}")
            result = next(item for item in saved["markdown_results"] if item["question_id"] == group)
            self.assertEqual(result["error"], FORMATTING_PENDING)
            self.assertIsNone(result["formatting"])
            self.assertEqual(result["solver_request"]["raw_response"], "".join(line["text"] for line in payload["lines"]))
            self.assertEqual(saved["formatter_model"], Formatter.model)
            child_ids = [answer["id"] for answer in payload["expected_answers"]]
            self.assertTrue(all(saved["markdown_question_statuses"][identifier] == "pending" for identifier in child_ids))
            checkpoints.append(group)

        run, solver, formatter = self.solve(formatter=Formatter(callback=inspect), diagrams=True)
        self.assertEqual(run["answer_formatting_policy"], POLICY)
        self.assertEqual((run["status"], len(run["answers"])), ("ok", 8))
        self.assertEqual(len(checkpoints), 4)
        self.assertEqual(run["api_calls"], 10)  # Two plans, four solving and four formatting requests.
        self.assertEqual(run["usage"], {"input_tokens": 168, "output_tokens": 82})
        for messages, cap in solver.calls:
            self.assertIsNone(cap)
            self.assertEqual(messages[0]["content"], MARKDOWN_NUMBERED_GROUP_FREEFORM_SYSTEM)
            self.assertNotIn("JSON", messages[0]["content"])
            self.assertNotIn("expected_answers", data(messages))
            self.assertNotIn("REFERENCE_SENTINEL", repr(messages))
            self.assertIn("image_url", repr(messages))
        for messages, cap in formatter.calls:
            self.assertIsNone(cap)
            self.assertEqual(messages[0]["content"], ANSWER_FORMATTER_SYSTEM)
            self.assertEqual(set(data(messages)), {"expected_answers", "lines"})
            self.assertNotIn("TARGET_", repr(messages))
            self.assertNotIn("SHARED_GIVENS", repr(messages))
        first = run["markdown_results"][0]
        self.assertIn("\\frac{1}{2}\r\n", first["raw_response"])
        self.assertEqual(first["raw_response"], first["solver_request"]["raw_response"])
        self.assertEqual(first["answers"][0]["answer"], first["raw_response"].splitlines(keepends=True)[0])
        self.assertEqual(len(prepare_grading(run, {"questions": run["solver_questions"]})["inventory"]), 8)

    def test_formatting_failure_retry_reuses_solver_and_preserves_independent_grades_and_parent(self):
        parent, _, _ = self.solve(formatter=Formatter(failures={"md_1_q_1": ClientError("Invented formatter failure")}))
        self.assertEqual(parent["markdown_results"][0]["status"], "failed")
        self.assertEqual(parent["markdown_results"][1]["blocked_by"], ["md_1_q_1"])
        marks = deepcopy(parent["grading"]["items"])
        marks[0].update(points=.5, notes="Keep independent mark")
        parent = self.store.save_grades(parent["id"], {"revision": 0, "finalized": False, "items": marks})
        old = self.store._record_path(parent["id"]).read_bytes()
        solver, formatter = FreeSolver(), Formatter()
        child = self.store.run(self.store.retry_run(parent["id"], solver, question_id="md_1_q_1", formatter_client=formatter))
        self.assertEqual(child["status"], "ok")
        self.assertEqual([data(messages)["subproblem"] for messages, _ in solver.calls], ["1.2", "1.4"])
        self.assertEqual(len(formatter.calls), 3)
        self.assertTrue(child["markdown_results"][0]["solver_reused"])
        self.assertEqual(child["markdown_results"][0]["solver_request"], parent["markdown_results"][0]["solver_request"])
        self.assertEqual(child["markdown_results"][2], parent["markdown_results"][2])
        self.assertEqual(next(item for item in child["grading"]["items"] if item["id"] == marks[0]["id"]), marks[0])
        self.assertEqual(self.store._record_path(parent["id"]).read_bytes(), old)
        self.assertEqual(child["api_calls"], 10)
        self.assertEqual(child["usage"], {"input_tokens": 168, "output_tokens": 82})
        prior = data(solver.calls[0][0])["previous_answers"][0]["answers"]
        self.assertEqual(prior, child["markdown_results"][0]["answers"])

    def test_interrupted_formatter_leaves_readable_raw_checkpoint_that_can_retry_without_solver(self):
        class Interrupted(BaseException):
            pass

        with self.assertRaises(Interrupted):
            self.solve(formatter=Formatter(failures={"md_1_q_1": Interrupted()}))
        saved = self.store.run("run_" + f"{1:032x}")
        first = saved["markdown_results"][0]
        self.assertEqual(first["error"], FORMATTING_PENDING)
        self.assertIsNone(first["formatting"])
        self.assertTrue(first["raw_response"])
        solver = FreeSolver()
        child = self.store.run(self.store.retry_run(saved["id"], solver, question_id="md_1_q_1", formatter_client=Formatter()))
        self.assertNotIn("md_1_q_1", [data(messages)["question_id"] for messages, _ in solver.calls])
        self.assertTrue(child["markdown_results"][0]["solver_reused"])

    def test_solver_failure_does_not_call_formatter_and_retry_repeats_solver_only_where_needed(self):
        parent, solver, formatter = self.solve(solver=FreeSolver(failures={"md_1_q_1": ClientError("Invented failure")}))
        self.assertEqual(len(solver.calls), 2)
        self.assertEqual(len(formatter.calls), 1)
        self.assertIsNone(parent["markdown_results"][0]["formatting"])
        retry = FreeSolver()
        child = self.store.run(self.store.retry_run(parent["id"], retry, question_id="md_1_q_1", formatter_client=Formatter()))
        self.assertEqual([data(messages)["subproblem"] for messages, _ in retry.calls], ["1.1", "1.2", "1.4"])
        self.assertFalse(child["markdown_results"][0]["solver_reused"])

    def test_both_stages_allow_four_ready_requests_but_dependencies_wait_for_formatted_answers(self):
        solve_barrier, format_barrier = threading.Barrier(4), threading.Barrier(4)

        def solve_inspect(payload):
            if payload["subproblem"].endswith((".1", ".3")):
                solve_barrier.wait(timeout=5)
            if payload["subproblem"].endswith(".2"):
                self.assertEqual(len(payload["previous_answers"][0]["answers"]), 2)

        def format_inspect(group, payload):
            if group.endswith(("_q_1", "_q_3")):
                format_barrier.wait(timeout=5)

        run, solver, formatter = self.solve(count=2, solver=FreeSolver(callback=solve_inspect), formatter=Formatter(callback=format_inspect))
        self.assertEqual((solver.maximum, formatter.maximum), (4, 4))
        self.assertEqual(run["status"], "ok")

    def test_missing_child_is_explicitly_recorded_for_grading_without_inventing_work(self):
        run, _, _ = self.solve(formatter=Formatter(missing=True))
        first = run["markdown_results"][0]
        self.assertEqual(first["answers"][0]["answer"], MISSING_ANSWER)
        self.assertEqual(first["formatting"]["missing_answer_ids"], [first["answers"][0]["id"]])
        self.assertEqual(first["status"], "ok")
        self.assertEqual(len(run["answers"]), 8)

    def test_offline_validation_rejects_rewritten_answers_and_solver_provenance(self):
        run, _, _ = self.solve()
        with patch.object(Formatter, "complete", side_effect=AssertionError("Offline validation called API")):
            validate_subquestion_run(run)
        for mutate in (lambda item: item["answers"][0].update(answer="Formatter invented a better answer"),
                       lambda item: item.update(raw_response="Changed original response"),
                       lambda item: item["formatting"].update(model="wrong formatter")):
            broken = deepcopy(run)
            mutate(broken["markdown_results"][0])
            with self.assertRaises(HarnessError):
                validate_subquestion_run(broken)

    def test_retry_requires_original_formatter_and_does_not_write_unusable_child(self):
        parent, _, _ = self.solve(formatter=Formatter(failures={"md_1_q_1": ClientError("Synthetic failure")}))
        before = len(self.store.snapshots)
        wrong = Formatter()
        wrong.model = "different-formatter"
        with self.assertRaisesRegex(HarnessError, "original saved"):
            self.store.retry_run(parent["id"], FreeSolver(), question_id="md_1_q_1", formatter_client=wrong)
        self.assertEqual(len(self.store.snapshots), before)

    def test_run_exam_passes_lazy_formatter_factory_and_retry_retains_frozen_model(self):
        markdown, whole, targets = numbered.numbered_exam(1)
        self.store.output_dir.mkdir(parents=True)
        (self.store.output_dir / "invented.md").write_text(markdown)
        exam = self.store.catalog()[0]
        formatter = Formatter()
        factories = []

        def factory():
            factories.append(True)
            return formatter

        identifier = self.store.run_exam(exam["id"], FreeSolver(), per_question=True, markdown_groups=True,
            markdown_subquestions=True, markdown_numbered_groups=True,
            preparation_client=numbered.NumberedStructurer(whole, targets), formatter_factory=factory)
        self.assertEqual(len(factories), 1)
        self.assertEqual(self.store.run(identifier)["formatter_model"], Formatter.model)


if __name__ == "__main__":
    unittest.main()
