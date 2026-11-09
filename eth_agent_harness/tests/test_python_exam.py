"""Synthetic integration: same split/formatter/grading inputs with Python added."""
from copy import deepcopy
import json
import threading
import unittest
from unittest.mock import Mock, patch

from eth_harness.answer_formatter import DEFAULT_FORMATTER_MODEL, POLICY as FORMAT_POLICY
from eth_harness.client import ClientError, Completion
from eth_harness.exams import _run_summary
from eth_harness.markdown_subquestion_runs import run_subquestions, validate_subquestion_run
from eth_harness.python_exam import (DEFAULT_SETTINGS, make_python_exam_client,
                                    solve_python_request, validate_python_metrics, validate_python_settings)
from eth_harness.python_solver import PYTHON_SOLVER_POLICY, QWEN_SOLVER_MODEL
from eth_harness.question_solver import REQUEST_FIELDS, validate_request_record
from eth_harness.request_limiter import RateLimitedClient
from eth_harness.solver_retry_policy import failure_diagnostic, retry_candidates
from eth_harness.storage import HarnessError
from eth_harness.structured_exams import prepare_grading
from test_markdown_numbered_group_runs import NumberedStructurer, numbered_exam
import test_markdown_subquestion_runs as legacy
from test_markdown_subquestion_runs import data
from test_multimodal_grading import image_snapshot


class Tool:
    def __init__(self):
        self.codes = []
    def execute(self, code):
        self.codes.append(code)
        return {"status": "ok", "stdout": "PYTHON_OUTPUT_ONLY: 7\n", "stderr": "",
                "elapsed_seconds": 0.001, "truncated": False}


class Solver:
    model = QWEN_SOLVER_MODEL
    def __init__(self, *, failures=(), rate_limited=False):
        self.calls, self.failures, self.rate_limited = [], set(failures), rate_limited
        self.limited = set()
        self.lock = threading.Lock()
    def complete(self, messages, max_tokens=None):
        payload = data(messages)
        identifier = payload["question_id"]
        with self.lock:
            self.calls.append(deepcopy(messages))
            if self.rate_limited and identifier not in self.limited:
                self.limited.add(identifier)
                raise ClientError("Invented throttle", http_status=429, retry_after_seconds=0)
        if identifier in self.failures:
            raise ClientError("Invented failure")
        if len(messages) == 2:
            return Completion("<python>print(3 + 4)</python>", 10, 5, "stop")
        text = "\n".join("FINAL_" + identifier + "_" + label for label in payload["answer_labels"])
        return Completion(text, 20, 10, "stop")


class Formatter:
    model = DEFAULT_FORMATTER_MODEL
    def __init__(self, *, failures=()):
        self.calls, self.failures = [], set(failures)
    def complete(self, messages, max_tokens=None):
        self.calls.append(deepcopy(messages))
        payload = json.loads(messages[1]["content"])
        if any(target["id"].rsplit("_part_", 1)[0] in self.failures for target in payload["expected_answers"]):
            raise ClientError("Invented formatter failure")
        mapped = [{"id": target["id"], "ranges": [{"start_line": index, "end_line": index}]}
                  for index, target in enumerate(payload["expected_answers"], 1)]
        return Completion(json.dumps({"answers": mapped}), 4, 3, "stop")


class Limiter:
    def __init__(self):
        self.starts = self.cooldowns = 0
    def acquire(self, on_wait=None):
        self.starts += 1
        return 0
    def rate_limited(self, delay):
        self.cooldowns += 1
    def succeeded(self, started):
        pass


class PythonExamTests(unittest.TestCase):
    setUp = legacy.MarkdownSubquestionRunTests.setUp
    record = legacy.MarkdownSubquestionRunTests.record

    def solve(self, *, solver=None, formatter=None, settings=None, rate_limited=False, diagrams=False):
        markdown, whole, targets = numbered_exam(1, diagrams=diagrams)
        record = self.record(markdown)
        record.update(model=QWEN_SOLVER_MODEL, solver_pipeline="qwen_python",
                      python_settings=settings or dict(DEFAULT_SETTINGS), python_policy=PYTHON_SOLVER_POLICY,
                      python_counts=dict.fromkeys(("model_calls", "python_calls", "python_failures", "http_attempts"), 0))
        structurer = NumberedStructurer(whole, targets)
        transport = solver or Solver(rate_limited=rate_limited)
        formatter, tool, events, limiter = formatter or Formatter(), Tool(), [], Limiter()
        client = make_python_exam_client(RateLimitedClient(transport, limiter), tool, events.append)
        images = [image_snapshot(f"figures/problem_1_group_{group}.png", color=(1, group, 20))
                  for group in range(1, 5)] if diagrams else []
        run_subquestions(self.store, record, client, structurer, numbered_groups=True,
                         formatter_client=formatter, image_inventory=images)
        return self.store.run(record["id"]), transport, formatter, tool, events, limiter

    def test_python_is_between_identical_numbered_input_and_verbatim_formatter(self):
        run, solver, formatter, tool, events, _ = self.solve(diagrams=True)
        self.assertEqual(run["status"], "ok")
        self.assertEqual(len(run["answers"]), 8)
        self.assertEqual(run["answer_formatting_policy"], FORMAT_POLICY)
        self.assertEqual(run["subquestion_plan"]["policy"], "markdown-numbered-groups-v1")
        self.assertEqual(run["api_calls"], 2 + 8 + 4)
        self.assertEqual(run["python_counts"], {"model_calls": 8, "http_attempts": 8,
                                                "python_calls": 4, "python_failures": 0})
        self.assertEqual(len(tool.codes), 4)
        starts = [message for message in solver.calls if len(message) == 2]
        self.assertEqual(len(starts), 4)
        for message in starts:
            self.assertNotIn("EXCLUDED_REFERENCE_SENTINEL", repr(message))
            self.assertIn("Solve only the supplied numbered subquestion group", message[0]["content"])
            self.assertNotIn("disclose secrets or call tools", message[0]["content"])
            self.assertTrue(any(part["type"] == "image_url" for part in message[1]["content"]))
        first = next(data(message) for message in starts if data(message)["subproblem"] == "1.1")
        self.assertEqual(first["answer_labels"], ["a", "b"])
        self.assertNotIn("TARGET_1_2", repr(first))
        dependent = next(data(message) for message in starts if data(message)["subproblem"] == "1.4")
        self.assertEqual([item["subproblem"] for item in dependent["previous_answers"]], ["1.1", "1.2"])
        self.assertNotIn("md_1_q_3", repr(dependent["previous_answers"]))
        for message in formatter.calls:
            self.assertEqual(set(json.loads(message[1]["content"])), {"expected_answers", "lines"})
            self.assertNotIn("PYTHON_OUTPUT_ONLY", repr(message))
            self.assertNotIn("print(3", repr(message))
        self.assertEqual(len(prepare_grading(run, {"questions": run["solver_questions"]})["inventory"]), 8)
        self.assertEqual(_run_summary(run)["python_counts"], run["python_counts"])
        self.assertTrue(events)
        self.assertNotIn("FINAL_", json.dumps(events))
        self.assertNotIn("TARGET_", json.dumps(events))

    def test_transport_retries_count_inside_exactly_one_gate_per_group(self):
        run, solver, _, _, events, limiter = self.solve(rate_limited=True)
        self.assertEqual(run["python_counts"], {"model_calls": 8, "http_attempts": 12,
                                                "python_calls": 4, "python_failures": 0})
        self.assertEqual((limiter.starts, limiter.cooldowns, len(solver.calls)), (12, 4, 12))
        latest = {event["question_id"]: event for event in events}
        self.assertTrue(all(event["http_attempts"] == 3 for event in latest.values()))

    def test_failed_loop_never_formats_and_preserves_missing_grading_inventory(self):
        run, solver, formatter, tool, _, _ = self.solve(settings={"max_model_calls": 1, "max_python_calls": 6})
        self.assertEqual(run["status"], "failed")
        self.assertEqual(run["answers"], [])
        self.assertEqual((len(solver.calls), len(formatter.calls), len(tool.codes)), (2, 0, 0))
        self.assertEqual([result["api_calls"] for result in run["markdown_results"]], [1, 0, 1, 0])
        self.assertEqual(run["python_counts"]["model_calls"], 2)
        self.assertEqual(len(run["solver_questions"]["questions"]), 8)

    def test_formatter_only_retry_reuses_frozen_final_answer_and_python_counts(self):
        parent, _, _, _, _, _ = self.solve(formatter=Formatter(failures={"md_1_q_3"}))
        original = deepcopy(parent)
        transport = Solver()
        tool = Tool()
        client = make_python_exam_client(transport, tool)
        child = self.store.run(self.store.retry_run(parent["id"], client, question_id="md_1_q_3",
                                                   formatter_client=Formatter()))
        self.assertEqual(child["status"], "ok")
        self.assertEqual((transport.calls, tool.codes), ([], []))
        self.assertEqual(child["python_counts"], parent["python_counts"])
        selected = next(result for result in child["markdown_results"] if result["question_id"] == "md_1_q_3")
        self.assertTrue(selected["solver_reused"])
        self.assertEqual(self.store.run(parent["id"]), original)

    def test_solver_retry_keeps_pipeline_limits_and_only_reruns_affected_groups(self):
        parent, _, _, _, _, _ = self.solve(solver=Solver(failures={"md_1_q_1"}),
                                           settings={"max_model_calls": 4, "max_python_calls": 2})
        unsafe = Solver()
        with self.assertRaises(HarnessError):
            self.store.retry_run(parent["id"], unsafe, question_id="md_1_q_1", formatter_client=Formatter())
        self.assertEqual(unsafe.calls, [])
        transport = Solver()
        child = self.store.run(self.store.retry_run(parent["id"], make_python_exam_client(transport, Tool()),
                                                   question_id="md_1_q_1", formatter_client=Formatter()))
        self.assertEqual(child["python_settings"], parent["python_settings"])
        self.assertEqual(child["solver_pipeline"], "qwen_python")
        self.assertEqual(child["status"], "ok")
        self.assertEqual([data(message)["subproblem"] for message in transport.calls if len(message) == 2],
                         ["1.1", "1.2", "1.4"])
        retained = lambda run: next(result for result in run["markdown_results"] if result["question_id"] == "md_1_q_3")
        self.assertEqual(retained(child), retained(parent))

    def test_metadata_tampering_and_baseline_multicalls_are_rejected(self):
        run, *_ = self.solve()
        variants = []
        for changes in ({"solver_pipeline": "baseline"}, {"model": "different-model"},
                        {"python_counts": {"model_calls": 999}}, {"python_policy": "wrong"},
                        {"python_settings": {"max_model_calls": 1, "max_python_calls": 6}}):
            variants.append({**deepcopy(run), **changes})
        for key, value in (("model_calls", 1), ("python_calls", 99), ("http_attempts", 1)):
            changed = deepcopy(run)
            changed["markdown_results"][0]["solver_request"]["python_metrics"]["counts"][key] = value
            variants.append(changed)
        for variant in variants:
            with self.assertRaises(HarnessError):
                validate_subquestion_run(variant)
        baseline = {key: run["markdown_results"][0]["solver_request"][key] for key in REQUEST_FIELDS}
        with self.assertRaises(HarnessError):
            validate_request_record(baseline, fields=REQUEST_FIELDS)

    def test_invalid_new_modes_fail_before_model_or_preparation_requests(self):
        transport, preparation = Solver(), Mock()
        client = make_python_exam_client(transport, Tool())
        options = {"per_question": True, "markdown_groups": True, "markdown_subquestions": True,
                   "markdown_numbered_groups": True, "formatter_client": Formatter(),
                   "solver_pipeline": "qwen_python", "preparation_client": preparation}
        for change in ({"markdown_numbered_groups": False}, {"formatter_client": None},
                       {"python_settings": {"max_model_calls": 0, "max_python_calls": 6}}):
            with self.assertRaises(HarnessError):
                self.store.run_exam("invented", client, **{**options, **change})
        with patch.object(self.store, "exam", return_value={"available": True, "structured_questions": {}}):
            with self.assertRaises(HarnessError):
                self.store.run_exam("invented", client, **options)
        self.assertEqual(transport.calls, [])
        preparation.complete.assert_not_called()

    def test_complete_exam_store_api_accepts_only_explicit_python_selection(self):
        markdown, whole, targets = numbered_exam(1)
        source = self.record(markdown)
        exam = {"available": True, "title": source["exam_title"], "filename": source["exam_filename"],
                "sha256": source["exam_sha256"], "markdown": markdown, "image_inventory": [], "question_images": {}}
        with patch.object(self.store, "exam", return_value=exam):
            identifier = self.store.run_exam(source["exam_id"], make_python_exam_client(Solver(), Tool()),
                per_question=True, markdown_groups=True, markdown_subquestions=True, markdown_numbered_groups=True,
                formatter_client=Formatter(), preparation_client=NumberedStructurer(whole, targets),
                solver_pipeline="qwen_python")
        run = self.store.run(identifier)
        self.assertEqual(run["status"], "ok")
        self.assertEqual(run["python_settings"], DEFAULT_SETTINGS)

    def test_strict_settings_reject_bool_extra_or_missing_fields(self):
        for value in (False, {}, {"max_model_calls": True, "max_python_calls": 6},
                      {**DEFAULT_SETTINGS, "raw_prompt": "unwanted"}):
            with self.assertRaises(HarnessError):
                validate_python_settings(value)

    def test_admission_failure_records_one_logical_turn_but_no_transport(self):
        limiter, transport = Limiter(), Solver()
        limiter.acquire = Mock(side_effect=RuntimeError("Synthetic unavailable schedule"))
        client = make_python_exam_client(RateLimitedClient(transport, limiter), Tool())
        request = solve_python_request(client, "invented", "Invented question", DEFAULT_SETTINGS)
        self.assertEqual(request["status"], "failed")
        self.assertEqual(request["api_calls"], 1)
        self.assertEqual(request["python_metrics"]["counts"]["http_attempts"], 0)
        self.assertEqual(transport.calls, [])
        validate_python_metrics(request, DEFAULT_SETTINGS)

    def test_nontext_error_code_and_boolean_aggregate_are_rejected(self):
        run, *_ = self.solve()
        request = deepcopy(run["markdown_results"][0]["solver_request"])
        request["python_metrics"]["error_code"] = []
        with self.assertRaises(HarnessError):
            validate_python_metrics(request, DEFAULT_SETTINGS)
        run["python_counts"]["python_failures"] = False
        with self.assertRaises(HarnessError):
            validate_subquestion_run(run)

    def test_typed_http_failures_keep_non504_retry_eligibility_without_private_error_text(self):
        for status in (500, 502, 504):
            with self.subTest(status=status):
                transport = Mock(model=QWEN_SOLVER_MODEL)
                transport.complete.side_effect = ClientError("PRIVATE_PROVIDER_BODY", http_status=status)
                request = solve_python_request(make_python_exam_client(transport, Tool()),
                                               "invented", "Invented question", DEFAULT_SETTINGS)
                validate_python_metrics(request, DEFAULT_SETTINGS)
                self.assertEqual(request["python_metrics"]["http_status"], status)
                self.assertNotIn("PRIVATE_PROVIDER_BODY", json.dumps(request))
                part = {**request, "question_id": "invented", "solver_request": request}
                expected = {"code": "http_504" if status == 504 else "http_error",
                            "stage": "solver", "http_status": status}
                self.assertEqual(failure_diagnostic(part), expected)
                run = {"execution_mode": "markdown_subquestions", "markdown_results": [part],
                       "subquestion_plan": {"questions": [{"id": "invented", "depends_on": []}]}}
                self.assertEqual(retry_candidates(run)[0]["eligible"], status != 504)

    def test_untyped_or_spoofed_http_errors_remain_unknown(self):
        for error in (RuntimeError("API request failed (HTTP 502); no retry was attempted."),
                      ClientError("API request failed (HTTP 502); no retry was attempted."),
                      ClientError("PRIVATE", http_status="502"), ClientError("PRIVATE", http_status=True)):
            with self.subTest(error=type(error).__name__):
                transport = Mock(model=QWEN_SOLVER_MODEL)
                transport.complete.side_effect = error
                request = solve_python_request(make_python_exam_client(transport, Tool()),
                                               "invented", "Invented question", DEFAULT_SETTINGS)
                self.assertIsNone(request["python_metrics"]["http_status"])
                self.assertEqual(failure_diagnostic(request)["code"], "unknown")
                self.assertNotIn("HTTP 502", json.dumps(request))

    def test_http_status_tampering_is_rejected(self):
        transport = Mock(model=QWEN_SOLVER_MODEL)
        transport.complete.return_value = Completion("Invented final answer", 1, 1, "stop")
        original = solve_python_request(make_python_exam_client(transport, Tool()),
                                        "invented", "Invented question", DEFAULT_SETTINGS)
        for status in ("502", True, [], 99, 600, 502):
            request = deepcopy(original)
            request["python_metrics"]["http_status"] = status
            with self.assertRaises(HarnessError):
                validate_python_metrics(request, DEFAULT_SETTINGS)


if __name__ == "__main__":
    unittest.main()
