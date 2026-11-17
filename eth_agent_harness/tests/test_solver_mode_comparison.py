"""Solver-only paired comparisons use invented content and offline transports."""
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
import uuid

from eth_harness.answer_formatter import DEFAULT_FORMATTER_MODEL, POLICY
from eth_harness.client import ClientError, Completion
from eth_harness.markdown_subquestion_runs import MARKDOWN_NUMBERED_GROUP_FREEFORM_SYSTEM
from eth_harness.python_pipeline import RequestCountingClient
from eth_harness.python_solver import (PYTHON_SOLVER_POLICY, PERSISTENT_PYTHON_SOLVER_POLICY,
                                       QWEN_SOLVER_MODEL)
from eth_harness.request_limiter import RateLimitedClient
from eth_harness.solver_mode_comparison import comparison_status, run_comparison
from eth_harness.storage import HarnessError
from eth_harness.solver_inputs import COMPACT_SOLVER_INPUT_POLICY, COMPACT_NUMBERED_GROUP_FREEFORM_SYSTEM


SECRET = "INVENTED-PRIVATE-CONTENT"


class Tool:
    def __init__(self):
        self.calls, self.closed = [], 0
    def check_available(self):
        return {"status": "ok"}
    @contextmanager
    def session(self):
        try:
            yield self
        finally:
            self.closed += 1
    def execute(self, code):
        self.calls.append(code)
        return {"status": "ok", "stdout": SECRET, "stderr": "", "truncated": False, "elapsed_seconds": 0.001}


class Limiter:
    def __init__(self):
        self.starts, self.cooldowns = 0, 0
    def acquire(self, on_wait=None):
        self.starts += 1
        return 0
    def succeeded(self, started):
        pass
    def rate_limited(self, delay):
        self.cooldowns += 1


class Store:
    def __init__(self, record):
        self.record, self.reads = record, 0
    def run(self, identifier):
        self.reads += 1
        return deepcopy(self.record)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.request_id = str(uuid.uuid4())
        question = {"id": "B", "parent_id": "md_1", "problem": "1", "subproblem": "1.2",
                    "answer_labels": ["a", "b"], "context": SECRET, "markdown": SECRET, "depends_on": []}
        self.record = {"id": "run_" + "a" * 32, "model": QWEN_SOLVER_MODEL, "status": "truncated",
                       "source_mode": "extracted", "execution_mode": "markdown_subquestions", "structured_questions": None,
                       "solver_pipeline": "qwen_python", "python_policy": PERSISTENT_PYTHON_SOLVER_POLICY,
                       "python_settings": {"max_model_calls": 8, "max_python_calls": 6},
                       "answer_formatting_policy": POLICY, "formatter_model": DEFAULT_FORMATTER_MODEL,
                       "subquestion_plan": {"policy": "markdown-numbered-groups-v1", "questions": [question]},
                       "markdown_split": {"context": SECRET}, "markdown_question_images": {"md_1": []}, "budget": None,
                       "markdown_results": [{"question_id": "B", "status": "failed", "api_calls": 1,
                                             "dependency_context": [], "error": SECRET,
                                             "solver_request": {"status": "failed", "api_calls": 1}}]}
        self.store, self.tool, self.limiter = Store(self.record), Tool(), Limiter()
        self.sent, self.factories = [], []
        self.responses = [[Completion(SECRET, 1, 2, "stop")], [Completion(SECRET, 1, 2, "stop")]]

    def factory(self, model, request_started, *, temperature, reasoning_effort):
        self.factories.append((model, temperature, reasoning_effort))
        responses = self.responses[len(self.factories) - 1]
        outer = self
        class Transport:
            def complete(self, messages, max_tokens=None):
                outer.sent.append((deepcopy(messages), max_tokens))
                value = responses.pop(0)
                if isinstance(value, BaseException):
                    raise value
                return value
            complete_stream = complete
        client = Transport()
        client.model, client.temperature, client.reasoning_effort = model, temperature, reasoning_effort
        return RateLimitedClient(RequestCountingClient(client, request_started), self.limiter)

    def run_pair(self, **kwargs):
        return run_comparison(self.root, self.record["id"], "B", self.request_id, self.factory,
                              store=self.store, python_tool=self.tool, **kwargs)

    def test_identical_frozen_inputs_production_prompts_and_private_outputs(self):
        before = deepcopy(self.record)
        result = self.run_pair()
        self.assertEqual("complete", result["status"])
        self.assertTrue(result["same_initial_user_payload"])
        self.assertTrue(result["same_model_settings"])
        self.assertEqual(self.sent[0][0][1], self.sent[1][0][1])
        self.assertEqual(MARKDOWN_NUMBERED_GROUP_FREEFORM_SYSTEM, self.sent[0][0][0]["content"])
        self.assertIn("<python>", self.sent[1][0][0]["content"])
        self.assertEqual([None, None], [call[1] for call in self.sent])
        self.assertEqual(before, self.record)
        self.assertEqual(2, len(self.sent))
        self.assertEqual((0, 0), (result["formatter_calls"], result["grader_calls"]))
        self.assertNotIn(SECRET, json.dumps(result))
        private = self.root / "private" / "solver-mode-comparisons" / self.request_id
        self.assertIn(SECRET, (private / "standard-output.json").read_text())
        self.assertIn(SECRET, (private / "python-output.json").read_text())
        self.assertEqual(result, comparison_status(self.root, self.request_id))
        self.assertFalse((self.root / "results").exists())

    def test_python_turns_and_http429_are_counted_separately_without_logical_retry(self):
        self.responses[1] = [ClientError(SECRET, code="rate_limit", http_status=429, retry_after_seconds=0),
                             Completion("<python>print(7)</python>", 1, 2, "stop"),
                             Completion(SECRET, 1, 2, "stop")]
        result = self.run_pair()
        standard, python = result["modes"]["standard"], result["modes"]["python"]
        self.assertEqual((1, 1, 0), (standard["model_calls"], standard["http_attempts"], standard["python_calls"]))
        self.assertEqual((2, 3, 1), (python["model_calls"], python["http_attempts"], python["python_calls"]))
        self.assertEqual((4, 1, 1), (self.limiter.starts, self.limiter.cooldowns, self.tool.closed))

    def test_v3_comparison_uses_standard_system_user_protocol_and_stream_truthfully(self):
        self.record["python_policy"] = PYTHON_SOLVER_POLICY
        result = self.run_pair()
        self.assertEqual(result["modes"]["python"]["status"], "ok")
        self.assertTrue(result["settings"]["stream"])
        self.assertFalse(result["same_initial_user_payload"])
        self.assertFalse(result["same_model_settings"])
        standard, python = [call[0] for call in self.sent]
        self.assertEqual(standard[0], python[0])
        self.assertEqual(python[0]["content"], MARKDOWN_NUMBERED_GROUP_FREEFORM_SYSTEM)
        self.assertEqual(python[1]["content"][:-1], [{"type": "text", "text": standard[1]["content"]}])
        self.assertIn("To call Python", python[1]["content"][-1]["text"])
        self.assertEqual(result, comparison_status(self.root, self.request_id))

    def test_saved_v2_receipt_remains_readable_after_default_upgrade(self):
        result = self.run_pair()
        self.assertNotEqual(PYTHON_SOLVER_POLICY, PERSISTENT_PYTHON_SOLVER_POLICY)
        self.assertEqual(result["settings"]["python_policy"], PERSISTENT_PYTHON_SOLVER_POLICY)
        self.assertFalse(result["settings"]["stream"])
        self.assertEqual(result, comparison_status(self.root, self.request_id))

    def test_compact_comparison_preserves_frozen_policy_and_full_question(self):
        self.record.update(python_policy=PYTHON_SOLVER_POLICY,
                           solver_input_policy=COMPACT_SOLVER_INPUT_POLICY)
        before = deepcopy(self.record)
        result = self.run_pair()
        self.assertEqual(COMPACT_SOLVER_INPUT_POLICY, result["settings"]["solver_input_policy"])
        standard, python = [call[0] for call in self.sent]
        self.assertEqual(standard[0], python[0])
        self.assertEqual(COMPACT_NUMBERED_GROUP_FREEFORM_SYSTEM, standard[0]["content"])
        self.assertEqual(SECRET, json.loads(standard[1]["content"])["subquestion_markdown"])
        self.assertEqual(python[1]["content"][:-1], [{"type": "text", "text": standard[1]["content"]}])
        self.assertEqual(before, self.record)
        self.assertEqual(result, comparison_status(self.root, self.request_id))

    def test_typed_transport_failure_is_retained_for_both_modes_without_provider_text(self):
        self.responses = [[ClientError(SECRET, code="connection_error", transport_error="remote_disconnected",
                                      transport_phase="receive_headers")] for _ in range(2)]
        result = self.run_pair()
        for row in result["modes"].values():
            self.assertEqual("failed", row["status"])
            self.assertEqual("remote_disconnected", row["failure_diagnostics"]["transport_error"])
            self.assertEqual("receive_headers", row["failure_diagnostics"]["transport_phase"])
            self.assertEqual(1, row["http_attempts"])
        self.assertNotIn(SECRET, json.dumps(result))

    def test_receipt_replay_never_loads_inputs_or_creates_clients_and_rejects_mismatch(self):
        result = self.run_pair()
        reads = self.store.reads
        self.assertEqual(result, self.run_pair())
        self.assertEqual(reads, self.store.reads)
        self.assertEqual(2, len(self.factories))
        with self.assertRaises(HarnessError):
            run_comparison(self.root, self.record["id"], "different", self.request_id, self.factory)

    def test_crashed_attempt_is_claimed_and_never_automatically_replayed(self):
        self.responses[0] = [KeyboardInterrupt()]
        with self.assertRaises(KeyboardInterrupt):
            self.run_pair()
        result = self.run_pair()
        self.assertEqual("started_no_automatic_replay", result["status"])
        self.assertEqual("running", result["modes"]["standard"]["status"])
        self.assertEqual("pending", result["modes"]["python"]["status"])
        self.assertEqual(1, len(self.sent))

    def test_successful_or_changed_dependency_context_is_rejected_before_calls(self):
        for changes in ({"status": "ok"}, {"dependency_context": [{"question": SECRET}]}):
            self.record["markdown_results"][0].update(changes)
            with self.assertRaises(HarnessError):
                self.run_pair()
            self.record["markdown_results"][0]["status"] = "failed"
        self.assertEqual([], self.sent)

    def test_unexpected_source_error_is_sanitized(self):
        def fail(identifier):
            raise RuntimeError(SECRET)
        self.store.run = fail
        with self.assertRaises(HarnessError) as error:
            self.run_pair()
        self.assertNotIn(SECRET, str(error.exception))

    def test_invalid_request_id_or_selection_never_constructs_clients(self):
        for identifier in ("../escape", "not-a-uuid", ""):
            with self.assertRaises(HarnessError):
                run_comparison(self.root, self.record["id"], "B", identifier, self.factory,
                               store=self.store, python_tool=self.tool)
        with self.assertRaises(HarnessError):
            run_comparison(self.root, "../private", "B", self.request_id, self.factory)
        self.assertEqual([], self.factories)
        self.assertEqual(0, self.store.reads)


if __name__ == "__main__":
    unittest.main()
