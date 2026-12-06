"""An explicitly selected baseline group is probed once with Python, privately."""
from copy import deepcopy
import json
import unittest
import uuid

from eth_harness.client import ClientError, Completion
from eth_harness.markdown_subquestion_runs import _dependencies
from eth_harness.python_exam import DEFAULT_SETTINGS
from eth_harness.python_solver import (PYTHON_SOLVER_POLICY, LEGACY_PYTHON_SOLVER_POLICY, DEEPSEEK_PROBE_MODEL, QWEN_SOLVER_MODEL,
                                       solve_python)
from eth_harness.solver_mode_comparison import (comparison_status, python_probe_status,
                                               run_comparison, run_python_probe)
from eth_harness.storage import HarnessError
from eth_harness.solver_inputs import COMPACT_SOLVER_INPUT_POLICY, COMPACT_NUMBERED_GROUP_FREEFORM_SYSTEM
import test_solver_mode_comparison as paired


class PythonProbeTests(unittest.TestCase):
    factory = paired.ComparisonTests.factory

    def setUp(self):
        paired.ComparisonTests.setUp(self)
        self.record.update(status="ok", solver_pipeline="baseline")
        for key in ("python_policy", "python_settings"):
            self.record.pop(key)
        self.record["markdown_results"][0].update(status="ok", raw_response="SAVED_TARGET_ANSWER_NOT_INPUT",
                                                  solver_request={"status": "ok", "api_calls": 1})
        self.record["official_solution"] = "OFFICIAL_REFERENCE_NOT_INPUT"

    def run_probe(self, model=QWEN_SOLVER_MODEL):
        return run_python_probe(self.root, self.record["id"], "B", self.request_id, self.factory,
                                store=self.store, python_tool=self.tool, model=model)

    def deepseek_failed_source(self):
        self.record.update(model=DEEPSEEK_PROBE_MODEL, solver_pipeline="deepseek_python", status="failed",
                           python_policy=PYTHON_SOLVER_POLICY, python_settings=dict(DEFAULT_SETTINGS))
        self.record["markdown_results"][0].update(status="failed", raw_response="",
                                                  solver_request={"status": "failed", "api_calls": 1})
        self.record["grading"] = {"SAVED_GRADE_NOT_INPUT": "UNCHANGED"}

    def test_full_response_source_reports_no_formatter(self):
        self.deepseek_failed_source()
        self.record.pop("formatter_model")
        self.record["answer_formatting_policy"] = "full-response-v1"
        result = self.run_probe(DEEPSEEK_PROBE_MODEL)
        self.assertEqual(result["modes"]["python"]["status"], "ok")
        self.assertEqual(result["answer_formatting_policy"], "full-response-v1")
        self.assertIsNone(result["formatter_model"])
        self.assertEqual(result, python_probe_status(self.root, self.request_id))

    def test_failed_deepseek_python_source_is_probed_without_mutating_its_saved_state(self):
        self.deepseek_failed_source()
        original = deepcopy(self.record)
        result = self.run_probe(DEEPSEEK_PROBE_MODEL)
        self.assertEqual("deepseek_python", result["source_pipeline"])
        self.assertEqual(DEEPSEEK_PROBE_MODEL, result["model"])
        self.assertEqual(DEFAULT_SETTINGS, result["settings"]["python_limits"])
        self.assertEqual(PYTHON_SOLVER_POLICY, result["settings"]["python_policy"])
        self.assertEqual("ok", result["modes"]["python"]["status"])
        self.assertEqual((0, 0), (result["formatter_calls"], result["grader_calls"]))
        self.assertEqual(original, self.record)
        self.assertNotIn("SAVED_GRADE_NOT_INPUT", repr(self.sent))
        self.assertNotIn("OFFICIAL_REFERENCE_NOT_INPUT", repr(self.sent))
        self.assertEqual(result, self.run_probe(DEEPSEEK_PROBE_MODEL))
        self.assertEqual(1, len(self.factories))
        self.assertFalse((self.root / "results").exists())

    def test_python_source_never_repeats_successful_solver_or_formatter_only_failure(self):
        self.deepseek_failed_source()
        for part_status in ("ok", "failed"):
            self.record["markdown_results"][0].update(status=part_status,
                                                      solver_request={"status": "ok", "api_calls": 1})
            with self.subTest(part_status=part_status), self.assertRaises(HarnessError):
                self.run_probe(DEEPSEEK_PROBE_MODEL)
        self.assertEqual([], self.factories)

    def test_deepseek_probe_uses_saved_compact_python_inputs(self):
        self.deepseek_failed_source()
        self.record["solver_input_policy"] = COMPACT_SOLVER_INPUT_POLICY
        self.responses[0] = [Completion("<python>print(7)</python>", 1, 2, "stop"),
                             Completion("Worked answer: 7", 1, 2, "stop")]
        original = deepcopy(self.record)
        result = self.run_probe(DEEPSEEK_PROBE_MODEL)
        self.assertEqual("ok", result["modes"]["python"]["status"])
        self.assertEqual(COMPACT_SOLVER_INPUT_POLICY, result["settings"]["solver_input_policy"])
        self.assertEqual(COMPACT_NUMBERED_GROUP_FREEFORM_SYSTEM, self.sent[0][0][0]["content"])
        feedback = self.sent[1][0][-1]["content"]
        self.assertIn(paired.SECRET, feedback)
        self.assertNotIn("elapsed_seconds", feedback)
        self.assertEqual(original, self.record)
        self.assertEqual(result, python_probe_status(self.root, self.request_id))

    def test_python_source_mismatched_model_or_settings_rejected_before_dispatch(self):
        self.deepseek_failed_source()
        original = deepcopy(self.record)
        for changes in ({"model": QWEN_SOLVER_MODEL}, {"status": "running"},
                        {"python_policy": LEGACY_PYTHON_SOLVER_POLICY},
                        {"python_settings": {"max_model_calls": 7, "max_python_calls": 6}},
                        {"reasoning_effort": "high"}):
            self.store.record = {**deepcopy(original), **changes}
            with self.subTest(changes=changes), self.assertRaises(HarnessError):
                self.run_probe(DEEPSEEK_PROBE_MODEL)
        self.store.record = original
        with self.assertRaises(HarnessError):
            self.run_probe(QWEN_SOLVER_MODEL)
        self.assertEqual([], self.factories)

    def test_python_source_preserves_only_declared_unchanged_dependency_context(self):
        self.deepseek_failed_source()
        target = self.record["subquestion_plan"]["questions"][0]
        prior = {**deepcopy(target), "id": "A", "subproblem": "1.1", "markdown": "PRIOR_QUESTION"}
        target["depends_on"] = ["A"]
        self.record["subquestion_plan"]["questions"].insert(0, prior)
        self.record["markdown_results"].append({"question_id": "A", "status": "ok",
                                                "answers": [{"answer": "DECLARED_PRIOR_ANSWER"}]})
        context, blocked = _dependencies(self.record["subquestion_plan"]["questions"], "B",
                                         {row["question_id"]: row for row in self.record["markdown_results"]})
        self.assertEqual([], blocked)
        self.record["markdown_results"][0]["dependency_context"] = context
        original = deepcopy(self.record)
        self.run_probe(DEEPSEEK_PROBE_MODEL)
        self.assertIn("DECLARED_PRIOR_ANSWER", repr(self.sent))
        self.assertNotIn("SAVED_GRADE_NOT_INPUT", repr(self.sent))
        self.assertEqual(original, self.record)

    def test_deepseek_uses_identical_python_prompt_payload_and_preserves_source(self):
        original = deepcopy(self.record)
        qwen = self.run_probe()
        qwen_messages = deepcopy(self.sent[0][0])
        self.request_id = str(uuid.uuid4())
        self.responses[1] = [Completion("<python>print(7)</python>", 1, 2, "stop"),
                             Completion(paired.SECRET, 1, 2, "stop")]
        result = self.run_probe(DEEPSEEK_PROBE_MODEL)
        self.assertEqual(DEEPSEEK_PROBE_MODEL, result["model"])
        self.assertEqual("python_solver_probe", result["solver_pipeline"])
        self.assertEqual(DEEPSEEK_PROBE_MODEL, self.factories[1][0])
        self.assertEqual(qwen_messages, self.sent[1][0])
        self.assertEqual((2, 2, 1), tuple(result["modes"]["python"][k]
                                         for k in ("model_calls", "http_attempts", "python_calls")))
        self.assertEqual("ok", result["modes"]["python"]["status"])
        self.assertEqual(original, self.record)
        self.assertEqual(result, python_probe_status(self.root, self.request_id))
        self.assertNotIn(paired.SECRET, json.dumps(result))
        self.assertNotIn("SAVED_TARGET_ANSWER_NOT_INPUT", repr(self.sent))
        self.assertNotIn("OFFICIAL_REFERENCE_NOT_INPUT", repr(self.sent))
        self.assertEqual(qwen["settings"], result["settings"])
        self.assertEqual((0, 0), (result["formatter_calls"], result["grader_calls"]))
        calls = len(self.sent)
        self.assertEqual(result, self.run_probe(DEEPSEEK_PROBE_MODEL))
        self.assertEqual(calls, len(self.sent))
        with self.assertRaises(HarnessError):
            self.run_probe(QWEN_SOLVER_MODEL)
        self.assertEqual(calls, len(self.sent))

    def test_deepseek_probe_429_retry_does_not_consume_logical_turn(self):
        self.responses = [[ClientError(paired.SECRET, code="rate_limit", http_status=429, retry_after_seconds=0),
                           Completion(paired.SECRET, 1, 2, "stop")]]
        row = self.run_probe(DEEPSEEK_PROBE_MODEL)["modes"]["python"]
        self.assertEqual((1, 2, 0), tuple(row[k] for k in ("model_calls", "http_attempts", "python_calls")))
        self.assertEqual("ok", row["status"])

    def test_probe_rejects_unapproved_models_before_loading_inputs_or_credentials(self):
        with self.assertRaises(HarnessError):
            self.run_probe("unapproved-model")
        self.assertEqual(0, self.store.reads)
        self.assertEqual([], self.factories)

    def test_normal_solver_default_and_campaign_selection_require_explicit_deepseek(self):
        from eth_harness.python_exam import make_python_exam_client, require_python_client
        from types import SimpleNamespace
        client = SimpleNamespace(model=DEEPSEEK_PROBE_MODEL)
        configured = make_python_exam_client(client, self.tool)
        require_python_client(configured, pipeline="deepseek_python")
        with self.assertRaises(HarnessError):
            require_python_client(configured, pipeline="qwen_python")
        with self.assertRaises(HarnessError):
            solve_python(client, {"id": "invented", "_content": "invented", "_sha256": "a" * 64},
                         python_tool=self.tool)

    def test_legacy_receipts_without_model_default_to_qwen_and_cannot_switch(self):
        result = self.run_probe()
        path = self.root / "private" / "solver-mode-comparisons" / self.request_id / "receipt.json"
        state = json.loads(path.read_text())
        state.pop("model")
        state.pop("source_pipeline")
        path.write_text(json.dumps(state))
        self.assertEqual(result, python_probe_status(self.root, self.request_id))
        with self.assertRaises(HarnessError):
            self.run_probe(DEEPSEEK_PROBE_MODEL)
        self.assertEqual(1, len(self.factories))

    def test_only_python_runs_and_original_successful_run_stays_unchanged(self):
        self.responses = [[Completion("<python>print(7)</python>", 1, 2, "stop"),
                           Completion(paired.SECRET, 1, 2, "stop")]]
        original = deepcopy(self.record)
        result = self.run_probe()
        self.assertEqual("python_solver_probe", result["scope"])
        self.assertEqual({"python"}, set(result["modes"]))
        self.assertEqual("ok", result["modes"]["python"]["status"])
        self.assertEqual(1, len(self.factories))
        self.assertEqual(2, result["modes"]["python"]["model_calls"])
        self.assertEqual(1, result["modes"]["python"]["python_calls"])
        self.assertEqual(PYTHON_SOLVER_POLICY, result["settings"]["python_policy"])
        self.assertEqual(DEFAULT_SETTINGS, result["settings"]["python_limits"])
        self.assertIsNone(result["settings"]["budget"])
        self.assertEqual((0, 0), (result["formatter_calls"], result["grader_calls"]))
        self.assertEqual(original, self.record)
        self.assertNotIn("SAVED_TARGET_ANSWER_NOT_INPUT", repr(self.sent))
        self.assertNotIn("OFFICIAL_REFERENCE_NOT_INPUT", repr(self.sent))
        self.assertNotIn(paired.SECRET, json.dumps(result))
        self.assertFalse((self.root / "results").exists())
        self.assertEqual(result, python_probe_status(self.root, self.request_id))
        private = self.root / "private" / "solver-mode-comparisons" / self.request_id
        self.assertFalse((private / "standard-output.json").exists())
        self.assertTrue((private / "python-output.json").exists())

    def test_only_declared_unchanged_prior_context_is_sent(self):
        target = self.record["subquestion_plan"]["questions"][0]
        prior = {**deepcopy(target), "id": "A", "subproblem": "1.1", "markdown": "PRIOR_QUESTION"}
        target["depends_on"] = ["A"]
        self.record["subquestion_plan"]["questions"].insert(0, prior)
        self.record["markdown_results"].append({"question_id": "A", "status": "ok",
                                                "answers": [{"answer": "DECLARED_PRIOR_ANSWER"}]})
        context, blocked = _dependencies(self.record["subquestion_plan"]["questions"], "B",
                                         {row["question_id"]: row for row in self.record["markdown_results"]})
        self.assertEqual([], blocked)
        self.record["markdown_results"][0]["dependency_context"] = context
        self.run_probe()
        self.assertIn("DECLARED_PRIOR_ANSWER", repr(self.sent))
        self.assertNotIn("SAVED_TARGET_ANSWER_NOT_INPUT", repr(self.sent))

    def test_receipt_replay_reads_no_inputs_and_cannot_be_repurposed_as_pair(self):
        result = self.run_probe()
        reads = self.store.reads
        self.assertEqual(result, self.run_probe())
        self.assertEqual(reads, self.store.reads)
        self.assertEqual(1, len(self.factories))
        with self.assertRaises(HarnessError):
            run_comparison(self.root, self.record["id"], "B", self.request_id, self.factory,
                           store=self.store, python_tool=self.tool)
        self.assertEqual(result, comparison_status(self.root, self.request_id))

    def test_unknown_interrupted_outcome_never_replays_paid_attempt(self):
        self.responses = [[KeyboardInterrupt()]]
        with self.assertRaises(KeyboardInterrupt):
            self.run_probe()
        result = self.run_probe()
        self.assertEqual("started_no_automatic_replay", result["status"])
        self.assertEqual(1, result["modes"]["python"]["http_attempts"])
        self.assertEqual(1, len(self.sent))

    def test_known_transport_failure_is_typed_and_never_logically_retried(self):
        self.responses = [[ClientError(paired.SECRET, code="http_error", http_status=502)]]
        result = self.run_probe()
        row = result["modes"]["python"]
        self.assertEqual("failed", row["status"])
        self.assertEqual(502, row["failure_diagnostics"]["http_status"])
        self.assertEqual((1, 1, 0), (row["model_calls"], row["http_attempts"], row["python_calls"]))
        self.assertNotIn(paired.SECRET, json.dumps(result))

    def test_incompatible_provenance_or_changed_context_blocks_before_client_creation(self):
        original = deepcopy(self.record)
        for change in ({"model": "different-model"}, {"formatter_model": "different-formatter"},
                       {"answer_formatting_policy": None}, {"status": "running"},
                       {"execution_mode": "markdown_questions"}, {"python_policy": PYTHON_SOLVER_POLICY}):
            self.store.record = {**deepcopy(original), **change}
            with self.subTest(change=change), self.assertRaises(HarnessError):
                self.run_probe()
        self.store.record = deepcopy(original)
        self.store.record["markdown_results"][0]["dependency_context"] = [{"answer": paired.SECRET}]
        with self.assertRaises(HarnessError):
            self.run_probe()
        self.assertEqual([], self.factories)


if __name__ == "__main__":
    unittest.main()
