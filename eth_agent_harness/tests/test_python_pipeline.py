"""Synthetic pipeline, retry accounting and credential-free monitor checks."""
from copy import deepcopy
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from eth_harness.__main__ import dispatch, make_client, parser
from eth_harness.client import ClientError, Completion
from eth_harness.experiment import evaluate_run, load_run
from eth_harness.python_pipeline import (CallMonitor, RequestCountingClient, pipeline_status,
                                        run_python_pipeline)
from eth_harness.python_solver import LEGACY_PYTHON_SOLVER_POLICY, PYTHON_SOLVER_POLICY, QWEN_SOLVER_MODEL
from eth_harness.request_limiter import RateLimitedClient
from eth_harness.storage import HarnessError, digest, load_questions


class ImmediateLimiter:
    """Test admission; never sleeps and never touches the shared schedule."""
    def acquire(self, on_wait=None):
        return 0
    def rate_limited(self, delay):
        pass
    def succeeded(self, started):
        pass


class ScriptedClient:
    model, temperature = QWEN_SOLVER_MODEL, 0.0
    def __init__(self, responses):
        self.responses = iter(responses)
        self.messages = []
    def complete(self, messages, max_tokens=None):
        self.messages.append(deepcopy(messages))
        response = next(self.responses)
        if isinstance(response, BaseException):
            raise response
        return Completion(response, 10, 5, "stop")

    complete_stream = complete


class Tool:
    def __init__(self, **kwargs):
        self.codes = []
    def check_available(self):
        return {"status": "ok"}
    @contextlib.contextmanager
    def session(self):
        yield self
    def execute(self, code):
        self.codes.append(code)
        return {"status": "ok", "stdout": "36\n", "stderr": "", "truncated": False,
                "elapsed_seconds": 0.001}


class PythonPipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.private = self.root / "private"
        self.private.mkdir()
        self.source = self.private / "questions.jsonl"
        self.source.write_text(json.dumps({"id": "synthetic-1", "question": "SYNTHETIC-PROMPT-SENTINEL: calculate 12 * 3", "split": "dev"}) + "\n")
        self.questions = load_questions(self.source, self.private)
        self.output = self.root / "results" / "test-python"
        guard = patch("eth_harness.client.http.client.HTTPSConnection", side_effect=AssertionError("No live network"))
        guard.start()
        self.addCleanup(guard.stop)

    def factory(self, responses):
        self.transport = ScriptedClient(responses)
        return lambda notify: RateLimitedClient(RequestCountingClient(self.transport, notify), ImmediateLimiter())

    def test_two_turn_tool_run_counts_transport_retry_separately(self):
        factory = self.factory([ClientError("suppressed", http_status=429, retry_after_seconds=60),
                                "<python>print(12 * 3)</python>", "SYNTHETIC-ANSWER-SENTINEL: 36 N"])
        tool = Tool()
        result = run_python_pipeline(factory, self.questions, self.output, python_tool=tool, kind="synthetic_offline")
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["counts"], {"model_calls": 2, "http_attempts": 3, "python_calls": 1, "python_failures": 0})
        self.assertEqual(result["usage"], {"input_tokens": 20, "output_tokens": 10})
        self.assertEqual(tool.codes, ["print(12 * 3)"])
        status = pipeline_status(self.output)
        encoded = json.dumps(status)
        for sentinel in ("SYNTHETIC-PROMPT-SENTINEL", "SYNTHETIC-ANSWER-SENTINEL", "print("):
            self.assertNotIn(sentinel, encoded)
        manifest, records = load_run(self.output)
        self.assertEqual(manifest["modes"], ["qwen_python"])
        self.assertEqual(manifest["python_policy"], PYTHON_SOLVER_POLICY)
        self.assertEqual(records[0]["policy"], PYTHON_SOLVER_POLICY)
        self.assertEqual(status["python_policy"], PYTHON_SOLVER_POLICY)
        self.assertEqual(records[0]["http_attempts"], 3)
        self.assertEqual(records[0]["prediction"]["answer"], "SYNTHETIC-ANSWER-SENTINEL: 36 N")
        self.assertEqual(manifest["call_counts"], result["counts"])

    def test_network_failure_has_attempt_count_and_unknown_usage(self):
        result = run_python_pipeline(self.factory([ClientError("SYNTHETIC-PRIVATE-BODY", code="timeout")]),
                                     self.questions, self.output, python_tool=Tool(), kind="synthetic_offline")
        self.assertEqual(result["status"], "complete_with_failures")
        self.assertEqual(result["counts"]["http_attempts"], 1)
        self.assertEqual(result["usage"], {"input_tokens": None, "output_tokens": None})
        self.assertNotIn("SYNTHETIC-PRIVATE-BODY", json.dumps(result))

    def test_legacy_manifest_without_policy_remains_readable_and_cannot_relabel_records(self):
        run_python_pipeline(self.factory(["36 N"]), self.questions, self.output,
                            python_tool=Tool(), kind="synthetic_offline")
        path = self.output / "run.json"
        manifest = json.loads(path.read_text())
        manifest.pop("python_policy")
        prediction_path = self.output / manifest["records"][0]["file"]
        record = json.loads(prediction_path.read_text())
        record["policy"] = LEGACY_PYTHON_SOLVER_POLICY
        prediction_path.write_text(json.dumps(record))
        manifest["records"][0]["sha256"] = digest(record)
        path.write_text(json.dumps(manifest))
        loaded, records = load_run(self.output)
        self.assertNotIn("python_policy", loaded)
        self.assertEqual(records[0]["policy"], LEGACY_PYTHON_SOLVER_POLICY)
        manifest["python_policy"] = PYTHON_SOLVER_POLICY
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(HarnessError, "execution policy"):
            load_run(self.output)

    def test_interruption_preserves_completed_answer_and_inflight_count(self):
        self.source.write_text(self.source.read_text() + json.dumps({"id": "synthetic-2", "question": "Invented second question"}) + "\n")
        questions = load_questions(self.source, self.private)
        with self.assertRaises(KeyboardInterrupt):
            run_python_pipeline(self.factory(["36 N", KeyboardInterrupt()]), questions, self.output,
                                python_tool=Tool(), kind="synthetic_offline")
        state = pipeline_status(self.output)
        self.assertEqual(state["status"], "interrupted")
        self.assertEqual(state["counts"]["http_attempts"], 2)
        self.assertEqual([q["status"] for q in state["questions"]], ["ok", "interrupted"])
        self.assertTrue((self.output / "predictions/qwen_python--synthetic-1.json").exists())
        self.assertFalse((self.output / "run.json").exists())

    def test_existing_run_cannot_be_overwritten_or_restarted(self):
        factory = self.factory(["36 N"])
        run_python_pipeline(factory, self.questions, self.output, python_tool=Tool(), kind="synthetic_offline")
        before = (self.output / "run.json").read_bytes()
        with self.assertRaises(FileExistsError):
            run_python_pipeline(factory, self.questions, self.output, python_tool=Tool(), kind="synthetic_offline")
        self.assertEqual((self.output / "run.json").read_bytes(), before)
        self.assertEqual(len(self.transport.messages), 1)

    def test_invalid_limits_do_not_construct_client_or_create_output(self):
        factory = Mock()
        for options in ({"max_model_calls": 0}, {"max_python_calls": -1}, {"budget": 20}):
            with self.subTest(options=options), self.assertRaises(HarnessError):
                run_python_pipeline(factory, self.questions, self.output, python_tool=Tool(), **options)
        factory.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_counter_write_failure_prevents_transport(self):
        transport = Mock()
        counted = RequestCountingClient(transport, Mock(side_effect=OSError("synthetic disk full")))
        with self.assertRaises(OSError):
            counted.complete([], max_tokens=None)
        transport.complete.assert_not_called()

    def test_read_status_rejects_monitor_symlink(self):
        self.output.mkdir(parents=True)
        (self.output / "python-monitor.json").symlink_to(self.source)
        with self.assertRaises(HarnessError):
            pipeline_status(self.output)

    def test_status_rejects_nested_text_and_unrecognised_states(self):
        self.output.mkdir(parents=True)
        original = CallMonitor(self.output, ["synthetic-1"]).snapshot()
        variants = []
        bad_counts = deepcopy(original)
        bad_counts["counts"]["model_calls"] = {"private": "SYNTHETIC-CONTENT"}
        variants.append(bad_counts)
        bad_question = deepcopy(original)
        bad_question["questions"][0]["stage"] = "SYNTHETIC-CONTENT"
        variants.append(bad_question)
        bad_time = deepcopy(original)
        bad_time["updated_at"] = "SYNTHETIC-CONTENT"
        variants.append(bad_time)
        for variant in variants:
            (self.output / "python-monitor.json").write_text(json.dumps(variant))
            with self.subTest(variant=variants.index(variant)), self.assertRaises(HarnessError) as raised:
                pipeline_status(self.output)
            self.assertNotIn("SYNTHETIC-CONTENT", str(raised.exception))

    def test_new_freeform_answers_support_rubric_evaluation_only(self):
        run_python_pipeline(self.factory(["36 N"]), self.questions, self.output, python_tool=Tool(), kind="synthetic_offline")
        answers = {"synthetic-1": {"numeric": {"value": 36, "unit": "N", "atol": 0, "rtol": 0},
                    "reference_answer": "Synthetic reference 36 N", "rubric": [
                        {"id": "force", "description": "Correct force", "max_points": 1}]}}
        with self.assertRaisesRegex(HarnessError, "free-form"):
            evaluate_run(self.output, answers, "numeric")
        grader = ScriptedClient([json.dumps({"scores": [{"criterion_id": "force", "points": 1,
                                 "reason": "Synthetic result matches"}], "review_required": False, "review_reason": ""})])
        result = evaluate_run(self.output, answers, "rubric", client=grader, questions=self.questions)
        report = json.loads((result / "report.json").read_text())
        self.assertEqual(report["summary"]["modes"]["qwen_python"]["mean_question_percent"], 100)
        self.assertEqual(report["solver_call_counts"]["http_attempts"], 1)

    def test_cli_uses_qwen_without_model_request_timeouts(self):
        def fake_client(root, role, model=None, **kwargs):
            self.assertEqual(role, "solver")
            self.assertEqual(model, QWEN_SOLVER_MODEL)
            self.assertNotIn("timeout", kwargs)
            self.assertNotIn("connect_timeout", kwargs)
            return RequestCountingClient(ScriptedClient(["36 N"]), kwargs["request_started"])
        arguments = parser().parse_args(["python-run", "--questions", str(self.source), "--name", "test-python"])
        with patch("eth_harness.__main__.make_client", side_effect=fake_client), patch("eth_harness.python_tool.PythonTool", Tool), contextlib.redirect_stdout(io.StringIO()) as stream:
            dispatch(arguments, root=self.root)
        self.assertEqual(json.loads(stream.getvalue())["counts"]["http_attempts"], 1)
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("No credentials")), patch("eth_harness.__main__.load_questions", side_effect=AssertionError("No questions")), contextlib.redirect_stdout(io.StringIO()) as stream:
            dispatch(parser().parse_args(["python-status", "--name", "test-python"]), root=self.root)
        self.assertEqual(json.loads(stream.getvalue())["status"], "complete")

    def test_sandbox_unavailable_aborts_before_loading_inputs_or_credentials(self):
        tool = Tool()
        tool.check_available = lambda: {"status": "unavailable"}
        arguments = parser().parse_args(["python-run", "--questions", str(self.source), "--name", "test-python"])
        with patch("eth_harness.python_tool.PythonTool", return_value=tool), patch("eth_harness.__main__.make_client", side_effect=AssertionError("No credentials")), patch("eth_harness.__main__.load_questions", side_effect=AssertionError("No questions")), self.assertRaises(HarnessError):
            dispatch(arguments, root=self.root)

    def test_factory_keeps_counting_inside_rate_limiter(self):
        notify = Mock()
        with patch("eth_harness.__main__.load_env", return_value={"SWISSAI_API_KEY": "synthetic-key"}):
            client = make_client(self.root, "solver", QWEN_SOLVER_MODEL, request_started=notify)
        self.assertIsInstance(client, RateLimitedClient)
        self.assertIsInstance(client._client, RequestCountingClient)
        self.assertIsNone(client.timeout)
        self.assertIsNone(client.connect_timeout)
        self.assertEqual(client._limiter._spacing, 6.5)
        notify.assert_not_called()

    @unittest.skipUnless(sys.platform == "darwin", "The isolated Python tool is macOS-only")
    def test_offline_demo_runs_real_isolated_python_without_credentials(self):
        arguments = parser().parse_args(["python-demo", "--name", "test-python"])
        with patch("eth_harness.__main__.load_env", side_effect=AssertionError("No credentials")), contextlib.redirect_stdout(io.StringIO()) as stream:
            dispatch(arguments, root=self.root)
        result = json.loads(stream.getvalue())
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["counts"], {"model_calls": 3, "http_attempts": 0,
                                            "python_calls": 2, "python_failures": 0})


if __name__ == "__main__":
    unittest.main()
