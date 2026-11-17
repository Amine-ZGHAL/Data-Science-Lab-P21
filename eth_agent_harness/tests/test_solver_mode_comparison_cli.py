"""Synthetic CLI boundaries for the explicitly authorized solver comparison."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eth_harness.__main__ import dispatch, parser
from eth_harness.storage import HarnessError


class SolverComparisonCLITests(unittest.TestCase):
    def test_python_probe_does_not_dispatch_the_paired_comparison(self):
        request_id = "12345678-1234-4234-8234-123456789abc"
        run_id = "run_" + "a" * 32
        summary = {"request_id": request_id, "scope": "python_solver_probe"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = parser().parse_args(["exam-python-probe", "--run-id", run_id,
                                        "--question-id", "md_1_q_1", "--request-id", request_id])
            with patch("eth_harness.solver_mode_comparison.run_python_probe", return_value=summary) as probe, \
                    patch("eth_harness.solver_mode_comparison.run_comparison", side_effect=AssertionError("No paired run")), \
                    patch("eth_harness.__main__.make_client", side_effect=AssertionError("No unnecessary client")), \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                dispatch(args, root=root)
            self.assertEqual(probe.call_args.args[:4], (root, run_id, "md_1_q_1", request_id))
            self.assertEqual(probe.call_args.kwargs, {"model": "SwissAI-Research/Qwen/Qwen3.8-27B"})
            self.assertEqual(json.loads(output.getvalue()), summary)

    def test_deepseek_probe_uses_explicit_solver_model_without_paired_run(self):
        model = "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017"
        request_id = "12345678-1234-4234-8234-123456789abc"
        args = parser().parse_args(["exam-python-probe", "--run-id", "run_" + "a" * 32,
                                    "--question-id", "md_1_q_1", "--request-id", request_id,
                                    "--model", model])
        client, callback = object(), lambda: None

        def fake_probe(root, run_id, question_id, received_request_id, factory, *, model):
            self.assertEqual(received_request_id, request_id)
            self.assertIs(factory(model, callback, temperature=0.0, reasoning_effort=None), client)
            return {"model": model, "scope": "python_solver_probe"}

        with tempfile.TemporaryDirectory() as directory, \
                patch("eth_harness.solver_mode_comparison.run_python_probe", side_effect=fake_probe), \
                patch("eth_harness.solver_mode_comparison.run_comparison", side_effect=AssertionError("No paired run")), \
                patch("eth_harness.__main__.make_client", return_value=client) as factory, \
                contextlib.redirect_stdout(io.StringIO()) as output:
            root = Path(directory)
            dispatch(args, root=root)
        factory.assert_called_once_with(root, "solver", model=model, temperature=0.0,
                                        reasoning_effort=None, request_started=callback)
        self.assertEqual(json.loads(output.getvalue())["model"], model)

    def test_python_probe_status_never_loads_credentials_or_runs_a_model(self):
        request_id = "12345678-1234-4234-8234-123456789abc"
        summary = {"request_id": request_id, "scope": "python_solver_probe"}
        args = parser().parse_args(["exam-python-probe-status", "--request-id", request_id])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("eth_harness.solver_mode_comparison.python_probe_status", return_value=summary) as status, \
                    patch("eth_harness.__main__.make_client", side_effect=AssertionError("No credentials")), \
                    patch("eth_harness.solver_mode_comparison.run_python_probe", side_effect=AssertionError("No model call")), \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                dispatch(args, root=root)
            status.assert_called_once_with(root, request_id)
            self.assertEqual(json.loads(output.getvalue()), summary)

    def test_unexpected_status_error_does_not_expose_private_details(self):
        args = parser().parse_args(["exam-compare-solvers-status", "--request-id",
                                    "12345678-1234-4234-8234-123456789abc"])
        with tempfile.TemporaryDirectory() as directory, \
                patch("eth_harness.solver_mode_comparison.comparison_status",
                      side_effect=RuntimeError("SYNTHETIC_PRIVATE_SENTINEL")), \
                self.assertRaises(HarnessError) as failure:
            dispatch(args, root=Path(directory))
        self.assertNotIn("SYNTHETIC_PRIVATE_SENTINEL", str(failure.exception))

    def test_status_never_constructs_a_credentialed_client(self):
        request_id = "12345678-1234-4234-8234-123456789abc"
        summary = {"request_id": request_id, "status": "complete"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = parser().parse_args(["exam-compare-solvers-status", "--request-id", request_id])
            with patch("eth_harness.solver_mode_comparison.comparison_status", return_value=summary) as status, \
                    patch("eth_harness.__main__.make_client", side_effect=AssertionError("No credentials")), \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                dispatch(args, root=root)
            status.assert_called_once_with(root, request_id)
            self.assertEqual(json.loads(output.getvalue()), summary)

    def test_live_comparison_uses_existing_role_and_counted_client_factory(self):
        request_id = "12345678-1234-4234-8234-123456789abc"
        run_id = "run_" + "a" * 32
        model = "SwissAI-Research/Qwen/Qwen3.8-27B"
        callback = lambda: None
        client = object()
        summary = {"request_id": request_id, "status": "complete"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = parser().parse_args(["exam-compare-solvers", "--run-id", run_id,
                                        "--question-id", "md_2_q_2", "--request-id", request_id])

            def fake_comparison(received_root, received_run, received_question, received_request, factory):
                self.assertEqual((received_root, received_run, received_question, received_request),
                                 (root, run_id, "md_2_q_2", request_id))
                self.assertIs(factory(model, callback, temperature=0.0, reasoning_effort=None), client)
                return summary

            with patch("eth_harness.solver_mode_comparison.run_comparison", side_effect=fake_comparison), \
                    patch("eth_harness.__main__.make_client", return_value=client) as factory, \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                dispatch(args, root=root)
            factory.assert_called_once_with(root, "solver", model=model, temperature=0.0,
                                            reasoning_effort=None, request_started=callback)
            self.assertEqual(json.loads(output.getvalue()), summary)
