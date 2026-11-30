"""Synthetic, content-free diagnostics; no real records, credentials or network."""

from copy import deepcopy
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eth_harness.__main__ import dispatch, parser
from eth_harness.python_exam import DEFAULT_SETTINGS, python_run_status
from eth_harness.python_solver import LEGACY_PYTHON_SOLVER_POLICY, PYTHON_SOLVER_POLICY, QWEN_SOLVER_MODEL
from eth_harness.storage import HarnessError


RUN_ID = "run_" + "a" * 32
SENTINEL = "INVENTED_PRIVATE_CONTENT_MUST_NOT_ESCAPE"


def metrics(error=None, *, model_calls=1, python_calls=0):
    return {"policy": PYTHON_SOLVER_POLICY, "limits": dict(DEFAULT_SETTINGS),
            "counts": {"model_calls": model_calls, "http_attempts": model_calls,
                       "python_calls": python_calls, "python_failures": 0},
            "error_code": error, "http_status": None}


def details(source="client_error", code="empty_answer", **changes):
    return {"source": source, "code": code, "exception_type": "EmptyAnswerError",
            "http_status": None, "finish_reason": "stop", "reasoning_present": True,
            "reasoning_tokens": 12, "final_answer_present": False, **changes}


def fixture():
    parts = []
    for status, error, turns, calls in (("ok", None, 2, 1),
                                        ("failed", "invalid_tool_request", 1, 0),
                                        ("truncated", "incomplete_response", 1, 0)):
        parts.append({"question_id": SENTINEL, "status": status,
                      "solver_request": {"status": "ok" if error is None else "failed",
                                         "api_calls": turns, "raw_response": SENTINEL,
                                         "error": SENTINEL,
                                         "python_metrics": metrics(error, model_calls=turns,
                                                                   python_calls=calls)},
                      "question": SENTINEL, "answers": [SENTINEL],
                      "code": SENTINEL, "stdout": SENTINEL, "stderr": SENTINEL})
    parts.extend([{"question_id": SENTINEL, "status": "pending"},
                  {"question_id": SENTINEL, "status": "running"}])
    return {"id": RUN_ID, "solver_pipeline": "qwen_python", "python_policy": PYTHON_SOLVER_POLICY,
            "python_settings": dict(DEFAULT_SETTINGS), "model": QWEN_SOLVER_MODEL,
            "source_mode": "extracted", "execution_mode": "markdown_subquestions",
            "answer_formatting_policy": "verbatim-answer-format-v1",
            "formatter_model": QWEN_SOLVER_MODEL, "status": "truncated",
            "markdown_results": parts, "question": SENTINEL, "source": SENTINEL,
            "answers": [SENTINEL], "rubric": SENTINEL, "reference": SENTINEL,
            "raw_response": SENTINEL, "error": SENTINEL, "code": SENTINEL,
            "stdout": SENTINEL, "stderr": SENTINEL}


class PythonRunStatusProjectionTests(unittest.TestCase):
    def test_only_fixed_aggregate_metadata_is_returned(self):
        record = fixture()
        original = deepcopy(record)
        result = python_run_status(record)
        self.assertEqual(set(result), {"run_id", "python_policy", "status", "groups", "preparation",
                                       "counts", "error_code_counts", "groups_without_metrics", "stage_counts",
                                       "request_failure_counts", "finish_reason_counts", "http_status_counts",
                                       "transport_error_counts", "transport_phase_counts",
                                       "exception_type_counts", "empty_response_counts", "request_failures_without_diagnostics"})
        self.assertEqual(result["run_id"], RUN_ID)
        self.assertEqual(result["python_policy"], PYTHON_SOLVER_POLICY)
        self.assertEqual(result["groups"], {"total": 5, "successful": 1, "failed": 2,
                                            "pending": 1, "running": 1})
        self.assertEqual(result["counts"], {"model_calls": 4, "http_attempts": 4,
                                            "python_calls": 1, "python_failures": 0})
        self.assertEqual(result["error_code_counts"].get("invalid_tool_request"), 1)
        self.assertEqual(result["error_code_counts"].get("incomplete_response"), 1)
        self.assertEqual(sum(result["error_code_counts"].values()), 2)
        self.assertEqual(result["groups_without_metrics"], 2)
        self.assertEqual(result["stage_counts"], {"solver_failed": 2, "formatter_failed": 0,
                                                  "missing_answers": 0, "unclassified_failed": 0})
        self.assertNotIn(SENTINEL, json.dumps(result))
        self.assertEqual(record, original)
        self.assertEqual(result["request_failures_without_diagnostics"], 1)
        self.assertEqual(result["request_failure_counts"], {})
        self.assertEqual(result["transport_error_counts"], {})
        self.assertEqual(result["transport_phase_counts"], {})

    def test_typed_request_failures_are_aggregated_without_free_form_details(self):
        record = fixture()
        record["markdown_results"] = []
        cases = [details(), details(code="output_limit", finish_reason="length"),
                 details(code="http_error", exception_type="ClientError", http_status=502,
                         finish_reason=None, reasoning_present=None, reasoning_tokens=None, final_answer_present=None),
                 details(source="local_exception", code="local_exception", exception_type="RuntimeError",
                         finish_reason=None, reasoning_present=None, reasoning_tokens=None, final_answer_present=None)]
        for detail in cases:
            saved = metrics("api_error")
            saved.update(failure_diagnostics=detail, http_status=detail["http_status"])
            record["markdown_results"].append({"status": "failed", "error": SENTINEL, "raw_response": SENTINEL,
                                                "python_metrics": saved})
        record["markdown_results"].append({"status": "failed", "python_metrics": metrics("api_error")})
        result = python_run_status(record)
        self.assertEqual(result["request_failure_counts"], {"empty_answer": 1, "output_limit": 1,
                                                           "http_error": 1, "local_exception": 1})
        self.assertEqual(result["finish_reason_counts"], {"stop": 1, "length": 1})
        self.assertEqual(result["http_status_counts"], {"502": 1})
        self.assertEqual(result["exception_type_counts"], {"EmptyAnswerError": 2, "ClientError": 1, "RuntimeError": 1})
        self.assertEqual(result["empty_response_counts"], {"reasoning_without_final_answer": 2})
        self.assertEqual(result["request_failures_without_diagnostics"], 1)
        self.assertEqual(result["error_code_counts"], {"api_error": 5})
        self.assertNotIn(SENTINEL, json.dumps(result))

    def test_transport_counts_are_fixed_labels_and_old_details_stay_valid(self):
        record = fixture()
        detail = details(code="connection_error", exception_type="ClientError", finish_reason=None,
                         reasoning_present=None, reasoning_tokens=None, final_answer_present=None)
        record["markdown_results"] = []
        for transport in ({}, {"transport_error": "incomplete_response_body", "transport_phase": "read_body"},
                          {"transport_error": "remote_disconnected", "transport_phase": "receive_headers"}):
            saved = metrics("api_error")
            saved["failure_diagnostics"] = {**detail, **transport}
            record["markdown_results"].append({"status": "failed", "python_metrics": saved, "error": SENTINEL})
        result = python_run_status(record)
        self.assertEqual(result["request_failure_counts"], {"connection_error": 3})
        self.assertEqual(result["transport_error_counts"], {"incomplete_response_body": 1, "remote_disconnected": 1})
        self.assertEqual(result["transport_phase_counts"], {"read_body": 1, "receive_headers": 1})
        self.assertNotIn(SENTINEL, json.dumps(result))

    def test_unsafe_or_mismatched_request_detail_fields_are_rejected(self):
        for change in ({"source": SENTINEL}, {"code": SENTINEL}, {"exception_type": SENTINEL},
                       {"http_status": SENTINEL}, {"finish_reason": SENTINEL}, {"reasoning_present": SENTINEL},
                       {"reasoning_tokens": SENTINEL}, {"final_answer_present": SENTINEL},
                       {"response": SENTINEL}, {"code": []}, {"reasoning_tokens": True},
                       {"transport_error": SENTINEL, "transport_phase": "read_body"},
                       {"transport_error": "remote_disconnected", "transport_phase": SENTINEL},
                       {"transport_error": "remote_disconnected", "transport_phase": "read_body"}):
            record = fixture()
            saved = metrics("api_error")
            saved["failure_diagnostics"] = details(**change)
            record["markdown_results"] = [{"status": "failed", "python_metrics": saved}]
            with self.subTest(change=change):
                self.assert_safe_rejection(record)

    def test_legacy_policy_is_reported_without_relabeling(self):
        record = fixture()
        record["python_policy"] = LEGACY_PYTHON_SOLVER_POLICY
        for part in record["markdown_results"][:3]:
            part["solver_request"]["python_metrics"]["policy"] = LEGACY_PYTHON_SOLVER_POLICY
        self.assertEqual(python_run_status(record)["python_policy"], LEGACY_PYTHON_SOLVER_POLICY)

    def test_flat_request_metrics_and_missing_metrics_are_handled(self):
        record = fixture()
        record["markdown_results"] = [
            {"status": "failed", "python_metrics": metrics("python_unavailable")},
            {"status": "failed", "error": SENTINEL},
        ]
        result = python_run_status(record)
        self.assertEqual(result["error_code_counts"].get("python_unavailable"), 1)
        self.assertEqual(result["groups_without_metrics"], 1)
        self.assertEqual(result["groups"]["failed"], 2)
        self.assertNotIn(SENTINEL, json.dumps(result))

    def test_formatter_failures_and_omitted_answers_are_not_solver_failures(self):
        record = fixture()
        solver = {"status": "ok", "python_metrics": metrics(), "raw_response": SENTINEL}
        record["markdown_results"] = [
            {"status": "failed", "solver_request": deepcopy(solver),
             "formatting": {"status": "failed", "error": SENTINEL}},
            {"status": "ok", "solver_request": deepcopy(solver),
             "formatting": {"status": "ok", "missing_answer_ids": [SENTINEL]}},
            {"status": "failed", "solver_request": {"status": "failed",
             "python_metrics": metrics("invalid_tool_request")}},
        ]
        result = python_run_status(record)
        self.assertEqual(result["groups"]["failed"], 3)
        self.assertEqual(result["groups"]["successful"], 0)
        self.assertEqual(result["stage_counts"], {"solver_failed": 1, "formatter_failed": 1,
                                                  "missing_answers": 1, "unclassified_failed": 0})
        self.assertEqual(result["error_code_counts"].get("invalid_tool_request"), 1)
        self.assertEqual(sum(result["error_code_counts"].values()), 1)
        self.assertNotIn(SENTINEL, json.dumps(result))

    def test_standard_runs_and_untrusted_top_level_values_are_rejected(self):
        for changes in ({"solver_pipeline": "baseline"}, {"id": SENTINEL},
                        {"python_policy": SENTINEL}, {"python_policy": []},
                        {"status": SENTINEL}, {"markdown_results": SENTINEL}):
            with self.subTest(changes=changes):
                self.assert_safe_rejection({**fixture(), **changes})

    def test_untrusted_group_status_and_error_codes_are_rejected(self):
        for field, value in (("error_code", SENTINEL), ("error_code", []),
                             ("policy", SENTINEL), ("counts", SENTINEL)):
            record = fixture()
            record["markdown_results"][0]["solver_request"]["python_metrics"][field] = value
            with self.subTest(field=field, value=value):
                self.assert_safe_rejection(record)
        record = fixture()
        record["markdown_results"][0]["status"] = SENTINEL
        self.assert_safe_rejection(record)

    def test_non_integer_or_negative_counters_are_rejected(self):
        for value in (True, -1, 1.5, SENTINEL, None):
            record = fixture()
            record["markdown_results"][0]["solver_request"]["python_metrics"]["counts"]["model_calls"] = value
            with self.subTest(value=value):
                self.assert_safe_rejection(record)

    def assert_safe_rejection(self, record):
        with self.assertRaises(HarnessError) as raised:
            python_run_status(record)
        self.assertNotIn(SENTINEL, str(raised.exception))


class PythonRunStatusCLITests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.guards = contextlib.ExitStack()
        self.addCleanup(self.guards.close)
        for target in ("eth_harness.__main__.load_env", "eth_harness.__main__.make_client",
                       "eth_harness.__main__.load_questions", "eth_harness.__main__.load_answers",
                       "eth_harness.client.http.client.HTTPSConnection"):
            self.guards.enter_context(patch(target, side_effect=AssertionError("No inputs, credentials or network")))

    def test_cli_reads_only_selected_run_and_prints_aggregate_projection(self):
        args = parser().parse_args(["exam-python-status", "--run-id", RUN_ID])
        with patch("eth_harness.exams.ExamStore") as store, contextlib.redirect_stdout(io.StringIO()) as output:
            store.return_value.run.return_value = fixture()
            dispatch(args, root=self.root)
        store.assert_called_once_with(self.root)
        store.return_value.run.assert_called_once_with(RUN_ID)
        result = json.loads(output.getvalue())
        self.assertEqual(result["error_code_counts"].get("invalid_tool_request"), 1)
        self.assertNotIn(SENTINEL, output.getvalue())
        self.assertEqual(list(self.root.iterdir()), [])

    def test_invalid_run_id_is_rejected_before_store_construction(self):
        args = parser().parse_args(["exam-python-status", "--run-id", "../../" + SENTINEL])
        with patch("eth_harness.exams.ExamStore") as store, self.assertRaises(HarnessError) as raised:
            dispatch(args, root=self.root)
        store.assert_not_called()
        self.assertNotIn(SENTINEL, str(raised.exception))

    def test_loader_failures_are_replaced_with_fixed_safe_message(self):
        args = parser().parse_args(["exam-python-status", "--run-id", RUN_ID])
        with patch("eth_harness.exams.ExamStore") as store, self.assertRaises(HarnessError) as raised:
            store.return_value.run.side_effect = RuntimeError(SENTINEL)
            dispatch(args, root=self.root)
        self.assertEqual(str(raised.exception), "Could not read Python run diagnostics.")

    def test_projection_failures_do_not_print_partial_private_output(self):
        args = parser().parse_args(["exam-python-status", "--run-id", RUN_ID])
        with patch("eth_harness.exams.ExamStore") as store, contextlib.redirect_stdout(io.StringIO()) as output:
            record = fixture()
            record["python_policy"] = SENTINEL
            store.return_value.run.return_value = record
            with self.assertRaises(HarnessError) as raised:
                dispatch(args, root=self.root)
        self.assertEqual(str(raised.exception), "Could not read Python run diagnostics.")
        self.assertEqual(output.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
