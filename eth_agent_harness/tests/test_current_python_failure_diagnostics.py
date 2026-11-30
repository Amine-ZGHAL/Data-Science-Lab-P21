"""Latest-failure projections use invented checkpoints, never live requests."""
from copy import deepcopy
import json
import unittest

from eth_harness.answer_selection import select_answer
from eth_harness.client import ClientError, EmptyAnswerError
from eth_harness.python_exam import python_run_status
from eth_harness.python_solver import _failure_diagnostics
from test_answer_selection import CONFIG, MODEL, QUESTION, Judge, request
from test_exam_python_status import SENTINEL, fixture, metrics


def candidate(code=None, *, http_status=None):
    value = request(SENTINEL, status="failed" if code else "ok")
    value["error"] = SENTINEL if code else None
    value["python_metrics"] = metrics("api_error" if code else None)
    if code:
        if code == "empty_answer":
            error = EmptyAnswerError(finish_reason="stop", input_tokens=3, output_tokens=9,
                                    reasoning_present=True, reasoning_tokens=9)
        else:
            error = ClientError(SENTINEL, code=code, http_status=http_status)
        value["python_metrics"].update(http_status=error.http_status,
                                       failure_diagnostics=_failure_diagnostics(exception=error))
    return value


def selection_record(latest, *, history=None, formatter_error=None, judge=None):
    record = fixture()
    qid = SENTINEL + "_QUESTION_ID"
    checkpoint = None
    if history:
        _, checkpoint = select_answer(CONFIG, QUESTION, lambda index: deepcopy(history[index - 1]),
                                      Judge(), solver_model=MODEL)
    result, checkpoint = select_answer(CONFIG, QUESTION, lambda index: deepcopy(latest[index - 1]),
                                      judge or Judge(), solver_model=MODEL, checkpoint=checkpoint)
    part = {"question_id": qid, "status": result["status"], "api_calls": 1,
            "solver_request": result, "raw_response": SENTINEL, "answers": [],
            "blocked_by": []}
    if formatter_error is not None:
        part.update(status="failed", formatting={"status": "failed", "api_calls": 1,
                                                "error": formatter_error,
                                                "raw_response": SENTINEL})
    record.update(answer_selection=deepcopy(checkpoint["config"]),
                  answer_selection_results={qid: checkpoint},
                  subquestion_plan={"questions": [{"id": qid, "depends_on": []}]},
                  markdown_results=[part])
    return record


class CurrentPythonFailureProjectionTests(unittest.TestCase):
    def test_latest_non504_failures_exclude_recovered_historical_http_504(self):
        old = [candidate("http_error", http_status=504) for _ in range(3)]
        record = selection_record([candidate("invalid_fields"), candidate("incomplete_stream"), candidate("empty_answer")],
                                  history=old)
        before = deepcopy(record)
        result = python_run_status(record)
        current = result["current_failed_groups"]
        self.assertEqual(current["total"], 1)
        self.assertEqual(current["unresolved_request_counts"], {"invalid_fields": 1, "incomplete_stream": 1, "empty_answer": 1})
        self.assertEqual(current["unresolved_stage_counts"], {"candidate": 3})
        self.assertEqual(current["confirmed_http_504_groups"], 0)
        self.assertEqual(current["http_status_counts"], {})
        self.assertEqual(result["candidate_attempt_diagnostics"]["http_status_counts"], {"504": 3})
        self.assertEqual(result["candidate_attempt_diagnostics_scope"],
                         "all_saved_candidate_attempts_including_history")
        self.assertEqual(record, before)
        self.assertNotIn(SENTINEL, json.dumps(result))

    def test_any_current_http_504_is_counted_without_hiding_other_failures(self):
        record = selection_record([candidate("incomplete_stream"),
                                   candidate("http_error", http_status=504), candidate("invalid_fields")])
        current = python_run_status(record)["current_failed_groups"]
        self.assertEqual(current["total"], 1)
        self.assertEqual(current["confirmed_http_504_groups"], 1)
        self.assertEqual(current["http_status_counts"], {"504": 1})
        self.assertEqual(current["unresolved_request_counts"], {"incomplete_stream": 1, "http_504": 1, "invalid_fields": 1})

    def test_successful_group_has_no_current_failures_despite_failed_history(self):
        record = selection_record([candidate(), candidate(), candidate()],
                                  history=[candidate("invalid_fields") for _ in range(3)])
        current = python_run_status(record)["current_failed_groups"]
        self.assertEqual(current["total"], 0)
        self.assertEqual(current["unresolved_request_counts"], {})
        self.assertEqual(current["groups_without_current_failure_evidence"], 0)

    def test_unknown_current_cause_stays_unknown_without_echoing_error_text(self):
        record = selection_record([candidate("unknown") for _ in range(3)])
        result = python_run_status(record)
        current = result["current_failed_groups"]
        self.assertEqual(current["groups_with_unknown_causes"], 1)
        self.assertEqual(current["unresolved_request_counts"], {"unknown": 3})
        self.assertEqual(current["confirmed_http_504_groups"], 0)
        self.assertNotIn(SENTINEL, json.dumps(result))

    def test_saved_candidate_selection_keeps_unused_504_only_in_history(self):
        record = selection_record([candidate(), candidate("http_error", http_status=504), candidate("unknown")])
        # Recreate an old checkpoint saved before the available-answer fallback.
        checkpoint = next(iter(record["answer_selection_results"].values()))
        checkpoint.pop("selection_method")
        checkpoint["selected_candidate"] = None
        record["markdown_results"][0].update(status="failed", solver_request=deepcopy(checkpoint["candidates"][1]["attempts"][-1]))
        result = python_run_status(record)
        self.assertEqual(result["current_failed_groups"]["total"], 0)
        self.assertEqual(result["current_failed_groups"]["unresolved_request_counts"], {})
        self.assertEqual(result["current_failed_groups"]["groups_without_current_failure_evidence"], 1)
        self.assertEqual(result["candidate_attempt_diagnostics"]["http_status_counts"], {"504": 1})
        self.assertNotIn(SENTINEL, json.dumps(result))

    def test_formatter_failure_uses_formatter_stage_and_keeps_candidate_history_separate(self):
        record = selection_record([candidate(), candidate(), candidate()],
                                  history=[candidate("http_error", http_status=504) for _ in range(3)],
                                  formatter_error="API request failed (HTTP 502); no retry was attempted.")
        result = python_run_status(record)
        current = result["current_failed_groups"]
        self.assertEqual(current["total"], 1)
        self.assertEqual(current["unresolved_stage_counts"], {"formatter": 1})
        self.assertEqual(current["http_status_counts"], {"502": 1})
        self.assertEqual(current["confirmed_http_504_groups"], 0)
        self.assertNotIn(SENTINEL, json.dumps(result))

    def test_unattempted_group_is_not_claimed_as_a_failed_request(self):
        record = fixture()
        record.update(subquestion_plan={"questions": [{"id": SENTINEL, "depends_on": []}]},
                      markdown_results=[{"question_id": SENTINEL, "status": "pending"}])
        current = python_run_status(record)["current_failed_groups"]
        self.assertEqual(current["total"], 0)
        self.assertEqual(current["unresolved_request_counts"], {})
        self.assertEqual(current["groups_without_current_failure_evidence"], 1)

    def test_judge_failure_is_current_without_reclassifying_successful_candidates(self):
        judge = Judge([ClientError("API request failed (HTTP 502); no retry was attempted.",
                                   code="http_error", http_status=502)])
        record = selection_record([candidate(), candidate(), candidate()], judge=judge)
        current = python_run_status(record)["current_failed_groups"]
        self.assertEqual(current["total"], 1)
        self.assertEqual(current["unresolved_stage_counts"], {"judge": 1})
        self.assertEqual(current["http_status_counts"], {"502": 1})
        self.assertEqual(current["confirmed_http_504_groups"], 0)


if __name__ == "__main__":
    unittest.main()
