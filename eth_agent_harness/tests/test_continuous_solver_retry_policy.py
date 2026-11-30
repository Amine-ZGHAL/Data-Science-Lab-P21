"""Synthetic current-failure diagnostics and opt-in continuous retry scope."""
from copy import deepcopy
import json
import unittest

from eth_harness.answer_selection import validate_selection_config
from eth_harness.python_solver import PYTHON_SOLVER_POLICY
from eth_harness.solver_retry_policy import (
    continuous_failure_diagnostic, continuous_retry_candidates, retry_candidates,
)
from eth_harness.storage import HarnessError


PRIVATE = "SYNTHETIC_PRIVATE_RESPONSE_OR_ERROR"


def request(*, status="failed", http=None, error=PRIVATE, python_code=None):
    result = {"status": status, "error": None if status == "ok" else error,
              "raw_response": PRIVATE if status == "ok" else "", "api_calls": 1,
              "finish_reason": "stop" if status == "ok" else None,
              "latency_seconds": 0.1, "usage": {"input_tokens": 1, "output_tokens": 1},
              "response_diagnostics": None}
    if http is not None:
        result["error"] = f"API request failed (HTTP {http}); no retry was attempted."
    if python_code is not None:
        result["python_metrics"] = {"policy": PYTHON_SOLVER_POLICY, "error_code": "api_error",
                                    "http_status": http,
                                    "counts": {"model_calls": 1, "http_attempts": 1,
                                               "python_calls": 0, "python_failures": 0},
                                    "failure_diagnostics": {"code": python_code, "http_status": http}}
    return result


def part(identifier="A", **kwargs):
    return {"question_id": identifier, **request(**kwargs), "answers": [], "blocked_by": []}


def selection_run(histories=None, *, judges=None, selected=None, formatting=None):
    histories = histories or [[request()], [request()], [request()]]
    config = validate_selection_config({"policy": "three-solver-judge-v1", "candidate_count": 3})
    run = {
        "execution_mode": "markdown_subquestions", "answer_selection": config,
        "subquestion_plan": {"questions": [{"id": "A", "depends_on": []}]},
        "markdown_results": [{**part(), "error": "Three successful candidate answers and a valid judge selection are required.",
                              "solver_request": request(), "formatting": formatting}],
        "answer_selection_results": {"A": {
            "policy": config["policy"], "config": deepcopy(config), "judge_model": "synthetic-model",
            "input_sha256": "a" * 64,
            "candidates": [{"id": index, "attempts": deepcopy(attempts)} for index, attempts in enumerate(histories, 1)],
            "judge_attempts": deepcopy(judges or []), "selected_candidate": selected,
        }},
    }
    if selected is not None:
        run["markdown_results"][0]["solver_request"] = deepcopy(histories[selected - 1][-1])
    return run


def judge_attempt(value, *, invalid=False, selected=None):
    decision = {"agreement_groups": [[1, 2, 3]], "selected_candidate": selected} if selected is not None else None
    if decision is not None:
        value = {**value, "raw_response": json.dumps(decision)}
    return {"request": value, "decision": decision,
            "error_code": None if selected is not None else "invalid_selection" if invalid else "judge_failed"}


def rows(run, **kwargs):
    return {item["question_id"]: item for item in continuous_retry_candidates(run, **kwargs)}


def selected_formatter_run():
    from eth_harness.answer_selection import outcome_request
    from eth_harness.markdown_subquestion_runs import _pending_format
    run = selection_run([[request(status="ok")]] * 3,
                        judges=[judge_attempt(request(status="ok"), selected=2)], selected=2)
    run.update(model="synthetic-model", status="truncated", answers=[])
    question = run["subquestion_plan"]["questions"][0]
    question.update(parent_id="md_1", problem="1", subproblem="1.1")
    run["markdown_results"] = [_pending_format(question, outcome_request(run["answer_selection_results"]["A"]), [])]
    return run


class ContinuousCurrentFailureTests(unittest.TestCase):
    def test_selected_answer_waiting_for_formatter_can_resume_without_new_selection(self):
        run = selected_formatter_run()
        before = deepcopy(run)
        result = rows(run)["A"]
        self.assertEqual((result["eligible"], result["code"], result["stage"]),
                         (True, "saved_formatter", "formatter"))
        self.assertEqual(result["current_failures"], [])
        self.assertEqual(result["affected_question_ids"], ["A"])
        self.assertEqual(run, before)
        self.assertNotIn(PRIVATE, json.dumps(result))

    def test_pending_formatter_does_not_include_omissions_or_returned_504(self):
        run = selected_formatter_run()
        run["markdown_results"][0]["formatting"] = request(http=504)
        self.assertEqual(rows(run)["A"]["excluded_reason"], "http_504")
        run["markdown_results"][0].update(status="ok", formatting={"missing_answer_ids": ["A"]})
        self.assertEqual(rows(run)["A"]["excluded_reason"], "missing_answer")
        run["markdown_results"][0]["formatting"]["missing_answer_ids"] = []
        self.assertEqual(rows(run), {})

    def test_pending_formatter_requires_exact_selected_text_and_no_saved_answer(self):
        for change in ({"raw_response": "changed"}, {"answers": [{"id": "A"}]},
                       {"solver_request": request()}, {"solver_reused": "false"}):
            with self.subTest(field=next(iter(change))):
                run = selected_formatter_run()
                run["markdown_results"][0].update(change)
                self.assertFalse(rows(run)["A"]["eligible"])
        run = selected_formatter_run()
        run["answers"] = [{"id": "A", "answer": PRIVATE}]
        self.assertFalse(rows(run)["A"]["eligible"])
        run = selected_formatter_run()
        run["answer_selection_results"]["A"]["judge_model"] = "changed-model"
        self.assertFalse(rows(run)["A"]["eligible"])

    def test_pending_formatter_does_not_override_active_or_successful_dependencies(self):
        run = selected_formatter_run()
        run["markdown_results"][0]["status"] = "running"
        self.assertEqual(rows(run)["A"]["excluded_reason"], "active_work")
        run = selected_formatter_run()
        run["subquestion_plan"]["questions"].append({"id": "B", "depends_on": ["A"]})
        run["markdown_results"].append(part("B", status="ok"))
        self.assertEqual(rows(run)["A"]["excluded_reason"], "affected_successful")

    def test_unknown_failed_call_is_eligible_without_exposing_text_or_mutating_run(self):
        run = selection_run()
        before = deepcopy(run)
        result = rows(run)["A"]
        self.assertTrue(result["eligible"])
        self.assertEqual((result["code"], result["stage"]), ("unknown", "candidate"))
        self.assertEqual(result["current_failures"], [
            {"code": "unknown", "stage": "candidate", "http_status": None, "candidate_id": index}
            for index in (1, 2, 3)])
        self.assertNotIn(PRIVATE, json.dumps(result))
        self.assertEqual(run, before)
        self.assertEqual(retry_candidates(run)[0]["excluded_reason"], "unknown")

    def test_current_504_without_saved_success_excludes_the_entire_group(self):
        run = selection_run([[request(http=502)], [request(http=504)], [request()]])
        result = rows(run)["A"]
        self.assertEqual((result["eligible"], result["excluded_reason"], result["code"], result["http_status"]),
                         (False, "http_504", "http_504", 504))
        self.assertEqual([cause["candidate_id"] for cause in result["current_failures"]], [1, 2, 3])
        self.assertFalse(rows(run, recovery_targets={"A"})["A"]["eligible"])

    def test_recovered_504_and_successful_slots_are_not_current_failures(self):
        run = selection_run([[request(http=504), request(status="ok")],
                             [request(http=504), request(http=502)], [request(status="ok")]])
        result = rows(run)["A"]
        self.assertTrue(result["eligible"])
        self.assertEqual(result["code"], "saved_candidates")
        self.assertEqual(result["current_failures"], [])

    def test_python_fixed_failure_codes_are_taken_from_each_latest_candidate(self):
        run = selection_run([[request(python_code="incomplete_stream")],
                             [request(python_code="empty_answer")], [request(python_code="invalid_fields")]])
        result = rows(run)["A"]
        self.assertEqual([cause["code"] for cause in result["current_failures"]],
                         ["incomplete_stream", "empty_answer", "invalid_fields"])
        self.assertTrue(result["eligible"])
        run["answer_selection_results"]["A"]["candidates"][1]["attempts"][-1] = request(http=504, python_code="http_error")
        self.assertEqual(rows(run)["A"]["code"], "http_504")

    def test_unknown_python_metadata_cannot_become_arbitrary_diagnostic_text(self):
        failed = request(python_code=PRIVATE)
        failed["python_metrics"]["error_code"] = PRIVATE
        run = selection_run([[failed], [request()], [request()]])
        result = rows(run)["A"]
        self.assertEqual(result["code"], "unknown")
        self.assertNotIn(PRIVATE, json.dumps(result))

    def test_only_latest_unresolved_judge_failure_is_classified(self):
        run = selection_run([[request(status="ok")]] * 3,
                            judges=[judge_attempt(request(http=504)), judge_attempt(request(status="invalid_output"), invalid=True)])
        result = rows(run)["A"]
        self.assertTrue(result["eligible"])
        self.assertEqual(result["current_failures"], [
            {"code": "invalid_selection", "stage": "judge", "http_status": None, "candidate_id": None}])
        run["answer_selection_results"]["A"]["judge_attempts"].append(judge_attempt(request(http=504)))
        self.assertEqual(rows(run)["A"]["excluded_reason"], "http_504")

    def test_formatter_failure_uses_saved_selection_without_reclassifying_history(self):
        run = selection_run([[request(http=504), request(status="ok")]] * 3,
                            judges=[judge_attempt(request(http=504)), judge_attempt(request(status="ok"), selected=2)],
                            selected=2, formatting=request(http=502))
        result = rows(run)["A"]
        self.assertTrue(result["eligible"])
        self.assertEqual(result["current_failures"], [
            {"code": "http_error", "stage": "formatter", "http_status": 502, "candidate_id": None}])
        run["markdown_results"][0]["formatting"] = request(http=504)
        self.assertEqual(rows(run)["A"]["excluded_reason"], "http_504")

    def test_success_and_omitted_answers_are_never_retried(self):
        run = selection_run()
        run["markdown_results"][0].update(status="ok", formatting={"missing_answer_ids": []})
        self.assertEqual(rows(run), {})
        run["markdown_results"][0]["formatting"]["missing_answer_ids"] = ["A_part_1"]
        self.assertEqual(rows(run)["A"]["excluded_reason"], "missing_answer")
        self.assertFalse(rows(run, recovery_targets={"A"})["A"]["eligible"])

    def test_a_bare_504_mention_is_not_confirmed_http_status(self):
        run = selection_run([[request(error="upstream mentioned 504 maybe " + PRIVATE)],
                             [request()], [request()]])
        self.assertTrue(rows(run)["A"]["eligible"])
        self.assertEqual(rows(run)["A"]["code"], "unknown")

    def test_unreturned_candidates_without_saved_success_require_frozen_recovery_scope(self):
        for run in (selection_run([[request()], [], [request()]]), selection_run([[], [], []])):
            self.assertEqual(rows(run)["A"]["excluded_reason"], "unattempted")
            self.assertTrue(rows(run, recovery_targets={"A"})["A"]["eligible"])

    def test_interrupted_or_absent_group_still_exposes_current_checkpoint_504(self):
        run = selection_run([[request()], [request(http=504)], []])
        for state in ("running", "pending", None):
            with self.subTest(state=state):
                run["markdown_results"] = [] if state is None else [{**part(), "status": state}]
                diagnostic = continuous_failure_diagnostic(run, "A")
                self.assertEqual((diagnostic["code"], diagnostic["http_status"]), ("http_504", 504))
                self.assertEqual(len(diagnostic["current_failures"]), 2)
                self.assertFalse(rows(run, recovery_targets={"A"})["A"]["eligible"])

    def test_invalid_checkpoint_cannot_be_recovered_as_unattempted_work(self):
        run = selection_run()
        run["answer_selection_results"]["A"]["candidates"] = []
        run["markdown_results"] = []
        result = rows(run, recovery_targets={"A"})["A"]
        self.assertEqual(result["excluded_reason"], "invalid_checkpoint")
        self.assertFalse(result["eligible"])


class SavedCandidateContinuationTests(unittest.TestCase):
    def test_one_two_or_three_saved_candidates_need_no_failed_sibling_retry(self):
        for count in (1, 2, 3):
            with self.subTest(count=count):
                run = selection_run([[request(status="ok")] if index < count else [request(http=504)]
                                     for index in range(3)])
                before = deepcopy(run)
                row = rows(run)["A"]
                self.assertTrue(row["eligible"])
                self.assertEqual((row["code"], row["stage"], row["http_status"]),
                                 ("saved_candidates", "selection", None))
                self.assertEqual(row["current_failures"], [])
                self.assertEqual(run, before)
                self.assertNotIn(PRIVATE, json.dumps(row))

    def test_saved_candidate_continuation_can_adopt_cold_missing_or_pending_group(self):
        run = selection_run([[request(status="ok")], [], [request()]])
        for state in (None, "pending", "failed", "invalid_output", "truncated"):
            with self.subTest(state=state):
                run["markdown_results"] = ([] if state is None else
                    [{"question_id": "A", "status": state, "api_calls": 0}])
                self.assertTrue(rows(run)["A"]["eligible"])
                self.assertEqual(rows(run)["A"]["code"], "saved_candidates")

    def test_saved_candidate_running_checkpoint_requires_explicit_recovery_scope(self):
        run = selection_run([[request(status="ok")], [request(http=504)], []])
        run["markdown_results"][0]["status"] = "running"
        self.assertEqual(rows(run)["A"]["excluded_reason"], "active_work")
        self.assertTrue(rows(run, recovery_targets={"A"})["A"]["eligible"])
        self.assertEqual(rows(run, recovery_targets={"A"})["A"]["code"], "saved_candidates")

    def test_selected_sole_candidate_uses_only_formatter_failure(self):
        run = selection_run([[request(http=504)], [request(status="ok")], []],
                            selected=2, formatting=request(http=502))
        run["answer_selection_results"]["A"]["selection_method"] = "sole_candidate"
        row = rows(run)["A"]
        self.assertTrue(row["eligible"])
        self.assertEqual(row["current_failures"], [
            {"code": "http_error", "stage": "formatter", "http_status": 502, "candidate_id": None}])
        run["markdown_results"][0]["formatting"] = request(http=504)
        self.assertEqual(rows(run)["A"]["excluded_reason"], "http_504")

    def test_subset_judge_failure_keeps_its_own_504_rule(self):
        failure = {**judge_attempt(request(http=502)), "candidate_ids": [1, 3]}
        run = selection_run([[request(status="ok")], [request(http=504)], [request(status="ok")]],
                            judges=[failure])
        row = rows(run)["A"]
        self.assertTrue(row["eligible"])
        self.assertEqual(row["current_failures"], [
            {"code": "http_error", "stage": "judge", "http_status": 502, "candidate_id": None}])
        run["answer_selection_results"]["A"]["judge_attempts"][-1]["request"] = request(http=504)
        self.assertEqual(rows(run)["A"]["excluded_reason"], "http_504")

    def test_selected_pair_uses_formatter_without_reviving_excluded_candidate(self):
        decision = {"agreement_groups": [[1, 3]], "selected_candidate": 3}
        judge = {"request": {**request(status="ok"), "raw_response": json.dumps(decision)},
                 "decision": decision, "error_code": None, "candidate_ids": [1, 3]}
        run = selection_run([[request(status="ok")], [request(http=504)], [request(status="ok")]],
                            judges=[judge], selected=3, formatting=request(http=502))
        self.assertTrue(rows(run)["A"]["eligible"])
        self.assertEqual(rows(run)["A"]["stage"], "formatter")
        run["markdown_results"][0].update(status="ok", formatting={"missing_answer_ids": []})
        self.assertEqual(rows(run), {})

    def test_malformed_checkpoint_cannot_enable_saved_candidate_continuation(self):
        original = selection_run([[request(status="ok")], [request()], []])
        for change in ({"config": {"policy": PRIVATE}}, {"selected_candidate": 3},
                       {"selection_method": PRIVATE}, {"judge_attempts": [{"request": PRIVATE}]}):
            with self.subTest(field=next(iter(change))):
                run = deepcopy(original)
                run["answer_selection_results"]["A"].update(change)
                row = rows(run, recovery_targets={"A"})["A"]
                self.assertFalse(row["eligible"])
                self.assertEqual(row["excluded_reason"], "invalid_checkpoint")
                self.assertNotIn(PRIVATE, json.dumps(row))
        run = deepcopy(original)
        run["answer_selection_results"]["A"]["candidates"][0]["attempts"][-1]["raw_response"] = " "
        self.assertFalse(rows(run)["A"]["eligible"])


class ContinuousClosureTests(unittest.TestCase):
    def setUp(self):
        self.run = {"execution_mode": "markdown_subquestions", "subquestion_plan": {"questions": [
            {"id": "A", "depends_on": []}, {"id": "B", "depends_on": ["A"]},
            {"id": "C", "depends_on": []}]},
            "markdown_results": [part(), {"question_id": "B", "status": "failed", "api_calls": 0,
                "blocked_by": ["A"], "answers": [], "raw_response": ""}, part("C", status="ok")]}

    def test_clean_blocked_descendant_is_only_resumed_with_failed_root(self):
        values = rows(self.run)
        self.assertTrue(values["A"]["eligible"])
        self.assertEqual(values["A"]["affected_question_ids"], ["A", "B"])
        self.assertEqual(values["B"]["excluded_reason"], "blocked")
        self.assertEqual(values["B"]["current_failures"], [])

    def test_descendant_504_is_excluded_even_when_root_unknown(self):
        self.run["markdown_results"][1] = part("B", http=504)
        self.assertEqual(rows(self.run)["A"]["excluded_reason"], "affected_http_504")

    def test_successful_descendant_and_formatter_only_descendant_are_protected(self):
        for child, reason in ((part("B", status="ok"), "affected_successful"),
                             ({**part("B"), "solver_request": request(status="ok"), "formatting": request(http=502)},
                              "affected_saved_work")):
            self.run["markdown_results"][1] = child
            self.assertEqual(rows(self.run)["A"]["excluded_reason"], reason)

    def test_saved_successful_candidate_in_failed_descendant_is_protected(self):
        selected = selection_run([[request(status="ok")], [request()], [request()]])
        self.run["answer_selection"] = selected["answer_selection"]
        self.run["answer_selection_results"] = {
            "A": selection_run()["answer_selection_results"]["A"],
            "B": selected["answer_selection_results"]["A"]}
        self.run["markdown_results"][1] = part("B")
        result = rows(self.run)["A"]
        self.assertEqual(result["excluded_reason"], "affected_saved_work")
        self.run["answer_selection_results"]["B"]["candidates"][0]["attempts"] = [request()]
        self.assertTrue(rows(self.run)["A"]["eligible"])

    def test_saved_candidate_root_preserves_successful_or_saved_candidate_descendants(self):
        selected = selection_run([[request(status="ok")], [request(http=504)], []])
        self.run["answer_selection"] = selected["answer_selection"]
        self.run["answer_selection_results"] = {"A": selected["answer_selection_results"]["A"]}
        self.assertTrue(rows(self.run)["A"]["eligible"])
        self.assertEqual(rows(self.run)["A"]["affected_question_ids"], ["A", "B"])
        self.run["markdown_results"][1] = part("B", status="ok")
        self.assertEqual(rows(self.run)["A"]["excluded_reason"], "affected_successful")
        self.run["markdown_results"][1] = part("B")
        self.run["answer_selection_results"]["B"] = deepcopy(selected["answer_selection_results"]["A"])
        self.assertEqual(rows(self.run)["A"]["excluded_reason"], "affected_saved_work")

    def test_unknown_failed_descendant_is_eligible_but_unattempted_is_not(self):
        self.run["markdown_results"][1] = part("B")
        self.assertTrue(rows(self.run)["A"]["eligible"])
        for child in (None, {"question_id": "B", "status": "pending", "api_calls": 0},
                      {"question_id": "B", "status": "failed", "api_calls": 0}):
            self.run["markdown_results"] = [part(), part("C", status="ok")] + ([child] if child else [])
            self.assertEqual(rows(self.run)["A"]["excluded_reason"], "affected_unattempted")
            self.assertTrue(rows(self.run, recovery_targets={"A", "B"})["A"]["eligible"])

    def test_blocked_descendant_with_recorded_work_is_not_safe_to_replace(self):
        for update in ({"raw_response": PRIVATE}, {"answers": [{"id": "B", "answer": PRIVATE}]},
                       {"api_calls": 1}, {"blocked_by": ["absent"]}):
            original = deepcopy(self.run["markdown_results"][1])
            self.run["markdown_results"][1].update(update)
            self.assertFalse(rows(self.run)["A"]["eligible"])
            self.run["markdown_results"][1] = original

    def test_unresolved_external_dependencies_block_root(self):
        self.run["subquestion_plan"]["questions"][1]["depends_on"] = ["A", "C"]
        self.run["markdown_results"][1]["blocked_by"] = ["A", "C"]
        self.run["markdown_results"][2] = part("C")
        self.assertEqual(rows(self.run)["A"]["excluded_reason"], "blocked")

    def test_explicit_recovery_cannot_expand_beyond_frozen_scope(self):
        self.assertEqual(rows(self.run, recovery_targets={"A"})["A"]["excluded_reason"], "outside_recovery_scope")
        self.assertTrue(rows(self.run, recovery_targets={"A", "B"})["A"]["eligible"])
        for invalid in ("A", {"absent"}, {None}):
            with self.assertRaises(HarnessError):
                continuous_retry_candidates(self.run, recovery_targets=invalid)

    def test_interrupted_running_closure_requires_complete_explicit_recovery_scope(self):
        self.run["markdown_results"][0]["status"] = "running"
        self.run["markdown_results"][1] = {"question_id": "B", "status": "running", "api_calls": 0}
        self.assertEqual(rows(self.run)["A"]["excluded_reason"], "active_work")
        self.assertEqual(rows(self.run, recovery_targets={"A"})["A"]["excluded_reason"], "outside_recovery_scope")
        self.assertTrue(rows(self.run, recovery_targets={"A", "B"})["A"]["eligible"])
        self.run["markdown_results"][1] = part("B", status="ok")
        self.assertEqual(rows(self.run, recovery_targets={"A", "B"})["A"]["excluded_reason"], "affected_successful")

    def test_interrupted_running_recovery_does_not_bypass_504_or_missing_answers(self):
        for update, reason in (({"solver_request": request(http=504)}, "http_504"),
                               ({"formatting": {"missing_answer_ids": ["A_part_1"]}}, "missing_answer")):
            with self.subTest(reason=reason):
                run = deepcopy(self.run)
                run["markdown_results"][0].update(status="running", **update)
                self.assertEqual(rows(run, recovery_targets={"A", "B"})["A"]["excluded_reason"], reason)

    def test_single_formatter_retry_never_regenerates_successful_solver(self):
        self.run["subquestion_plan"]["questions"][1]["depends_on"] = []
        self.run["markdown_results"][0].update(solver_request=request(status="ok"), formatting=request(http=502))
        value = rows(self.run)["A"]
        self.assertTrue(value["eligible"])
        self.assertEqual((value["stage"], value["http_status"]), ("formatter", 502))


if __name__ == "__main__":
    unittest.main()
