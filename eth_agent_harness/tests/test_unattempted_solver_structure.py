"""Operational structure is projected without exposing any saved content."""
from copy import deepcopy
import json
import unittest

from eth_harness.answer_selection import outcome_request, validate_selection_config
from eth_harness.markdown_subquestion_runs import _pending_format
from eth_harness.python_exam import python_run_status
from eth_harness.solver_retry_policy import solver_group_structure, unattempted_retry_candidates
from eth_harness.storage import digest
from test_answer_selection import CONFIG, MODEL, request
from test_exam_python_status import fixture


SECRET = "SYNTHETIC_PRIVATE_QUESTION_ANSWER_ERROR"


def empty_selection_run():
    config = validate_selection_config(CONFIG)
    question = {"id": "md_2_q_1", "parent_id": "md_2", "problem": "2", "subproblem": "2.1",
                "depends_on": [], "answer_labels": ["a"], "markdown": SECRET}
    checkpoint = {"policy": config["policy"], "config": config, "judge_model": MODEL,
                  "input_sha256": digest(SECRET),
                  "candidates": [{"id": index, "attempts": []} for index in (1, 2, 3)],
                  "judge_attempts": [], "selected_candidate": None}
    run = {"model": MODEL, "execution_mode": "markdown_subquestions", "status": "truncated",
           "answer_selection": config, "answer_selection_results": {question["id"]: checkpoint},
           "subquestion_plan": {"questions": [question]}, "answers": [],
           "markdown_results": [_pending_format(question, outcome_request(checkpoint), [])]}
    return run


class SolverStructureTests(unittest.TestCase):
    def test_empty_checkpoint_and_canonical_placeholder_are_distinguished(self):
        run = empty_selection_run()
        before = deepcopy(run)
        row = solver_group_structure(run)[0]
        self.assertTrue(row["empty_selection_checkpoint"])
        self.assertTrue(row["canonical_pending_wrapper"])
        self.assertEqual(row["candidate_attempt_counts"], [0, 0, 0])
        self.assertEqual(row["judge_attempt_count"], 0)
        self.assertEqual(row["part_api_calls"], 0)
        self.assertEqual(row["part_status"], "failed")
        self.assertEqual(run, before)
        self.assertNotIn(SECRET, json.dumps(row))

    def test_saved_attempt_content_is_counted_without_being_exposed(self):
        run = empty_selection_run()
        checkpoint = run["answer_selection_results"]["md_2_q_1"]
        checkpoint["candidates"][0]["attempts"].append(request(SECRET))
        row = solver_group_structure(run)[0]
        self.assertFalse(row["empty_selection_checkpoint"])
        self.assertEqual(row["candidate_attempt_counts"], [1, 0, 0])
        self.assertEqual(row["candidate_success_count"], 1)
        self.assertEqual(row["candidate_api_calls"], 1)
        self.assertTrue(row["candidate_output_present"])
        self.assertNotIn(SECRET, json.dumps(row))

    def test_bad_checkpoint_and_noncanonical_labels_are_not_echoed(self):
        run = empty_selection_run()
        run["answer_selection_results"]["md_2_q_1"]["config"] = {"policy": SECRET}
        self.assertFalse(solver_group_structure(run)[0]["selection_checkpoint_valid"])
        run["subquestion_plan"]["questions"][0]["id"] = SECRET
        row = solver_group_structure(run)[0]
        self.assertIsNone(row["question_id"])
        self.assertEqual(row["group_index"], 1)
        self.assertNotIn(SECRET, json.dumps(row))

    def test_cli_projection_excludes_even_operational_question_ids(self):
        run = fixture()
        run.update(empty_selection_run())
        result = python_run_status(run)
        row = result["solver_group_structure"][0]
        self.assertNotIn("question_id", row)
        self.assertTrue(row["canonical_pending_wrapper"])
        self.assertNotIn(SECRET, json.dumps(result))
        self.assertNotIn("md_2_q_1", json.dumps(result))


class EmptySelectionAdmissionTests(unittest.TestCase):
    def test_exact_empty_placeholder_and_absent_outer_row_are_unattempted(self):
        run = empty_selection_run()
        expected = [{"question_id": "md_2_q_1", "affected_question_ids": ["md_2_q_1"]}]
        self.assertEqual(unattempted_retry_candidates(run), expected)
        run["markdown_results"] = []
        self.assertEqual(unattempted_retry_candidates(run), expected)

    def test_any_saved_candidate_attempt_is_excluded_even_without_outer_row(self):
        for status in ("ok", "failed", "truncated", "invalid_output"):
            for present in (True, False):
                with self.subTest(status=status, present=present):
                    run = empty_selection_run()
                    saved = request(SECRET, status=status)
                    if status == "failed":
                        saved["error"] = "API request failed (HTTP 504); no retry was attempted."
                    run["answer_selection_results"]["md_2_q_1"]["candidates"][0]["attempts"] = [saved]
                    if not present:
                        run["markdown_results"] = []
                    self.assertEqual(unattempted_retry_candidates(run), [])

    def test_noncanonical_wrapper_cannot_hide_recorded_work(self):
        changes = ({"api_calls": 1}, {"api_calls": False}, {"raw_response": SECRET},
                   {"answers": [{"id": "md_2_q_1_part_1", "answer": SECRET}]},
                   {"formatting": {"api_calls": 0, "raw_response": SECRET}},
                   {"usage": {"input_tokens": 1, "output_tokens": 0}},
                   {"latency_seconds": .1}, {"status": "running"}, {"status": "ok"},
                   {"blocked_by": ["md_1_q_1"]}, {"solver_reused": True})
        for change in changes:
            with self.subTest(change=next(iter(change))):
                run = empty_selection_run()
                run["markdown_results"][0].update(change)
                self.assertEqual(unattempted_retry_candidates(run), [])
        for key, value in (("raw_response", SECRET), ("api_calls", 1),
                           ("usage", {"input_tokens": 0, "output_tokens": 1})):
            run = empty_selection_run()
            run["markdown_results"][0]["solver_request"][key] = value
            self.assertEqual(unattempted_retry_candidates(run), [])

    def test_bad_selection_and_saved_answers_are_excluded(self):
        for key, value in (("selected_candidate", 1), ("judge_attempts", [{"request": SECRET}]),
                           ("config", {"policy": SECRET}), ("judge_model", "other-model")):
            with self.subTest(key=key):
                run = empty_selection_run()
                run["answer_selection_results"]["md_2_q_1"][key] = value
                self.assertEqual(unattempted_retry_candidates(run), [])
        run = empty_selection_run()
        run["answers"] = [{"id": "md_2_q_1_part_1", "answer": SECRET}]
        self.assertEqual(unattempted_retry_candidates(run), [])

    def test_descendant_with_saved_candidate_or_answer_prevents_root_replacement(self):
        run = empty_selection_run()
        child = deepcopy(run["subquestion_plan"]["questions"][0])
        child.update(id="md_2_q_2", depends_on=["md_2_q_1"])
        run["subquestion_plan"]["questions"].append(child)
        checkpoint = deepcopy(run["answer_selection_results"]["md_2_q_1"])
        run["answer_selection_results"][child["id"]] = checkpoint
        run["markdown_results"].append(_pending_format(child, outcome_request(checkpoint), []))
        self.assertEqual(unattempted_retry_candidates(run)[0]["affected_question_ids"], ["md_2_q_1", "md_2_q_2"])
        checkpoint["candidates"][0]["attempts"] = [request(SECRET)]
        self.assertEqual(unattempted_retry_candidates(run), [])


if __name__ == "__main__":
    unittest.main()
