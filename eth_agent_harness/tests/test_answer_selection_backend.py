"""Three-candidate UI/campaign plumbing with invented clients and records only."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from eth_harness.exam_batches import BatchManager, _check_solver_pipeline, _solver_summary
from eth_harness.python_solver import QWEN_SOLVER_MODEL, PYTHON_SOLVER_POLICY
from eth_harness.storage import HarnessError
from test_exam_batches import App, EXAM_A, SECRET
from test_ui import UITestCase


CONFIG = {"policy": "three-solver-judge-v1", "candidate_count": 3,
          "candidate_temperature": 0.7, "judge_policy": "same_as_solver"}


class SelectionUIBackendTests(UITestCase):
    def setUp(self):
        super().setUp()
        self.app.exam_store = Mock()
        self.app.exam_store.exam.return_value = {"id": "invented-exam", "available": True}

    def test_standard_start_uses_sampling_and_same_model_judge_without_references(self):
        def make(root, role, **options):
            return Mock(model=options.get("model") or "synthetic-selected", temperature=options.get("temperature", 0.0))

        def run(identifier, client, budget, **options):
            self.assertEqual(CONFIG, options["answer_selection"])
            self.assertEqual(0.7, client.temperature)
            judge = options["judge_factory"]()
            self.assertEqual(client.model, judge.model)
            self.assertEqual(0.0, judge.temperature)
            self.assertTrue(options["markdown_numbered_groups"])
            self.assertNotIn("reference_solution", options)
            self.assertNotIn("rubric", options)
            return "invented-selection-run"

        self.app.exam_store.run_exam.side_effect = run
        with patch("eth_harness.__main__.make_client", side_effect=make) as factory:
            job = self.finish(self.app, self.app.start_exam_run({"exam_id": "invented-exam", "model": "synthetic-selected",
                                                               "answer_selection": CONFIG}))
        self.assertEqual("synthetic-selected", job["model"])
        self.assertEqual(["solver", "judge"], [call.args[1] for call in factory.call_args_list])
        self.assertEqual(factory.call_args_list[0].kwargs, {"model": "synthetic-selected", "temperature": 0.7})
        self.assertEqual(factory.call_args_list[1].kwargs, {"model": "synthetic-selected"})
        self.assertTrue(self.app.status()["answer_selection_available"])

    def test_python_start_preserves_pipeline_and_same_solver_judge(self):
        solver = Mock(model=QWEN_SOLVER_MODEL, temperature=0.7)

        def run(identifier, client, budget, **options):
            self.assertIs(client, solver)
            self.assertEqual(CONFIG, options["answer_selection"])
            self.assertEqual(PYTHON_SOLVER_POLICY, options["python_policy"])
            self.assertEqual(QWEN_SOLVER_MODEL, options["judge_factory"]().model)
            self.assertEqual(QWEN_SOLVER_MODEL, options["formatter_factory"]().model)
            return "invented-python-selection-run"

        self.app.exam_store.run_exam.side_effect = run
        with patch.object(self.app, "_python_solver_client", return_value=solver) as python, \
                patch("eth_harness.__main__.make_client", return_value=Mock(model=QWEN_SOLVER_MODEL)) as factory:
            job = self.finish(self.app, self.app.start_exam_run({"exam_id": "invented-exam", "model": "",
                                        "solver_pipeline": "qwen_python", "answer_selection": CONFIG}))
        python.assert_called_once_with(job["id"], {"max_model_calls": 8, "max_python_calls": 6}, temperature=0.7)
        self.assertEqual(["judge", "formatter"], [call.args[1] for call in factory.call_args_list])

    def test_retry_inherits_saved_selection_and_does_not_accept_a_new_config(self):
        parent = {"id": "invented-run", "exam_id": "invented-exam", "model": "synthetic-solver",
                  "status": "truncated", "answer_selection": CONFIG,
                  "answer_formatting_policy": "verbatim-answer-format-v1", "formatter_model": QWEN_SOLVER_MODEL}
        self.app.exam_store.retryable_run.return_value = parent
        def retry(identifier, client, **options):
            self.assertEqual(0.7, client.temperature)
            self.assertEqual(client.model, options["judge_factory"]().model)
            self.assertNotIn("answer_selection", options)
            return "invented-child"
        self.app.exam_store.retry_run.side_effect = retry
        def make(root, role, **options):
            return Mock(model=options["model"], temperature=options.get("temperature", 0.0))
        with patch("eth_harness.__main__.make_client", side_effect=make):
            self.finish(self.app, self.app.retry_exam_run({"run_id": parent["id"], "question_id": "q1"}))
        with self.assertRaises(HarnessError):
            self.app.retry_exam_run({"run_id": parent["id"], "question_id": "q1", "answer_selection": CONFIG})

    def test_invalid_selection_or_structured_exam_rejected_before_live_clients(self):
        with patch("eth_harness.__main__.make_client") as factory, patch.object(self.app, "_start") as start:
            for config in (None, {}, {**CONFIG, "candidate_count": 2}, {**CONFIG, "judge_model": "another"}):
                with self.subTest(config=config), self.assertRaises(HarnessError):
                    self.app.start_exam_run({"exam_id": "invented-exam", "model": "synthetic", "answer_selection": config})
            self.app.exam_store.exam.return_value["structured_questions"] = {"questions": []}
            with self.assertRaises(HarnessError):
                self.app.start_exam_run({"exam_id": "invented-exam", "model": "synthetic", "answer_selection": CONFIG})
        factory.assert_not_called()
        start.assert_not_called()

    def test_single_solver_work_stays_single_and_keeps_original_temperature(self):
        self.app.exam_store.run_exam.return_value = "invented-single"
        with patch("eth_harness.__main__.make_client", return_value=Mock(model="synthetic")) as factory:
            self.finish(self.app, self.app.start_exam_run({"exam_id": "invented-exam", "model": "synthetic"}))
        self.assertNotIn("answer_selection", self.app.exam_store.run_exam.call_args.kwargs)
        self.assertNotIn("judge_factory", self.app.exam_store.run_exam.call_args.kwargs)
        factory.assert_called_once_with(self.root, "solver", model="synthetic")


class SelectionCampaignTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.app = App(Path(self.temporary.name).resolve())
        self.manager = BatchManager(self.app, autostart=False)
        self.addCleanup(self.manager.close)

    def create(self, **changes):
        return self.manager.create({"name": "Invented selection", "exam_ids": [EXAM_A],
                                    "models": ["synthetic-solver"], "grader_model": "synthetic-grader",
                                    "answer_selection": CONFIG, **changes})

    def test_creation_freezes_config_and_dispatches_it_across_reload(self):
        batch = self.create(answer_selection={"policy": CONFIG["policy"], "candidate_count": 3})
        self.assertEqual(CONFIG, batch["answer_selection"])
        restarted = BatchManager(self.app, autostart=False)
        self.addCleanup(restarted.close)
        restarted.tick()
        self.assertEqual(CONFIG, self.app.calls[0][1]["answer_selection"])
        self.assertEqual(CONFIG, restarted.get(batch["id"])["answer_selection"])

    def test_configuration_mismatch_rejected_for_saved_run_and_summary(self):
        batch = self.create()
        record = self.manager._records[batch["id"]]
        run = {"solver_pipeline": "baseline", "reasoning_effort": None}
        with self.assertRaises(HarnessError):
            _check_solver_pipeline(record, run)
        run["answer_selection"] = CONFIG
        _check_solver_pipeline(record, run)
        run["answer_selection"] = {**CONFIG, "candidate_temperature": 0.5}
        with self.assertRaises(HarnessError):
            _check_solver_pipeline(record, run)

    def test_old_single_solver_campaign_does_not_acquire_selection(self):
        payload = {"name": "Invented old", "exam_ids": [EXAM_A], "models": ["synthetic"], "grader_model": "grader"}
        batch = self.manager.create(payload)
        self.assertNotIn("answer_selection", batch)
        self.manager.tick()
        self.assertNotIn("answer_selection", self.app.calls[0][1])

    def test_unknown_configuration_fields_rejected_without_scheduling(self):
        for selection in ({**CONFIG, "judge_model": "synthetic"}, {**CONFIG, "candidate_count": True}, None):
            with self.subTest(selection=selection), self.assertRaises(HarnessError):
                self.create(answer_selection=selection)
        self.assertEqual([], self.app.calls)


class SelectionAccountingTests(unittest.TestCase):
    setUp = SelectionCampaignTests.setUp
    create = SelectionCampaignTests.create

    @staticmethod
    def request(text=SECRET):
        return {"status": "ok", "error": None, "raw_response": text,
                "usage": {"input_tokens": 10, "output_tokens": 4}, "latency_seconds": 0.2,
                "api_calls": 1, "finish_reason": "stop", "response_diagnostics": None}

    def test_sole_candidate_summary_saves_and_reloads_without_inventing_judge_calls(self):
        from eth_harness.answer_selection import select_answer
        from test_answer_selection import request

        batch = self.create()
        self.manager.tick()
        run = self.app.finish_solver("1", execution_mode="markdown_subquestions")
        judge = Mock(model="synthetic-solver")
        chosen, checkpoint = select_answer(CONFIG, "Invented question", lambda index:
            self.request("Unchanged saved answer") if index == 2 else request(status="failed"),
            judge, solver_model="synthetic-solver")
        judge.complete.assert_not_called()
        run.update(answer_selection=deepcopy(CONFIG), answer_selection_results={"q1": checkpoint},
                   answer_formatting_policy="verbatim-answer-format-v1", formatter_model=QWEN_SOLVER_MODEL,
                   subquestion_plan={"policy": "markdown-numbered-groups-v1", "questions": [
                       {"id": "q1", "answer_labels": ["a"], "depends_on": []}]},
                   markdown_question_statuses={"1a": "ok"}, api_calls=4,
                   markdown_results=[{"question_id": "q1", "status": "ok", "api_calls": 4,
                                      "solver_request": chosen, "formatting": self.request("Invented formatting")}])
        self.manager.tick()
        self.assertEqual("grader", self.app.calls[-1][0])
        current = self.manager.get(batch["id"])
        counts = current["items"][0]["solver"]["answer_selection_counts"]
        self.assertEqual(counts, {"groups": 1, "selected_groups": 1, "successful_candidates": 1,
                                  "candidate_attempts": 3, "judge_calls": 0,
                                  "solver_api_calls": 3, "judge_api_calls": 0})
        self.assertEqual(current["items"][0]["attempts"]["solver"][-1]["api_calls"], 4)
        restored = BatchManager(self.app, autostart=False)
        self.addCleanup(restored.close)
        self.assertEqual(restored.get(batch["id"])["items"][0]["solver"]["answer_selection_counts"], counts)
        invalid = deepcopy(self.manager._records[batch["id"]])
        invalid["items"][0]["solver"]["answer_selection_counts"]["successful_candidates"] = 0
        with self.assertRaises(HarnessError):
            BatchManager._validate(invalid, batch["id"])

    def test_judge_and_format_retries_count_new_calls_only_and_keep_safe_summary(self):
        from eth_harness.answer_selection import select_answer
        from eth_harness.client import Completion
        config = deepcopy(CONFIG)
        failed_judge = Mock(model="synthetic-solver")
        failed_judge.complete.return_value = Completion("invalid", 5, 1, "stop")
        failed, checkpoint = select_answer(config, "Invented force question", lambda index: self.request(),
                                          failed_judge, solver_model="synthetic-solver")
        batch = self.create()
        item = self.manager._records[batch["id"]]["items"][0]
        run = {"id": "run_" + "1" * 32, "exam_id": EXAM_A, "model": "synthetic-solver",
               "status": "truncated", "answer_selection": config,
               "solver_input_policy": batch["solver_input_policy"],
               "answer_selection_results": {"q1": checkpoint},
               "execution_mode": "markdown_subquestions", "answer_formatting_policy": "verbatim-answer-format-v1",
               "formatter_model": QWEN_SOLVER_MODEL, "subquestion_plan": {
                   "policy": "markdown-numbered-groups-v1", "questions": [{"id": "q1", "answer_labels": ["a"]}]},
               "solver_questions": {"questions": [{"id": "q1_part_1"}]}, "answers": [],
               "markdown_question_statuses": {"q1_part_1": "failed"},
               "markdown_results": [{"question_id": "q1", "status": "failed", "api_calls": 1,
                                     "solver_request": failed, "solver_reused": False, "formatting": None}],
               "usage": {"input_tokens": 35, "output_tokens": 13}, "api_calls": 4, "latency_seconds": 1.0}
        self.app.exam_store.runs[run["id"]] = deepcopy(run)
        self.manager._record_solver_attempt(item, run)
        self.assertEqual(item["solver_attempt_counts"], {"q1": 1})
        self.assertEqual(item["attempts"]["solver"][-1]["api_calls"], 4)

        judge = Mock(model="synthetic-solver")
        judge.complete.return_value = Completion(json.dumps({"agreement_groups": [[1, 2], [3]], "selected_candidate": 2}), 5, 1, "stop")
        solver = Mock(side_effect=AssertionError("Cached successful candidates must not be repeated"))
        chosen, next_checkpoint = select_answer(config, "Invented force question", solver, judge,
                                                solver_model="synthetic-solver", checkpoint=checkpoint)
        child = deepcopy(run)
        child.update(id="run_" + "2" * 32, parent_id=run["id"], status="ok", api_calls=6, latency_seconds=2.0,
                     answers=[{"id": "q1_part_1", "answer": SECRET}], markdown_question_statuses={"q1_part_1": "ok"})
        child["answer_selection_results"]["q1"] = next_checkpoint
        child["markdown_results"][0].update(status="ok", solver_request=chosen,
                                             formatting=self.request("Invented formatting"))
        item.update(retry_phase="solver", retry_question_id="q1", _retry_affected=["q1"])
        self.manager._record_solver_attempt(item, child)
        self.assertEqual(item["attempts"]["solver"][-1]["api_calls"], 2)
        self.assertEqual(item["solver"]["api_calls"], 6)
        self.assertEqual(item["solver"]["answer_selection_counts"], {
            "groups": 1, "selected_groups": 1, "successful_candidates": 3, "candidate_attempts": 3,
            "judge_calls": 2, "solver_api_calls": 3, "judge_api_calls": 2})
        self.assertNotIn(SECRET, json.dumps(item))
        self.assertNotIn("raw_response", json.dumps(item))
        self.assertEqual(item["solver_attempt_counts"], {"q1": 2})
        solver.assert_not_called()

        # A copied valid selection never counts its three candidates or judge again.
        self.app.exam_store.runs[child["id"]] = deepcopy(child)
        formatting_retry = deepcopy(child)
        formatting_retry.update(id="run_" + "3" * 32, parent_id=child["id"], latency_seconds=3.0)
        formatting_retry["markdown_results"][0]["solver_reused"] = True
        item.update(retry_phase="solver", retry_question_id="q1", _retry_affected=["q1"])
        self.manager._record_solver_attempt(item, formatting_retry)
        self.assertEqual(item["attempts"]["solver"][-1]["api_calls"], 1)
        self.assertEqual(item["solver"]["api_calls"], 7)

    def test_interrupted_partial_candidates_are_queued_without_invented_calls(self):
        from eth_harness.answer_selection import select_answer, outcome_request
        saved = []
        def checkpoint(value):
            saved.append(deepcopy(value))
            if sum(len(slot["attempts"]) for slot in value["candidates"]) == 2:
                raise RuntimeError("Invented interruption after the second candidate checkpoint")
        with self.assertRaises(RuntimeError):
            select_answer(CONFIG, "Invented question", lambda index: self.request(), Mock(model="synthetic-solver"),
                          solver_model="synthetic-solver", on_checkpoint=checkpoint)
        latest = saved[-1]
        placeholder = outcome_request(latest)
        self.assertEqual(placeholder["api_calls"], 0)
        batch = self.create()
        item = self.manager._records[batch["id"]]["items"][0]
        run = {"id": "run_" + "5" * 32, "status": "truncated", "answer_selection": CONFIG,
               "solver_input_policy": batch["solver_input_policy"],
               "answer_selection_results": {"q1": latest},
               "execution_mode": "markdown_subquestions", "answer_formatting_policy": "verbatim-answer-format-v1",
               "formatter_model": QWEN_SOLVER_MODEL, "subquestion_plan": {
                   "policy": "markdown-numbered-groups-v1", "questions": [{"id": "q1", "answer_labels": ["a"], "depends_on": []}]},
               "solver_questions": {"questions": [{"id": "q1_part_1"}]}, "answers": [],
               "markdown_question_statuses": {"q1_part_1": "failed"},
               "markdown_results": [{"question_id": "q1", "status": "failed", "api_calls": 0,
                                     "solver_request": placeholder, "solver_reused": False, "formatting": None}],
               "usage": {"input_tokens": 20, "output_tokens": 8}, "api_calls": 2, "latency_seconds": 1.0}
        self.manager._record_solver_attempt(item, run, interrupted=True)
        self.assertEqual(item["solver_attempt_counts"], {"q1": 1})
        self.assertEqual(item["attempts"]["solver"][-1]["api_calls"], 2)
        self.assertEqual(item["solver"]["answer_selection_counts"]["successful_candidates"], 2)
        self.assertTrue(self.manager._queue_solver_retry(item, run))
        self.assertEqual(item["retry_question_id"], "q1")
        self.assertEqual(item["_retry_affected"], ["q1"])
        self.manager._save(self.manager._records[batch["id"]])
        report = self.manager.get(batch["id"])
        self.assertNotIn(SECRET, json.dumps(report))
        self.assertNotIn("judge_attempts", json.dumps(report))
        broken = deepcopy(self.manager._records[batch["id"]])
        broken["items"][0]["solver"]["answer_selection_counts"]["candidate_text"] = SECRET
        with self.assertRaises(HarnessError):
            BatchManager._validate(broken, broken["id"])

    def test_changed_dependency_candidates_count_as_new_but_target_reset_is_rejected(self):
        from eth_harness.answer_selection import select_answer
        from eth_harness.client import Completion
        from eth_harness.exam_batches import _selection_new_requests
        judge = Mock(model="synthetic-solver")
        judge.complete.return_value = Completion(json.dumps({"agreement_groups": [[1, 2, 3]], "selected_candidate": 1}), 5, 1, "stop")
        _, old = select_answer(CONFIG, "Invented old prerequisite", lambda _: self.request(), judge,
                               solver_model="synthetic-solver")
        _, changed = select_answer(CONFIG, "Invented new prerequisite", lambda _: self.request(), judge,
                                   solver_model="synthetic-solver")
        parent = {"answer_selection_results": {"q2": old}, "subquestion_plan": {"questions": [
            {"id": "q1", "depends_on": []}, {"id": "q2", "depends_on": ["q1"]}, {"id": "q3", "depends_on": []}]}}
        child = {"answer_selection_results": {"q2": changed}, "retried_part": {"question_id": "q1"}}
        part = {"question_id": "q2", "formatting": None}
        self.assertEqual(len(_selection_new_requests(child, [part], parent)), 4)
        child["retried_part"]["question_id"] = "q2"
        with self.assertRaises(HarnessError):
            _selection_new_requests(child, [part], parent)
        child["retried_part"]["question_id"] = "q3"
        with self.assertRaises(HarnessError):
            _selection_new_requests(child, [part], parent)
