"""Exam browser integration with invented local fixtures and no network."""
from copy import deepcopy
import json
import re
from unittest.mock import call, patch

from eth_harness.__main__ import dispatch, parser
from eth_harness.client import Completion
from eth_harness.storage import HarnessError
from eth_harness.python_solver import PYTHON_SOLVER_POLICY
from eth_harness.markdown_runs import MARKDOWN_PROBLEM_SYSTEM
from eth_harness.markdown_splitter import MARKDOWN_SPLIT_SYSTEM
from eth_harness.markdown_subquestions import MARKDOWN_SUBQUESTION_SYSTEM, MARKDOWN_NUMBERED_GROUP_SYSTEM, INHERITED_DIAGRAM_POLICY
from eth_harness.inherited_planning import INHERITED_SYSTEM
from eth_harness.markdown_subquestion_runs import MARKDOWN_SUBQUESTION_SOLVER_SYSTEM, MARKDOWN_NUMBERED_GROUP_FREEFORM_SYSTEM
from eth_harness.solver_inputs import (CONCISE_NUMBERED_GROUP_FREEFORM_SYSTEM,
                                      COMPACT_SUBQUESTION_SOLVER_SYSTEM, CONCISE_SUBQUESTION_SOLVER_SYSTEM)
from eth_harness.ui_server import DEMO_EXAM, UIApp, make_server
from test_exams import FakeClient, FakeFormatter, exam_clients
from test_request_limiter import auto_advance_limiter
import test_ui as fixtures


class RecordingExamClient(FakeClient):
    model = "invented-exam-model"

    def __init__(self):
        answers = json.dumps({"answers": [
            {"id": "1a", "problem": "1", "subproblem": "a", "answer": "Force = 36 N.", "selected_option": None},
            {"id": "1b", "problem": "1", "subproblem": "b", "answer": "Kinetic energy = 24 J.", "selected_option": None},
            {"id": "2", "problem": "2", "subproblem": "", "answer": "B, newton.", "selected_option": "B"},
        ]})
        questions = {"context": "Invented mechanics demo.", "warnings": [], "questions": [
            {"question_id": "1a", "problem": "1", "subproblem": "a", "question": "Calculate the force.",
             "context": "A cart has mass 12 kg and acceleration 3 m/s².", "choices": [], "source_pages": [1], "max_points": None},
            {"question_id": "1b", "problem": "1", "subproblem": "b", "question": "Calculate kinetic energy at 2 m/s.",
             "context": "A cart has mass 12 kg.", "choices": [], "source_pages": [1], "max_points": None},
            {"question_id": "2", "problem": "2", "subproblem": "", "question": "Select the SI unit of force.",
             "context": "", "choices": [{"label": label, "text": text} for label, text in
                                           (("A", "kg"), ("B", "N"), ("C", "J"), ("D", "W"))],
             "source_pages": [1], "max_points": None},
        ]}
        super().__init__(content=answers, model=self.model, questions=questions)

    def complete(self, messages, max_tokens):
        system = messages[0]["content"]
        if system == MARKDOWN_SUBQUESTION_SYSTEM:
            self.calls.append((deepcopy(messages), max_tokens))
            data = json.loads(messages[1]["content"])
            lines = {line["line_number"]: line["text"] for line in data["lines"]}
            questions = []
            for problem in data["problems"]:
                starts = [(number, re.match(r"^\(([a-z])\)", text).group(1))
                          for number, text in lines.items()
                          if problem["start_line"] <= number <= problem["end_line"]
                          and re.match(r"^\(([a-z])\)", text)]
                context = ([{"start_line": problem["start_line"], "end_line": starts[0][0] - 1}]
                           if starts and starts[0][0] > problem["start_line"] else [])
                for index, (start, label) in enumerate(starts or [(problem["start_line"], "")]):
                    questions.append({"parent_id": problem["id"], "subproblem": label,
                                      "start_line": start,
                                      "end_line": starts[index + 1][0] - 1 if index + 1 < len(starts) else problem["end_line"],
                                      "context_ranges": context,
                                      "depends_on": ["a"] if label != "a" and "Use (a)" in lines[start] else []})
            return Completion(json.dumps({"questions": questions, "warnings": []}), 123, 45, "stop")
        if system in (MARKDOWN_SUBQUESTION_SOLVER_SYSTEM, COMPACT_SUBQUESTION_SOLVER_SYSTEM,
                      CONCISE_SUBQUESTION_SOLVER_SYSTEM):
            self.calls.append((deepcopy(messages), max_tokens))
            data = json.loads(messages[1]["content"])
            answers = json.loads(self.content)["answers"]
            answer = next(item for item in answers
                          if (item["problem"], item["subproblem"]) == (data["problem"], data["subproblem"]))
            return Completion(json.dumps({key: answer[key] for key in ("answer", "selected_option")}),
                              123, 45, self.finish_reason)
        return super().complete(messages, max_tokens)


class ExamUIWorkflowTests(fixtures.UITestCase):
    def setUp(self):
        super().setUp()
        self.output = self.root / "invented-extractor-output"
        self.output.mkdir()
        (self.output / "invented.paddle.md").write_text(DEMO_EXAM)
        self.app = UIApp(self.root, exam_output=self.output)
        self.app._request_limiter = auto_advance_limiter()
        self.exam_id = self.app.state()["exams"][0]["id"]

    def exam_payload(self, **changes):
        payload = {"exam_id": self.exam_id, "model": "invented-exam-model", "budget": 16384}
        payload.update(changes)
        return payload

    def run_exam(self, client=None):
        with patch("eth_harness.__main__.make_client", return_value=client or RecordingExamClient()):
            return self.finish(self.app, self.app.start_exam_run(self.exam_payload()))["run_id"]

    def test_catalog_is_exam_based_and_status_does_not_read_content(self):
        self.assertNotIn("runs", self.app.state())
        self.assertEqual(self.app.state()["exams"][0]["run_count"], 0)
        with patch.object(self.app.exam_store, "catalog", side_effect=AssertionError("No catalog access")):
            status = self.app.status()
            self.assertFalse(status["demo_only"])
            self.assertFalse(status["busy"])
            self.assertIsNone(status["active_job"])
            self.assertEqual(status["active_jobs"], [])
            self.assertEqual(status["max_active_jobs"], 4)
            self.assertEqual(status["rate_limit"]["requests_per_minute"], 10)
            self.assertEqual(status["markdown_solver_mode"], "numbered_groups")

    def test_numbered_question_calls_and_saved_manual_marks_never_enter_rerun(self):
        client = RecordingExamClient()
        identifier = self.run_exam(client)
        record = self.app.exam_run_detail(identifier)
        items = deepcopy(record["grading"]["items"])
        for item in items:
            item.update(points=1, notes="SYNTHETIC-PRIVATE-MANUAL-FEEDBACK")
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("Manual grading is offline")):
            saved = self.app.manual_grade({"run_id": identifier, "revision": 0, "finalized": True, "items": items})
        self.assertEqual(saved["grading"]["summary"]["percent"], 100)
        rerun = self.app.exam_run_detail(self.run_exam(client))
        self.assertEqual(len(client.calls), 6)
        self.assertEqual(rerun["markdown_split"], record["markdown_split"])
        self.assertEqual(rerun["subquestion_plan"], record["subquestion_plan"])
        self.assertEqual(rerun["subquestion_preparation"]["source"], "cached")
        self.assertEqual(rerun["question_preparation"]["source"], "cached")
        self.assertEqual(rerun["question_preparation"]["api_calls"], 0)
        self.assertEqual(rerun["grading"]["revision"], 0)
        self.assertFalse(rerun["grading"]["finalized"])
        self.assertTrue(all(item["points"] is None and item["notes"] == ""
                            for item in rerun["grading"]["items"]))
        for index, (messages, budget) in enumerate(client.calls):
            self.assertEqual([m["role"] for m in messages], ["system", "user"])
            if index == 0:
                lines = json.loads(messages[1]["content"])["lines"]
                self.assertEqual("".join(line["text"] for line in lines), DEMO_EXAM)
                self.assertEqual(messages[0]["content"], MARKDOWN_SPLIT_SYSTEM)
            elif index == 1:
                self.assertEqual(messages[0]["content"], INHERITED_SYSTEM)
            else:
                question = json.loads(messages[1]["content"])
                self.assertIn(question["question_id"], ("md_1_q_1", "md_2_q_1"))
                self.assertEqual(messages[0]["content"], CONCISE_NUMBERED_GROUP_FREEFORM_SYSTEM)
                self.assertNotIn("previous_answers", question)
                if question["question_id"] == "md_1_q_1":
                    self.assertIn("(a) Find the net force", question["subquestion_markdown"])
                    self.assertIn("(b) Find its kinetic energy", question["subquestion_markdown"])
                    self.assertNotIn("## Problem 2", question["subquestion_markdown"])
                    self.assertEqual(question["answer_labels"], ["a", "b"])
                self.assertNotIn(DEMO_EXAM, messages[1]["content"])
            self.assertNotIn("SYNTHETIC-PRIVATE-MANUAL-FEEDBACK", json.dumps(messages))
            self.assertEqual(budget, None if messages[0]["content"] == INHERITED_SYSTEM else 16384)
        self.assertEqual(len(self.app.exam_detail(self.exam_id)["runs"]), 2)
        self.assertEqual(record["execution_mode"], "markdown_subquestions")
        self.assertEqual([(item["problem"], item["subproblem"]) for item in record["answers"]],
                         [("1", "a"), ("1", "b"), ("2", "")])
        self.assertEqual(record["markdown_answer_questions"],
                         {"md_1_q_1_part_1": "md_1", "md_1_q_1_part_2": "md_1", "md_2_q_1_part_1": "md_2"})

    def test_grade_draft_final_revision_and_reload(self):
        identifier = self.run_exam()
        record = self.app.exam_run_detail(identifier)
        items = deepcopy(record["grading"]["items"])
        items[0]["points"] = 1
        saved = self.app.manual_grade({"run_id": identifier, "revision": 0, "finalized": False, "items": items})
        self.assertIsNone(saved["grading"]["summary"]["percent"])
        self.assertEqual(saved["grading"]["summary"]["graded_count"], 1)
        with self.assertRaisesRegex(HarnessError, "changed|reload|Reload"):
            self.app.manual_grade({"run_id": identifier, "revision": 0, "finalized": False, "items": items})
        for item in items:
            item["points"] = 1
        final = self.app.manual_grade({"run_id": identifier, "revision": 1, "finalized": True, "items": items})
        reopened = UIApp(self.root, exam_output=self.output).exam_run_detail(identifier)
        self.assertEqual(reopened, final)
        self.assertEqual(len(reopened["grade_history"]), 2)

    def test_new_run_payload_rejects_references_and_invalid_values(self):
        for changes in ({"rubric": "invented"}, {"solution": "invented"}, {"model": 3},
                        {"budget": True}, {"budget": 0}, {"budget": -1},
                        {"budget": 511}, {"budget": 512.5}, {"budget": "65536"},
                        {"exam_id": "../.env"}, {"reasoning_effort": "none"},
                        {"reasoning_effort": {}}, {"reasoning_effort": True}):
            with self.subTest(changes=changes), self.assertRaises(HarnessError):
                self.app.start_exam_run(self.exam_payload(**changes))
        self.assertFalse(self.app.status()["busy"])

    def test_large_output_budgets_reach_every_question_request_and_reopened_ui(self):
        for index, budget in enumerate((65536, 1_000_001)):
            with self.subTest(budget=budget):
                client = RecordingExamClient()
                with patch("eth_harness.__main__.make_client", return_value=client):
                    job = self.finish(self.app, self.app.start_exam_run(self.exam_payload(budget=budget)))
                self.assertEqual(len(client.calls), 4 if index == 0 else 2)
                self.assertTrue(all(request_budget == (None if messages[0]["content"] == INHERITED_SYSTEM else budget)
                                    for messages, request_budget in client.calls))
                reopened = UIApp(self.root, exam_output=self.output)
                self.assertEqual(reopened.exam_run_detail(job["run_id"])["budget"], budget)
                self.assertEqual(reopened.exam_run_detail(job["run_id"])["status"], "ok")

    def test_explicit_reasoning_effort_reaches_client_and_history(self):
        client = RecordingExamClient()
        client.model = "CSCS-Inference/zai-org/GLM-5.3"
        client.reasoning_effort = "low"
        structurer = RecordingExamClient()
        structurer.model = "invented-dedicated-structuring-model"
        with patch("eth_harness.__main__.make_client", side_effect=exam_clients(client, structurer)) as make:
            job = self.finish(self.app, self.app.start_exam_run(self.exam_payload(
                model=client.model, reasoning_effort="low")))
        self.assertEqual(make.call_args_list, [
            call(self.root, "solver", model=client.model, reasoning_effort="low"),
            call(self.root, "structuring"),
        ])
        record = self.app.exam_run_detail(job["run_id"])
        self.assertEqual(record["reasoning_effort"], "low")
        self.assertEqual(record["structuring_model"], structurer.model)
        self.assertEqual(record["execution_mode"], "markdown_subquestions")
        self.assertEqual(record["solver_concurrency"], 2)
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(len(structurer.calls), 2)
        self.assertEqual(structurer.calls[0][0][0]["content"], MARKDOWN_SPLIT_SYSTEM)
        self.assertTrue(all(messages[0]["content"] == CONCISE_NUMBERED_GROUP_FREEFORM_SYSTEM for messages, _ in client.calls))
        self.assertEqual(record["markdown_split"]["questions"][0]["markdown"],
                         "".join(DEMO_EXAM.splitlines(keepends=True)[2:6]))
        self.assertEqual([answer["id"] for answer in record["answers"]],
                         ["md_1_q_1_part_1", "md_1_q_1_part_2", "md_2_q_1_part_1"])

    def test_markdown_exam_page_skips_solver_image_inventory(self):
        with patch("eth_harness.exams.load_markdown_images", return_value=[]) as load_images:
            detail = self.app.exam_detail(self.exam_id)
            self.assertTrue(detail["available"])
            self.assertEqual(detail["image_inventory"], [])
            load_images.assert_not_called()

            self.app.exam_store.exam(self.exam_id)
            load_images.assert_called_once()

    def test_missing_source_keeps_history_but_cannot_start_new_run(self):
        identifier = self.run_exam()
        (self.output / "invented.paddle.md").unlink()
        detail = self.app.exam_detail(self.exam_id)
        self.assertFalse(detail["available"])
        self.assertEqual(detail["runs"][0]["id"], identifier)
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("Do not load credentials")), \
                self.assertRaisesRegex(HarnessError, "no longer available"):
            self.app.start_exam_run(self.exam_payload())

    def test_new_solver_model_reuses_original_split_without_structuring_client(self):
        solver, structurer = RecordingExamClient(), RecordingExamClient()
        structurer.model = "invented-dedicated-structuring-model"
        with patch("eth_harness.__main__.make_client", side_effect=exam_clients(solver, structurer)):
            first_job = self.finish(self.app, self.app.start_exam_run(self.exam_payload()))
        original = self.app.exam_run_detail(first_job["run_id"])

        second_solver = RecordingExamClient()
        second_solver.model = "invented-second-solver-model"
        second_answers = json.loads(second_solver.content)
        for answer in second_answers["answers"]:
            answer["answer"] = "Invented fresh answer from the second model."
        second_solver.content = json.dumps(second_answers)
        reopened = UIApp(self.root, exam_output=self.output)
        reopened._request_limiter = auto_advance_limiter()
        with patch("eth_harness.__main__.make_client", return_value=second_solver) as make:
            second_job = self.finish(reopened, reopened.start_exam_run(
                self.exam_payload(model=second_solver.model)))
        self.assertEqual(make.call_args_list, [call(self.root, "solver", model=second_solver.model)])
        record = reopened.exam_run_detail(second_job["run_id"])
        self.assertEqual(record["model"], second_solver.model)
        self.assertEqual(record["structuring_model"], structurer.model)
        self.assertEqual(record["markdown_split"], original["markdown_split"])
        self.assertEqual(record["split_reused_from"], original["id"])
        self.assertEqual(record["question_preparation"]["source"], "cached")
        self.assertEqual(record["question_preparation"]["api_calls"], 0)
        self.assertEqual(record["question_preparation"]["usage"],
                         {"input_tokens": 0, "output_tokens": 0})
        self.assertEqual(record["question_preparation"]["raw_response"],
                         original["question_preparation"]["raw_response"])
        self.assertEqual(record["subquestion_plan"], original["subquestion_plan"])
        self.assertEqual(record["subquestion_preparation"]["source"], "cached")
        self.assertEqual(len(second_solver.calls), 2)
        self.assertEqual(record["api_calls"], 2)
        text = "Invented fresh answer from the second model."
        self.assertEqual([answer["answer"] for answer in record["answers"]],
                         [f"### a\n{text}\n### b\n{text}"] * 2 + [f"### 2\n{text}"])
        self.assertTrue(all(messages[0]["content"] == CONCISE_NUMBERED_GROUP_FREEFORM_SYSTEM
                            for messages, _ in second_solver.calls))

    def test_numbered_group_run_reuses_legacy_boundaries_but_prepares_new_grouping(self):
        legacy_id = self.app.exam_store.run_exam(
            self.exam_id, RecordingExamClient(), per_question=True, markdown_groups=True,
            markdown_subquestions=True, preparation_client=RecordingExamClient(), solver_input_policy=None)
        legacy = self.app.exam_run_detail(legacy_id)
        solver, structurer = RecordingExamClient(), RecordingExamClient()
        solver.model = "invented-numbered-group-model"
        reopened = UIApp(self.root, exam_output=self.output)
        reopened._request_limiter = auto_advance_limiter()
        with patch("eth_harness.__main__.make_client", side_effect=exam_clients(solver, structurer)) as make:
            job = self.finish(reopened, reopened.start_exam_run(
                self.exam_payload(model=solver.model, budget=None)))
        record = reopened.exam_run_detail(job["run_id"])
        self.assertEqual(make.call_args_list, [call(self.root, "solver", model=solver.model),
                                               call(self.root, "structuring")])
        self.assertEqual(record["execution_mode"], "markdown_subquestions")
        self.assertEqual(record["markdown_split"], legacy["markdown_split"])
        self.assertEqual(record["split_reused_from"], legacy_id)
        self.assertEqual(record["question_preparation"]["source"], "cached")
        self.assertEqual(record["subquestion_plan"]["policy"], INHERITED_DIAGRAM_POLICY)
        self.assertNotEqual(record["subquestion_plan"]["policy"], legacy["subquestion_plan"]["policy"])
        self.assertEqual(len(structurer.calls), 1)
        self.assertEqual(structurer.calls[0][0][0]["content"], INHERITED_SYSTEM)
        self.assertEqual(len(solver.calls), 2)
        self.assertEqual(len(record["answers"]), 3)
        self.assertTrue(all(messages[0]["content"] == CONCISE_NUMBERED_GROUP_FREEFORM_SYSTEM and budget is None
                            for messages, budget in solver.calls))
        self.assertEqual(reopened.exam_run_detail(legacy_id), legacy)

    def test_invalid_markdown_boundaries_save_diagnostics_without_solver_calls(self):
        class InvalidStructurer:
            model = "invented-invalid-structurer"

            def complete(self, messages, max_tokens):
                return Completion(json.dumps({"questions": [{"problem": "1", "start_line": 3,
                                                             "end_line": 1000}],
                                              "context_ranges": [], "warnings": []}), 10, 5, "stop")

        solver = RecordingExamClient()
        with patch("eth_harness.__main__.make_client", side_effect=exam_clients(solver, InvalidStructurer())):
            job = self.finish(self.app, self.app.start_exam_run(self.exam_payload()))
        record = self.app.exam_run_detail(job["run_id"])
        self.assertEqual(solver.calls, [])
        self.assertEqual(record["status"], "failed")
        self.assertIsNone(record["markdown_split"])
        self.assertEqual(record["markdown_results"], [])
        self.assertEqual(record["question_preparation"]["status"], "invalid_output")
        self.assertIn("outside the source", record["error"])
        self.assertIn('"end_line": 1000', record["question_preparation"]["raw_response"])
        self.assertEqual(UIApp(self.root, exam_output=self.output).exam_run_detail(record["id"]), record)

    def test_markdown_subquestion_retry_reuses_saved_split_after_source_is_removed(self):
        class PartiallyInvalidSolver(RecordingExamClient):
            def complete(self, messages, max_tokens):
                if (messages[0]["content"] == MARKDOWN_SUBQUESTION_SOLVER_SYSTEM
                        and json.loads(messages[1]["content"])["question_id"] == "md_1_q_1"):
                    self.calls.append((deepcopy(messages), max_tokens))
                    return Completion("Invented invalid answer format.", 10, 5, "stop")
                return super().complete(messages, max_tokens)

        solver, structurer = PartiallyInvalidSolver(), RecordingExamClient()
        identifier = self.app.exam_store.run_exam(
            self.exam_id, solver, per_question=True, markdown_groups=True,
            markdown_subquestions=True, preparation_client=structurer, solver_input_policy=None)
        parent = self.app.exam_run_detail(identifier)
        self.assertEqual(parent["markdown_results"][0]["status"], "invalid_output")
        self.assertEqual(parent["markdown_results"][1]["status"], "ok")
        (self.output / "invented.paddle.md").unlink()
        retry_solver = RecordingExamClient()
        with patch("eth_harness.__main__.make_client", return_value=retry_solver) as make, \
                patch("eth_harness.markdown_splitter.split_markdown",
                      side_effect=AssertionError("Retry must reuse the saved split")):
            job = self.finish(self.app, self.app.retry_exam_run({"run_id": parent["id"],
                                                               "question_id": "md_1_q_1"}))
        child = self.app.exam_run_detail(job["run_id"])
        make.assert_called_once_with(self.root, "solver", model=parent["model"])
        self.assertEqual(len(retry_solver.calls), 1)
        retry_input = json.loads(retry_solver.calls[0][0][1]["content"])
        self.assertEqual(retry_input["question_id"], "md_1_q_1")
        self.assertEqual(retry_input["subquestion_markdown"], parent["subquestion_plan"]["questions"][0]["markdown"])
        self.assertEqual(child["markdown_split"], parent["markdown_split"])
        self.assertEqual(child["question_preparation"], parent["question_preparation"])
        self.assertEqual(child["subquestion_plan"], parent["subquestion_plan"])
        self.assertEqual(child["markdown_results"][1], parent["markdown_results"][1])
        self.assertEqual(child["markdown_results"][2], parent["markdown_results"][2])
        self.assertEqual(child["status"], "ok")
        self.assertEqual(self.app.exam_run_detail(parent["id"]), parent)

    def test_demo_catalog_is_isolated_from_supplied_sources_and_live_results(self):
        self.run_exam()
        app = UIApp(self.root, demo_only=True, exam_output=self.output)
        self.assertNotEqual(app.exam_store.output_dir, self.output)
        state = app.state()
        self.assertEqual(len(state["exams"]), 1)
        self.assertEqual(state["exams"][0]["run_count"], 0)
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("Demo is offline")):
            job = self.finish(app, app.start_exam_demo())
        self.assertEqual(len(app.exam_run_detail(job["run_id"])["answers"]), 3)
        with self.assertRaises(HarnessError):
            app.start_exam_run(self.exam_payload())

    def test_extractor_output_flag_is_forwarded_without_reading_it(self):
        with patch("eth_harness.ui_server.serve") as server:
            dispatch(parser().parse_args(["ui", "--extractor-output", str(self.output)]), self.root)
        server.assert_called_once_with(self.root, port=8765, demo_only=False, exam_output=self.output,
                                       pdf_folder=self.root.parent / "exams")


class ExamHTTPTests(fixtures.UITestCase):
    request = fixtures.UIHTTPTests.request

    def setUp(self):
        super().setUp()
        with patch("eth_harness.ui_server.LocalServer", fixtures.MemoryServer):
            self.server = make_server(self.root, port=0, demo_only=True)
        self.app = self.server.app

    def test_exam_routes_demo_answers_and_manual_grading(self):
        status, _, body = self.request("/api/state")
        self.assertEqual(status, 200)
        exam_id = json.loads(body)["exams"][0]["id"]
        self.assertEqual(self.request("/api/exams/" + exam_id)[0], 200)
        status, _, body = self.request("/api/exam-demo", "POST")
        self.assertEqual(status, 200)
        identifier = self.finish(self.app, json.loads(body))["run_id"]
        status, _, body = self.request("/api/exam-runs/" + identifier)
        self.assertEqual(status, 200)
        record = json.loads(body)
        self.assertEqual(record["answers"][-1]["selected_option"], "B")
        items = record["grading"]["items"]
        items[0].update(points=1, notes="<script>inventedAttack()</script>")
        status, headers, body = self.request("/api/manual-grade", "POST", {
            "run_id": identifier, "revision": 0, "finalized": False, "items": items})
        self.assertEqual(status, 200)
        self.assertEqual(headers["content-type"], "application/json; charset=utf-8")
        self.assertEqual(json.loads(body)["grading"]["items"][0]["notes"], items[0]["notes"])

    def test_new_routes_require_token_and_reject_cross_origin(self):
        for method, path in (("GET", "/api/status"), ("GET", "/api/exams/exam_" + "0" * 32),
                             ("GET", "/api/exam-runs/run_" + "0" * 32),
                             ("POST", "/api/exam-demo"), ("POST", "/api/exam-run"),
                             ("POST", "/api/manual-grade")):
            with self.subTest(path=path):
                self.assertEqual(self.request(path, method, authenticated=False)[0], 400)
                self.assertEqual(self.request(path, method, headers={"Origin": "https://invalid.example"})[0], 400)

    def test_operational_status_never_scans_exam_catalog(self):
        with patch.object(self.app.exam_store, "catalog", side_effect=AssertionError("No catalog access")):
            status, _, body = self.request("/api/status")
        self.assertEqual(status, 200)
        self.assertEqual(set(json.loads(body)), {"demo_only", "busy", "active_job", "active_jobs",
                                                "max_active_jobs", "rate_limit", "can_delete_runs",
                                                "can_attach_solution_pages", "can_accept_grader_score", "shared_solution_preparation",
                                        "markdown_solver_mode", "markdown_answer_formatting", "answer_selection_available", "plan_verify", "plan_verify_python", "can_control_questions",
                                            "python_solver_available", "python_solver_model", "python_solver_pipelines", "python_solver_policy"})
        self.assertIs(json.loads(body)["can_delete_runs"], True)
        self.assertIs(json.loads(body)["can_attach_solution_pages"], True)
        self.assertIs(json.loads(body)["can_accept_grader_score"], True)
        self.assertIsInstance(json.loads(body)["shared_solution_preparation"], bool)
        self.assertEqual(json.loads(body)["markdown_solver_mode"], "numbered_groups")
        self.assertEqual(json.loads(body)["python_solver_policy"], PYTHON_SOLVER_POLICY)
        self.assertEqual(json.loads(body)["python_solver_pipelines"], {
            "qwen_python": "SwissAI-Research/Qwen/Qwen3.8-27B",
            "deepseek_python": "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017"})
