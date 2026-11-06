"""Synthetic dependency scheduling, saved contexts and isolated retry coverage."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from eth_harness.client import ClientError, Completion
from eth_harness.exams import ExamStore, _exam_id, _summary
from eth_harness.markdown_splitter import MARKDOWN_SPLIT_SYSTEM
from eth_harness.markdown_subquestions import MARKDOWN_SUBQUESTION_SYSTEM
from eth_harness.markdown_subquestion_runs import (MARKDOWN_SUBQUESTION_SOLVER_SYSTEM,
    hydrate_subquestion_run, retry_affected_ids, retry_subquestion, run_subquestions,
    validate_subquestion_run)
from eth_harness.storage import HarnessError
from eth_harness.structured_exams import prepare_grading
from test_multimodal_grading import image_snapshot


def invented_exam(count=2, *, diagrams=False):
    lines = ["# Invented mechanics exam\n", "SHARED_GIVENS: use SI units.\n"]
    boundaries, targets = [], []
    for problem in range(1, count + 1):
        start = len(lines) + 1
        lines.extend([f"## Problem {problem}\n", f"PARENT_{problem}: a block has mass {problem} kg.\n"])
        if diagrams:
            lines.append(f"![invented](figures/problem_{problem}.png)\n")
        context_end = len(lines)
        parts = [("a", f"TARGET_{problem}_a: calculate the force.\n", []),
                 ("b", f"TARGET_{problem}_b: double the result from (a).\n", ["(A)"]),
                 ("c", f"TARGET_{problem}_c: independently calculate 3 + 4.\n", []),
                 ("d", f"TARGET_{problem}_d: use the result from (b).\n", ["b"])]
        for subpart, text, depends in parts:
            number = len(lines) + 1
            lines.append(f"({subpart}) " + text)
            targets.append({"parent_id": f"md_{problem}", "subproblem": subpart,
                            "start_line": number, "end_line": number,
                            "context_ranges": [{"start_line": start, "end_line": context_end}],
                            "depends_on": depends})
        boundaries.append({"problem": str(problem), "start_line": start, "end_line": len(lines)})
    lines.append("EXCLUDED_OFFICIAL_SOLUTION_AND_RUBRIC_SENTINEL\n")
    return "".join(lines), {"questions": boundaries, "context_ranges": [{"start_line": 1, "end_line": 2}],
                            "warnings": []}, {"questions": targets, "warnings": []}


def data(messages):
    content = messages[1]["content"]
    return json.loads(content[0]["text"] if isinstance(content, list) else content)


class Structurer:
    model = "invented-structuring-model"

    def __init__(self, whole, targets, *, malformed_split=False, malformed_plan=False):
        self.whole, self.targets = whole, targets
        self.malformed_split, self.malformed_plan = malformed_split, malformed_plan
        self.calls = []

    def complete(self, messages, max_tokens=None):
        self.calls.append((deepcopy(messages), max_tokens))
        if messages[0]["content"] == MARKDOWN_SPLIT_SYSTEM:
            value = "not JSON" if self.malformed_split else json.dumps(self.whole)
        elif messages[0]["content"] == MARKDOWN_SUBQUESTION_SYSTEM:
            value = "not JSON" if self.malformed_plan else json.dumps(self.targets)
        else:
            raise AssertionError("Unexpected synthetic preparation request")
        return Completion(value, 30, 15, "stop")


class Solver:
    model = "invented-solver"

    def __init__(self, *, responses=None, callback=None):
        self.responses, self.callback = responses or {}, callback
        self.calls, self.active, self.maximum = [], 0, 0
        self.lock = threading.Lock()

    def complete(self, messages, max_tokens=None):
        payload = data(messages)
        with self.lock:
            self.calls.append((deepcopy(messages), max_tokens))
            self.active += 1
            self.maximum = max(self.maximum, self.active)
        try:
            if self.callback:
                self.callback(payload)
            identifier = payload["question_id"]
            response = self.responses.get(identifier, {"answer": "SOLVER_RESULT_" + identifier,
                                                       "selected_option": None})
            if isinstance(response, Exception):
                raise response
            return response if isinstance(response, Completion) else Completion(json.dumps(response), 20, 10, "stop")
        finally:
            with self.lock:
                self.active -= 1


class RecordingStore(ExamStore):
    def __init__(self, root):
        super().__init__(root, root / "unused-extractor")
        self.snapshots = []

    def _write(self, record):
        if record.get("execution_mode") == "markdown_subquestions":
            validate_subquestion_run(record)
        super()._write(record)
        self.snapshots.append(deepcopy(record))


class MarkdownSubquestionRunTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.store = RecordingStore(self.root)
        self.counter = 0

    def record(self, markdown):
        self.counter += 1
        return {"id": "run_" + f"{self.counter:032x}", "exam_id": _exam_id("invented.md"),
                "exam_title": "Invented mechanics", "exam_filename": "invented.md",
                "exam_markdown": markdown, "exam_sha256": hashlib.sha256(markdown.encode()).hexdigest(),
                "created_at": "2026-01-01T00:00:00+00:00", "model": Solver.model, "budget": None,
                "status": "running", "error": None, "raw_response": "", "answers": [],
                "usage": {"input_tokens": 0, "output_tokens": 0}, "latency_seconds": 0,
                "api_calls": 0, "finish_reason": None,
                "grading": {"revision": 0, "finalized": False, "items": [], "summary": _summary([], False)},
                "grade_history": []}

    def solve(self, count=2, *, diagrams=False, solver=None, structurer=None, concurrency=4):
        markdown, whole, targets = invented_exam(count, diagrams=diagrams)
        record = self.record(markdown)
        structurer = structurer or Structurer(whole, targets)
        solver = solver or Solver()
        images = [image_snapshot(f"figures/problem_{index}.png", color=(index, 10, 20))
                  for index in range(1, count + 1)] if diagrams else None
        run_subquestions(self.store, record, solver, structurer,
                         image_inventory=images, concurrency=concurrency)
        return self.store.run(record["id"]), solver, structurer

    def test_source_plan_inventory_and_diagrams_are_saved_before_first_solver_call(self):
        checkpoints = []

        def inspect(payload):
            saved = self.store.run("run_" + f"{1:032x}")
            self.assertEqual(saved["status"], "running")
            self.assertEqual(len(saved["solver_questions"]["questions"]), 8)
            self.assertTrue(saved["subquestion_plan"])
            self.assertEqual(saved["markdown_answer_questions"][payload["question_id"]], payload["question_id"].split("_q_", 1)[0])
            checkpoints.append(payload["question_id"])

        run, solver, structurer = self.solve(diagrams=True, solver=Solver(callback=inspect))
        self.assertEqual((run["execution_mode"], run["status"]), ("markdown_subquestions", "ok"))
        self.assertEqual(len(checkpoints), 8)
        self.assertEqual(len(structurer.calls), 2)
        self.assertEqual(len(solver.calls), 8)
        self.assertEqual(run["api_calls"], 10)
        self.assertEqual(run["usage"], {"input_tokens": 220, "output_tokens": 110})
        self.assertTrue(all(cap is None for _, cap in structurer.calls + solver.calls))
        for messages, _ in solver.calls:
            self.assertEqual(messages[0]["content"], MARKDOWN_SUBQUESTION_SOLVER_SYSTEM)
            self.assertNotIn("EXCLUDED_OFFICIAL_SOLUTION", repr(messages))
            payload = data(messages)
            question = next(item for item in run["subquestion_plan"]["questions"] if item["id"] == payload["question_id"])
            self.assertEqual(payload["subquestion_markdown"], question["markdown"])
            self.assertIn("SHARED_GIVENS", payload["shared_context"])
            self.assertIn("PARENT_" + payload["problem"], payload["context"])
            self.assertEqual(len([part for part in messages[1]["content"] if part["type"] == "image_url"]), 1)
            unrelated = "2" if payload["problem"] == "1" else "1"
            self.assertNotIn("TARGET_" + unrelated, repr(messages))
            if payload["subproblem"] == "a":
                self.assertNotIn("TARGET_" + payload["problem"] + "_b", repr(messages))

    def test_independent_subparts_run_four_at_a_time_and_dependencies_wait_for_answers(self):
        barrier = threading.Barrier(4)
        completed_a = set()
        monitor = threading.Lock()

        def inspect(payload):
            if payload["subproblem"] in ("a", "c"):
                barrier.wait(timeout=5)
            if payload["subproblem"] == "a":
                with monitor:
                    completed_a.add(payload["problem"])
            if payload["subproblem"] == "b":
                self.assertIn(payload["problem"], completed_a)
                self.assertEqual(len(payload["previous_answers"]), 1)
            if payload["subproblem"] == "c":
                self.assertEqual(payload["previous_answers"], [])

        run, solver, _ = self.solve(solver=Solver(callback=inspect))
        self.assertEqual(solver.maximum, 4)
        self.assertEqual(run["status"], "ok")
        self.assertEqual([item["question_id"] for item in run["markdown_results"]],
                         [f"md_{problem}_q_{part}" for problem in (1, 2) for part in (1, 2, 3, 4)])

    def test_transitive_related_answers_include_statements_and_labels_without_independent_answers(self):
        run, solver, _ = self.solve(count=1)
        requests = {data(messages)["question_id"]: data(messages) for messages, _ in solver.calls}
        dependencies = requests["md_1_q_4"]["previous_answers"]
        self.assertEqual([item["question_id"] for item in dependencies], ["md_1_q_1", "md_1_q_2"])
        self.assertEqual([item["subproblem"] for item in dependencies], ["a", "b"])
        self.assertTrue(all("TARGET_1_" + item["subproblem"] in item["question"] for item in dependencies))
        self.assertEqual(dependencies[1]["answer"]["text"], "SOLVER_RESULT_md_1_q_2")
        self.assertNotIn("SOLVER_RESULT_md_1_q_3", repr(requests["md_1_q_4"]))
        self.assertEqual(run["markdown_results"][3]["dependency_context"], dependencies)

    def test_failed_prerequisite_blocks_only_its_descendants_without_requests(self):
        run, solver, _ = self.solve(count=1, solver=Solver(responses={"md_1_q_1": ClientError("Invented timeout")}))
        self.assertEqual(run["status"], "truncated")
        self.assertEqual({data(messages)["question_id"] for messages, _ in solver.calls}, {"md_1_q_1", "md_1_q_3"})
        self.assertEqual([item["api_calls"] for item in run["markdown_results"]], [1, 0, 1, 0])
        self.assertEqual(run["markdown_results"][1]["blocked_by"], ["md_1_q_1"])
        self.assertEqual(run["markdown_results"][3]["blocked_by"], ["md_1_q_1", "md_1_q_2"])
        self.assertEqual(len(run["solver_questions"]["questions"]), 4)
        plan = prepare_grading(run, {"questions": run["solver_questions"]})
        self.assertEqual(len(plan["inventory"]), 4)
        self.assertEqual([item["solver_status"] for item in plan["inventory"]], ["failed", "failed", "ok", "failed"])
        self.assertEqual([answer["id"] for answer in run["answers"]], ["md_1_q_3"])

    def test_retry_recomputes_only_target_and_descendants_and_preserves_independent_marks(self):
        parent, _, _ = self.solve(count=1, solver=Solver(responses={"md_1_q_1": ClientError("Invented timeout")}))
        items = deepcopy(parent["grading"]["items"])
        items[0].update(points=.75, max_points=1, notes="Keep independent mark")
        parent = self.store.save_grades(parent["id"], {"revision": 0, "finalized": False, "items": items})
        before = self.store._record_path(parent["id"]).read_bytes()
        retained = deepcopy(parent["markdown_results"][2])
        retry = Solver()
        identifier = self.store.retry_run(parent["id"], retry, question_id="md_1_q_1")
        child = self.store.run(identifier)
        self.assertEqual(child["status"], "ok")
        self.assertEqual([data(messages)["question_id"] for messages, _ in retry.calls],
                         ["md_1_q_1", "md_1_q_2", "md_1_q_4"])
        self.assertEqual(child["markdown_results"][2], retained)
        self.assertEqual(next(item for item in child["grading"]["items"] if item["id"] == "md_1_q_3"), items[0])
        self.assertEqual(self.store._record_path(parent["id"]).read_bytes(), before)
        self.assertEqual(retry_affected_ids(parent, "md_1_q_1"), {"md_1_q_1", "md_1_q_2", "md_1_q_4"})
        for result in (child["markdown_results"][1], child["markdown_results"][3]):
            self.assertEqual(result["dependency_context"][0]["answer"]["text"], "SOLVER_RESULT_md_1_q_1")

    def test_retry_of_interrupted_plan_keeps_unattempted_independent_questions_incomplete(self):
        self.solve(count=1, concurrency=1)
        checkpoint = next(deepcopy(record) for record in self.store.snapshots
                          if record.get("subquestion_plan") and record.get("markdown_results") == [])
        self.store._write(checkpoint)
        solver = Solver()
        child = self.store.run(self.store.retry_run(checkpoint["id"], solver, question_id="md_1_q_1"))
        self.assertEqual(child["status"], "truncated")
        self.assertEqual({data(messages)["question_id"] for messages, _ in solver.calls},
                         {"md_1_q_1", "md_1_q_2", "md_1_q_4"})
        self.assertEqual(len(child["answers"]), 3)
        self.assertIn("1 subquestion(s)", child["error"])
        self.assertNotIn("md_1_q_3", {part["question_id"] for part in child["markdown_results"]})

    def test_second_model_reuses_both_preparations_without_client_or_origin_run(self):
        parent, _, _ = self.solve(count=1, diagrams=True)
        self.store._record_path(parent["id"]).unlink()
        fresh = self.record(parent["exam_markdown"])
        fresh["model"] = "different-invented-solver"
        solver = Solver(responses={f"md_1_q_{index}": {"answer": f"FRESH_MODEL_{index}", "selected_option": None}
                                   for index in range(1, 5)})
        run_subquestions(self.store, fresh, solver,
            preparation_factory=lambda: self.fail("A cache hit must not construct a structuring client"),
            saved_preparation_factory=lambda: self.fail("A cache hit must not scan previous runs"),
            image_inventory=[image_snapshot("figures/problem_1.png", color=(99, 1, 2))])
        saved = self.store.run(fresh["id"])
        self.assertEqual(saved["question_preparation"]["source"], "cached")
        self.assertEqual(saved["subquestion_preparation"]["source"], "cached")
        self.assertEqual((saved["split_reused_from"], saved["subquestions_reused_from"]), (parent["id"], parent["id"]))
        self.assertEqual(saved["api_calls"], 4)
        self.assertEqual(saved["usage"], {"input_tokens": 80, "output_tokens": 40})
        self.assertEqual(len(solver.calls), 4)
        self.assertNotEqual(saved["markdown_question_images"], parent["markdown_question_images"])
        self.assertTrue(all("SOLVER_RESULT_" not in repr(messages) for messages, _ in solver.calls))

    def test_split_or_plan_failure_saves_diagnostics_without_solving_or_invalid_inventory(self):
        for field in ("malformed_split", "malformed_plan"):
            with self.subTest(field=field):
                markdown, whole, targets = invented_exam(count=1)
                # Different source prevents a previous valid boundary cache from masking failure.
                markdown += field
                record = self.record(markdown)
                client = Structurer(whole, targets, **{field: True})
                solver = Solver()
                run_subquestions(self.store, record, solver, client)
                saved = self.store.run(record["id"])
                self.assertEqual(saved["status"], "failed")
                self.assertIsNone(saved["subquestion_plan"])
                self.assertEqual(solver.calls, [])
                self.assertEqual(saved["api_calls"], 1 if field == "malformed_split" else 2)

    def test_fresh_preparation_factory_is_constructed_once_for_two_preparation_requests(self):
        markdown, whole, targets = invented_exam(count=1)
        record, structurer, calls = self.record(markdown), Structurer(whole, targets), []

        def factory():
            calls.append(True)
            return structurer

        run_subquestions(self.store, record, Solver(), preparation_factory=factory)
        self.assertEqual(calls, [True])
        self.assertEqual(len(structurer.calls), 2)
        self.assertEqual(self.store.run(record["id"])["status"], "ok")

    def test_invalid_output_or_truncated_answer_blocks_dependents_and_retains_raw_response(self):
        for response in (Completion("not JSON", 20, 10, "stop"),
                         Completion(json.dumps({"answer": "INCOMPLETE_VALUE", "selected_option": None}), 20, 10, "length")):
            with self.subTest(response=response):
                run, solver, _ = self.solve(count=1, solver=Solver(responses={"md_1_q_1": response}))
                result = run["markdown_results"][0]
                self.assertIn(result["status"], ("invalid_output", "truncated"))
                self.assertEqual(result["raw_response"], response.content)
                self.assertEqual(len(solver.calls), 2)
                self.assertEqual(run["markdown_results"][1]["api_calls"], 0)

    def test_saved_dependency_graph_answers_context_and_totals_tampering_are_rejected(self):
        run, _, _ = self.solve(count=1, diagrams=True)
        mutations = [lambda value: value["subquestion_plan"]["questions"][1].update(depends_on=[]),
                     lambda value: value["markdown_results"][1]["dependency_context"][0]["answer"].update(text="EDITED"),
                     lambda value: value["markdown_results"][0]["answers"][0].update(answer="EDITED"),
                     lambda value: value["markdown_results"][0].update(question_id="other"),
                     lambda value: value["markdown_results"][1].update(blocked_by=["md_1_q_1"]),
                     lambda value: value["markdown_results"].reverse(),
                     lambda value: value["markdown_answer_questions"].update(md_1_q_1="other"),
                     lambda value: value["usage"].update(input_tokens=9999),
                     lambda value: value["subquestion_preparation"].update(raw_response='{"questions":[],"warnings":[]}')]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                altered = deepcopy(run)
                mutation(altered)
                with self.assertRaises(HarnessError):
                    validate_subquestion_run(altered)

    def test_saved_pixels_hydrate_once_without_source_reads_and_failed_prerequisite_retry_is_rejected(self):
        run, solver, _ = self.solve(count=1, diagrams=True,
            solver=Solver(responses={"md_1_q_1": ClientError("Invented timeout")}))
        stored = json.loads(self.store._record_path(run["id"]).read_text())
        self.assertNotIn("question_images", stored)
        with patch.object(Path, "read_bytes", side_effect=AssertionError("Use frozen pixels")):
            self.assertEqual(hydrate_subquestion_run(stored), run)
        previous = len(solver.calls)
        with self.assertRaises(HarnessError):
            retry_subquestion(self.store, run, solver, question_id="md_1_q_2")
        self.assertEqual(len(solver.calls), previous)

    def test_unlabelled_whole_problem_remains_one_target_without_prior_answers(self):
        markdown = "# Invented exam\n## Problem 1\nCompute 2 + 3.\n"
        whole = {"questions": [{"problem": "1", "start_line": 2, "end_line": 3}],
                 "context_ranges": [{"start_line": 1, "end_line": 1}], "warnings": []}
        targets = {"questions": [{"parent_id": "md_1", "subproblem": "", "start_line": 2, "end_line": 3,
                                   "context_ranges": [], "depends_on": []}], "warnings": []}
        record, solver = self.record(markdown), Solver()
        run_subquestions(self.store, record, solver, Structurer(whole, targets))
        saved = self.store.run(record["id"])
        self.assertEqual((saved["status"], saved["solver_concurrency"]), ("ok", 1))
        self.assertEqual(len(solver.calls), 1)
        self.assertEqual(data(solver.calls[0][0])["previous_answers"], [])
        self.assertEqual(saved["answers"][0]["subproblem"], "")

    def test_retry_replaces_truncated_previous_value_and_resets_its_mark(self):
        response = Completion(json.dumps({"answer": "OLD_TRUNCATED_VALUE", "selected_option": None}), 20, 10, "length")
        parent, _, _ = self.solve(count=1, solver=Solver(responses={"md_1_q_1": response}))
        items = deepcopy(parent["grading"]["items"])
        for item in items:
            item.update(points=.5, notes="A previous provisional grade")
        self.store.save_grades(parent["id"], {"revision": 0, "finalized": False, "items": items})
        solver = Solver()
        child = self.store.run(self.store.retry_run(parent["id"], solver, question_id="md_1_q_1"))
        self.assertEqual(child["status"], "ok")
        self.assertTrue(all("OLD_TRUNCATED_VALUE" not in repr(messages) for messages, _ in solver.calls))
        marks = {item["id"]: item for item in child["grading"]["items"]}
        self.assertIsNone(marks["md_1_q_1"]["points"])
        self.assertEqual(marks["md_1_q_3"]["points"], .5)
        self.assertEqual(marks["md_1_q_1"]["notes"], "")

    def test_unknown_usage_and_explicit_historical_budget_preserve_request_accounting(self):
        markdown, whole, targets = invented_exam(count=1)
        record, solver = self.record(markdown), Solver(responses={
            "md_1_q_1": Completion(json.dumps({"answer": "Unknown usage answer", "selected_option": None}), None, 4, "stop")})
        record["budget"] = 4096
        structurer = Structurer(whole, targets)
        run_subquestions(self.store, record, solver, structurer)
        saved = self.store.run(record["id"])
        self.assertIsNone(saved["usage"]["input_tokens"])
        self.assertEqual(saved["usage"]["output_tokens"], 64)
        self.assertEqual([cap for _, cap in structurer.calls], [4096, None])
        self.assertTrue(all(cap == 4096 for _, cap in solver.calls))

    def test_preflight_rejects_malformed_image_snapshots_before_preparation_or_solving(self):
        markdown, whole, targets = invented_exam(count=1)
        record, solver, structurer = self.record(markdown), Solver(), Structurer(whole, targets)
        with self.assertRaises(HarnessError):
            run_subquestions(self.store, record, solver, structurer, image_inventory=[{"path": "invalid"}])
        self.assertEqual(structurer.calls, [])
        self.assertEqual(solver.calls, [])
        self.assertEqual(self.store.snapshots, [])


if __name__ == "__main__":
    unittest.main()
