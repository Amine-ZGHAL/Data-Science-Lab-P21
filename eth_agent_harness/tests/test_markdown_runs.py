"""Concurrent whole-problem Markdown execution with invented offline fixtures."""

from copy import deepcopy
import base64
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

from eth_harness.client import ClientError, Completion
from eth_harness.exams import ExamStore, _exam_id, _summary
from eth_harness.exam_scoring import build_exam_score
from eth_harness.markdown_runs import (MARKDOWN_PROBLEM_SYSTEM, hydrate_markdown_run,
                                      retry_markdown_question, run_markdown,
                                      validate_markdown_run)
from eth_harness.storage import HarnessError
from eth_harness.structured_exams import prepare_grading
from test_question_solver import FakeClient, completed


def synthetic_exam(count=2, *, diagrams=False):
    lines = ["# Invented exam\n", "SHARED_DATA: use SI units.\n"]
    boundaries = []
    for number in range(1, count + 1):
        start = len(lines) + 1
        lines.extend([f"<!-- PDF page {number} -->\n", f"## Problem {number}\n",
                      f"GIVENS_{number}: body mass is {number} kg.\n",
                      f"(a) Calculate FIRST_{number}.\n", f"(b) Use (a) to calculate SECOND_{number}.\n"])
        if diagrams:
            lines.append(f"![invented](figures/problem_{number}.png)\n")
        boundaries.append({"problem": str(number), "start_line": start, "end_line": len(lines)})
    # A reference is deliberately present outside all selected question ranges.
    lines.append("SOLUTIONS_MUST_NOT_LEAK: official answer and scoring rubric.\n")
    return "".join(lines), {"questions": boundaries,
                             "context_ranges": [{"start_line": 1, "end_line": 2}],
                             "warnings": []}


def answer_response(problem="1", *, subparts=("a", "b"), answer="Invented calculated answer"):
    return {"answers": [{"id": problem + subpart, "problem": problem, "subproblem": subpart,
                         "answer": answer + " " + subpart, "selected_option": None}
                        for subpart in subparts]}


def image(number):
    raw = b"\x89PNG\r\n\x1a\n" + str(number).encode()
    return {"path": f"figures/problem_{number}.png", "sha256": hashlib.sha256(raw).hexdigest(),
            "mime_type": "image/png", "data_url": "data:image/png;base64," + base64.b64encode(raw).decode(),
            "id": f"invented_{number}", "source_page": number}


class RecordingStore(ExamStore):
    def __init__(self, *args):
        super().__init__(*args)
        self.snapshots = []

    def _write(self, record):
        if record.get("execution_mode") == "markdown_questions":
            validate_markdown_run(record)
        super()._write(record)
        self.snapshots.append(deepcopy(record))


class ProblemClient:
    model = "invented-solver"

    def __init__(self, responses=None, callback=None):
        self.responses = responses or {}
        self.callback = callback
        self.calls, self.active, self.maximum = [], 0, 0
        self.lock = threading.Lock()

    def complete(self, messages, max_tokens=None):
        content = messages[1]["content"]
        data = json.loads(content[0]["text"] if isinstance(content, list) else content)
        with self.lock:
            self.calls.append((deepcopy(messages), max_tokens))
            self.active += 1
            self.maximum = max(self.maximum, self.active)
        try:
            if self.callback:
                self.callback(data)
            response = self.responses.get(data["problem"], completed(answer_response(data["problem"])))
            if isinstance(response, Exception):
                raise response
            return response
        finally:
            with self.lock:
                self.active -= 1


class MarkdownRunTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = RecordingStore(self.root, self.root / "unused-extractor")
        self.record_counter = 0

    def record(self, markdown):
        identifier = "run_" + f"{int('1' * 32, 16) + self.record_counter:032x}"
        self.record_counter += 1
        return {"id": identifier, "exam_id": _exam_id("invented.md"),
                "exam_title": "Invented exam", "exam_filename": "invented.md",
                "exam_markdown": markdown, "exam_sha256": hashlib.sha256(markdown.encode()).hexdigest(),
                "created_at": "2026-01-01T00:00:00+00:00", "model": "invented-solver", "budget": None,
                "status": "running", "error": None, "raw_response": "", "answers": [],
                "usage": {"input_tokens": 0, "output_tokens": 0}, "latency_seconds": 0,
                "api_calls": 0, "finish_reason": None,
                "grading": {"revision": 0, "finalized": False, "items": [], "summary": _summary([], False)},
                "grade_history": []}

    def solve(self, count=2, *, responses=None, callback=None, diagrams=False, concurrency=4):
        markdown, metadata = synthetic_exam(count, diagrams=diagrams)
        splitter = FakeClient(completed(metadata))
        splitter.model = "invented-structuring-model"
        solver = ProblemClient(responses, callback)
        record = self.record(markdown)
        run_markdown(self.store, record, solver, splitter,
                     image_inventory=[image(n) for n in range(1, count + 1)] if diagrams else None,
                     concurrency=concurrency)
        return self.store.run(record["id"]), solver, splitter, metadata

    def test_exact_whole_problems_saved_before_solver_and_no_reference_material(self):
        checkpoints = []

        def callback(data):
            checkpoint = self.store.run("run_" + "1" * 32)
            checkpoints.append(checkpoint)
            self.assertEqual(checkpoint["status"], "running")
            self.assertEqual(checkpoint["question_preparation"]["status"], "ok")
            self.assertEqual(len(checkpoint["markdown_split"]["questions"]), 2)

        run, solver, splitter, metadata = self.solve(callback=callback, diagrams=True, concurrency=1)
        self.assertEqual((run["execution_mode"], run["source_mode"], run["status"]),
                         ("markdown_questions", "extracted", "ok"))
        self.assertEqual(len(splitter.calls), 1)
        self.assertEqual(run["structuring_model"], "invented-structuring-model")
        self.assertEqual(len(solver.calls), 2)
        self.assertEqual(len(checkpoints), 2)
        lines = run["exam_markdown"].splitlines(keepends=True)
        for index, (messages, budget) in enumerate(solver.calls):
            self.assertEqual(messages[0]["content"], MARKDOWN_PROBLEM_SYSTEM)
            self.assertIsNone(budget)
            data = json.loads(messages[1]["content"][0]["text"])
            bounds = metadata["questions"][index]
            self.assertEqual(set(data), {"question_id", "problem", "shared_context", "problem_markdown"})
            self.assertEqual(data["problem_markdown"], "".join(lines[bounds["start_line"] - 1:bounds["end_line"]]))
            self.assertIn("(a)", data["problem_markdown"])
            self.assertIn("(b) Use (a)", data["problem_markdown"])
            self.assertIn("SHARED_DATA", data["shared_context"])
            self.assertNotIn("SOLUTIONS_MUST_NOT_LEAK", repr(messages))
            self.assertNotIn("GIVENS_" + str(2 - index), repr(messages))
            self.assertNotIn("Invented calculated answer", repr(messages))
            self.assertEqual([part["image_url"]["url"] for part in messages[1]["content"] if part["type"] == "image_url"],
                             [image(index + 1)["data_url"]])
        self.assertEqual([item["id"] for item in run["answers"]],
                         ["md_1_q_1", "md_1_q_2", "md_2_q_1", "md_2_q_2"])
        self.assertEqual(run["api_calls"], 3)
        self.assertEqual(run["usage"], {"input_tokens": 60, "output_tokens": 30})

    def test_four_parallel_calls_and_source_order_with_out_of_order_snapshots(self):
        barrier = threading.Barrier(4)
        release_first = threading.Event()
        self.addCleanup(release_first.set)

        def callback(data):
            number = int(data["problem"])
            if number <= 4:
                barrier.wait(timeout=5)
            if number == 1:
                self.assertTrue(release_first.wait(timeout=5))
            elif number == 5:
                # The fifth starts after an earlier completion was saved.
                checkpoint = self.store.run("run_" + "1" * 32)
                self.assertNotIn("md_1", [item["question_id"] for item in checkpoint["markdown_results"]])
                self.assertTrue(checkpoint["markdown_results"])
                release_first.set()

        run, solver, _, _ = self.solve(6, callback=callback)
        self.assertEqual(solver.maximum, 4)
        self.assertEqual(run["solver_concurrency"], 4)
        self.assertEqual([item["question_id"] for item in run["markdown_results"]], [f"md_{n}" for n in range(1, 7)])
        self.assertEqual([item["problem"] for item in run["answers"]], [str(n) for n in range(1, 7) for _ in range(2)])
        self.assertTrue(any(snapshot["markdown_results"] and snapshot["markdown_results"][0]["question_id"] != "md_1"
                            for snapshot in self.store.snapshots))
        self.assertEqual(ExamStore(self.root, self.root / "unused-extractor").run(run["id"]), run)

    def test_subparts_remain_independently_gradable_with_full_original_context(self):
        run, _, _, _ = self.solve(diagrams=True)
        bundle = {"questions": run["solver_questions"], "solutions": None, "rubric": None}
        plan = prepare_grading(run, bundle)
        self.assertEqual(len(plan["cases"]), 4)
        self.assertEqual([case["question_id"] for case in plan["cases"]], [answer["id"] for answer in run["answers"]])
        for case in plan["cases"]:
            number = case["question_id"].split("_")[1]
            self.assertIn("GIVENS_" + number, case["question"])
            self.assertIn("SHARED_DATA", case["context"])
            self.assertIn("Assess only problem " + number + ", subpart ", case["question"])
            self.assertEqual(case["images"][0]["path"], f"figures/problem_{number}.png")
            self.assertNotIn("SOLUTIONS_MUST_NOT_LEAK", repr(case))
        self.assertTrue(all(item["solver_status"] == "ok" for item in plan["inventory"]))

    def test_later_official_question_ids_keep_solver_status_and_complete_weighted_score(self):
        run, _, _, _ = self.solve(count=1)
        questions = deepcopy(run["solver_questions"])
        for question, maximum in zip(questions["questions"], (2, 7)):
            question["question_id"] = "official_1" + question["subproblem"]
            question["max_points"] = maximum
        plan = prepare_grading(run, {"questions": questions})
        self.assertEqual([item["question_id"] for item in plan["inventory"]],
                         ["official_1a", "official_1b"])
        self.assertEqual([item["answer_id"] for item in plan["inventory"]],
                         ["md_1_q_1", "md_1_q_2"])
        self.assertTrue(all(item["solver_status"] == "ok" for item in plan["inventory"]))
        results = [{"question_id": case["question_id"], "mode": "solution", "status": "graded",
                    "verdict": "correct", "points": None, "max_points": None}
                   for case in plan["cases"]]
        score = build_exam_score(plan["inventory"], results)
        self.assertEqual(score["status"], "complete")
        self.assertEqual(score["policy"], "provided_points")
        self.assertEqual((score["points"], score["max_points"], score["percent"]), (9, 9, 100))

    def test_split_failure_saves_diagnostics_and_sends_no_solver_call(self):
        markdown, _ = synthetic_exam()
        record = self.record(markdown)
        solver = ProblemClient()
        splitter = FakeClient(Completion("not valid JSON", 7, 3, "stop"))
        run_markdown(self.store, record, solver, splitter)
        saved = self.store.run(record["id"])
        self.assertEqual(saved["status"], "failed")
        self.assertEqual(saved["question_preparation"]["raw_response"], "not valid JSON")
        self.assertEqual(saved["api_calls"], 1)
        self.assertEqual(solver.calls, [])
        self.assertIsNone(saved["markdown_split"])

    def test_failed_problem_preserves_others_and_retry_only_replaces_target(self):
        run, _, _, _ = self.solve(responses={"1": ClientError("Synthetic timeout. No retry was attempted.")})
        self.assertEqual(run["status"], "truncated")
        self.assertEqual(run["markdown_question_statuses"]["md_1_unanswered"], "failed")
        self.assertEqual(run["markdown_question_statuses"]["md_2_q_1"], "ok")
        for item in run["grading"]["items"]:
            item.update(points=0.5, max_points=1, notes="Keep this manual mark")
        old_results = deepcopy(run["markdown_results"][1:])
        old_marks = deepcopy(run["grading"]["items"])
        run.update(parent_id="run_" + "2" * 32, retried_part={"question_id": "md_1"}, status="running")
        retry = ProblemClient({"1": completed(answer_response("1", answer="Retried answer"))})
        retry_markdown_question(self.store, run, retry, question_id="md_1")
        self.assertEqual(len(retry.calls), 1)
        self.assertEqual(run["markdown_results"][1:], old_results)
        self.assertEqual([item for item in run["grading"]["items"] if item["id"].startswith("md_2_")], old_marks)
        self.assertTrue(all(item["points"] is None for item in run["grading"]["items"] if item["id"].startswith("md_1_")))
        self.assertEqual(run["status"], "ok")
        self.assertEqual(run["api_calls"], 3)
        self.assertEqual(self.store.run(run["id"]), run)

    def test_invalid_wrong_problem_or_duplicate_sublabel_outputs_keep_raw_responses(self):
        invalid = [completed({"answer": "Wrong envelope", "selected_option": None}),
                   completed(answer_response("9")), completed(answer_response("1", subparts=("a", "(a)"))),
                   Completion("not JSON", 20, 10, "stop")]
        for response in invalid:
            with self.subTest(raw=response.content):
                run, _, _, _ = self.solve(responses={"1": response}, concurrency=1)
                self.assertEqual(run["markdown_results"][0]["status"], "invalid_output")
                self.assertEqual(run["markdown_results"][0]["raw_response"], response.content)
                self.assertEqual(run["markdown_results"][0]["answers"], [])
                self.assertEqual(run["markdown_results"][1]["status"], "ok")
                self.assertEqual(run["status"], "truncated")

    def test_bare_arrays_and_normalized_problem_labels_are_accepted(self):
        payload = answer_response("Problem 01")["answers"]
        for index, item in enumerate(payload):
            item["id"] = "external_" + str(index)
        raw = "```json\n" + json.dumps(payload) + "\n```"
        run, _, _, _ = self.solve(responses={"1": Completion(raw, 20, 10, "stop")})
        self.assertEqual(run["status"], "ok")
        self.assertEqual(run["markdown_results"][0]["raw_response"], raw)
        self.assertTrue(all(answer["problem"] == "1" for answer in run["markdown_results"][0]["answers"]))

    def test_unicode_problem_labels_normalize_like_the_boundary_splitter(self):
        payload = answer_response()
        for item in payload["answers"]:
            item["problem"] = "Ｐｒｏｂｌｅｍ １"
        run, _, _, _ = self.solve(responses={"1": completed(payload)})
        self.assertEqual(run["status"], "ok")
        self.assertEqual([item["problem"] for item in run["markdown_results"][0]["answers"]], ["1", "1"])
        duplicate = answer_response("1", subparts=("a", "（ａ）"))
        for index, item in enumerate(duplicate["answers"]):
            item["id"] = "external_" + str(index)
        run, _, _, _ = self.solve(responses={"1": completed(duplicate)})
        self.assertEqual(run["markdown_results"][0]["status"], "invalid_output")

    def test_malformed_image_inventory_stops_before_models_or_a_running_snapshot(self):
        markdown, metadata = synthetic_exam()
        malformed = [{"path": "PRIVATE_DETAIL_MUST_NOT_LEAK"}, image(1)]
        for inventory in (malformed, [image(1), image(1)], "not an inventory list"):
            record = self.record(markdown)
            splitter, solver = FakeClient(completed(metadata)), ProblemClient()
            with self.assertRaises(HarnessError) as error:
                run_markdown(self.store, record, solver, splitter, image_inventory=inventory)
            self.assertNotIn("PRIVATE_DETAIL_MUST_NOT_LEAK", str(error.exception))
            self.assertEqual(splitter.calls, [])
            self.assertEqual(solver.calls, [])
            self.assertEqual(self.store.snapshots, [])

    def test_per_problem_image_preflight_failure_preserves_exact_split_and_blocks_retry(self):
        markdown, metadata = synthetic_exam(1, diagrams=True)
        lines = markdown.splitlines(keepends=True)
        extra = [f"![invented](figures/problem_{number}.png)\n" for number in range(2, 10)]
        lines[-1:-1] = extra
        metadata["questions"][0]["end_line"] += len(extra)
        markdown = "".join(lines)
        record = self.record(markdown)
        splitter, solver = FakeClient(completed(metadata)), ProblemClient()
        run_markdown(self.store, record, solver, splitter, image_inventory=[image(n) for n in range(1, 10)])
        saved = self.store.run(record["id"])
        self.assertEqual(saved["status"], "failed")
        self.assertEqual(solver.calls, [])
        self.assertEqual(len(splitter.calls), 1)
        self.assertIn("no solving requests", saved["markdown_preflight_error"])
        self.assertEqual(saved["markdown_results"], [])
        self.assertEqual(saved["markdown_split"]["questions"][0]["markdown"], "".join(lines[2:-1]))
        self.assertEqual(saved["api_calls"], 1)
        with self.assertRaises(HarnessError):
            retry_markdown_question(self.store, saved, solver, question_id="md_1")
        self.assertEqual(solver.calls, [])

    def test_truncated_but_parseable_answers_are_saved_and_not_marked_successful(self):
        run, _, _, _ = self.solve(responses={"1": completed(answer_response(), finish="length")})
        self.assertEqual(run["status"], "truncated")
        self.assertEqual(run["markdown_results"][0]["status"], "truncated")
        self.assertEqual(len(run["answers"]), 4)
        self.assertEqual(run["markdown_question_statuses"]["md_1_q_1"], "truncated")

    def test_unknown_usage_remains_unknown_and_no_default_token_budget(self):
        run, solver, _, _ = self.solve(responses={"1": completed(answer_response(), usage=(None, 4))})
        self.assertEqual(run["usage"], {"input_tokens": None, "output_tokens": 24})
        self.assertTrue(all(budget is None for _, budget in solver.calls))

    def test_snapshot_validation_rejects_tampered_split_answers_mappings_and_usage(self):
        run, _, _, _ = self.solve(diagrams=True)
        mutations = [lambda r: r["markdown_split"]["questions"][0].update(markdown="rewritten problem"),
                     lambda r: r["markdown_results"][0]["answers"][0].update(id="md_2_q_1"),
                     lambda r: r["markdown_results"].reverse(),
                     lambda r: r["markdown_answer_questions"].update(md_1_q_1="md_2"),
                     lambda r: r["markdown_question_statuses"].update(md_1_q_1="failed"),
                     lambda r: r["usage"].update(input_tokens=999),
                     lambda r: r.update(solver_concurrency=True),
                     lambda r: r["markdown_question_images"].update(md_1=r["markdown_question_images"]["md_2"])]
        for mutate in mutations:
            changed = deepcopy(run)
            mutate(changed)
            with self.assertRaises(HarnessError):
                validate_markdown_run(changed)

    def test_pixels_are_saved_once_and_subpart_images_rehydrate_without_source_access(self):
        run, _, _, _ = self.solve(diagrams=True)
        stored = json.loads(self.store._record_path(run["id"]).read_text())
        self.assertNotIn("question_images", stored)
        self.assertEqual(set(stored["markdown_question_images"]), {"md_1", "md_2"})
        self.assertEqual(hydrate_markdown_run(stored), run)

    def test_next_solver_reuses_exact_split_without_creating_structuring_client(self):
        original, _, _, _ = self.solve(diagrams=True)
        previous_bytes = self.store._record_path(original["id"]).read_bytes()
        second = self.record(original["exam_markdown"])
        second["model"] = "different-invented-solver"
        solver = ProblemClient({str(n): completed(answer_response(str(n), answer="Fresh model answer"))
                                for n in range(1, 3)})
        solver.model = second["model"]

        def forbidden_factory():
            self.fail("A cached split must not create a structuring client or inspect old runs.")

        progress = []
        run_markdown(self.store, second, solver, preparation_factory=forbidden_factory,
                     saved_preparation_factory=forbidden_factory,
                     image_inventory=[image(1), image(2)], progress=progress.append)
        saved = self.store.run(second["id"])
        self.assertEqual(saved["markdown_split"], original["markdown_split"])
        self.assertEqual(saved["structuring_model"], original["structuring_model"])
        self.assertEqual(saved["split_reused_from"], original["id"])
        self.assertEqual(saved["question_preparation"]["source"], "cached")
        self.assertEqual(saved["question_preparation"]["raw_response"], original["question_preparation"]["raw_response"])
        self.assertEqual(saved["question_preparation"]["api_calls"], 0)
        self.assertEqual(saved["question_preparation"]["usage"], {"input_tokens": 0, "output_tokens": 0})
        self.assertEqual((saved["api_calls"], saved["usage"]),
                         (2, {"input_tokens": 40, "output_tokens": 20}))
        self.assertEqual(self.store._record_path(original["id"]).read_bytes(), previous_bytes)
        self.assertEqual(len(solver.calls), 2)
        self.assertTrue(any("Reusing saved Markdown" in message for message in progress))
        for messages, _ in solver.calls:
            self.assertNotIn("Invented calculated answer", repr(messages))
            self.assertNotIn("SOLUTIONS_MUST_NOT_LEAK", repr(messages))
        self.assertTrue(all(item["points"] is None for item in saved["grading"]["items"]))

    def test_reuse_survives_store_restart_and_origin_run_deletion(self):
        original, _, _, _ = self.solve(count=1)
        self.store._record_path(original["id"]).unlink()
        restarted = RecordingStore(self.root, self.root / "unused-extractor")
        second = self.record(original["exam_markdown"])
        run_markdown(restarted, second, ProblemClient())
        self.assertEqual(restarted.run(second["id"])["status"], "ok")
        self.assertEqual(second["split_reused_from"], original["id"])
        self.assertEqual(second["api_calls"], 1)
        self.assertEqual(second["structuring_model"], original["structuring_model"])

    def test_changed_markdown_requires_a_new_split_and_lazy_factory(self):
        original, _, _, metadata = self.solve()
        markdown = original["exam_markdown"] + "\nNew invented appendix.\n"
        second = self.record(markdown)
        splitter = FakeClient(completed(metadata))
        splitter.model = "new-structuring-model"
        factory_calls = []

        def factory():
            factory_calls.append(True)
            return splitter

        run_markdown(self.store, second, ProblemClient(), preparation_factory=factory)
        self.assertEqual(factory_calls, [True])
        self.assertEqual(len(splitter.calls), 1)
        self.assertEqual(second["structuring_model"], "new-structuring-model")
        self.assertEqual(second["api_calls"], 3)
        self.assertNotIn("split_reused_from", second)

    def test_failed_split_is_not_reused_but_next_valid_split_is(self):
        markdown, metadata = synthetic_exam()
        first = self.record(markdown)
        broken = FakeClient(Completion("not JSON", 3, 2, "stop"))
        run_markdown(self.store, first, ProblemClient(), broken)
        first_bytes = self.store._record_path(first["id"]).read_bytes()
        second = self.record(markdown)
        splitter = FakeClient(completed(metadata))
        factory_calls = []

        def factory():
            factory_calls.append(True)
            return splitter

        run_markdown(self.store, second, ProblemClient(), preparation_factory=factory)
        third = self.record(markdown)
        run_markdown(self.store, third, ProblemClient(), preparation_factory=factory)
        self.assertEqual(factory_calls, [True])
        self.assertEqual(len(splitter.calls), 1)
        self.assertEqual(second["question_preparation"]["source"], "model")
        self.assertEqual(third["question_preparation"]["source"], "cached")
        self.assertEqual(third["split_reused_from"], second["id"])
        self.assertEqual(self.store._record_path(first["id"]).read_bytes(), first_bytes)

    def test_valid_legacy_run_can_seed_cache_without_a_structuring_client(self):
        original, _, _, _ = self.solve()
        for path in (self.root / "results" / "markdown_splits").glob("*.json"):
            path.unlink()
        saved_calls = []

        def legacy_preparation():
            saved_calls.append(True)
            return {"split": deepcopy(original["markdown_split"]),
                    "preparation": deepcopy(original["question_preparation"]),
                    "structuring_model": original["structuring_model"], "origin_run_id": original["id"]}

        second = self.record(original["exam_markdown"])
        run_markdown(self.store, second, ProblemClient(), saved_preparation_factory=legacy_preparation)
        third = self.record(original["exam_markdown"])
        run_markdown(self.store, third, ProblemClient(), saved_preparation_factory=legacy_preparation)
        self.assertEqual(saved_calls, [True])
        self.assertEqual(second["api_calls"], 2)
        self.assertEqual(second["split_reused_from"], original["id"])
        self.assertEqual(third["split_reused_from"], original["id"])

    def test_cached_run_reloads_current_diagrams_instead_of_original_pixels(self):
        original, _, _, _ = self.solve(count=1, diagrams=True)
        current = image(1)
        raw = b"\x89PNG\r\n\x1a\nNew invented pixels"
        current.update(sha256=hashlib.sha256(raw).hexdigest(),
                       data_url="data:image/png;base64," + base64.b64encode(raw).decode())
        second = self.record(original["exam_markdown"])
        solver = ProblemClient()
        run_markdown(self.store, second, solver, image_inventory=[current])
        self.assertEqual(second["markdown_question_images"]["md_1"][0]["data_url"], current["data_url"])
        self.assertNotEqual(second["markdown_question_images"], original["markdown_question_images"])
        payload_images = [part for part in solver.calls[0][0][1]["content"] if part["type"] == "image_url"]
        self.assertEqual(payload_images[0]["image_url"]["url"], current["data_url"])

    def test_cached_preparation_survives_individual_retry_and_parent_is_unchanged(self):
        original, _, _, _ = self.solve()
        second = self.record(original["exam_markdown"])
        run_markdown(self.store, second, ProblemClient({"1": ClientError("Invented failed request")}))
        before = self.store._record_path(second["id"]).read_bytes()
        retry = ProblemClient()
        retry_id = self.store.retry_run(second["id"], retry, question_id="md_1")
        child = self.store.run(retry_id)
        self.assertEqual(child["status"], "ok")
        self.assertEqual(child["question_preparation"]["source"], "cached")
        self.assertEqual(child["split_reused_from"], original["id"])
        self.assertEqual(child["api_calls"], 2)
        self.assertEqual(len(retry.calls), 1)
        self.assertEqual(child["markdown_results"][1], second["markdown_results"][1])
        self.assertEqual(self.store._record_path(second["id"]).read_bytes(), before)

    def test_cached_provenance_and_request_counters_are_validated(self):
        original, _, _, _ = self.solve()
        second = self.record(original["exam_markdown"])
        run_markdown(self.store, second, ProblemClient())
        mutations = [lambda r: r.pop("split_reused_from"),
                     lambda r: r.update(split_reused_from=r["id"]),
                     lambda r: r.update(split_reused_from="not-a-run"),
                     lambda r: r["question_preparation"].update(api_calls=1),
                     lambda r: r["question_preparation"]["usage"].update(input_tokens=1),
                     lambda r: r["question_preparation"].update(latency_seconds=1),
                     lambda r: r["question_preparation"].update(finish_reason="length"),
                     lambda r: r["question_preparation"].update(source="model")]
        for mutate in mutations:
            changed = deepcopy(second)
            mutate(changed)
            with self.assertRaises(HarnessError):
                validate_markdown_run(changed)


if __name__ == "__main__":
    unittest.main()
