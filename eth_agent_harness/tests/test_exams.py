"""Invented temporary exams only; no credentials, real outputs, or network."""
import copy
import json
import os
import re
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from eth_harness.answer_formatter import ANSWER_FORMATTER_SYSTEM, DEFAULT_FORMATTER_MODEL
from eth_harness.client import ClientError, Completion, EmptyAnswerError
from eth_harness.exams import ExamStore, EXAM_BASELINE_SYSTEM, parse_exam_answers
from eth_harness.markdown_runs import MARKDOWN_PROBLEM_SYSTEM
from eth_harness.markdown_splitter import MARKDOWN_SPLIT_SYSTEM
from eth_harness.inherited_planning import INHERITED_SYSTEM
from eth_harness.markdown_subquestions import MARKDOWN_SUBQUESTION_SYSTEM, MARKDOWN_NUMBERED_GROUP_SYSTEM, MARKDOWN_DIAGRAM_GROUP_SYSTEM, MARKDOWN_SEPARATED_DIAGRAM_GROUP_SYSTEM
from eth_harness.markdown_subquestion_runs import (MARKDOWN_SUBQUESTION_SOLVER_SYSTEM,
    MARKDOWN_NUMBERED_GROUP_SOLVER_SYSTEM, MARKDOWN_NUMBERED_GROUP_FREEFORM_SYSTEM)
from eth_harness.solver_inputs import (COMPACT_SUBQUESTION_SOLVER_SYSTEM,
    COMPACT_NUMBERED_GROUP_SOLVER_SYSTEM, COMPACT_NUMBERED_GROUP_FREEFORM_SYSTEM,
    CONCISE_SUBQUESTION_SOLVER_SYSTEM, CONCISE_NUMBERED_GROUP_SOLVER_SYSTEM,
    CONCISE_NUMBERED_GROUP_FREEFORM_SYSTEM)
from eth_harness.storage import HarnessError


ANSWERS = [
    {"id": "1a", "problem": "1", "subproblem": "a", "answer": "2 + 2 = 4.", "selected_option": None},
    {"id": "2", "problem": "2", "subproblem": "", "answer": "Option B: four.", "selected_option": "B"},
]
MARKDOWN = "<!-- PDF page 1 -->\n# Invented arithmetic\n1a: Calculate 2+2.\n2: Choose A:3 or B:4.\n"


def formatter_response(messages):
    payload = json.loads(messages[1]["content"])
    lines = payload["lines"]
    starts = [(line["text"].strip()[4:], line["line_number"]) for line in lines
              if line["text"].startswith("### ")]
    answers = []
    for expected in payload["expected_answers"]:
        match = next(((index, start) for index, (label, start) in enumerate(starts)
                      if label == (expected["subproblem"] or expected["problem"])), None)
        if match:
            index, start = match
            end = starts[index + 1][1] - 1 if index + 1 < len(starts) else len(lines)
            ranges = [{"start_line": start + 1, "end_line": end}]
        else:
            ranges = []
        answers.append({"id": expected["id"], "ranges": ranges})
    return Completion(json.dumps({"answers": answers}), 20, 10, "stop")


class FakeFormatter:
    model = DEFAULT_FORMATTER_MODEL

    def __init__(self):
        self.calls = []

    def complete(self, messages, max_tokens):
        if messages[0]["content"] != ANSWER_FORMATTER_SYSTEM:
            raise AssertionError("Formatter cannot solve or plan")
        self.calls.append((copy.deepcopy(messages), max_tokens))
        return formatter_response(messages)


def exam_clients(solver, structurer=None, formatter=None):
    """Use distinct role clients without coupling fixtures to construction order."""
    formatter = formatter or FakeFormatter()

    def make(root, role, **options):
        return {"solver": solver, "structuring": structurer or solver, "formatter": formatter}[role]
    return make


class FakeClient:
    def __init__(self, content=None, finish_reason="stop", error=None, model="synthetic-model", questions=None):
        self.model = model
        self.content = json.dumps({"answers": ANSWERS}) if content is None else content
        self.finish_reason = finish_reason
        self.error = error
        self.calls = []
        self.formatting_calls = []
        self.questions = questions or {"context": "# Invented arithmetic", "warnings": [], "questions": [
            {"question_id": "1a", "problem": "1", "subproblem": "a", "question": "Calculate 2+2.",
             "context": "", "choices": [], "source_pages": [1], "max_points": None},
            {"question_id": "2", "problem": "2", "subproblem": "", "question": "Choose the value of two plus two.",
             "context": "", "choices": [{"label": "A", "text": "3"}, {"label": "B", "text": "4"}],
             "source_pages": [1], "max_points": None},
        ]}

    def complete(self, messages, max_tokens):
        if messages[0]["content"] == ANSWER_FORMATTER_SYSTEM:
            self.formatting_calls.append((copy.deepcopy(messages), max_tokens))
            return formatter_response(messages)
        self.calls.append((copy.deepcopy(messages), max_tokens))
        if self.error:
            raise self.error
        system = messages[0]["content"]
        if system == MARKDOWN_SPLIT_SYSTEM:
            lines = json.loads(messages[1]["content"])["lines"]
            starts = []
            for line in lines:
                match = re.match(r"^\s*(?:\#{1,6}\s*)?(?:Problem|Question|Exercise)\s+([A-Za-z0-9]+)",
                                 line["text"], re.I)
                match = match or re.match(r"^\s*(\d+)[A-Za-z]?\s*[:.)]", line["text"])
                if match and (not starts or starts[-1][0] != match.group(1)):
                    starts.append((match.group(1), line["line_number"]))
            if not starts:
                starts = [(self.questions["questions"][0]["problem"], 1)]
            boundaries = [{"problem": problem, "start_line": start,
                           "end_line": starts[index + 1][1] - 1 if index + 1 < len(starts) else len(lines)}
                          for index, (problem, start) in enumerate(starts)]
            context = ([{"start_line": 1, "end_line": starts[0][1] - 1}]
                       if starts[0][1] > 1 else [])
            return Completion(json.dumps({"questions": boundaries, "context_ranges": context,
                                          "warnings": []}), 123, 45, "stop")
        if system == MARKDOWN_PROBLEM_SYSTEM:
            question = json.loads(messages[1]["content"])
            try:
                answers = json.loads(self.content)["answers"]
            except (ValueError, KeyError, TypeError):
                return Completion(self.content, 123, 45, self.finish_reason)
            matching = [answer for answer in answers if answer["problem"] == question["problem"]]
            return Completion(json.dumps({"answers": matching}), 123, 45, self.finish_reason)
        if system in (MARKDOWN_NUMBERED_GROUP_SYSTEM, MARKDOWN_DIAGRAM_GROUP_SYSTEM, MARKDOWN_SEPARATED_DIAGRAM_GROUP_SYSTEM, INHERITED_SYSTEM):
            payload = json.loads(messages[1]["content"])
            targets = []
            for parent in payload["problems"]:
                lines = [line for line in payload["lines"]
                         if parent["start_line"] <= line["line_number"] <= parent["end_line"]]
                pattern = r"^\s*(?:\#{1,6}\s*)?(" + re.escape(parent["problem"]) + r"\.\d+)(?=\s|[:)])"
                starts = [(match.group(1), line["line_number"]) for line in lines
                          if (match := re.match(pattern, line["text"]))]
                starts = starts or [("", parent["start_line"])]
                for index, (label, start) in enumerate(starts):
                    end = starts[index + 1][1] - 1 if index + 1 < len(starts) else parent["end_line"]
                    if label:
                        children = []
                        for line in lines:
                            match = re.match(r"^\s*(?:\(([a-z])\)|([a-z])[.)])", line["text"], re.I)
                            if start <= line["line_number"] <= end and match:
                                children.append(match.group(1) or match.group(2))
                    else:
                        children = [item["subproblem"] for item in self.questions["questions"]
                                    if item["problem"] == parent["problem"]]
                    targets.append({"parent_id": parent["id"], "subproblem": label,
                                    "start_line": start, "end_line": end,
                                    "context_ranges": ([{"start_line": parent["start_line"], "end_line": starts[0][1] - 1}]
                                                       if starts[0][1] > parent["start_line"] else []),
                                    "depends_on": [], "answer_labels": children or [""]})
            return Completion(json.dumps({"questions": targets, "warnings": []}), 123, 45, "stop")
        if system in (MARKDOWN_NUMBERED_GROUP_SOLVER_SYSTEM, MARKDOWN_NUMBERED_GROUP_FREEFORM_SYSTEM,
                      COMPACT_NUMBERED_GROUP_SOLVER_SYSTEM, COMPACT_NUMBERED_GROUP_FREEFORM_SYSTEM,
                      CONCISE_NUMBERED_GROUP_SOLVER_SYSTEM, CONCISE_NUMBERED_GROUP_FREEFORM_SYSTEM):
            content = messages[1]["content"]
            question = json.loads(content[0]["text"] if isinstance(content, list) else content)
            try:
                answers = json.loads(self.content)["answers"]
            except (ValueError, KeyError, TypeError):
                return Completion(self.content, 123, 45, self.finish_reason)
            matching = [answer for answer in answers if answer["problem"] == question["problem"]]
            if system in (MARKDOWN_NUMBERED_GROUP_FREEFORM_SYSTEM, COMPACT_NUMBERED_GROUP_FREEFORM_SYSTEM,
                          CONCISE_NUMBERED_GROUP_FREEFORM_SYSTEM):
                labels = [(question["subproblem"] + "".join("(" + part + ")" for part in label.split("/"))
                           if question["subproblem"] and label else question["subproblem"] or label)
                          for label in question["answer_labels"]]
                parts = []
                for label in labels:
                    match = next((answer for answer in matching if answer["subproblem"] == label), None)
                    match = match or (matching[0] if len(matching) == 1 else None)
                    if match:
                        parts.append("### " + (label or question["problem"]) + "\n" + match["answer"])
                return Completion("\n".join(parts), 123, 45, self.finish_reason)
            normalized = []
            for expected in question["expected_answers"]:
                match = next((answer for answer in matching if answer["subproblem"] == expected["subproblem"]), None)
                match = match or (matching[0] if len(matching) == 1 else None)
                if match:
                    normalized.append({**expected, "answer": match["answer"], "selected_option": match["selected_option"]})
            return Completion(json.dumps({"answers": normalized}), 123, 45, self.finish_reason)
        if system == MARKDOWN_SUBQUESTION_SYSTEM:
            payload = json.loads(messages[1]["content"])

            def label(value):
                return re.sub(r"[^a-z0-9]", "", re.sub(r"^(?:problem|question|exercise)\s*", "", value.strip(), flags=re.I).lower())

            targets = []
            for parent in payload["problems"]:
                matching = [question for question in self.questions["questions"]
                            if label(question["problem"]) == label(parent["problem"])]
                matching = matching or [{"subproblem": "", "question": ""}]
                lines = [line for line in payload["lines"]
                         if parent["start_line"] <= line["line_number"] <= parent["end_line"]]
                starts = []
                for index, question in enumerate(matching):
                    part = question["subproblem"]
                    pattern = (r"^\s*(?:\(\s*" + re.escape(part) + r"\s*\)|"
                               + re.escape(parent["problem"]) + re.escape(part) + r"\s*[:.)]|"
                               + re.escape(part) + r"\s*[.)])") if part else None
                    candidates = [line["line_number"] for line in lines
                                  if (pattern is not None and re.match(pattern, line["text"], re.I))
                                  or (question["question"] and question["question"] in line["text"])]
                    start = candidates[0] if candidates else parent["start_line"] + index
                    starts.append((part, start))
                starts.sort(key=lambda item: item[1])
                for index, (part, start) in enumerate(starts):
                    targets.append({"parent_id": parent["id"], "subproblem": part,
                                    "start_line": start,
                                    "end_line": starts[index + 1][1] - 1 if index + 1 < len(starts) else parent["end_line"],
                                    "context_ranges": ([{"start_line": parent["start_line"], "end_line": start - 1}]
                                                       if start > parent["start_line"] else []),
                                    "depends_on": []})
            return Completion(json.dumps({"questions": targets, "warnings": []}), 123, 45, "stop")
        if system.startswith("Structure an exam transcription; do not solve or grade it."):
            return Completion(json.dumps(self.questions), 123, 45, "stop")
        if system.startswith("Solve only the supplied question or subproblem.") or system in (
                MARKDOWN_SUBQUESTION_SOLVER_SYSTEM, COMPACT_SUBQUESTION_SOLVER_SYSTEM,
                CONCISE_SUBQUESTION_SOLVER_SYSTEM):
            question = json.loads(messages[1]["content"])
            try:
                answers = json.loads(self.content)["answers"]
            except (ValueError, KeyError, TypeError):
                return Completion(self.content, 123, 45, self.finish_reason)
            matching = [answer for answer in answers if answer["id"] == question["question_id"] or (
                answer["problem"], answer["subproblem"]) == (question["problem"], question["subproblem"])]
            answer = matching[0] if matching else {"answer": "", "selected_option": None}
            return Completion(json.dumps({"answer": answer["answer"], "selected_option": answer["selected_option"]}),
                              123, 45, self.finish_reason)
        return Completion(self.content, 123, 45, self.finish_reason)


class ExamStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name).resolve()
        self.root = self.base / "eth_agent_harness"
        self.root.mkdir()
        self.output = self.base / "pdf_text_extractor" / "output"
        self.output.mkdir(parents=True)
        self.source = self.output / "invented_exam.paddle.md"
        self.source.write_text(MARKDOWN)
        self.store = ExamStore(self.root)
        self.exam_id = self.store.catalog()[0]["id"]

    def start(self, client=None):
        client = client or FakeClient()
        run_id = self.store.run_exam(self.exam_id, client, 4096)
        return self.store.run(run_id), client

    def grades(self, record, *, finalized=False, points=1):
        items = copy.deepcopy(record["grading"]["items"])
        for item in items:
            item["points"] = points
        return {"revision": record["grading"]["revision"], "finalized": finalized, "items": items}

    def test_catalog_metadata_and_no_exam_read(self):
        with patch("eth_harness.exams._read_text", side_effect=AssertionError("catalog read source")):
            catalog = self.store.catalog()
        self.assertEqual(len(catalog), 1)
        self.assertEqual(catalog[0]["title"], "invented exam")
        self.assertEqual(catalog[0]["filename"], self.source.name)
        self.assertTrue(catalog[0]["available"])
        self.assertEqual(catalog[0]["run_count"], 0)

    def test_catalog_is_flat_and_ignores_hidden_pdf_and_symlinks(self):
        (self.output / ".hidden.md").write_text("hidden")
        (self.output / "exam.pdf").write_bytes(b"not a PDF")
        (self.output / "nested").mkdir()
        (self.output / "nested" / "not-catalogued.md").write_text("nested")
        (self.output / "linked.md").symlink_to(self.source)
        self.assertEqual(len(self.store.catalog()), 1)

    def test_missing_output_and_results_are_not_created_by_catalog(self):
        missing = ExamStore(self.base / "another-component", self.base / "absent-output")
        self.assertEqual(missing.catalog(), [])
        self.assertFalse(missing.area.exists())

    def test_extract_warnings_and_page_count(self):
        self.source.write_text(MARKDOWN + "\n<!-- PDF page 2 -->\n"
                               "[FIGURE OMITTED: consult original PDF.]\n"
                               "[NO TEXT EXTRACTED ON THIS PAGE: check the original PDF.]")
        exam = self.store.exam(self.exam_id)
        self.assertEqual(exam["page_count"], 2)
        self.assertEqual(exam["figures_omitted"], 1)
        self.assertEqual(len(exam["warnings"]), 2)

    def test_whole_exam_exactly_one_request_without_grades_or_paths(self):
        record, client = self.start()
        self.assertEqual(len(client.calls), 1)
        messages, budget = client.calls[0]
        self.assertEqual(budget, 4096)
        self.assertEqual(messages, [{"role": "system", "content": EXAM_BASELINE_SYSTEM},
                                    {"role": "user", "content": MARKDOWN}])
        self.assertNotIn(str(self.base), json.dumps(messages))
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["api_calls"], 1)
        self.assertEqual(record["answers"], ANSWERS)
        self.assertEqual(record["usage"], {"input_tokens": 123, "output_tokens": 45})
        self.assertEqual(record["grading"]["revision"], 0)
        self.assertIsNone(record["grading"]["summary"]["percent"])

    def test_private_env_and_references_are_never_read(self):
        # All these are invented sentinels in this test's temporary directory.
        (self.root / ".env").write_text("PRIVATE_SENTINEL")
        private = self.root / "private"
        private.mkdir()
        (private / "references.json").write_text("REFERENCE_SENTINEL")
        with patch("eth_harness.storage.load_env", side_effect=AssertionError("credential access")):
            record, client = self.start()
        self.assertNotIn("SENTINEL", json.dumps(client.calls))
        self.assertNotIn("SENTINEL", json.dumps(record))

    def test_external_images_are_only_text_and_never_fetched(self):
        text = MARKDOWN + "![image](https://invalid.example/x.png)\n![secret](../../.env)"
        self.source.write_text(text)
        with patch("socket.socket", side_effect=AssertionError("network fetch")):
            record, client = self.start()
        self.assertEqual(client.calls[0][0][1]["content"], text)
        self.assertEqual(record["exam_markdown"], text)

    def test_saved_history_restart_change_and_missing_source(self):
        original, _ = self.start()
        original_hash = original["exam_sha256"]
        self.source.write_text(MARKDOWN + "\n3: Calculate 3+3.")
        new_store = ExamStore(self.root)
        exam = new_store.exam(self.exam_id)
        self.assertNotEqual(exam["sha256"], original_hash)
        self.assertEqual(exam["runs"][0]["exam_sha256"], original_hash)
        self.assertEqual(new_store.run(original["id"])["exam_markdown"], MARKDOWN)
        self.source.unlink()
        self.assertFalse(new_store.catalog()[0]["available"])
        missing = new_store.exam(self.exam_id)
        self.assertFalse(missing["available"])
        self.assertEqual(missing["markdown"], MARKDOWN)
        self.assertEqual(len(missing["runs"]), 1)
        client = FakeClient()
        with self.assertRaises(HarnessError):
            new_store.run_exam(self.exam_id, client, 4096)
        self.assertFalse(client.calls)

    def test_rerun_does_not_send_previous_answers_or_manual_notes(self):
        record, _ = self.start()
        payload = self.grades(record)
        payload["items"][0]["notes"] = "PRIVATE_MARKING_NOTE"
        self.store.save_grades(record["id"], payload)
        _, client = self.start(FakeClient(model="different-synthetic-model"))
        self.assertNotIn("PRIVATE_MARKING_NOTE", json.dumps(client.calls))
        self.assertEqual(len(client.calls[0][0]), 2)
        self.assertEqual(self.store.catalog()[0]["run_count"], 2)
        models = {run["model"] for run in self.store.exam(self.exam_id)["runs"]}
        self.assertEqual(models, {"synthetic-model", "different-synthetic-model"})

    def test_invalid_output_preserved_and_manually_gradable(self):
        record, _ = self.start(FakeClient(content="Plain text: answer 1a is 4; option B."))
        self.assertEqual(record["status"], "invalid_output")
        self.assertTrue(record["raw_response"].startswith("Plain text"))
        self.assertEqual(record["answers"], [])
        saved = self.store.save_grades(record["id"], {"revision": 0, "finalized": True,
            "items": [{"id": "1a", "problem": "1", "subproblem": "a", "points": 1,
                       "max_points": 2, "notes": "Marked from full output"}]})
        self.assertEqual(saved["grading"]["summary"]["percent"], 50)

    def test_truncated_output_preserved(self):
        record, _ = self.start(FakeClient(content='{"answers":[', finish_reason="length"))
        self.assertEqual(record["status"], "truncated")
        self.assertEqual(record["raw_response"], '{"answers":[')
        self.assertEqual(record["usage"]["output_tokens"], 45)

    def test_truncated_but_parseable_output_retains_answers(self):
        record, _ = self.start(FakeClient(finish_reason="length"))
        self.assertEqual(record["status"], "truncated")
        self.assertEqual(record["answers"], ANSWERS)

    def test_failed_request_saves_sanitized_failure_without_retry(self):
        record, client = self.start(FakeClient(error=RuntimeError("AUTH PRIVATE RESPONSE BODY")))
        self.assertEqual(record["status"], "failed")
        self.assertNotIn("AUTH", json.dumps(record))
        self.assertEqual(len(client.calls), 1)
        self.assertIsNone(record["usage"]["input_tokens"])

    def test_safe_client_diagnostic_is_preserved_without_retry(self):
        message = "The Swiss AI connection timed out. Try again later. No retry was attempted."
        record, client = self.start(FakeClient(error=ClientError(message)))
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["error"], message)
        self.assertEqual(len(client.calls), 1)

    def test_empty_truncated_response_keeps_usage_and_never_becomes_an_answer(self):
        error = EmptyAnswerError(finish_reason="length", input_tokens=123, output_tokens=4096,
                                 reasoning_present=True, reasoning_tokens=4096)
        record, client = self.start(FakeClient(error=error))
        self.assertEqual(record["status"], "truncated")
        self.assertEqual(record["finish_reason"], "length")
        self.assertEqual(record["usage"], {"input_tokens": 123, "output_tokens": 4096})
        self.assertEqual(record["response_diagnostics"], {"reasoning_present": True,
                         "reasoning_tokens": 4096, "final_answer_present": False})
        self.assertEqual(record["answers"], [])
        self.assertEqual(record["raw_response"], "")
        self.assertIsNone(record["grading"]["summary"]["percent"])
        self.assertEqual(len(client.calls), 1)

    def test_reasoning_only_stop_is_failed_not_truncated(self):
        error = EmptyAnswerError(finish_reason="stop", input_tokens=None, output_tokens=37,
                                 reasoning_present=True)
        record, _ = self.start(FakeClient(error=error))
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["finish_reason"], "stop")
        self.assertEqual(record["usage"]["output_tokens"], 37)
        self.assertIn("reasoning without a final answer", record["error"])

    def test_reasoning_effort_is_preserved_in_history_and_default_is_compatible(self):
        client = FakeClient(model="CSCS-Inference/zai-org/GLM-5.3")
        client.reasoning_effort = "low"
        record, _ = self.start(client)
        self.assertEqual(record["reasoning_effort"], "low")
        self.assertEqual(self.store.exam(self.exam_id)["runs"][0]["reasoning_effort"], "low")
        record.pop("reasoning_effort")
        self.store._write(record)
        self.assertIsNone(self.store.exam(self.exam_id)["runs"][0]["reasoning_effort"])

    def test_pending_run_persists_before_network_call(self):
        owner = self

        class InspectClient(FakeClient):
            def complete(self, messages, max_tokens):
                history = owner.store.exam(owner.exam_id)["runs"]
                owner.assertEqual(len(history), 1)
                owner.assertEqual(history[0]["status"], "running")
                with owner.assertRaises(HarnessError):
                    owner.store.save_grades(history[0]["id"], {"revision": 0, "finalized": False, "items": []})
                return super().complete(messages, max_tokens)

        self.start(InspectClient())

    def test_partial_grading_has_no_exam_percentage(self):
        record, _ = self.start()
        payload = self.grades(record)
        payload["items"][1]["points"] = None
        saved = self.store.save_grades(record["id"], payload)
        summary = saved["grading"]["summary"]
        self.assertEqual(summary["graded_count"], 1)
        self.assertFalse(summary["complete"])
        self.assertIsNone(summary["percent"])
        self.assertEqual(summary["graded_percent"], 100)
        payload["revision"] = 1
        payload["finalized"] = True
        with self.assertRaises(HarnessError):
            self.store.save_grades(record["id"], payload)

    def test_fully_graded_draft_requires_explicit_finalization(self):
        record, _ = self.start()
        draft = self.store.save_grades(record["id"], self.grades(record))
        self.assertTrue(draft["grading"]["summary"]["complete"])
        self.assertIsNone(draft["grading"]["summary"]["percent"])
        final = self.store.save_grades(record["id"], self.grades(draft, finalized=True))
        self.assertEqual(final["grading"]["summary"]["percent"], 100)
        self.assertEqual(final["grading"]["revision"], 2)
        self.assertEqual(len(final["grade_history"]), 2)
        self.assertEqual(final["grade_history"][0]["grading"]["revision"], 0)
        self.assertEqual(final["grade_history"][1]["grading"]["revision"], 1)
        self.assertEqual(self.store.catalog()[0]["latest_score"], 100)

    def test_add_missing_part_and_weighted_total(self):
        record, client = self.start()
        payload = self.grades(record, finalized=True)
        payload["items"][0].update(points=7, max_points=10)
        payload["items"][1].update(points=12, max_points=20)
        payload["items"].append({"id": "3", "problem": "3", "subproblem": "",
                                 "points": 0, "max_points": 10, "notes": "Model omitted this problem"})
        saved = self.store.save_grades(record["id"], payload)
        self.assertEqual(saved["grading"]["summary"]["percent"], 47.5)
        self.assertEqual(saved["grading"]["summary"]["max_points"], 40)
        self.assertEqual(saved["answers"], ANSWERS)
        self.assertEqual(len(client.calls), 1)

    def test_cannot_drop_existing_answer_or_change_its_labels(self):
        record, _ = self.start()
        dropped = self.grades(record)
        dropped["items"].pop()
        with self.assertRaises(HarnessError):
            self.store.save_grades(record["id"], dropped)
        relabelled = self.grades(record)
        relabelled["items"][0]["problem"] = "another"
        with self.assertRaises(HarnessError):
            self.store.save_grades(record["id"], relabelled)

    def test_stale_revision_rejected_without_overwrite(self):
        record, _ = self.start()
        payload = self.grades(record)
        self.store.save_grades(record["id"], payload)
        with self.assertRaisesRegex(HarnessError, "another tab"):
            ExamStore(self.root).save_grades(record["id"], payload)
        self.assertEqual(self.store.run(record["id"])["grading"]["revision"], 1)

    def test_parallel_saves_from_two_stores_preserve_revision(self):
        record, _ = self.start()
        payload = self.grades(record)
        statuses = []
        barrier = threading.Barrier(2)

        def save():
            barrier.wait()
            try:
                ExamStore(self.root).save_grades(record["id"], copy.deepcopy(payload))
                statuses.append("saved")
            except HarnessError:
                statuses.append("conflict")

        workers = [threading.Thread(target=save) for _ in range(2)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=10)
            self.assertFalse(worker.is_alive())
        self.assertCountEqual(statuses, ["saved", "conflict"])

    def test_grade_types_and_bounds(self):
        record, _ = self.start()
        for field, value in [("points", -1), ("points", 2), ("points", float("nan")),
                             ("points", True), ("max_points", 0), ("max_points", float("inf")),
                             ("max_points", True), ("notes", 12), ("notes", "x" * 4001),
                             ("id", "../escape")]:
            with self.subTest(field=field, value=str(value)[:20]):
                payload = self.grades(record)
                payload["items"][0][field] = value
                with self.assertRaises(HarnessError):
                    self.store.save_grades(record["id"], payload)
        payload = self.grades(record)
        payload["items"].append(copy.deepcopy(payload["items"][0]))
        with self.assertRaises(HarnessError):
            self.store.save_grades(record["id"], payload)

    def test_budget_validation_before_request(self):
        client = FakeClient()
        for budget in [True, False, 0, -1, 511, 4096.0, 512.5, "65536"]:
            with self.assertRaises(HarnessError):
                self.store.run_exam(self.exam_id, client, budget)
        self.assertFalse(client.calls)

    def test_large_output_budgets_pass_through_once_and_reopen_in_history(self):
        for budget in (65536, 1_000_001):
            with self.subTest(budget=budget):
                client = FakeClient()
                identifier = self.store.run_exam(self.exam_id, client, budget)
                self.assertEqual(len(client.calls), 1)
                self.assertEqual(client.calls[0][1], budget)
                reopened = ExamStore(self.root, self.output)
                self.assertEqual(reopened.run(identifier)["budget"], budget)
                self.assertEqual(reopened.run(identifier)["status"], "ok")
                summaries = reopened.exam(self.exam_id)["runs"]
                self.assertEqual(next(run for run in summaries if run["id"] == identifier)["budget"], budget)

    def test_run_and_exam_path_traversal_rejected(self):
        for invalid in ["../.env", "/etc/passwd", "https://invalid.example", "run_" + "0" * 31, None]:
            with self.subTest(invalid=invalid):
                with self.assertRaises(HarnessError):
                    self.store.run(invalid)
                with self.assertRaises(HarnessError):
                    self.store.exam(invalid)

    def test_output_directory_symlink_rejected(self):
        link = self.base / "linked-output"
        link.symlink_to(self.output, target_is_directory=True)
        with self.assertRaises(HarnessError):
            ExamStore(self.root, link).catalog()

    def test_output_parent_symlink_rejected(self):
        link = self.base / "linked-parent"
        link.symlink_to(self.output.parent, target_is_directory=True)
        with self.assertRaises(HarnessError):
            ExamStore(self.root, link / "output").catalog()

    def test_results_parent_symlink_rejected_without_write(self):
        elsewhere = self.base / "elsewhere"
        elsewhere.mkdir()
        (self.root / "results").symlink_to(elsewhere, target_is_directory=True)
        client = FakeClient()
        with self.assertRaises(HarnessError):
            self.store.run_exam(self.exam_id, client, 4096)
        self.assertFalse(client.calls)
        self.assertFalse(list(elsewhere.iterdir()))

    def test_run_file_symlink_rejected(self):
        record, _ = self.start()
        path = self.store.area / (record["id"] + ".json")
        duplicate = self.base / "external.json"
        path.rename(duplicate)
        path.symlink_to(duplicate)
        with self.assertRaises(HarnessError):
            self.store.run(record["id"])

    def test_source_size_and_empty_rejected_before_request(self):
        with patch("eth_harness.exams.MAX_EXAM_BYTES", 8):
            with self.assertRaises(HarnessError):
                self.start()
        self.source.write_text(" \n ")
        with self.assertRaises(HarnessError):
            self.start()

    def test_results_private_permissions(self):
        record, _ = self.start()
        self.store.save_grades(record["id"], self.grades(record))
        saved_path = self.store.area / (record["id"] + ".json")
        self.assertEqual(saved_path.stat().st_mode & 0o777, 0o600)
        self.assertEqual((self.store.area / ".grading.lock").stat().st_mode & 0o777, 0o600)
        self.assertFalse(list(self.store.area.glob("*.tmp")))

    def test_model_text_is_data_not_storage_path(self):
        model = "../../invented<script>alert('example')</script>"
        record, _ = self.start(FakeClient(model=model))
        self.assertEqual(record["model"], model)
        self.assertRegex(record["id"], r"^run_[0-9a-f]{32}$")

    def test_corrupted_run_is_preserved_without_hiding_other_history(self):
        record, _ = self.start()
        broken, _ = self.start()
        path = self.store.area / (broken["id"] + ".json")
        path.write_text('{"incomplete":')
        catalog = self.store.catalog()
        self.assertEqual(catalog[0]["run_count"], 1)
        self.assertTrue(catalog[0]["warnings"])
        self.assertTrue(self.store.history_warnings)
        self.assertEqual(path.read_text(), '{"incomplete":')
        exam = self.store.exam(self.exam_id)
        self.assertEqual(exam["runs"][0]["id"], record["id"])
        self.assertTrue(exam["warnings"])
        with self.assertRaisesRegex(HarnessError, "damaged"):
            self.store.run(broken["id"])
        path.unlink()
        self.store.catalog()
        self.assertEqual(self.store.history_warnings, [])

    def test_exam_navigation_reuses_history_during_running_checkpoints(self):
        previous, _ = self.start()
        owner = self

        class InspectClient(FakeClient):
            def complete(self, messages, max_tokens):
                load_run = owner.store.run
                with patch.object(owner.store, "run", wraps=load_run) as read_run:
                    history = owner.store.exam(owner.exam_id)["runs"]
                    running = next(item for item in history if item["status"] == "running")
                    owner.assertIn(previous["id"], {item["id"] for item in history})
                    owner.assertEqual(read_run.call_count, 1)
                    owner.store.exam(owner.exam_id)
                    owner.assertEqual(read_run.call_count, 1)

                    # Simulate an atomic save while the solver is still active.
                    owner.store._write(load_run(running["id"]))
                    read_run.reset_mock()
                    owner.store.exam(owner.exam_id)
                    read_run.assert_called_once_with(running["id"], _dependencies={running["id"]})
                return super().complete(messages, max_tokens)

        self.store.catalog()
        completed, _ = self.start(InspectClient())
        self.assertEqual(completed["status"], "ok")
        history = self.store.exam(self.exam_id)["runs"]
        self.assertEqual({item["id"]: item["status"] for item in history},
                         {previous["id"]: previous["status"], completed["id"]: completed["status"]})

    def test_corrupted_totals_and_snapshot_detected(self):
        record, _ = self.start()
        original = self.store.save_grades(record["id"], self.grades(record, finalized=True))
        path = self.store.area / (record["id"] + ".json")
        for field, value in [("summary", {"percent": 999}), ("revision", 99),
                             ("finalized", "yes"), ("items", None)]:
            with self.subTest(field=field):
                edited = copy.deepcopy(original)
                edited["grading"][field] = value
                path.write_text(json.dumps(edited))
                with self.assertRaises(HarnessError):
                    self.store.run(record["id"])
        edited = copy.deepcopy(original)
        edited["exam_markdown"] += "Changed snapshot"
        path.write_text(json.dumps(edited))
        with self.assertRaises(HarnessError):
            self.store.run(record["id"])

    def test_reopen_final_grade_restores_draft_percentage_rules(self):
        record, _ = self.start()
        final = self.store.save_grades(record["id"], self.grades(record, finalized=True))
        draft = self.grades(final, finalized=False)
        draft["items"][1]["points"] = None
        reopened = self.store.save_grades(record["id"], draft)
        self.assertIsNone(reopened["grading"]["summary"]["percent"])
        self.assertEqual(reopened["grade_history"][1]["grading"]["summary"]["percent"], 100)
        self.assertIsNone(self.store.catalog()[0]["latest_score"])

    def test_unknown_grading_fields_cannot_change_candidate_answer(self):
        record, _ = self.start()
        payload = self.grades(record)
        payload["answers"] = []
        with self.assertRaises(HarnessError):
            self.store.save_grades(record["id"], payload)
        payload = self.grades(record)
        payload["items"][0]["answer"] = "Changed answer"
        with self.assertRaises(HarnessError):
            self.store.save_grades(record["id"], payload)
        self.assertEqual(self.store.run(record["id"])["answers"], ANSWERS)


class ExamAnswerParsingTests(unittest.TestCase):
    def test_bare_arrays_are_accepted_without_changing_answer_content(self):
        payload = json.dumps(ANSWERS, ensure_ascii=False)
        for content in (payload, "```json\n" + payload + "\n```", "```\n" + payload + "\n```"):
            with self.subTest(content=content[:20]):
                self.assertEqual(parse_exam_answers(content), ANSWERS)

    def test_json_fences_accepted(self):
        payload = json.dumps({"answers": ANSWERS})
        self.assertEqual(parse_exam_answers("```json\n" + payload + "\n```"), ANSWERS)

    def test_duplicate_ids_keys_empty_and_bad_types_rejected(self):
        samples = ["{}", '{"answers":[]}', '{"answers":[],"answers":[]}',
                   json.dumps({"answers": ANSWERS + [ANSWERS[0]]}),
                   "[]", "[null]", json.dumps(ANSWERS + [ANSWERS[0]]),
                   json.dumps(ANSWERS[0])]
        for field, value in [("answer", ""), ("answer", None), ("id", "../bad"),
                             ("problem", 1), ("selected_option", 1), ("subproblem", None)]:
            answers = copy.deepcopy(ANSWERS)
            answers[0][field] = value
            samples.append(json.dumps({"answers": answers}))
            samples.append(json.dumps(answers))
        for payload in samples:
            with self.subTest(payload=payload[:40]):
                with self.assertRaises(HarnessError):
                    parse_exam_answers(payload)


if __name__ == "__main__":
    unittest.main()
