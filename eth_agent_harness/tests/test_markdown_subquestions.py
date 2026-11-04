"""Invented source-only planner/cache tests; no files outside temporary roots."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import os
from pathlib import Path
import stat
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock

from eth_harness.client import ClientError, Completion
from eth_harness.markdown_splitter import split_markdown
from eth_harness.markdown_subquestions import (MARKDOWN_SUBQUESTION_SYSTEM, POLICY,
                                              metadata_from_plan, prepare_subquestions,
                                              validate_plan)
from eth_harness.question_solver import PREPARATION_FIELDS, validate_request_record
from eth_harness.storage import HarnessError


LINES = ["# Invented exam\r\n", "Use SI units.\r\n", "<!-- PDF page 1 -->\r\n",
         "## Problem 1\r\n", "A block has mass m.\r\n", "![Block](figures/block.png)\r\n",
         "(a) Compute 2 + 3.\r\n", "<!-- PDF page 2 -->\r\n",
         "(b) Double the result from (a).\r\n", "(c) Independently compute 9 - 4.\r\n",
         "## Problem 2\r\n", "Compute 6 + 7.\r\n", "PRIVATE_EXCLUDED_SOLUTION_SENTINEL\r\n"]
MARKDOWN = "".join(LINES)
RUN_A, RUN_B = "run_" + "a" * 32, "run_" + "b" * 32


def metadata():
    return {"questions": [
        {"parent_id": "md_1", "subproblem": "a", "start_line": 7, "end_line": 7,
         "context_ranges": [{"start_line": 4, "end_line": 6}], "depends_on": []},
        {"parent_id": "md_1", "subproblem": "b", "start_line": 8, "end_line": 9,
         "context_ranges": [{"start_line": 4, "end_line": 7}], "depends_on": ["(A)"]},
        {"parent_id": "md_1", "subproblem": "c", "start_line": 10, "end_line": 10,
         "context_ranges": [{"start_line": 4, "end_line": 6}], "depends_on": []},
        {"parent_id": "md_2", "subproblem": "", "start_line": 11, "end_line": 12,
         "context_ranges": [], "depends_on": []}], "warnings": []}


class Client:
    model = "invented/structurer"

    def __init__(self, value=None, *, finish="stop"):
        self.value, self.finish, self.calls = metadata() if value is None else value, finish, []

    def complete(self, messages, max_tokens=None):
        self.calls.append((deepcopy(messages), max_tokens))
        if isinstance(self.value, Exception):
            raise self.value
        return Completion(self.value if isinstance(self.value, str) else json.dumps(self.value), 70, 25, self.finish)


def whole_split(markdown=MARKDOWN, *, altered=False):
    boundaries = {"questions": [{"problem": "1", "start_line": 4, "end_line": 10},
                                {"problem": "2", "start_line": 11, "end_line": 12}],
                  "context_ranges": [{"start_line": 1, "end_line": 2}], "warnings": []}
    if altered:
        boundaries["warnings"] = ["Review altered whole-problem boundaries."]
    return split_markdown(Client(boundaries), markdown)[0]


class MarkdownSubquestionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.split = whole_split()

    def prepare(self, client=None, *, markdown=MARKDOWN, split=None, run=RUN_A):
        client = client or Client()
        return prepare_subquestions(self.root, markdown, self.split if split is None else split,
                                    client_factory=lambda: client, origin_run_id=run)

    def test_one_numbered_source_only_request_materializes_exact_subparts_and_dependencies(self):
        client = Client()
        original = deepcopy(self.split)
        result = self.prepare(client)
        self.assertEqual(len(client.calls), 1)
        messages, budget = client.calls[0]
        self.assertIsNone(budget)
        self.assertEqual(messages[0]["content"], MARKDOWN_SUBQUESTION_SYSTEM)
        payload = json.loads(messages[1]["content"])
        self.assertEqual(payload["problems"], [{key: item[key] for key in ("id", "problem", "start_line", "end_line")}
                                               for item in self.split["questions"]])
        self.assertEqual(payload["lines"][0], {"line_number": 4, "text": LINES[3]})
        self.assertNotIn("PRIVATE_EXCLUDED_SOLUTION_SENTINEL", json.dumps(messages))
        self.assertNotIn("Use SI units", json.dumps(messages))
        plan = result["plan"]
        self.assertEqual(plan["policy"], POLICY)
        self.assertEqual([item["id"] for item in plan["questions"]], ["md_1_q_1", "md_1_q_2", "md_1_q_3", "md_2_q_1"])
        self.assertEqual(plan["questions"][0]["markdown"], LINES[6])
        self.assertEqual(plan["questions"][1]["markdown"], "".join(LINES[7:9]))
        self.assertEqual(plan["questions"][1]["context"], "".join(LINES[3:7]))
        self.assertEqual(plan["questions"][1]["depends_on"], ["md_1_q_1"])
        self.assertEqual(plan["questions"][2]["depends_on"], [])
        self.assertEqual(plan["questions"][1]["source_pages"], [1, 2])
        self.assertEqual(plan["questions"][3]["subproblem"], "")
        self.assertEqual(validate_plan(MARKDOWN, self.split, plan), plan)
        self.assertEqual(set(result["preparation"]), PREPARATION_FIELDS)
        validate_request_record(result["preparation"], fields=PREPARATION_FIELDS)
        self.assertEqual(self.split, original)

    def test_plain_and_fenced_metadata_round_trip_with_canonical_dependency_labels(self):
        raw = "```json\n" + json.dumps(metadata()) + "\n```"
        result = self.prepare(Client(raw))
        normalized = metadata_from_plan(result["plan"])
        self.assertEqual(normalized["questions"][1]["depends_on"], ["a"])
        self.assertEqual(result["plan"]["questions"][1]["depends_on"], ["md_1_q_1"])

    def test_forward_missing_self_duplicate_and_cross_parent_dependencies_are_rejected(self):
        for target, dependencies in ((0, ["b"]), (0, ["a"]), (1, ["missing"]), (1, ["a", "(A)"]), (3, ["a"])):
            with self.subTest(target=target, dependencies=dependencies):
                value = metadata()
                value["questions"][target]["depends_on"] = dependencies
                result = self.prepare(Client(value))
                self.assertIsNone(result["plan"])
                self.assertEqual(result["preparation"]["status"], "invalid_output")
                self.assertFalse(list((self.root / "results" / "markdown_subquestions").glob("*.json")))

    def test_invalid_target_boundaries_parent_membership_labels_and_schema_are_rejected(self):
        changes = [lambda value: value["questions"][0].update(start_line=True),
                   lambda value: value["questions"][0].update(start_line=2),
                   lambda value: value["questions"][1].update(start_line=7),
                   lambda value: value["questions"][0].update(end_line=11),
                   lambda value: value["questions"][0].update(parent_id="unknown"),
                   lambda value: value["questions"][1].update(subproblem="(A)"),
                   lambda value: value["questions"][1].update(subproblem=""),
                   lambda value: value["questions"][0].update(answer="PRIVATE_MODEL_SENTINEL"),
                   lambda value: value.update(answers=[]),
                   lambda value: value["questions"].pop(),
                   lambda value: value.update(questions=[])]
        for change in changes:
            with self.subTest(change=change):
                value = metadata()
                change(value)
                result = self.prepare(Client(value))
                self.assertIsNone(result["plan"])
                self.assertEqual(result["preparation"]["status"], "invalid_output")
                self.assertNotIn("PRIVATE_MODEL_SENTINEL", result["preparation"]["error"])

    def test_context_cannot_include_later_questions_other_parents_or_overlap_target(self):
        for ranges in ([{"start_line": 9, "end_line": 10}], [{"start_line": 1, "end_line": 2}],
                       [{"start_line": 4, "end_line": 7}], [{"start_line": 4, "end_line": 6}, {"start_line": 5, "end_line": 6}]):
            with self.subTest(ranges=ranges):
                value = metadata()
                value["questions"][0]["context_ranges"] = ranges
                self.assertIsNone(self.prepare(Client(value))["plan"])

    def test_saved_text_context_pages_identifiers_and_dependency_tampering_are_rejected(self):
        original = self.prepare()["plan"]
        for field, value in (("markdown", "Rewritten question"), ("context", "Invented context"),
                             ("source_pages", [True]), ("id", "changed"), ("problem", "99"),
                             ("depends_on", ["md_2_q_1"])):
            with self.subTest(field=field):
                plan = deepcopy(original)
                plan["questions"][0][field] = value
                with self.assertRaises(HarnessError):
                    validate_plan(MARKDOWN, self.split, plan)

    def test_transport_format_and_truncated_failures_have_no_retry_and_are_not_cached(self):
        for client in (Client(ClientError("Invented provider failure")), Client("not JSON"), Client(finish="length")):
            with self.subTest(client=client):
                result = self.prepare(client)
                self.assertIsNone(result["plan"])
                self.assertEqual(len(client.calls), 1)
                self.assertFalse(list((self.root / "results" / "markdown_subquestions").glob("*.json")))

    def test_reuse_across_models_and_runs_is_lazy_and_records_zero_usage(self):
        original = self.prepare()
        factory = Mock(side_effect=AssertionError("A cached plan must not create a model client"))
        reused = prepare_subquestions(self.root, MARKDOWN, self.split, client_factory=factory, origin_run_id=RUN_B)
        factory.assert_not_called()
        self.assertEqual(reused["plan"], original["plan"])
        self.assertEqual(reused["origin_run_id"], RUN_A)
        self.assertEqual(reused["preparation"]["source"], "cached")
        self.assertEqual(reused["preparation"]["usage"], {"input_tokens": 0, "output_tokens": 0})
        self.assertEqual(reused["preparation"]["api_calls"], 0)
        self.assertEqual(reused["preparation"]["latency_seconds"], 0)

    def test_source_and_whole_split_changes_have_distinct_cache_keys(self):
        self.prepare()
        changed = MARKDOWN.replace("2 + 3", "2 + 4")
        self.assertEqual(self.prepare(markdown=changed, split=whole_split(changed))["preparation"]["source"], "model")
        self.assertEqual(self.prepare(split=whole_split(altered=True))["preparation"]["source"], "model")
        self.assertEqual(len(list((self.root / "results" / "markdown_subquestions").glob("*.json"))), 3)

    def test_concurrent_runs_share_one_planning_request(self):
        barrier, calls = threading.Barrier(2), []

        def run(identifier):
            barrier.wait(timeout=5)

            def factory():
                calls.append(identifier)
                time.sleep(0.05)
                return Client()

            return prepare_subquestions(self.root, MARKDOWN, self.split, client_factory=factory, origin_run_id=identifier)

        with ThreadPoolExecutor(max_workers=2) as executor:
            values = [future.result(timeout=10) for future in [executor.submit(run, identifier) for identifier in (RUN_A, RUN_B)]]
        self.assertEqual(len(calls), 1)
        self.assertEqual(sorted(value["preparation"]["source"] for value in values), ["cached", "model"])
        self.assertEqual(values[0]["plan"], values[1]["plan"])

    def test_tampered_or_corrupt_cache_regenerates_without_losing_raw_request_provenance(self):
        original = self.prepare()
        path = next((self.root / "results" / "markdown_subquestions").glob("*.json"))
        stored = json.loads(path.read_text())
        for mutate in (lambda value: value["plan"]["questions"][0].update(markdown="Changed"),
                       lambda value: value.update(policy="obsolete"),
                       lambda value: value.update(split_sha256="0" * 64),
                       lambda value: value.update(created_at="bad time"),
                       lambda value: value["preparation"].update(raw_response='{"answers":[]}')):
            value = deepcopy(stored)
            mutate(value)
            path.write_text(json.dumps(value))
            result = self.prepare()
            self.assertEqual(result["preparation"]["source"], "model")
            self.assertEqual(result["plan"], original["plan"])
        path.write_bytes(b"\xff")
        self.assertEqual(self.prepare()["preparation"]["source"], "model")

    def test_private_atomic_files_and_path_symlink_rejection(self):
        self.prepare()
        area = self.root / "results" / "markdown_subquestions"
        self.assertEqual(stat.S_IMODE(area.stat().st_mode), 0o700)
        for path in area.iterdir():
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertFalse(list(area.glob("*.tmp")))
        with tempfile.TemporaryDirectory() as outside:
            separate = self.root / "other"
            separate.mkdir()
            (separate / "results").symlink_to(outside, target_is_directory=True)
            with self.assertRaises(HarnessError):
                prepare_subquestions(separate, MARKDOWN, self.split, client_factory=Client, origin_run_id=RUN_A)

    def test_cache_hardlinks_are_rejected_before_read_or_replacement(self):
        self.prepare()
        path = next((self.root / "results" / "markdown_subquestions").glob("*.json"))
        os.link(path, self.root / "invented-hardlink")
        with self.assertRaises(HarnessError):
            self.prepare()

    def test_invalid_source_or_run_fails_before_client_creation(self):
        factory = Mock(side_effect=AssertionError("Invalid data must not reach model factory"))
        for run, markdown in (("unsafe", MARKDOWN), (RUN_A, ""), (RUN_A, "different source")):
            with self.subTest(run=run, markdown=markdown[:10]):
                with self.assertRaises(HarnessError):
                    prepare_subquestions(self.root, markdown, self.split, client_factory=factory, origin_run_id=run)
        factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
