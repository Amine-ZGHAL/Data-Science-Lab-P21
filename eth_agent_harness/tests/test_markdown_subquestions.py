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
from eth_harness.markdown_subquestions import (DIAGRAM_POLICY, SEPARATED_DIAGRAM_POLICY,
                                              MARKDOWN_SUBQUESTION_SYSTEM, MARKDOWN_NUMBERED_GROUP_SYSTEM,
                                              POLICY, NUMBERED_POLICY, MarkdownSubquestionStore,
                                              materialize_metadata, metadata_from_plan, prepare_subquestions,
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

    def test_inherited_whole_problem_restores_full_bounds_and_replays_without_a_call(self):
        from eth_harness.markdown_subquestions import INHERITED_DIAGRAM_POLICY
        md = ("> Figure description: Cover logo.\n"
              "Problem 1\nGiven n = 2.\n(a) Count.\n(b) Compare.\n"
              "> Figure description: Two squares.\n")
        split = split_markdown(Client({"questions": [{"problem": "1", "start_line": 2, "end_line": 6}],
                                       "context_ranges": [], "warnings": []}), md)[0]
        raw = {"questions": [{"parent_id": "md_1", "subproblem": "", "answer_labels": ["a", "b"],
                              "start_line": 4, "end_line": 5, "context_ranges": [], "depends_on": []}],
               "warnings": [], "figure_exceptions": [{"figure_line": 6, "parent_id": "md_1",
                                                        "subproblems": [], "evidence_line": 3}]}
        client = Client(raw)
        def prepare(run):
            return prepare_subquestions(self.root, md, split, client_factory=lambda: client,
                                        origin_run_id=run, policy=INHERITED_DIAGRAM_POLICY)["plan"]
        plan = prepare(RUN_A)
        target, = plan["questions"]
        self.assertEqual((target["start_line"], target["end_line"]), (2, 6))
        self.assertIn("Given n = 2.\n(a) Count.\n(b) Compare.", target["markdown"])
        self.assertEqual(target["answer_labels"], ["a", "b"])
        self.assertEqual(target["diagram_refs"], ["diagram_6_6"])
        self.assertEqual(plan["diagram_coverage"]["outside_refs"], ["diagram_1_1"])
        self.assertEqual(plan["diagram_coverage"]["status"], "complete")
        self.assertEqual(plan["figure_exceptions"], [])
        self.assertTrue(plan["warnings"])
        self.assertEqual(prepare(RUN_B), plan)
        self.assertEqual(len(client.calls), 1)

    def test_scoped_figure_and_givens_follow_every_target_of_only_the_named_parents(self):
        markdown = ("Use SI units.\n<!-- PDF page 1 -->\n1.1 Count.\n1.2 Sum.\n"
                    "2.1 Compare.\n3.1 Subtract.\n<!-- PDF page 2 -->\nUse n = 7.\n"
                    "> Figure description: A square.\n")
        boundaries = {"questions": [{"problem": "1", "start_line": 2, "end_line": 4},
                                    {"problem": "2", "start_line": 5, "end_line": 5},
                                    {"problem": "3", "start_line": 6, "end_line": 6}],
                      "context_ranges": [{"start_line": 1, "end_line": 1, "applies_to": []},
                                         {"start_line": 7, "end_line": 9, "applies_to": ["1", "3"]}],
                      "warnings": []}
        split = split_markdown(Client(boundaries), markdown)[0]
        ref = "diagram_9_9"
        # Deliberately assign the figure only to the unrelated parent.
        raw = {"questions": [
            {"parent_id": "md_" + label[0], "subproblem": label, "answer_labels": [""],
             "start_line": line, "end_line": line, "context_ranges": [], "depends_on": [],
             "diagram_refs": [ref] if label == "2.1" else []}
            for line, label in enumerate(("1.1", "1.2", "2.1", "3.1"), 3)], "warnings": []}
        for policy in (DIAGRAM_POLICY, SEPARATED_DIAGRAM_POLICY):
            with self.subTest(policy=policy):
                plan = materialize_metadata(markdown, split, raw, policy=policy)
                self.assertEqual(plan.get("shared_context", split["context"]), "Use SI units.\n")
                self.assertEqual(plan["diagram_descriptions"][0]["parent_ids"], ["md_1", "md_3"])
                self.assertEqual(plan["diagram_coverage"]["status"], "complete")
                for question in plan["questions"]:
                    scoped = question["problem"] in ("1", "3")
                    self.assertEqual("Use n = 7." in question["context"], scoped)
                    self.assertEqual(question["diagram_refs"], [ref] if scoped else [])
                    self.assertEqual(question["source_pages"], [1, 2] if scoped else [1])
                self.assertEqual(validate_plan(markdown, split, plan), plan)
                plan["questions"][0]["diagram_refs"] = []
                with self.assertRaises(HarnessError):
                    validate_plan(markdown, split, plan)

    def test_v3_scoped_text_cannot_reintroduce_excluded_solutions(self):
        markdown = ("Count.\nUse n = 7.\n## Solution\nEXCLUDED_BODY\n"
                    "> Figure description: EXCLUDED_FIGURE\n")
        boundaries = {"questions": [{"problem": "1", "start_line": 1, "end_line": 1}],
                      "context_ranges": [{"start_line": 2, "end_line": 5, "applies_to": ["1"]}],
                      "warnings": []}
        split = split_markdown(Client(boundaries), markdown)[0]
        raw = {"questions": [{"parent_id": "md_1", "subproblem": "", "answer_labels": [""],
                              "start_line": 1, "end_line": 1, "context_ranges": [],
                              "depends_on": [], "diagram_refs": []}], "warnings": []}
        plan = materialize_metadata(markdown, split, raw, policy=SEPARATED_DIAGRAM_POLICY)
        self.assertEqual(plan["shared_context"], "")
        self.assertIn("Use n = 7.", plan["questions"][0]["context"])
        self.assertNotIn("EXCLUDED_", json.dumps(plan))
        self.assertEqual(plan["diagram_coverage"]["excluded_count"], 1)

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


NUMBERED_LINES = [
    "# Invented grouped exam\n", "Use SI units.\n", "<!-- PDF page 1 -->\n",
    "## Problem 1\n", "A block has mass m.\n", "![Block](figures/block.png)\n",
    "### 1.1 Initial calculation\n", "(a) Find the first quantities.\n",
    "(i) Compute 2 + 3.\n", "(ii) Compute 2 + 4.\n", "(b) Compute 4 + 5.\n",
    "<!-- PDF page 2 -->\n", "### 1.2 Continued calculation\n",
    "Use the result from 1.1(b).\n", "(a) Double that result.\n", "(b) Triple it.\n",
    "### 1.3 Independent calculation\n", "Compute 9 - 4.\n",
    "## Problem 2\n", "(a) Compute 6 + 7.\n", "(b) Compute 8 + 9.\n",
    "PRIVATE_EXCLUDED_GROUP_SOLUTION_SENTINEL\n"]
NUMBERED_MARKDOWN = "".join(NUMBERED_LINES)


def numbered_split():
    value = {"questions": [{"problem": "Problem 1", "start_line": 4, "end_line": 18},
                            {"problem": "2", "start_line": 19, "end_line": 21}],
             "context_ranges": [{"start_line": 1, "end_line": 2}], "warnings": []}
    return split_markdown(Client(value), NUMBERED_MARKDOWN)[0]


def numbered_metadata():
    return {"questions": [
        {"parent_id": "md_1", "subproblem": "1.1", "answer_labels": ["a/i", "a/ii", "b"],
         "start_line": 7, "end_line": 11, "context_ranges": [{"start_line": 4, "end_line": 6}], "depends_on": []},
        {"parent_id": "md_1", "subproblem": "1.2", "answer_labels": ["a", "b"],
         "start_line": 12, "end_line": 16, "context_ranges": [{"start_line": 4, "end_line": 11}], "depends_on": ["1.1"]},
        {"parent_id": "md_1", "subproblem": "1.3", "answer_labels": [""],
         "start_line": 17, "end_line": 18, "context_ranges": [{"start_line": 4, "end_line": 6}], "depends_on": []},
        {"parent_id": "md_2", "subproblem": "", "answer_labels": ["a", "b"],
         "start_line": 19, "end_line": 21, "context_ranges": [], "depends_on": []}], "warnings": []}


class MarkdownNumberedGroupTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.split = numbered_split()

    def prepare(self, value=None, *, run=RUN_A, factory=None, policy=NUMBERED_POLICY):
        client = Client(numbered_metadata() if value is None else value)
        return prepare_subquestions(self.root, NUMBERED_MARKDOWN, self.split,
                                    client_factory=factory or (lambda: client), origin_run_id=run, policy=policy)

    def test_numbered_children_are_targets_and_every_nested_part_stays_in_exact_source_slice(self):
        client = Client(numbered_metadata())
        result = self.prepare(factory=lambda: client)
        plan = result["plan"]
        self.assertEqual(plan["policy"], NUMBERED_POLICY)
        self.assertEqual([item["subproblem"] for item in plan["questions"]], ["1.1", "1.2", "1.3", ""])
        first, second, third, fallback = plan["questions"]
        self.assertEqual(first["markdown"], "".join(NUMBERED_LINES[6:11]))
        self.assertEqual(first["answer_labels"], ["a/i", "a/ii", "b"])
        self.assertEqual(first["context"], "".join(NUMBERED_LINES[3:6]))
        self.assertEqual(second["depends_on"], [first["id"]])
        self.assertEqual(second["source_pages"], [1, 2])
        self.assertEqual(third["answer_labels"], [""])
        self.assertEqual(fallback["markdown"], "".join(NUMBERED_LINES[18:21]))
        self.assertEqual(fallback["answer_labels"], ["a", "b"])
        self.assertEqual(validate_plan(NUMBERED_MARKDOWN, self.split, plan), plan)
        self.assertEqual(metadata_from_plan(plan), numbered_metadata())
        self.assertEqual(len(client.calls), 1)
        messages, token_limit = client.calls[0]
        self.assertIsNone(token_limit)
        self.assertEqual(messages[0]["content"], MARKDOWN_NUMBERED_GROUP_SYSTEM)
        self.assertNotIn("PRIVATE_EXCLUDED_GROUP_SOLUTION_SENTINEL", json.dumps(messages))
        self.assertNotIn("Use SI units", json.dumps(messages))

    def test_lettered_deeper_numeric_and_wrong_parent_request_labels_are_rejected(self):
        for label in ("a", "1.1(a)", "1.1.1", "2.1", "1", "1.0", "1.1\n", None):
            with self.subTest(label=label):
                value = numbered_metadata()
                value["questions"][0]["subproblem"] = label
                result = self.prepare(value)
                self.assertIsNone(result["plan"])
                self.assertEqual(result["preparation"]["status"], "invalid_output")

    def test_answer_labels_are_unique_terminal_paths_and_unlabelled_slot_stands_alone(self):
        for labels in ([], ["a", "(A)"], ["a/i", "(A)/(I)"], ["a/i", "a(i)"], ["a", "a/i"],
                       ["a/i", "a"], ["", "a"], ["a//i"], ["a\n"], [1], "a"):
            with self.subTest(labels=labels):
                value = numbered_metadata()
                value["questions"][0]["answer_labels"] = labels
                self.assertIsNone(self.prepare(value)["plan"])
        value = numbered_metadata()
        value["questions"][0]["answer_labels"] = ["a/i", "ai", "b"]
        self.assertIsNotNone(self.prepare(value)["plan"])

    def test_composed_answer_labels_fit_grading_format(self):
        oversized = numbered_metadata()
        oversized["questions"][0]["answer_labels"] = ["a" * 78]
        self.assertIsNone(self.prepare(oversized)["plan"])

    def test_grouped_schema_requires_answer_inventory_and_rejects_rewritten_source(self):
        value = numbered_metadata()
        del value["questions"][0]["answer_labels"]
        self.assertIsNone(self.prepare(value)["plan"])
        plan = self.prepare()["plan"]
        for field, altered in (("markdown", "Rewritten source"), ("context", "Rewritten givens"),
                               ("source_pages", [99]), ("answer_labels", ["a", "a"]),
                               ("subproblem", "1.1.1")):
            with self.subTest(field=field):
                changed = deepcopy(plan)
                changed["questions"][0][field] = altered
                with self.assertRaises(HarnessError):
                    validate_plan(NUMBERED_MARKDOWN, self.split, changed)

    def test_unlabelled_fallback_must_keep_complete_whole_parent(self):
        for changes in ({"start_line": 20}, {"end_line": 20}):
            value = numbered_metadata()
            value["questions"][-1].update(changes)
            self.assertIsNone(self.prepare(value)["plan"])

    def test_dependencies_are_previous_numbered_groups_not_their_answer_labels(self):
        for dependencies in (["a"], ["1.1(a)"], ["1.1.1"], ["1.3"], ["2.1"], ["1.1", "1.1"]):
            with self.subTest(dependencies=dependencies):
                value = numbered_metadata()
                value["questions"][1]["depends_on"] = dependencies
                self.assertIsNone(self.prepare(value)["plan"])

    def test_legacy_and_numbered_caches_are_distinct_and_both_remain_reusable(self):
        legacy = numbered_metadata()
        for item in legacy["questions"]:
            del item["answer_labels"]
        legacy_result = self.prepare(legacy, policy=POLICY)
        grouped_result = self.prepare()
        self.assertEqual(legacy_result["plan"]["policy"], POLICY)
        self.assertEqual(grouped_result["plan"]["policy"], NUMBERED_POLICY)
        self.assertEqual(len(list((self.root / "results" / "markdown_subquestions").glob("*.json"))), 2)
        factory = Mock(side_effect=AssertionError("Cached policies must not call a model"))
        for policy, original in ((POLICY, legacy_result), (NUMBERED_POLICY, grouped_result)):
            with self.subTest(policy=policy):
                reused = self.prepare(run=RUN_B, factory=factory, policy=policy)
                self.assertEqual(reused["plan"], original["plan"])
                self.assertEqual(reused["origin_run_id"], RUN_A)
                self.assertEqual(reused["preparation"]["source"], "cached")
                self.assertEqual(reused["preparation"]["api_calls"], 0)
        factory.assert_not_called()

    def test_grouped_cache_rejects_a_legacy_plan_even_if_outer_policy_was_changed(self):
        legacy = numbered_metadata()
        for item in legacy["questions"]:
            del item["answer_labels"]
        self.prepare(legacy, policy=POLICY)
        expected = self.prepare()
        files = list((self.root / "results" / "markdown_subquestions").glob("*.json"))
        entries = {json.loads(path.read_text())["policy"]: (path, json.loads(path.read_text())) for path in files}
        replaced = deepcopy(entries[POLICY][1])
        replaced["policy"] = NUMBERED_POLICY
        entries[NUMBERED_POLICY][0].write_text(json.dumps(replaced))
        repaired = self.prepare()
        self.assertEqual(repaired["preparation"]["source"], "model")
        self.assertEqual(repaired["plan"], expected["plan"])

    def test_unknown_policy_fails_before_any_client_is_created(self):
        factory = Mock(side_effect=AssertionError("Unknown policy must not call a model"))
        with self.assertRaises(HarnessError):
            self.prepare(factory=factory, policy="unknown")
        with self.assertRaises(HarnessError):
            MarkdownSubquestionStore(self.root, policy="unknown")
        with self.assertRaises(HarnessError):
            materialize_metadata(NUMBERED_MARKDOWN, self.split, numbered_metadata(), policy="unknown")
        factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
