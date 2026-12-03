"""Preparation recovery uses invented sources and fake model responses only."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from eth_harness.client import ClientError, Completion
from eth_harness.markdown_subquestion_runs import run_subquestions
from eth_harness.preparation_diagnostics import preparation_status
from eth_harness.preparation_recovery import validate_preparation_ancestry, validate_unfinished_preparation
from eth_harness.python_exam import DEFAULT_SETTINGS, make_python_exam_client
from eth_harness.python_solver import PYTHON_SOLVER_POLICY
from eth_harness.storage import HarnessError
from test_markdown_numbered_group_runs import NumberedStructurer, numbered_exam
import test_markdown_subquestion_runs as synthetic_runs
from test_answer_selection_integration import CONFIG, Judge, Solver
from test_python_exam import Formatter, Solver as PythonSolver, Tool


class PreparationRecoveryTests(unittest.TestCase):
    setUp = synthetic_runs.MarkdownSubquestionRunTests.setUp
    record = synthetic_runs.MarkdownSubquestionRunTests.record

    def failed(self, phase="question_split", http=502, *, python=False, selection=False):
        markdown, whole, targets = numbered_exam(1)
        self.preparation_fixture = getattr(self, "preparation_fixture", 0) + 1
        markdown += f"\nINVENTED_PREPARATION_FIXTURE_{self.preparation_fixture}\n"
        record = self.record(markdown); record["model"] = Solver.model
        solver = PythonSolver() if python else Solver()
        solver.temperature = .7
        if python:
            record.update(solver_pipeline="qwen_python", python_policy=PYTHON_SOLVER_POLICY,
                          python_settings=dict(DEFAULT_SETTINGS), python_counts={
                              key: 0 for key in ("model_calls", "http_attempts", "python_calls", "python_failures")})
            client = make_python_exam_client(solver, Tool())
        else:
            client = solver
        if selection:
            record.update(answer_selection=deepcopy(CONFIG), answer_selection_results={})
        self.store.output_dir.mkdir(parents=True, exist_ok=True)
        (self.store.output_dir / "invented.md").write_text(markdown)
        structurer = NumberedStructurer(whole, targets)
        original = structurer.complete
        def complete(messages, max_tokens=None):
            from eth_harness.markdown_splitter import MARKDOWN_SPLIT_SYSTEM
            if phase == "question_split" or messages[0]["content"] != MARKDOWN_SPLIT_SYSTEM:
                if http is None:
                    return Completion("invalid invented metadata", 2, 1, "stop")
                raise ClientError(f"API request failed (HTTP {http}); no retry was attempted.")
            return original(messages, max_tokens)
        structurer.complete = complete
        run_subquestions(self.store, record, client, structurer, numbered_groups=True,
                         formatter_client=Formatter(), judge_client=Judge() if selection else None)
        self.assertEqual(len(solver.calls), 0)
        return self.store.run(record["id"]), whole, targets

    def retry(self, parent, whole, targets, *, formatter=None):
        python = parent.get("solver_pipeline") == "qwen_python"
        structurer, solver = NumberedStructurer(whole, targets), PythonSolver() if python else Solver()
        solver.temperature = .7
        client = make_python_exam_client(solver, Tool()) if python else solver
        identifier = self.store.retry_preparation(parent["id"], client,
            preparation_factory=lambda: structurer, formatter_factory=lambda: formatter or Formatter(),
            judge_factory=Judge if parent.get("answer_selection") else None)
        return self.store.run(identifier), structurer, solver

    def test_retry_frozen_source_and_preserve_parent(self):
        parent, whole, targets = self.failed()
        saved = deepcopy(parent)
        child, preparation, solver = self.retry(parent, whole, targets)
        self.assertEqual("ok", child["status"])
        self.assertEqual(parent["id"], child["preparation_parent_id"])
        self.assertEqual(saved, self.store.run(parent["id"]))
        self.assertEqual(2, len(preparation.calls))
        self.assertEqual(4, len(solver.calls))

    def test_reuse_valid_coarse_split_without_request_or_cache_dependency(self):
        parent, whole, targets = self.failed("subquestion_plan", http=None)
        with patch("eth_harness.markdown_split_store.MarkdownSplitStore.resolve", side_effect=AssertionError("must use saved split")):
            child, preparation, _ = self.retry(parent, whole, targets)
        self.assertEqual(parent["markdown_split"], child["markdown_split"])
        self.assertEqual(1, len(preparation.calls))
        self.assertEqual(0, child["question_preparation"]["api_calls"])
        self.assertEqual("cached", child["question_preparation"]["source"])

    def test_pristine_interrupted_child_retains_parent_split_and_can_continue_as_sibling(self):
        from eth_harness.markdown_subquestions import DIAGRAM_POLICY
        parent, whole, targets = self.failed("subquestion_plan", http=None, python=True, selection=True)
        parent["requested_subquestion_policy"] = DIAGRAM_POLICY
        parent["preparation_image_inventory"] = []
        self.store._write(parent)
        parent = self.store.run(parent["id"])
        before = self.store._record_path(parent["id"]).read_bytes()

        class Interrupted(BaseException):
            pass

        class WaitingStructurer:
            model = NumberedStructurer.model
            def complete(self, messages, max_tokens=None):
                raise Interrupted()

        transport = PythonSolver()
        transport.temperature = .7
        with self.assertRaises(Interrupted):
            self.store.retry_preparation(parent["id"], make_python_exam_client(transport, Tool()),
                preparation_factory=WaitingStructurer, formatter_factory=Formatter, judge_factory=Judge)
        pending = self.store.run(self.store.snapshots[-1]["id"])
        pending_bytes = self.store._record_path(pending["id"]).read_bytes()
        self.assertEqual(pending["status"], "running")
        self.assertIsNone(pending["markdown_split"])
        self.assertIsNone(pending["question_preparation"])
        validate_unfinished_preparation(parent, pending)
        self.assertFalse(preparation_status(pending)["retryable"])
        with self.assertRaises(HarnessError):
            self.store.retryable_preparation(pending["id"])
        with patch("eth_harness.markdown_split_store.MarkdownSplitStore.resolve", side_effect=AssertionError("reuse parent split")):
            sibling, preparation, _ = self.retry(parent, whole, targets)
        self.assertEqual(sibling["status"], "ok")
        self.assertEqual(sibling["preparation_parent_id"], parent["id"])
        self.assertEqual(sibling["requested_subquestion_policy"], DIAGRAM_POLICY)
        self.assertEqual(sibling["markdown_split"], parent["markdown_split"])
        self.assertEqual(len(preparation.calls), 1)
        self.assertEqual(self.store._record_path(parent["id"]).read_bytes(), before)
        self.assertEqual(self.store._record_path(pending["id"]).read_bytes(), pending_bytes)

        for field, value in (("api_calls", 1), ("latency_seconds", 1), ("usage", {"input_tokens": 1, "output_tokens": 0}),
                             ("subquestion_preparation", {"status": "failed"}),
                             ("question_preparation", parent["question_preparation"]),
                             ("markdown_split", parent["markdown_split"]),
                             ("answers", [{"id": "invented"}]), ("markdown_results", [{"question_id": "invented"}]),
                             ("answer_selection_results", {"invented": {}}),
                             ("subquestion_plan", {"questions": []}),
                             ("preparation_image_inventory", [{"changed": True}]),
                             ("requested_subquestion_policy", "markdown-numbered-groups-v1")):
            with self.subTest(field=field), self.assertRaises(HarnessError):
                validate_unfinished_preparation(parent, {**deepcopy(pending), field: value})
        excluded = deepcopy(parent)
        excluded["subquestion_preparation"]["status"] = "failed"
        excluded["subquestion_preparation"]["error"] = "API request failed (HTTP 504); no retry was attempted."
        with self.assertRaises(HarnessError):
            validate_unfinished_preparation(excluded, pending)

    def test_changed_source_and_confirmed_504_are_rejected_before_requests(self):
        parent, whole, targets = self.failed(http=504)
        with self.assertRaises(HarnessError): self.retry(parent, whole, targets)
        parent, whole, targets = self.failed()
        (self.store.output_dir / "invented.md").write_text("Changed invented source")
        with self.assertRaises(HarnessError): self.retry(parent, whole, targets)

    def test_saved_answers_cannot_be_reprepared(self):
        parent, whole, targets = self.failed()
        child, _, _ = self.retry(parent, whole, targets)
        with self.assertRaises(HarnessError): self.store.retryable_preparation(child["id"])

    def test_tampered_frozen_model_fails_load(self):
        parent, whole, targets = self.failed()
        child, _, _ = self.retry(parent, whole, targets)
        child["model"] = "different-invented-model"
        self.store._write(child)
        with self.assertRaises(HarnessError): self.store.run(child["id"])

    def test_saved_image_inventory_allows_recovery_without_accessing_live_source(self):
        from test_multimodal_grading import image_snapshot
        parent, whole, targets = self.failed()
        parent["preparation_image_inventory"] = [image_snapshot("figures/synthetic.png")]
        self.store._write(parent)
        original = deepcopy(self.store.run(parent["id"]))
        with patch.object(self.store, "_sources", side_effect=AssertionError("must retain frozen source")):
            child, _, _ = self.retry(parent, whole, targets)
        self.assertEqual(child["exam_markdown"], original["exam_markdown"])
        self.assertEqual(child["preparation_image_inventory"], original["preparation_image_inventory"])
        self.assertEqual(self.store.run(parent["id"]), original)

    def test_python_and_selection_preparation_children_roundtrip_without_changing_configuration(self):
        for python, selection in ((True, False), (False, True), (True, True)):
            with self.subTest(python=python, selection=selection):
                parent, whole, targets = self.failed("subquestion_plan", http=None,
                                                   python=python, selection=selection)
                original = deepcopy(parent)
                child, structurer, solver = self.retry(parent, whole, targets)
                self.assertEqual(child["status"], "ok")
                self.assertEqual(len(structurer.calls), 1)
                self.assertEqual(len(solver.calls), (8 if python else 4) * (3 if selection else 1))
                self.assertEqual(self.store.run(child["id"]), child)
                self.assertEqual(self.store.run(parent["id"]), original)
                for field in ("solver_pipeline", "python_policy", "python_settings", "solver_input_policy",
                              "answer_selection", "formatter_model", "answer_formatting_policy"):
                    self.assertEqual(child.get(field), parent.get(field))
                if python:
                    self.assertEqual(child["python_counts"]["python_calls"], 12 if selection else 4)
                if selection:
                    self.assertEqual(len(child["answer_selection_results"]), 4)
                    self.assertTrue(all(state["selected_candidate"] is not None
                                        for state in child["answer_selection_results"].values()))
                with self.assertRaises(HarnessError):
                    self.store.retryable_preparation(child["id"])

    def test_normal_question_descendant_keeps_preparation_lineage_and_unchanged_saved_answers(self):
        for selection in (False, True):
            with self.subTest(selection=selection):
                parent, whole, targets = self.failed(selection=selection)
                prepared, _, _ = self.retry(parent, whole, targets,
                                           formatter=Formatter(failures={"md_1_q_3"}))
                solver, judge = Solver(), Judge()
                child = self.store.run(self.store.retry_run(prepared["id"], solver, question_id="md_1_q_3",
                    formatter_client=Formatter(), judge_client=judge if selection else None))
                self.assertEqual(child["status"], "ok")
                self.assertEqual(child["parent_id"], prepared["id"])
                self.assertNotIn("preparation_parent_id", child)
                self.assertEqual(solver.calls, [])
                self.assertEqual(judge.calls, [])
                old = [row for row in prepared["markdown_results"] if row["question_id"] != "md_1_q_3"]
                new = [row for row in child["markdown_results"] if row["question_id"] != "md_1_q_3"]
                self.assertEqual(new, old)
                self.assertEqual(self.store.run(prepared["id"]), prepared)
                changed = deepcopy(parent)
                changed["model"] = "tampered-preparation-source-model"
                self.store._write(changed)
                with self.assertRaises(HarnessError):
                    self.store.run(prepared["id"])
                with self.assertRaises(HarnessError):
                    self.store.run(child["id"])

    def test_valid_coarse_preparation_origin_and_model_cannot_change(self):
        parent, whole, targets = self.failed("subquestion_plan", http=None)
        child, _, _ = self.retry(parent, whole, targets)
        for field, value in (("structuring_model", "other-valid-structuring-model"),
                             ("split_reused_from", "run_" + "f" * 32)):
            changed = deepcopy(child)
            changed[field] = value
            with self.subTest(field=field), self.assertRaises(HarnessError):
                validate_preparation_ancestry(parent, changed)

    def test_preparation_recovery_rejects_cycles_and_changed_diagram_snapshots(self):
        parent, whole, targets = self.failed()
        parent["preparation_image_inventory"] = []
        self.store._write(parent)
        child, _, _ = self.retry(parent, whole, targets)
        changed = deepcopy(child)
        changed["preparation_parent_id"] = child["id"]
        self.store._write(changed)
        with self.assertRaises(HarnessError):
            self.store.run(child["id"])
        changed = deepcopy(child)
        changed.pop("preparation_image_inventory")
        with self.assertRaises(HarnessError):
            validate_preparation_ancestry(parent, changed)
