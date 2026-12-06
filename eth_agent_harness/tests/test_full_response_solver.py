"""Synthetic numbered groups with a complete response shared by each grading target."""
from copy import deepcopy
import unittest
from unittest.mock import Mock, patch

from eth_harness.answer_formatter import FULL_RESPONSE_POLICY
from eth_harness.client import ClientError, Completion
from eth_harness.markdown_subquestion_runs import validate_subquestion_run
from eth_harness.python_exam import make_python_exam_client
from eth_harness.retry_models import QWEN_FP8_MODEL
from eth_harness.storage import HarnessError
import test_markdown_subquestion_runs as legacy
from test_markdown_freeform_runs import FreeSolver
from test_markdown_numbered_group_runs import numbered_exam, NumberedStructurer
from test_answer_selection_integration import CONFIG, Judge, Solver as CandidateSolver
from test_python_exam import Solver, Tool
from test_retry_model_override_core import FP8Transport, TARGET


class FullResponseSolverTests(unittest.TestCase):
    setUp = legacy.MarkdownSubquestionRunTests.setUp
    record = legacy.MarkdownSubquestionRunTests.record

    def solve(self, client, **options):
        markdown, whole, targets = numbered_exam(1)
        source = self.record(markdown)
        exam = {"available": True, "title": source["exam_title"], "filename": source["exam_filename"],
                "sha256": source["exam_sha256"], "markdown": markdown, "image_inventory": [], "question_images": {}}
        self.preparer = NumberedStructurer(whole, targets)
        options.setdefault("preparation_client", self.preparer)
        with patch.object(self.store, "exam", return_value=exam):
            identifier = self.store.run_exam(source["exam_id"], client, per_question=True,
                markdown_groups=True, markdown_subquestions=True, markdown_numbered_groups=True, **options)
        return self.store.run(identifier)

    def check_answers(self, run):
        self.assertEqual(run["status"], "ok")
        self.assertEqual(run["answer_formatting_policy"], FULL_RESPONSE_POLICY)
        self.assertNotIn("formatter_model", run)
        self.assertEqual(len(run["answers"]), 8)
        for part in run["markdown_results"]:
            self.assertIsNone(part["formatting"])
            for answer in part["answers"]:
                self.assertEqual(answer["answer"], part["solver_request"]["raw_response"])
                self.assertIsNone(answer["selected_option"])

    def test_complete_text_sent_once_to_prerequisite_and_bound_to_all_targets(self):
        raw = "  Shared work\r\n(a) option C\r\n(b) option B\n  "
        solver = FreeSolver(failures={"md_1_q_1": raw})
        run = self.solve(solver)
        self.check_answers(run)
        self.assertEqual(run["api_calls"], 6)
        self.assertEqual([answer["answer"] for answer in run["answers"][:2]], [raw, raw])
        payload = next(legacy.data(m) for m, _ in solver.calls if legacy.data(m)["question_id"] == "md_1_q_2")
        previous, = payload["previous_answers"]
        self.assertNotIn("answers", previous)
        self.assertEqual(previous["answer"]["text"], raw)
        for field, value in (("answer", raw.strip()), ("selected_option", "C")):
            changed = deepcopy(run)
            changed["answers"][0][field] = changed["markdown_results"][0]["answers"][0][field] = value
            with self.assertRaises(HarnessError):
                validate_subquestion_run(changed)

    def test_incomplete_attempt_and_descendant_retry_preserve_original(self):
        parent = self.solve(FreeSolver(failures={"md_1_q_1": Completion("partial", 1, 1, "length")}))
        self.assertEqual(parent["markdown_results"][0]["answers"], [])
        self.assertEqual(parent["markdown_results"][0]["raw_response"], "partial")
        factory, solver = Mock(), FreeSolver()
        child = self.store.run(self.store.retry_run(parent["id"], solver, question_id="md_1_q_1",
                                                     formatter_factory=factory))
        self.check_answers(child)
        factory.assert_not_called()
        self.assertEqual(len(solver.calls), 3)
        self.assertEqual(self.store.run(parent["id"]), parent)

    def test_preparation_retry_does_not_construct_a_formatter(self):
        broken = NumberedStructurer(None, None)
        broken.complete = Mock(side_effect=ClientError("API request failed (HTTP 502); no retry was attempted."))
        parent = self.solve(FreeSolver(), preparation_client=broken)
        self.store.output_dir.mkdir(parents=True, exist_ok=True)
        (self.store.output_dir / "invented.md").write_text(parent["exam_markdown"])
        factory = Mock()
        child = self.store.run(self.store.retry_preparation(parent["id"], FreeSolver(),
            preparation_factory=lambda: self.preparer, formatter_factory=factory))
        self.check_answers(child)
        factory.assert_not_called()

    def test_selected_python_response_including_whitespace(self):
        class PaddedSolver(Solver):
            temperature = .7
            def complete_stream(self, messages, max_tokens=None):
                result = super().complete(messages, max_tokens)
                return Completion("  " + result.content + "\r\n", 10, 5, "stop")
        client = make_python_exam_client(PaddedSolver(), Tool())
        run = self.solve(client, solver_pipeline="qwen_python", answer_selection=CONFIG, judge_client=Judge())
        self.check_answers(run)
        self.assertEqual(run["api_calls"], 30)
        self.assertTrue(run["answers"][0]["answer"].startswith("  FINAL_"))
        self.assertTrue(run["answers"][0]["answer"].endswith("\r\n"))

    def test_failed_judge_retry_keeps_candidates_and_original_run(self):
        parent = self.solve(CandidateSolver(), answer_selection=CONFIG, judge_client=Judge(fail=True))
        self.assertEqual(parent["status"], "failed")
        solver, judge = CandidateSolver(), Judge()
        child = self.store.run(self.store.retry_run(parent["id"], solver, question_id=TARGET, judge_client=judge))
        self.assertEqual(len(solver.calls), 0)
        self.assertEqual(len(judge.calls), 1)
        checkpoint = child["answer_selection_results"][TARGET]
        self.assertEqual(checkpoint["candidates"], parent["answer_selection_results"][TARGET]["candidates"])
        self.assertEqual(len(checkpoint["judge_attempts"]), 2)
        selected = next(part for part in child["markdown_results"] if part["question_id"] == TARGET)
        self.assertEqual(selected["status"], "ok")
        self.assertIsNone(selected["formatting"])
        self.assertEqual(selected["answers"][0]["answer"], selected["solver_request"]["raw_response"])
        self.assertEqual(self.store.run(parent["id"]), parent)

    def test_fp8_endpoint_retry_changes_only_solver(self):
        parent = self.solve(make_python_exam_client(Solver(failures={TARGET}), Tool()), solver_pipeline="qwen_python")
        retry = make_python_exam_client(FP8Transport(), Tool(), model_override=QWEN_FP8_MODEL)
        child = self.store.run(self.store.retry_run(parent["id"], retry, question_id=TARGET, model_override=QWEN_FP8_MODEL))
        self.check_answers(child)
        self.assertEqual(child["question_model_overrides"][TARGET], {"solver_model": QWEN_FP8_MODEL, "formatter_model": None})
