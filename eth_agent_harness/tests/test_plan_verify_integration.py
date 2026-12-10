"""Synthetic grouped exam execution, recovery and accounting for plan verification."""

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from eth_harness import plan_verify as pv
from eth_harness.client import ClientError, Completion
from eth_harness.markdown_subquestion_runs import run_subquestions, validate_subquestion_run
from eth_harness.python_exam import COUNTERS, PIPELINE_MODELS, make_python_exam_client, python_run_status
from eth_harness.python_solver import LEGACY_PYTHON_SOLVER_POLICY, PYTHON_SOLVER_POLICY
from eth_harness.solver_inputs import DEFAULT_SOLVER_INPUT_POLICY
from eth_harness.storage import HarnessError
from test_markdown_numbered_group_runs import NumberedStructurer, numbered_exam
import test_markdown_subquestion_runs as legacy
from test_python_exam import Tool


FIRST = "md_1_q_1"
LEAF = "md_1_q_3"


class Solver:
    model = "invented-solver"

    def __init__(self, *, fail=False):
        self.fail = fail
        self.calls = []

    def complete(self, messages, max_tokens=None):
        system = messages[0]["content"]
        payload = json.JSONDecoder().raw_decode(messages[1]["content"])[0]
        identifier = payload["question_id"]
        stage = ("planner" if system == pv.PLANNER else "verifier" if system == pv.VERIFIER
                 else "worker" if len(messages) == 2 else "fix")
        self.calls.append((identifier, stage, payload, messages, max_tokens))
        if stage == "verifier":
            if self.fail and identifier == FIRST:
                raise ClientError("Synthetic interruption")
            text = ("1. Check the units." if identifier == FIRST and "fix:" not in messages[1]["content"]
                    else "PASS")
        else:
            text = f"  {stage}: {identifier}  "
        return Completion(text, 8, 5, "stop")


class PythonSolver:
    """One tool call per stage, including the verifier and the corrected draft."""

    def __init__(self, model, *, invalid_review=False, finish_reason="stop"):
        self.model = model
        self.invalid_review = invalid_review
        self.finish_reason = finish_reason
        self.calls = []

    def complete_stream(self, messages, max_tokens=None):
        system = messages[0]["content"]
        identifier = json.JSONDecoder().raw_decode(messages[1]["content"][0]["text"])[0]["question_id"]
        if system == pv.PYTHON_PLANNER:
            stage = "planner"
        elif system == pv.PYTHON_VERIFIER:
            stage = "verifier"
        elif system.startswith(pv.WORKER):
            stage = "fix" if "1. Check the units." in repr(messages) else "worker"
        else:
            raise AssertionError("Unexpected Python stage")
        self.calls.append((identifier, stage, deepcopy(messages)))
        if "PYTHON_OUTPUT_ONLY" not in repr(messages[-1]):
            return Completion("<python>print(3 + 4)</python>", 3, 4, "stop")
        text = f"  {stage}: {identifier}  "
        if stage == "verifier":
            text = "PASS"
            if identifier == FIRST:
                if "fix:" not in repr(messages):
                    text = "1. Check the units."
                elif self.invalid_review:
                    text = "Looks fine."
        return Completion(text, 8, 5, self.finish_reason)


class PlanVerifyIntegrationTests(unittest.TestCase):
    setUp = legacy.MarkdownSubquestionRunTests.setUp
    record = legacy.MarkdownSubquestionRunTests.record

    def solve(self, solver, concurrency=2):
        markdown, whole, targets = numbered_exam(1)
        record = self.record(markdown)
        record.update(plan_verify=pv.POLICY, plan_verify_results={}, budget=1024)
        run_subquestions(self.store, record, solver, NumberedStructurer(whole, targets),
                         numbered_groups=True, concurrency=concurrency)
        return self.store.run(record["id"])

    def test_only_final_worker_text_reaches_targets_and_dependents(self):
        solver = Solver()
        run = self.solve(solver)
        self.assertEqual(run["status"], "ok")
        self.assertEqual(run["api_calls"], 2 + 14)
        self.assertEqual(run["usage"], {"input_tokens": 60 + 8 * 14, "output_tokens": 30 + 5 * 14})
        expected = f"  fix: {FIRST}  "
        self.assertEqual([a["answer"] for a in run["markdown_results"][0]["answers"]], [expected, expected])
        for identifier, _, payload, messages, budget in solver.calls:
            self.assertEqual(budget, 1024)
            self.assertNotIn("EXCLUDED_REFERENCE_SENTINEL", repr(messages))
            if identifier == "md_1_q_2":
                self.assertEqual(payload["previous_answers"][0]["answer"]["text"], expected)
        self.assertEqual(pv.summary(run)["plan_verify_counts"]["passed"], 4)
        for mutation in (lambda r: r["plan_verify_results"].pop(FIRST),
                         lambda r: r["plan_verify_results"][FIRST]["attempts"].reverse(),
                         lambda r: r.update(model="other"),
                         lambda r: r.update(budget=1025),
                         lambda r: r["markdown_results"][0]["solver_request"].update(raw_response="changed")):
            invalid = deepcopy(run)
            mutation(invalid)
            with self.assertRaises(HarnessError):
                validate_subquestion_run(invalid)

    def test_verifier_retry_preserves_history_and_unrelated_work(self):
        parent = self.solve(Solver(fail=True))
        self.assertEqual(parent["status"], "truncated")
        self.assertEqual(set(parent["plan_verify_results"]), {LEAF, FIRST})
        solver = Solver()
        child = self.store.run(self.store.retry_run(parent["id"], solver, question_id=FIRST))
        self.assertEqual(child["status"], "ok")
        self.assertEqual(child["plan_verify_results"][LEAF], parent["plan_verify_results"][LEAF])
        self.assertEqual([stage for qid, stage, *_ in solver.calls if qid == FIRST],
                         ["verifier", "fix", "verifier"])
        self.assertEqual(child["api_calls"], parent["api_calls"] + len(solver.calls))
        self.assertEqual(self.store.run(parent["id"]), parent)
        # A structurally valid edit to an old planner violates retry ancestry.
        child["plan_verify_results"][FIRST]["attempts"][0]["request"]["raw_response"] = "changed plan"
        self.store._write(child)
        with self.assertRaises(HarnessError):
            self.store.run(child["id"])

    def test_interruption_after_saved_planner_resumes_at_worker(self):
        write = self.store._write
        saved = []

        def interrupt(record):
            write(record)
            if record["plan_verify_results"]:
                saved.append(record["id"])
                raise HarnessError("Synthetic interruption")

        solver = Solver()
        with patch.object(self.store, "_write", side_effect=interrupt), self.assertRaises(HarnessError):
            self.solve(solver, concurrency=1)
        self.assertEqual(len(solver.calls), 1)
        run = self.store.run(saved[0])
        self.assertEqual(run["answers"], [])
        self.assertEqual(run["api_calls"], 3)
        resumed = Solver()
        child = self.store.run(self.store.retry_run(run["id"], resumed, question_id=FIRST))
        self.assertEqual(resumed.calls[0][:2], (FIRST, "worker"))
        self.assertEqual(child["markdown_results"][0]["status"], "ok")
        self.assertEqual(child["api_calls"], run["api_calls"] + len(resumed.calls))

    def test_python_stages_resume_and_count_every_call_on_both_models(self):
        for pipeline, model in PIPELINE_MODELS.items():
            with self.subTest(pipeline=pipeline):
                markdown, whole, targets = numbered_exam(1)
                record = self.record(markdown)
                record.update(plan_verify=pv.POLICY, plan_verify_results={}, model=model, solver_pipeline=pipeline,
                              python_policy=PYTHON_SOLVER_POLICY, solver_input_policy=DEFAULT_SOLVER_INPUT_POLICY,
                              python_settings={"max_model_calls": 2, "max_python_calls": 1},
                              python_counts=dict.fromkeys(COUNTERS, 0))
                solver, tool, events = PythonSolver(model, invalid_review=True), Tool(), []
                run_subquestions(self.store, record, make_python_exam_client(solver, tool, events.append),
                                 NumberedStructurer(whole, targets), numbered_groups=True, concurrency=2)
                parent = self.store.run(record["id"])
                self.assertEqual(parent["status"], "truncated")
                self.assertEqual(parent["markdown_results"][0]["python_metrics"]["error_code"], "invalid_review")
                self.assertEqual(parent["python_counts"]["python_calls"], 8)
                self.assertEqual(set(parent["plan_verify_results"]), {LEAF, FIRST})

                resumed = PythonSolver(model)
                client = make_python_exam_client(resumed, tool, events.append)
                child = self.store.run(self.store.retry_run(parent["id"], client, question_id=FIRST))
                self.assertEqual(child["status"], "ok")
                self.assertEqual([stage for qid, stage, _ in resumed.calls if qid == FIRST], ["verifier"] * 2)
                self.assertEqual(child["answers"][0]["answer"], f"  fix: {FIRST}  ")
                self.assertEqual(child["plan_verify_results"][LEAF], parent["plan_verify_results"][LEAF])
                self.assertEqual(child["api_calls"], parent["api_calls"] + len(resumed.calls))
                self.assertEqual(child["python_counts"], dict(model_calls=30, http_attempts=30,
                                                              python_calls=15, python_failures=0))
                self.assertEqual(python_run_status(child)["counts"], child["python_counts"])
                latest = {event["question_id"]: event for event in events}
                self.assertEqual({key: sum(event[key] for event in latest.values()) for key in COUNTERS},
                                 child["python_counts"])
                self.assertEqual(len(tool.sessions), 15)
                self.assertTrue(all(s["closed"] for s in tool.sessions))
                self.assertNotIn("PYTHON_OUTPUT_ONLY", repr(child))
                self.assertNotIn("EXCLUDED_REFERENCE_SENTINEL", repr(solver.calls + resumed.calls))
                for mutation in (lambda r: r["plan_verify_results"][LEAF]["attempts"][0]["request"].pop("python_metrics"),
                                 lambda r: r["python_settings"].update(max_model_calls=3),
                                 lambda r: r.update(python_policy=LEGACY_PYTHON_SOLVER_POLICY)):
                    invalid = deepcopy(child)
                    mutation(invalid)
                    with self.assertRaises(HarnessError):
                        validate_subquestion_run(invalid)

    def test_recovered_stage_outputs_are_kept_across_reload(self):
        markdown, whole, targets = numbered_exam(1)
        record = self.record(markdown)
        model = PIPELINE_MODELS["qwen_python"]
        record.update(plan_verify=pv.POLICY, plan_verify_results={}, model=model, solver_pipeline="qwen_python",
                      python_policy=PYTHON_SOLVER_POLICY, solver_input_policy=DEFAULT_SOLVER_INPUT_POLICY,
                      python_settings={"max_model_calls": 2, "max_python_calls": 1},
                      python_counts=dict.fromkeys(COUNTERS, 0))
        solver = PythonSolver(model, finish_reason="stream_interrupted")
        run_subquestions(self.store, record, make_python_exam_client(solver, Tool()),
                         NumberedStructurer(whole, targets), numbered_groups=True)
        saved = self.store.run(record["id"])
        self.assertEqual(saved["status"], "ok")
        self.assertEqual(saved["answers"][0]["answer"], f"  fix: {FIRST}  ")
        requests = pv.checkpoint_requests(saved["plan_verify_results"][FIRST])
        self.assertEqual([r["finish_reason"] for r in requests], ["stream_interrupted"] * 5)

    def test_revision_corrects_bad_python_format_inside_its_original_stage(self):
        class RepairingSolver(PythonSolver):
            revisions = 0

            def complete_stream(self, messages, max_tokens=None):
                if messages[0]["content"].startswith(pv.WORKER) and "1. Check the units." in repr(messages):
                    self.revisions += 1
                    response = ("Before <python>print('DO_NOT_RUN')</python>" if self.revisions == 1
                                else f"  fix: {FIRST}  ")
                    return Completion(response, 8, 5, "stop")
                return super().complete_stream(messages, max_tokens)

        markdown, whole, targets = numbered_exam(1)
        record = self.record(markdown)
        model = PIPELINE_MODELS["qwen_python"]
        record.update(plan_verify=pv.POLICY, plan_verify_results={}, model=model, solver_pipeline="qwen_python",
                      python_policy=PYTHON_SOLVER_POLICY, solver_input_policy=DEFAULT_SOLVER_INPUT_POLICY,
                      python_settings={"max_model_calls": 2, "max_python_calls": 1},
                      python_counts=dict.fromkeys(COUNTERS, 0))
        solver = RepairingSolver(model)
        run_subquestions(self.store, record, make_python_exam_client(solver, Tool()), NumberedStructurer(whole, targets),
                         numbered_groups=True)
        saved = self.store.run(record["id"])
        self.assertEqual(saved["status"], "ok")
        self.assertEqual(saved["answers"][0]["answer"], f"  fix: {FIRST}  ")
        attempts = saved["plan_verify_results"][FIRST]["attempts"]
        self.assertEqual([a["stage"] for a in attempts], ["planner", "worker", "verifier", "fix", "verifier"])
        request = attempts[3]["request"]
        self.assertEqual(request["api_calls"], 2)
        self.assertEqual(request["python_metrics"]["counts"]["python_calls"], 0)
        self.assertEqual(request["python_metrics"]["tool_format_issue"], "surrounding_text")
        self.assertNotIn("DO_NOT_RUN", repr(saved))
        request["python_metrics"]["tool_format_issue"] = "ARBITRARY_INPUT"
        with self.assertRaises(HarnessError):
            validate_subquestion_run(saved)
