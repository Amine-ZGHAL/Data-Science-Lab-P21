"""Synthetic integration tests for private data and paired evaluation boundaries."""

from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from eth_harness.client import Completion
from eth_harness.experiment import load_run, run_experiment
from eth_harness.solver import FINAL_FORMAT, PLAN_SYSTEM, solve
from eth_harness.storage import HarnessError, load_questions


PNG = b"\x89PNG\r\n\x1a\nsynthetic-image-fixture"
FINAL = json.dumps({"answer": "Synthetic calculation: F = 36 N.", "value": 36, "unit": "N"})
PLAN = json.dumps({"plan": "Synthetic plan: F=m*a.", "calculations": [{"name": "force", "expression": "12*3"}]})


class RecordingClient:
    model = "synthetic-boundary-fixture"
    temperature = 0.0

    def __init__(self):
        self.calls = []

    def complete(self, messages, max_tokens):
        self.calls.append({"messages": deepcopy(messages), "max_tokens": max_tokens})
        content = PLAN if messages[0]["content"] == PLAN_SYSTEM and len(messages) == 2 else FINAL
        return Completion(content, 20, 10, "stop")


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.private = self.root / "private"
        self.private.mkdir(mode=0o700)
        self.results = self.root / "results"
        self.results.mkdir(mode=0o700)
        self.source = self.private / "questions.jsonl"
        self.rows = [{"id": "synthetic-q1", "question": "Synthetic exercise: mass 12 kg, acceleration 3 m/s^2. Find force in N.", "split": "test"}]
        self.write_rows(self.rows)
        network = patch("eth_harness.client.http.client.HTTPSConnection", side_effect=AssertionError("Network is forbidden in boundary tests"))
        network.start()
        self.addCleanup(network.stop)

    def write_rows(self, rows):
        self.source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def questions(self):
        return load_questions(self.source, self.private)

    def new_run(self):
        output = self.results / "synthetic-run"
        run_experiment(RecordingClient(), self.questions(), output, ["baseline", "harness"], 1024, "synthetic_offline")
        return output

    def test_answer_bearing_question_schema_is_rejected(self):
        for field in ("answer", "solution", "solutions", "reference_answer", "rubric", "numeric", "metadata"):
            row = dict(self.rows[0], **{field: "SYNTHETIC-REFERENCE-SENTINEL"})
            self.write_rows([row])
            with self.subTest(field=field), self.assertRaises(HarnessError):
                self.questions()

    def test_absolute_and_parent_image_paths_are_rejected(self):
        (self.root / "outside.png").write_bytes(PNG)
        for image in (str(self.root / "outside.png"), "../outside.png", "figures/../../outside.png"):
            self.write_rows([dict(self.rows[0], images=[image])])
            with self.subTest(image_type="absolute" if image.startswith("/") else "relative"), self.assertRaises(HarnessError):
                self.questions()

    def test_external_url_image_paths_are_rejected_even_when_local_lookalike_exists(self):
        # Path normalisation can turn a URL into a valid local path unless rejected first.
        disguised = self.private / "https:" / "example.invalid" / "figure.png"
        disguised.parent.mkdir(parents=True)
        disguised.write_bytes(PNG)
        self.write_rows([dict(self.rows[0], images=["https://example.invalid/figure.png"])])
        with self.assertRaises(HarnessError):
            self.questions()

    def test_image_symlink_cannot_escape_private_area(self):
        target = self.root / "outside.png"
        target.write_bytes(PNG)
        (self.private / "linked.png").symlink_to(target)
        self.write_rows([dict(self.rows[0], images=["linked.png"])])
        with self.assertRaises(HarnessError):
            self.questions()

    def test_image_directory_symlink_cannot_escape_private_area(self):
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "figure.png").write_bytes(PNG)
        (self.private / "figures").symlink_to(outside, target_is_directory=True)
        self.write_rows([dict(self.rows[0], images=["figures/figure.png"])])
        with self.assertRaises(HarnessError):
            self.questions()

    def test_question_file_symlink_cannot_escape_private_area(self):
        outside = self.root / "outside.jsonl"
        outside.write_text(self.source.read_text())
        self.source.unlink()
        self.source.symlink_to(outside)
        with self.assertRaises(HarnessError):
            self.questions()

    def test_local_images_are_inlined_without_filesystem_paths(self):
        (self.private / "figure.png").write_bytes(PNG)
        self.write_rows([dict(self.rows[0], images=["figure.png"])])
        client = RecordingClient()
        result = solve(client, self.questions()[0], "baseline", 1024)
        self.assertEqual(result["status"], "ok")
        payload = json.dumps(client.calls)
        self.assertNotIn(str(self.private), payload)
        self.assertNotIn("figure.png", payload)
        self.assertIn("data:image/png;base64,", payload)

    def test_solver_payload_excludes_reference_and_rubric_fields(self):
        # Even a direct caller accidentally carrying answer metadata cannot forward it.
        question = self.questions()[0]
        question.update(solution="SYNTHETIC-SOLUTION-SENTINEL", rubric="SYNTHETIC-RUBRIC-SENTINEL", reference_answer="SYNTHETIC-REFERENCE-SENTINEL")
        client = RecordingClient()
        for mode in ("baseline", "harness"):
            self.assertEqual(solve(client, question, mode, 1024)["status"], "ok")
        payload = json.dumps(client.calls)
        for sentinel in ("SYNTHETIC-SOLUTION-SENTINEL", "SYNTHETIC-RUBRIC-SENTINEL", "SYNTHETIC-REFERENCE-SENTINEL"):
            self.assertNotIn(sentinel, payload)
        for call in client.calls:
            for message in call["messages"]:
                self.assertEqual(set(message), {"role", "content"})

    def test_matched_budget_and_counterbalanced_runs_never_load_grading_data(self):
        self.write_rows(self.rows + [dict(self.rows[0], id="synthetic-q2")])
        client = RecordingClient()
        output = self.results / "paired-run"
        with patch("eth_harness.storage.load_answers", side_effect=AssertionError("Answers must not load during solving")), patch("eth_harness.__main__.load_answers", side_effect=AssertionError("Answers must not load during solving")):
            manifest = run_experiment(client, self.questions(), output, ["baseline", "harness"], 1025, "synthetic_offline")
        _, records = load_run(output)
        self.assertEqual([(r["id"], r["mode"]) for r in records], [
            ("synthetic-q1", "baseline"), ("synthetic-q1", "harness"),
            ("synthetic-q2", "harness"), ("synthetic-q2", "baseline"),
        ])
        self.assertEqual(len(client.calls), 6)
        self.assertEqual(manifest["harness_plan_budget"] + manifest["harness_final_budget"], 1025)
        for record in records:
            self.assertEqual(record["status"], "ok")
            self.assertEqual(sum(turn["max_tokens"] for turn in record["trace"]), 1025)
            self.assertNotIn("rubric", record)
            self.assertNotIn("reference_answer", record)
        self.assertFalse((output / "evaluation").exists())

    def test_baseline_experiment_accepts_large_budget_without_changing_placeholder(self):
        for budget in (65536, 1_000_001):
            with self.subTest(budget=budget):
                client = RecordingClient()
                output = self.results / f"baseline-{budget}"
                run_experiment(client, self.questions(), output, ["baseline"], budget, "synthetic_offline")
                manifest, records = load_run(output)
                self.assertEqual(manifest["total_output_token_budget"], budget)
                self.assertEqual(records[0]["status"], "ok")
                self.assertEqual(len(client.calls), 1)
                self.assertEqual(client.calls[0]["max_tokens"], budget)
                for modes in (["harness"], ["baseline", "harness"]):
                    with self.assertRaisesRegex(HarnessError, "placeholder harness"):
                        run_experiment(client, self.questions(), self.results / "unused", modes, budget)
                with self.assertRaisesRegex(HarnessError, "placeholder harness"):
                    solve(client, self.questions()[0], "harness", budget)
                self.assertEqual(len(client.calls), 1)

    def test_baseline_experiment_rejects_invalid_budgets_without_calling_or_writing(self):
        client = RecordingClient()
        for budget in (True, False, 0, -1, 511, 512.5, "65536"):
            with self.subTest(budget=budget):
                with self.assertRaises(HarnessError):
                    run_experiment(client, self.questions(), self.results / "unused", ["baseline"], budget)
                with self.assertRaises(HarnessError):
                    solve(client, self.questions()[0], "baseline", budget)
        self.assertFalse(client.calls)
        self.assertFalse((self.results / "unused").exists())

    def test_default_baseline_omits_cap_and_null_budgets_survive_reload(self):
        client = RecordingClient()
        with patch("eth_harness.__main__.load_env", side_effect=AssertionError("No credentials")):
            direct = solve(client, self.questions()[0], "baseline")
            output = self.results / "uncapped-baseline"
            run_experiment(client, self.questions(), output, ["baseline"], kind="synthetic_offline")
        self.assertEqual(direct["status"], "ok")
        self.assertIsNone(direct["trace"][0]["max_tokens"])
        manifest, records = load_run(output)
        for field in ("total_output_token_budget", "harness_plan_budget", "harness_final_budget"):
            self.assertIsNone(manifest[field])
        self.assertEqual(records[0]["status"], "ok")
        self.assertIsNone(records[0]["trace"][0]["max_tokens"])
        self.assertEqual(len(client.calls), 2)
        self.assertTrue(all(call["max_tokens"] is None for call in client.calls))

    def test_placeholder_harness_requires_explicit_budget_without_calls_or_files(self):
        client = RecordingClient()
        with self.assertRaisesRegex(HarnessError, "placeholder harness.*explicit"):
            solve(client, self.questions()[0], "harness")
        for modes in (["harness"], ["baseline", "harness"]):
            with self.subTest(modes=modes), self.assertRaisesRegex(HarnessError, "placeholder harness.*explicit"):
                run_experiment(client, self.questions(), self.results / "unused", modes)
        self.assertFalse(client.calls)
        self.assertFalse((self.results / "unused").exists())

    def test_harness_final_system_requests_final_answer_not_another_plan(self):
        client = RecordingClient()
        record = solve(client, self.questions()[0], "harness", 1024)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(len(client.calls), 2)
        final_system = client.calls[1]["messages"][0]["content"]
        self.assertNotEqual(final_system, PLAN_SYSTEM)
        self.assertIn(FINAL_FORMAT, final_system)
        self.assertNotIn('Return only JSON: {"plan"', final_system)

    def test_truncated_response_is_saved_as_failed_without_retry(self):
        client = RecordingClient()
        with patch.object(client, "complete", return_value=Completion("Synthetic partial response", 11, 1024, "length")) as complete:
            output = self.results / "truncated"
            run_experiment(client, self.questions(), output, ["harness"], 1024, "synthetic_offline")
        _, records = load_run(output)
        self.assertEqual(complete.call_count, 1)
        self.assertEqual(records[0]["status"], "failed")
        self.assertIsNone(records[0]["prediction"])
        self.assertEqual(records[0]["trace"][0]["response"], "Synthetic partial response")
        self.assertEqual(records[0]["trace"][0]["finish_reason"], "length")

    def test_malformed_response_is_retained_locally_as_failure(self):
        client = RecordingClient()
        with patch.object(client, "complete", return_value=Completion("Synthetic non-JSON answer", 10, 10, "stop")):
            output = self.results / "malformed"
            run_experiment(client, self.questions(), output, ["baseline"], 1024, "synthetic_offline")
        _, records = load_run(output)
        self.assertEqual(records[0]["status"], "failed")
        self.assertEqual(records[0]["trace"][0]["response"], "Synthetic non-JSON answer")
        self.assertNotIn("Synthetic non-JSON answer", records[0]["error"])

    def test_provider_failure_keeps_failed_record_without_private_error_text(self):
        client = RecordingClient()
        with patch.object(client, "complete", side_effect=ValueError("SYNTHETIC-SECRET-ERROR")) as complete:
            output = self.results / "provider-failure"
            run_experiment(client, self.questions(), output, ["baseline"], 1024, "synthetic_offline")
        _, records = load_run(output)
        self.assertEqual(complete.call_count, 1)
        self.assertEqual(records[0]["status"], "failed")
        self.assertEqual(records[0]["usage"], {"input_tokens": None, "output_tokens": None})
        self.assertNotIn("SYNTHETIC-SECRET-ERROR", json.dumps(records))

    def test_modified_prediction_is_rejected_before_grading(self):
        output = self.new_run()
        target = output / "predictions" / "baseline--synthetic-q1.json"
        record = json.loads(target.read_text())
        record["prediction"]["value"] = 999
        target.write_text(json.dumps(record))
        with self.assertRaisesRegex(HarnessError, "changed"):
            load_run(output)

    def test_modified_question_manifest_is_rejected(self):
        output = self.new_run()
        target = output / "run.json"
        manifest = json.loads(target.read_text())
        manifest["questions"][0]["split"] = "dev"
        target.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(HarnessError, "changed"):
            load_run(output)

    def test_missing_paired_record_is_rejected(self):
        output = self.new_run()
        target = output / "run.json"
        manifest = json.loads(target.read_text())
        manifest["records"].pop()
        target.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(HarnessError, "Incomplete"):
            load_run(output)

    def test_manifest_symlink_cannot_read_outside_run(self):
        output = self.new_run()
        manifest = output / "run.json"
        outside = self.root / "external-run.json"
        outside.write_text(manifest.read_text())
        manifest.unlink()
        manifest.symlink_to(outside)
        with self.assertRaises(HarnessError):
            load_run(output)

    def test_programmatic_run_rejects_unsafe_identifier_before_writing(self):
        questions = self.questions()
        questions[0]["id"] = "../../escape"
        output = self.results / "unsafe-id"
        with self.assertRaises(HarnessError):
            run_experiment(RecordingClient(), questions, output, ["baseline"], 1024, "synthetic_offline")
        self.assertFalse(output.exists())

    def test_cli_init_validate_demo_and_errors_stay_local_and_sanitized(self):
        project = self.root / "isolated-cli"
        project.mkdir()
        source_package = Path(__file__).resolve().parent.parent / "eth_harness"
        shutil.copytree(source_package, project / "eth_harness", ignore=shutil.ignore_patterns("__pycache__"))
        (project / ".env.example").write_text("SWISSAI_API_KEY=REPLACE_LOCALLY\n")
        examples = project / "examples"
        examples.mkdir()
        (examples / "questions.jsonl").write_text(json.dumps(self.rows[0]) + "\n")
        answer = {"id": "synthetic-q1", "numeric": {"value": 36, "unit": "N", "atol": 0, "rtol": 0}}
        (examples / "answers.jsonl").write_text(json.dumps(answer) + "\n")

        def cli(*args):
            return subprocess.run(
                [sys.executable, "-m", "eth_harness", *args], cwd=project,
                env={"PATH": os.defpath, "PYTHONDONTWRITEBYTECODE": "1"},
                capture_output=True, text=True, timeout=15, check=False,
            )

        initialized = cli("init")
        self.assertEqual(initialized.returncode, 0, initialized.stderr)
        self.assertEqual((project / ".env").stat().st_mode & 0o777, 0o600)
        # An invalid credential file proves offline validation/demo never load it.
        (project / ".env").write_text("invalid credential format, never display\n")
        target = project / "private" / "questions.jsonl"
        target.write_text(json.dumps(self.rows[0]) + "\n")
        checked = cli("validate", "--questions", str(target))
        self.assertEqual(checked.returncode, 0, checked.stderr)
        demo = cli("demo", "--name", "fixture")
        self.assertEqual(demo.returncode, 0, demo.stderr)
        report = json.loads((project / "results" / "fixture" / "evaluation" / "report.json").read_text())
        self.assertEqual(report["kind"], "synthetic_offline")
        self.assertIsNone(report["summary"]["paired"])
        self.assertEqual(set(report["summary"]["modes"]), {"baseline"})
        target.write_text(json.dumps(dict(self.rows[0], solution="SYNTHETIC-PRIVATE-SENTINEL")) + "\n")
        rejected = cli("validate", "--questions", str(target))
        self.assertEqual(rejected.returncode, 2)
        for process in (initialized, checked, demo, rejected):
            visible = process.stdout + process.stderr
            self.assertNotIn("SYNTHETIC-PRIVATE-SENTINEL", visible)
            self.assertNotIn("invalid credential format", visible)
            self.assertNotIn("Traceback", visible)


if __name__ == "__main__":
    unittest.main()
