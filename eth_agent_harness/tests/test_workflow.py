"""End-to-end checks using invented data and mocked transport only."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from eth_harness.__main__ import DemoClient, dispatch, make_client, parser
from eth_harness.client import Completion
from eth_harness.experiment import evaluate_run, load_run, run_experiment
from eth_harness.storage import HarnessError, load_answers, load_questions

SOURCE = Path(__file__).resolve().parents[1]


class ClientConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.config = {"SWISSAI_API_KEY": "invented-config-key", "SWISSAI_SOLVER_MODEL": "invented-model"}
        guard = patch("eth_harness.client.http.client.HTTPSConnection", side_effect=AssertionError("No network"))
        guard.start()
        self.addCleanup(guard.stop)

    def test_existing_configuration_uses_long_exam_wait_without_file_edits(self):
        with patch("eth_harness.__main__.load_env", return_value=self.config):
            client = make_client(Path("/synthetic-config-root"), "solver")
        self.assertEqual(client.timeout, 600)
        self.assertEqual(client.connect_timeout, 30)

    def test_response_timeout_override_preserves_short_connection_limit(self):
        self.config["SWISSAI_TIMEOUT_SECONDS"] = "900"
        with patch("eth_harness.__main__.load_env", return_value=self.config):
            client = make_client(Path("/synthetic-config-root"), "solver", model="selected-model")
        self.assertEqual(client.timeout, 900)
        self.assertEqual(client.connect_timeout, 30)
        self.assertEqual(client.model, "selected-model")

    def test_bad_timeout_configuration_is_rejected_without_echoing_values(self):
        for value in ("", "invented-private-value", "nan", "inf", "-1", "0", "3601"):
            with self.subTest(value=value):
                self.config["SWISSAI_TIMEOUT_SECONDS"] = value
                with patch("eth_harness.__main__.load_env", return_value=self.config), self.assertRaises(HarnessError) as raised:
                    make_client(Path("/synthetic-config-root"), "solver")
                self.assertIn("SWISSAI_TIMEOUT_SECONDS", str(raised.exception))
                self.assertNotIn("invented-private", str(raised.exception))
                self.assertNotIn("invented-config-key", str(raised.exception))

    def test_explicit_glm_reasoning_effort_is_forwarded_from_ui_selection(self):
        with patch("eth_harness.__main__.load_env", return_value=self.config):
            client = make_client(Path("/synthetic-config-root"), "solver",
                                 model="CSCS-Inference/zai-org/GLM-5.3", reasoning_effort="low")
        self.assertEqual(client.reasoning_effort, "low")


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        shutil.copytree(SOURCE / "examples", self.root / "examples")
        shutil.copy(SOURCE / ".env.example", self.root)
        self.stdout = io.StringIO()
        self.addCleanup(patch.stopall)

    def command(self, arguments):
        with contextlib.redirect_stdout(self.stdout):
            dispatch(parser().parse_args(arguments), root=self.root)

    def test_offline_demo_never_loads_credentials_or_connects(self):
        with patch("eth_harness.__main__.load_env", side_effect=AssertionError("No credential reads")), \
             patch("eth_harness.client.http.client.HTTPSConnection", side_effect=AssertionError("No network")):
            self.command(["init"])
            self.command(["demo"])
        report = json.loads((self.root / "results/offline-demo/evaluation/report.json").read_text())
        self.assertEqual(report["kind"], "synthetic_offline")
        self.assertIsNone(report["summary"]["paired"])
        self.assertEqual(set(report["summary"]["modes"]), {"baseline"})
        self.assertIn("not measured model performance", self.stdout.getvalue())
        self.assertEqual((self.root / ".env").stat().st_mode & 0o777, 0o600)
        with self.assertRaises(FileExistsError):
            self.command(["demo"])

    def test_live_command_wiring_and_local_numeric_evaluation(self):
        self.command(["init"])
        for name in ("questions.jsonl", "answers.jsonl"):
            shutil.copy(self.root / "examples" / name, self.root / "private" / name)
        questions = str(self.root / "private/questions.jsonl")
        answers = str(self.root / "private/answers.jsonl")
        with patch("eth_harness.__main__.make_client", return_value=DemoClient()) as make:
            self.command(["run", "--questions", questions, "--name", "baseline-run"])
            self.assertEqual(make.call_count, 1)
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("Numeric grading is offline")):
            self.command(["evaluate", "--run", str(self.root / "results/baseline-run"), "--answers", answers])
        manifest, records = load_run(self.root / "results/baseline-run")
        self.assertEqual(manifest["modes"], ["baseline"])
        self.assertEqual([r["status"] for r in records], ["ok"])
        self.assertEqual(records[0]["api_calls"], 1)
        self.assertNotIn("calculations", records[0])
        self.assertNotIn("36 N", self.stdout.getvalue())

    def test_placeholder_modes_rejected_before_inputs_credentials_or_output(self):
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("No credentials")), \
                patch("eth_harness.__main__.load_questions", side_effect=AssertionError("No input reads")):
            for mode in ("harness", "both"):
                with self.subTest(mode=mode), self.assertRaisesRegex(HarnessError, "placeholders"):
                    self.command(["run", "--questions", str(self.root / "private/missing.jsonl"),
                                  "--name", "deferred", "--mode", mode])
        self.assertFalse((self.root / "results").exists())

    def test_rubric_evaluation_and_incomplete_grade_abort(self):
        area = self.root / "examples"
        questions = load_questions(area / "questions.jsonl", area)
        answers = load_answers(area / "answers.jsonl", area)
        run = self.root / "results/rubric-test"
        run_experiment(DemoClient(), questions, run, ["baseline", "harness"], 4096, "synthetic_offline")

        class Grader:
            model = "invented-grader-fixture"

            def complete(self, messages, max_tokens):
                payload = {"scores": [{"criterion_id": "law", "points": 1, "reason": "Correct law."},
                                      {"criterion_id": "result", "points": 1, "reason": "Correct value and unit."}],
                           "review_required": False, "review_reason": ""}
                return Completion(json.dumps(payload), 10, 10, "stop")

        evaluate_run(run, answers, "rubric", questions=questions, client=Grader())
        report = json.loads((run / "evaluation/report.json").read_text())
        self.assertEqual(report["summary"]["modes"]["harness"]["micro_point_percent"], 100)
        self.assertEqual(report["grader_model"], Grader.model)
        with patch.object(Grader, "complete", return_value=Completion("{}", 10, 2, "stop")):
            with self.assertRaises(HarnessError):
                evaluate_run(run, answers, "rubric", questions=questions, client=Grader(), evaluation_name="bad-grade")
        self.assertFalse((run / "bad-grade/report.json").exists())

    def test_ignored_private_files_and_source_only_commit_guard(self):
        if shutil.which("git") is None:
            self.skipTest("git unavailable")
        shutil.copy(SOURCE / ".gitignore", self.root)
        subprocess.run(["git", "init", "-q", str(self.root)], check=True, capture_output=True)
        self.command(["init"])
        private = self.root / "private/DO-NOT-COMMIT.txt"
        private.write_text("invented sentinel")
        result = subprocess.run(["git", "check-ignore", ".env", "private/DO-NOT-COMMIT.txt", "results/run.json"],
                                cwd=self.root, capture_output=True, text=True, check=True)
        self.assertEqual(len(result.stdout.splitlines()), 3)
        subprocess.run(["git", "add", ".env.example"], cwd=self.root, check=True)
        guard = ["python3", str(SOURCE / "scripts/check_staged.py")]
        self.assertEqual(subprocess.run(guard, cwd=self.root, capture_output=True).returncode, 0)
        subprocess.run(["git", "add", "-f", "private/DO-NOT-COMMIT.txt"], cwd=self.root, check=True)
        rejected = subprocess.run(guard, cwd=self.root, capture_output=True, text=True)
        self.assertEqual(rejected.returncode, 1)
        self.assertNotIn("invented sentinel", rejected.stdout)


if __name__ == "__main__":
    unittest.main()
