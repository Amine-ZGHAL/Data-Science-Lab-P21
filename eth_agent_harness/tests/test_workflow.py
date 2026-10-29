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
from eth_harness.storage import HarnessError, load_answers, load_env, load_questions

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
        self.assertEqual(client.timeout, 3600)
        self.assertEqual(client.connect_timeout, 30)

    def test_response_timeout_override_preserves_short_connection_limit(self):
        self.config["SWISSAI_TIMEOUT_SECONDS"] = "1200"
        with patch("eth_harness.__main__.load_env", return_value=self.config):
            client = make_client(Path("/synthetic-config-root"), "solver", model="selected-model")
        self.assertEqual(client.timeout, 1200)
        self.assertEqual(client.connect_timeout, 30)
        self.assertEqual(client.model, "selected-model")

    def test_extractor_role_uses_its_own_model(self):
        self.config["SWISSAI_EXTRACTOR_MODEL"] = "invented-vision-model"
        with patch("eth_harness.__main__.load_env", return_value=self.config):
            client = make_client(Path("/synthetic-config-root"), "extractor")
        self.assertEqual(client.model, "invented-vision-model")

    def test_extractor_requires_its_model_without_solver_fallback(self):
        with patch("eth_harness.__main__.load_env", return_value=self.config):
            with self.assertRaises(HarnessError):
                make_client(Path("/synthetic-config-root"), "extractor")

    def test_supplied_env_template_is_accepted_by_loader(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {}, clear=True):
            root = Path(directory)
            shutil.copyfile(SOURCE / ".env.example", root / ".env")
            config = load_env(root)
        self.assertEqual(config["SWISSAI_TIMEOUT_SECONDS"], "3600")

    def test_timeout_from_file_and_environment_reaches_client(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".env").write_text(
                "SWISSAI_API_KEY=invented-config-key\n"
                "SWISSAI_SOLVER_MODEL=invented-model\n"
                "SWISSAI_TIMEOUT_SECONDS=600\n"
            )
            for environment, expected in (({}, 600), ({"SWISSAI_TIMEOUT_SECONDS": "1200"}, 1200),
                                          ({"SWISSAI_TIMEOUT_SECONDS": "3600"}, 3600)):
                with self.subTest(timeout=expected), patch.dict("os.environ", environment, clear=True):
                    client = make_client(root, "solver")
                self.assertEqual(client.timeout, expected)
                self.assertEqual(client.connect_timeout, 30)

    def test_unknown_or_malformed_env_settings_still_fail_without_echoing_content(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {}, clear=True):
            root = Path(directory)
            for line in ("UNSUPPORTED_SETTING=invented-private-value", "invented-private-value"):
                (root / ".env").write_text(line + "\n")
                with self.subTest(has_equals="=" in line), self.assertRaises(HarnessError) as raised:
                    load_env(root)
                self.assertEqual(str(raised.exception), "Unsupported .env setting; use the supplied template.")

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
        solver = DemoClient()
        with patch("eth_harness.__main__.make_client", return_value=solver) as make, \
                patch.object(solver, "complete", wraps=solver.complete) as complete:
            self.command(["run", "--questions", questions, "--name", "baseline-run"])
            self.assertEqual(make.call_count, 1)
            self.assertIsNone(complete.call_args.kwargs["max_tokens"])
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("Numeric grading is offline")):
            self.command(["evaluate", "--run", str(self.root / "results/baseline-run"), "--answers", answers])
        manifest, records = load_run(self.root / "results/baseline-run")
        self.assertEqual(manifest["modes"], ["baseline"])
        self.assertIsNone(manifest["total_output_token_budget"])
        self.assertIsNone(manifest["harness_plan_budget"])
        self.assertIsNone(manifest["harness_final_budget"])
        self.assertEqual([r["status"] for r in records], ["ok"])
        self.assertEqual(records[0]["api_calls"], 1)
        self.assertNotIn("calculations", records[0])
        self.assertNotIn("36 N", self.stdout.getvalue())
        report_path = self.root / "results/baseline-run/evaluation"
        report = json.loads((report_path / "report.json").read_text())
        self.assertIsNone(report["solver_output_token_budget"])
        text = (report_path / "report.md").read_text()
        self.assertIn("No application output-token cap was requested", text)
        self.assertNotIn("Both modes have the same", text)

    def test_cli_default_caps_are_none_and_explicit_grader_cap_has_no_upper_bound(self):
        run = parser().parse_args(["run", "--questions", "invented.jsonl", "--name", "invented"])
        grade = parser().parse_args(["evaluate", "--run", "invented", "--answers", "invented.jsonl"])
        self.assertIsNone(run.budget)
        self.assertIsNone(grade.grader_budget)
        self.command(["init"])
        for name in ("questions.jsonl", "answers.jsonl"):
            shutil.copy(self.root / "examples" / name, self.root / "private" / name)
        questions = str(self.root / "private/questions.jsonl")
        answers = str(self.root / "private/answers.jsonl")
        with patch("eth_harness.__main__.make_client", return_value=DemoClient()):
            self.command(["run", "--questions", questions, "--name", "grader-caps"])

        class Grader:
            model = "invented-optional-cap-grader"

            def __init__(self):
                self.budgets = []

            def complete(self, messages, max_tokens):
                self.budgets.append(max_tokens)
                payload = {"scores": [{"criterion_id": "law", "points": 1, "reason": "Correct law."},
                                      {"criterion_id": "result", "points": 1, "reason": "Correct value and unit."}],
                           "review_required": False, "review_reason": ""}
                return Completion(json.dumps(payload), 10, 10, "stop")

        for budget in (None, 65536):
            with self.subTest(budget=budget):
                grader = Grader()
                name = "uncapped" if budget is None else "explicit-cap"
                arguments = ["evaluate", "--run", str(self.root / "results/grader-caps"),
                             "--answers", answers, "--questions", questions, "--method", "rubric", "--name", name]
                if budget is not None:
                    arguments.extend(["--grader-budget", str(budget)])
                with patch("eth_harness.__main__.make_client", return_value=grader), \
                        patch("eth_harness.__main__.load_env", side_effect=AssertionError("No credentials")), \
                        patch("eth_harness.client.http.client.HTTPSConnection", side_effect=AssertionError("No network")):
                    self.command(arguments)
                self.assertEqual(grader.budgets, [budget])
                report = json.loads((self.root / "results/grader-caps" / name / "report.json").read_text())
                self.assertEqual(report["grader_output_token_budget"], budget)

    def test_cli_invalid_explicit_caps_fail_before_input_or_credentials(self):
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("No credentials")), \
                patch("eth_harness.__main__.load_questions", side_effect=AssertionError("No question reads")), \
                patch("eth_harness.__main__.load_answers", side_effect=AssertionError("No reference reads")):
            for budget in ("0", "-1", "511"):
                with self.subTest(budget=budget, command="run"), self.assertRaises(HarnessError):
                    self.command(["run", "--questions", "invented.jsonl", "--name", "invented", "--budget", budget])
                with self.subTest(budget=budget, command="evaluate"), self.assertRaises(HarnessError):
                    self.command(["evaluate", "--run", "invented", "--answers", "invented.jsonl", "--grader-budget", budget])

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

        budgets = []

        class Grader:
            model = "invented-grader-fixture"

            def complete(self, messages, max_tokens):
                budgets.append(max_tokens)
                payload = {"scores": [{"criterion_id": "law", "points": 1, "reason": "Correct law."},
                                      {"criterion_id": "result", "points": 1, "reason": "Correct value and unit."}],
                           "review_required": False, "review_reason": ""}
                return Completion(json.dumps(payload), 10, 10, "stop")

        evaluate_run(run, answers, "rubric", questions=questions, client=Grader())
        report = json.loads((run / "evaluation/report.json").read_text())
        self.assertEqual(report["summary"]["modes"]["harness"]["micro_point_percent"], 100)
        self.assertEqual(report["grader_model"], Grader.model)
        self.assertEqual(budgets, [None, None])
        self.assertIsNone(report["grader_output_token_budget"])
        self.assertEqual(report["solver_output_token_budget"], 4096)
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
