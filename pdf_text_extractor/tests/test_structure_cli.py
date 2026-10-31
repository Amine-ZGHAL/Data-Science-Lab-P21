"""Standalone structuring integration with invented local Markdown and fake inference."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from eth_harness.client import Completion
import structure_exam as cli


EXAM = "<!-- PDF page 1 -->\n# SYNTHETIC-EXAM\nProblem 1 (2 points): What is two plus two?\n"
SOLUTIONS = "<!-- PDF page 1 -->\n# SYNTHETIC-OFFICIAL-SOLUTION\nProblem 1: two plus two is four.\n"
RUBRIC = "<!-- PDF page 1 -->\n# SYNTHETIC-PRIVATE-RUBRIC\nProblem 1: award 2 points for four.\n"
QUESTION_RESPONSE = {
    "context": "", "questions": [{"question_id": "q1", "problem": "1", "subproblem": "",
        "question": "What is two plus two?", "context": "", "choices": [],
        "source_pages": [1], "max_points": 2}], "warnings": [],
}
REFERENCE_RESPONSE = {
    "solutions": [{"question_id": "q1", "solution": "Two plus two is four.",
                   "selected_option": None, "source_pages": [1]}],
    "rubrics": [{"question_id": "q1", "criteria": [{"id": "result", "description": "Award points for four.",
                  "max_points": 2}], "source": "rubric", "source_pages": [1]}],
    "warnings": [],
}


class ScriptedStructurer:
    model = "invented-structuring-model"

    def __init__(self, responses, on_call=None):
        self.responses = responses
        self.calls = []
        self.on_call = on_call

    def complete(self, messages, max_tokens=None):
        self.calls.append({"messages": deepcopy(messages), "max_tokens": max_tokens})
        if self.on_call:
            self.on_call(len(self.calls))
        response = self.responses[len(self.calls) - 1]
        if isinstance(response, Exception):
            raise response
        return Completion(json.dumps(response), 20, 10, "stop")


class StructureCLITests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.exam = self.root / "invented-exam.md"
        self.solutions = self.root / "invented-solutions.md"
        self.rubric = self.root / "invented-rubric.md"
        self.exam.write_text(EXAM)
        self.solutions.write_text(SOLUTIONS)
        self.rubric.write_text(RUBRIC)
        self.output = self.root / "structured"
        for target in ("eth_harness.__main__.load_env", "eth_harness.storage.load_env",
                       "eth_harness.client.http.client.HTTPSConnection"):
            guard = patch(target, side_effect=AssertionError("No credentials or network in synthetic structuring tests"))
            guard.start()
            self.addCleanup(guard.stop)

    def args(self, *extra):
        return ["--exam-markdown", str(self.exam), "--exam-id", "invented-exam",
                "--output-dir", str(self.output), *extra]

    def run_structure(self, client, **changes):
        options = {"exam_id": "invented-exam", "client_factory": Mock(return_value=client)}
        options.update(changes)
        result = cli.run_structuring(self.exam, self.output, **options)
        return result, options["client_factory"]

    def test_questions_only_export_is_complete_private_and_preserves_source(self):
        client = ScriptedStructurer([QUESTION_RESPONSE])
        result, factory = self.run_structure(client, model=client.model)
        factory.assert_called_once_with(client.model)
        self.assertIsInstance(result, dict)
        self.assertEqual({path.name for path in self.output.iterdir()}, {"questions.json", "manifest.json"})
        questions = json.loads((self.output / "questions.json").read_text())
        self.assertEqual(questions["exam_id"], "invented-exam")
        self.assertEqual(questions["questions"], QUESTION_RESPONSE["questions"])
        self.assertIs(questions["review_required"], True)
        self.assertEqual(self.output.stat().st_mode & 0o777, 0o700)
        for path in self.output.iterdir():
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            json.loads(path.read_text())
        self.assertEqual(self.exam.read_text(), EXAM)
        self.assertEqual(self.solutions.read_text(), SOLUTIONS)
        self.assertEqual(self.rubric.read_text(), RUBRIC)
        self.assertEqual(len(client.calls), 1)
        self.assertIsNone(client.calls[0]["max_tokens"])

    def test_optional_reference_exports_are_separate_from_question_request(self):
        client = ScriptedStructurer([QUESTION_RESPONSE, REFERENCE_RESPONSE])
        self.run_structure(client, solutions_markdown=self.solutions, rubric_markdown=self.rubric)
        self.assertEqual({path.name for path in self.output.iterdir()},
                         {"questions.json", "solutions.json", "rubric.json", "manifest.json"})
        self.assertEqual(len(client.calls), 2)
        first, second = (json.dumps(call["messages"]) for call in client.calls)
        self.assertIn("SYNTHETIC-EXAM", first)
        self.assertNotIn("SYNTHETIC-OFFICIAL-SOLUTION", first)
        self.assertNotIn("SYNTHETIC-PRIVATE-RUBRIC", first)
        self.assertIn("SYNTHETIC-OFFICIAL-SOLUTION", second)
        self.assertIn("SYNTHETIC-PRIVATE-RUBRIC", second)
        self.assertTrue(all(call["max_tokens"] is None for call in client.calls))
        solution = json.loads((self.output / "solutions.json").read_text())
        rubric = json.loads((self.output / "rubric.json").read_text())
        self.assertEqual(solution["solutions"], REFERENCE_RESPONSE["solutions"])
        self.assertEqual(rubric["rubrics"], REFERENCE_RESPONSE["rubrics"])
        self.assertEqual(self.exam.read_text(), EXAM)
        self.assertEqual(self.solutions.read_text(), SOLUTIONS)
        self.assertEqual(self.rubric.read_text(), RUBRIC)

    def test_solutions_without_criteria_do_not_create_rubric_file(self):
        response = deepcopy(REFERENCE_RESPONSE)
        response["rubrics"] = []
        self.run_structure(ScriptedStructurer([QUESTION_RESPONSE, response]), solutions_markdown=self.solutions)
        self.assertTrue((self.output / "solutions.json").is_file())
        self.assertFalse((self.output / "rubric.json").exists())

    def test_structured_export_can_exceed_former_thirty_two_mib_cap(self):
        response = deepcopy(QUESTION_RESPONSE)
        # ASCII escaping expands this valid generated text beyond the old export cap.
        response["context"] = "\u20ac" * (6 * 1024 * 1024)
        result, _ = self.run_structure(ScriptedStructurer([response]))
        exported = self.output / "questions.json"
        self.assertGreater(exported.stat().st_size, 32 * 1024 * 1024)
        self.assertEqual(json.loads(exported.read_text())["context"], response["context"])
        self.assertEqual(result["questions"]["context"], response["context"])

    def test_markdown_source_above_former_four_mib_limit_reaches_structuring_unchanged(self):
        text = EXAM + "é" * (3 * 1024 * 1024)
        self.exam.write_text(text, encoding="utf-8")
        client = ScriptedStructurer([QUESTION_RESPONSE])
        result, _ = self.run_structure(client)
        self.assertEqual(json.loads(client.calls[0]["messages"][1]["content"])["exam_markdown"], text)
        self.assertEqual(result["questions"]["questions"], QUESTION_RESPONSE["questions"])

    def test_rubric_without_solution_does_not_invent_solution_file(self):
        response = deepcopy(REFERENCE_RESPONSE)
        response["solutions"] = []
        self.run_structure(ScriptedStructurer([QUESTION_RESPONSE, response]), rubric_markdown=self.rubric)
        self.assertTrue((self.output / "rubric.json").is_file())
        self.assertFalse((self.output / "solutions.json").exists())

    def test_invalid_inputs_are_rejected_before_client_construction(self):
        missing = self.root / "missing.md"
        bad_extension = self.root / "invented.txt"
        bad_extension.write_text(EXAM)
        empty = self.root / "empty.md"
        empty.write_text("  \n")
        invalid_utf8 = self.root / "invalid.md"
        invalid_utf8.write_bytes(b"\xff\xfe")
        cases = ((missing, {}), (self.root, {}), (bad_extension, {}), (empty, {}), (invalid_utf8, {}),
                 (self.exam, {"solutions_markdown": missing}),
                 (self.exam, {"rubric_markdown": missing}),
                 (self.exam, {"exam_id": "../escape"}), (self.exam, {"exam_id": ""}),
                 (self.exam, {"model": ""}), (self.exam, {"model": True}),
                 (self.exam, {"model": "invalid\nmodel"}), (self.exam, {"model": "m" * 513}))
        for exam, changes in cases:
            with self.subTest(path=exam.name, changes=changes):
                factory = Mock(side_effect=AssertionError("Validate before credentials"))
                options = {"exam_id": "invented-exam", "client_factory": factory, **changes}
                with self.assertRaises((ValueError, OSError)):
                    cli.run_structuring(exam, self.output, **options)
                factory.assert_not_called()
                self.assertFalse(self.output.exists())

    def test_existing_destination_is_rejected_before_client_and_unchanged(self):
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("SYNTHETIC-EXISTING-EXPORT")
        factory = Mock(side_effect=AssertionError("No inference for overwrite"))
        with self.assertRaises((ValueError, OSError)):
            cli.run_structuring(self.exam, self.output, exam_id="invented-exam", client_factory=factory)
        factory.assert_not_called()
        self.assertEqual(sentinel.read_text(), "SYNTHETIC-EXISTING-EXPORT")
        self.assertEqual({path.name for path in self.output.iterdir()}, {"keep.txt"})

    def test_input_and_output_symlinks_are_rejected_before_client(self):
        linked_input = self.root / "linked.md"
        linked_input.symlink_to(self.exam)
        linked_parent = self.root / "linked-folder"
        linked_parent.symlink_to(self.root, target_is_directory=True)
        linked_output = self.root / "dangling-output"
        linked_output.symlink_to(self.root / "missing-folder", target_is_directory=True)
        cases = ((linked_input, self.output), (self.exam, linked_output),
                 (self.exam, linked_parent / "new-output"),
                 (linked_parent / self.exam.name, self.output))
        for source, destination in cases:
            with self.subTest(source=source.name, destination=destination.name):
                factory = Mock(side_effect=AssertionError("Validate symlinks before credentials"))
                with self.assertRaises((ValueError, OSError)):
                    cli.run_structuring(source, destination, exam_id="invented-exam", client_factory=factory)
                factory.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assertFalse((self.root / "new-output").exists())

    def test_failed_reference_request_publishes_no_partial_bundle(self):
        before = {path.name for path in self.root.iterdir()}
        client = ScriptedStructurer([QUESTION_RESPONSE, RuntimeError("SYNTHETIC-PRIVATE-ERROR")])
        with self.assertRaises(cli.StructuringError):
            self.run_structure(client, solutions_markdown=self.solutions)
        self.assertEqual(len(client.calls), 2)
        self.assertFalse(self.output.exists())
        self.assertEqual({path.name for path in self.root.iterdir()}, before)
        self.assertEqual(self.exam.read_text(), EXAM)

    def test_malformed_model_response_publishes_no_bundle(self):
        client = ScriptedStructurer([{"questions": "invalid synthetic shape"}])
        with self.assertRaises((ValueError, OSError)):
            self.run_structure(client)
        self.assertEqual(len(client.calls), 1)
        self.assertFalse(self.output.exists())

    def test_destination_created_during_inference_is_never_overwritten(self):
        def create_destination(_call):
            self.output.mkdir()
            (self.output / "keep.txt").write_text("SYNTHETIC-RACE-WINNER")

        client = ScriptedStructurer([QUESTION_RESPONSE], on_call=create_destination)
        with self.assertRaises((ValueError, OSError)):
            self.run_structure(client)
        self.assertEqual((self.output / "keep.txt").read_text(), "SYNTHETIC-RACE-WINNER")
        self.assertEqual({path.name for path in self.output.iterdir()}, {"keep.txt"})

    def test_failure_writing_optional_file_removes_owned_partial_export(self):
        real_open = cli.os.open

        def fail_solution(path, *args, **kwargs):
            if Path(path).name == "solutions.json":
                raise OSError("SYNTHETIC-DISK-FAILURE")
            return real_open(path, *args, **kwargs)

        client = ScriptedStructurer([QUESTION_RESPONSE, REFERENCE_RESPONSE])
        with patch.object(cli.os, "open", side_effect=fail_solution), self.assertRaises(cli.StructuringError):
            self.run_structure(client, solutions_markdown=self.solutions, rubric_markdown=self.rubric)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.exam.read_text(), EXAM)
        self.assertEqual(self.solutions.read_text(), SOLUTIONS)

    def test_late_path_validation_failure_removes_owned_partial_export(self):
        real_check = cli._no_symlinks

        def fail_after_question(path):
            if path == self.output and (self.output / "questions.json").exists():
                raise cli.StructuringError("Synthetic late path validation failure.")
            return real_check(path)

        client = ScriptedStructurer([QUESTION_RESPONSE, REFERENCE_RESPONSE])
        with patch.object(cli, "_no_symlinks", side_effect=fail_after_question), self.assertRaises(cli.StructuringError):
            self.run_structure(client, solutions_markdown=self.solutions, rubric_markdown=self.rubric)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.exam.read_text(), EXAM)

    def test_keyboard_interrupt_during_publication_removes_owned_partial_export(self):
        real_open = cli.os.open

        def interrupt_solution(path, *args, **kwargs):
            if Path(path).name == "solutions.json":
                raise KeyboardInterrupt
            return real_open(path, *args, **kwargs)

        client = ScriptedStructurer([QUESTION_RESPONSE, REFERENCE_RESPONSE])
        with patch.object(cli.os, "open", side_effect=interrupt_solution), self.assertRaises(KeyboardInterrupt):
            self.run_structure(client, solutions_markdown=self.solutions, rubric_markdown=self.rubric)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.exam.read_text(), EXAM)

    def test_cli_explicit_action_lazily_constructs_selected_swiss_client(self):
        client = ScriptedStructurer([QUESTION_RESPONSE])
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch("eth_harness.__main__.make_client", return_value=client) as make, \
                redirect_stdout(stdout), redirect_stderr(stderr):
            self.assertEqual(cli.main(self.args("--model", client.model)), 0)
        make.assert_called_once()
        self.assertEqual(make.call_args.args[1], "structuring")
        self.assertEqual(make.call_args.kwargs["model"], client.model)
        self.assertEqual(len(client.calls), 1)
        self.assertTrue((self.output / "manifest.json").is_file())
        self.assertNotIn(EXAM, stdout.getvalue() + stderr.getvalue())

    def test_cli_without_override_selects_dedicated_structuring_role(self):
        client = ScriptedStructurer([QUESTION_RESPONSE])
        with patch("eth_harness.__main__.make_client", return_value=client) as make, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(self.args()), 0)
        make.assert_called_once()
        self.assertEqual(make.call_args.args[1], "structuring")
        self.assertIsNone(make.call_args.kwargs["model"])
        self.assertEqual(len(client.calls), 1)

    def test_cli_provider_failure_is_sanitized_and_returns_one(self):
        client = ScriptedStructurer([RuntimeError("SYNTHETIC-SECRET-PROVIDER-DETAIL")])
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch("eth_harness.__main__.make_client", return_value=client), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            self.assertEqual(cli.main(self.args()), 1)
        combined = stdout.getvalue() + stderr.getvalue()
        self.assertNotIn("SYNTHETIC-SECRET-PROVIDER-DETAIL", combined)
        self.assertNotIn(EXAM, combined)
        self.assertFalse(self.output.exists())

    def test_cli_help_and_missing_arguments_do_not_construct_client(self):
        with patch("eth_harness.__main__.make_client", side_effect=AssertionError("Help stays local")) as make:
            for args, expected in ((["--help"], 0), ([], 2)):
                with self.subTest(args=args), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
                        self.assertRaises(SystemExit) as raised:
                    cli.main(args)
                self.assertEqual(raised.exception.code, expected)
        make.assert_not_called()


if __name__ == "__main__":
    unittest.main()
