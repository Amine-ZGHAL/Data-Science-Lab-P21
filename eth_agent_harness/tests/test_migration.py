"""Synthetic checks for relocating this project inside another Git repository."""
import contextlib
import importlib.util
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("migration_guard", SOURCE / "scripts/check_staged.py")
GUARD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GUARD)


class ScopedGuardTests(unittest.TestCase):
    def test_unrelated_staged_paths_are_skipped_before_index_or_content_reads(self):
        with tempfile.TemporaryDirectory() as temporary:
            repository = Path(temporary).resolve()
            project = repository / "eth_agent_harness"
            reads = []

            def git_output(command, **kwargs):
                if command[1:] == ["rev-parse", "--show-toplevel"]:
                    return str(repository) + "\n"
                operation = command[3]
                if operation == "diff":
                    self.assertEqual(command[-2:], ["--", ":(literal)eth_agent_harness"])
                    # Include unexpected paths even though Git's pathspec filters them.
                    return (b"pdf_text_extractor/exams/invented.pdf\0"
                            b"pdf_text_extractor/output/invented.md\0"
                            b"README.md\0eth_agent_harness_other/README.md\0"
                            b"eth_agent_harness/README.md\0")
                reads.append(command[-1])
                self.assertIn(command[-1], ("eth_agent_harness/README.md",
                                           ":eth_agent_harness/README.md"))
                return b"100644 placeholder\n" if operation == "ls-files" else b"Synthetic documentation"

            with patch.object(GUARD.subprocess, "check_output", side_effect=git_output):
                self.assertEqual(GUARD.main(["--project-root", str(project)]), 0)
            self.assertEqual(reads, ["eth_agent_harness/README.md", ":eth_agent_harness/README.md"])

    def test_private_path_rejected_before_reading_staged_content(self):
        with tempfile.TemporaryDirectory() as temporary:
            repository = Path(temporary).resolve()

            def git_output(command, **kwargs):
                if command[1:] == ["rev-parse", "--show-toplevel"]:
                    return str(repository) + "\n"
                self.assertEqual(command[3], "diff")
                return b"eth_agent_harness/private/invented.json\0"

            with patch.object(GUARD.subprocess, "check_output", side_effect=git_output), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(GUARD.main(["--project-root", str(repository / "eth_agent_harness")]), 1)


@unittest.skipUnless(shutil.which("git"), "git unavailable")
class MigratedHookTests(unittest.TestCase):
    def test_hook_and_direct_script_work_in_parent_repository_with_spaces(self):
        with tempfile.TemporaryDirectory(prefix="parent repository ") as temporary:
            repository = Path(temporary).resolve()
            project = repository / "project with spaces"
            (project / "scripts").mkdir(parents=True)
            (project / ".githooks").mkdir()
            shutil.copy(SOURCE / "scripts/check_staged.py", project / "scripts/check_staged.py")
            shutil.copy(SOURCE / ".githooks/pre-commit", project / ".githooks/pre-commit")
            (project / "README.md").write_text("Invented source documentation")
            # This fixture would be rejected by the project guard if it read it.
            (repository / "unrelated.txt").write_text("sk-" + "SYNTHETIC" * 4)
            subprocess.run(["git", "init", "-q"], cwd=repository, check=True, capture_output=True)
            subprocess.run(["git", "add", "--", "project with spaces", "unrelated.txt"],
                           cwd=repository, check=True, capture_output=True)
            hook = ["sh", str(project / ".githooks/pre-commit")]
            direct = [sys.executable, str(project / "scripts/check_staged.py")]
            for command in (hook, direct):
                result = subprocess.run(command, cwd=repository, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            (project / "private").mkdir()
            (project / "private/invented.txt").write_text("Invented private fixture")
            subprocess.run(["git", "add", "--", "project with spaces/private/invented.txt"],
                           cwd=repository, check=True, capture_output=True)
            result = subprocess.run(hook, cwd=repository, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertNotIn("Invented private fixture", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
