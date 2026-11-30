#!/usr/bin/env python3
"""Reject staged data/credentials; inspect index contents, never print contents."""
import argparse
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

SAFE_FILES = {".gitignore", ".env.example", "README.md", "AGENTS.md", "pyproject.toml",
              ".githooks/pre-commit", "examples/README.md", "examples/questions.jsonl", "examples/answers.jsonl",
              "eth_harness/web/index.html", "eth_harness/web/app.js", "eth_harness/web/style.css",
              "eth_harness/web/batch-results.html", "eth_harness/web/batch-results.js",
              "eth_harness/web/batch-results.css", "tests/test_batch_results_web.js",
              "eth_harness/web/question-controls.js", "tests/test_question_controls_web.js",
              "tests/test_retry_model_override_web.js", "tests/test_python_ui.js",
              "tests/test_shared_diagram_web.js", "tests/test_grouped_scoring_web.js"}


def allowed(path):
    p = PurePosixPath(path)
    return path in SAFE_FILES or (len(p.parts) == 2 and p.parts[0] in {"eth_harness", "tests", "scripts"} and p.suffix == ".py")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path,
                        help="Project folder within the current Git repository")
    args = parser.parse_args(argv)
    repository = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"],
                                             text=True).strip()).resolve()
    project = (args.project_root or Path(__file__).resolve().parents[1]).resolve()
    if not project.is_relative_to(repository):
        if args.project_root is not None:
            print("Commit blocked: the project folder must be inside the current repository.")
            return 1
        # Standalone callers may use this script to check an external fixture repo.
        project = repository
    scope = project.relative_to(repository).as_posix()
    prefix = "" if scope == "." else scope + "/"
    git = ["git", "-C", str(repository)]
    command = git + ["diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"]
    if prefix:
        command += ["--", ":(literal)" + scope]
    names = subprocess.check_output(command).split(b"\0")
    for raw in filter(None, names):
        name = raw.decode("utf-8")
        # Scope before inspecting index entries or reading any staged content.
        if prefix and not name.startswith(prefix):
            continue
        relative = name[len(prefix):]
        if not allowed(relative):
            print("Commit blocked: a staged path is not on the source-only allowlist. Keep private data outside Git.")
            return 1
        entry = subprocess.check_output(git + ["ls-files", "--stage", "--", name])
        if entry.startswith(b"120000"):
            print("Commit blocked: staged symlinks are not permitted.")
            return 1
        data = subprocess.check_output(git + ["show", ":" + name])
        if len(data) > 1_000_000 or re.search(rb"(?:sk-[A-Za-z0-9_-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)", data):
            print("Commit blocked: oversized file or possible credential. Inspect locally without sharing it.")
            return 1
        if relative == ".env.example":
            for line in data.decode().splitlines():
                if line.strip().startswith("SWISSAI_API_KEY=") and line.split("=", 1)[1].strip() != "REPLACE_ME_LOCALLY":
                    print("Commit blocked: the public credential template must contain only its placeholder.")
                    return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
