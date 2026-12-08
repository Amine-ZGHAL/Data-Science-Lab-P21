"""Run with python3 -m eth_harness. No third-party packages required."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

from .answer_formatter import DEFAULT_FORMATTER_MODEL
from .client import BASE_URL, ClientError, Completion, SwissClient
from .experiment import evaluate_run, run_experiment
from .solver import HARNESS_PLACEHOLDER_MESSAGE
from .request_limiter import RateLimitedClient, RequestLimiter
from .shared_request_schedule import SharedRequestSchedule
from .storage import HarnessError, confined, load_answers, load_env, load_questions, local_area, valid_id

ROOT = Path(__file__).resolve().parent.parent


def make_client(root: Path, role: str, model: str | None = None, temperature=0.0, *, reasoning_effort=None,
                timeout=None, connect_timeout=None, request_started=None):
    env = load_env(root)
    key = env.get("SWISSAI_API_KEY", "")
    model_setting = "SWISSAI_" + role.upper() + "_MODEL"
    chosen = model or env.get(model_setting, "")
    if role == "formatter" and not chosen.strip():
        chosen = DEFAULT_FORMATTER_MODEL
    if not key or "REPLACE" in key or not chosen or "REPLACE" in chosen:
        raise HarnessError(f"Set the API key and {model_setting} locally in .env, or select a model explicitly; never paste keys into chat.")
    # Keep the legacy env key readable without imposing its old timeout on live runs.
    client = SwissClient(env.get("SWISSAI_BASE_URL") or BASE_URL, key, chosen,
                         temperature=temperature, timeout=timeout, connect_timeout=connect_timeout,
                         reasoning_effort=reasoning_effort)
    if request_started is not None:
        from .python_pipeline import RequestCountingClient
        client = RequestCountingClient(client, request_started)
    # CLI, extractor and additional UI processes share admission with this UI.
    schedule = SharedRequestSchedule(root.resolve() / "private" / "api-request-schedule.sqlite3")
    return RateLimitedClient(client, RequestLimiter(shared_schedule=schedule))


def initialize(root: Path):
    for name in ("private", "results"):
        local_area(root, name).mkdir(exist_ok=True, mode=0o700)
    env = root / ".env"
    if not env.exists() and not env.is_symlink():
        fd = os.open(env, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as handle:
            handle.write((root / ".env.example").read_text())
    print("Private directories and local credential template are ready. Existing files were preserved.")


class DemoClient:
    """Scripted transport fixture, deliberately not a simulated model benchmark."""
    model = "SCRIPTED-OFFLINE-FIXTURE"
    temperature = 0.0

    def complete(self, messages, max_tokens):
        # PLACEHOLDER compatibility for offline tests of the preserved prototype.
        if len(messages) == 2 and "restricted numerical calculator" in messages[0]["content"]:
            value = {"plan": "Use F=m*a.", "calculations": [{"name": "force", "expression": "12*3"}]}
        else:
            value = {"answer": "Synthetic worked answer: F = 12 * 3 = 36 N.", "value": 36.0, "unit": "N"}
        return Completion(json.dumps(value), 0, 0, "stop")


def parser():
    p = argparse.ArgumentParser(description="Private ETH evaluation and a separate Qwen/Python pipeline. No training.")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help="Create ignored private directories and a placeholder .env")
    sub.add_parser("models", help="List model IDs from Swiss AI (authenticated network request)")
    ui = sub.add_parser("ui", help="Start the private browser interface on 127.0.0.1")
    ui.add_argument("--port", type=int, default=8765, help="Local port, 1024..65535 (default: 8765)")
    ui.add_argument("--demo-only", action="store_true", help="Allow only the offline synthetic demo; no live API calls")
    ui.add_argument("--extractor-output", type=Path,
                    help="Local Markdown output directory (default: sibling pdf_text_extractor/output)")
    ui.add_argument("--pdf-folder", type=Path,
                    help="Local PDF exam/solution folder (default: project-root exams/)")
    ui.add_argument("--solution-map", type=Path,
                    help="Local JSON mapping extracted exam filenames to exact solution PDF filenames")
    exam_run = sub.add_parser("exam-run", help="LIVE: solve a Markdown exam using the browser's exam pipeline")
    exam_run.add_argument("--exam", required=True, help="Extracted Markdown filename, including .md")
    exam_run.add_argument("--extractor-output", type=Path, help="Override the local Markdown catalog")
    exam_run.add_argument("--model", default="", help="Standard solver model ID")
    exam_run.add_argument("--course-chunks", help="Course JSONL filename from results/course_chunks")
    exam_run.add_argument("--solver", choices=("baseline", "qwen_python", "deepseek_python"), default="baseline")
    strategy = exam_run.add_mutually_exclusive_group()
    strategy.add_argument("--plan-verify", action="store_true", help="Plan, solve and review each numbered group with the selected solver")
    strategy.add_argument("--three-solvers", action="store_true", help="Use the three-candidate answer strategy")
    demo = sub.add_parser("demo", help="Offline synthetic fixture; no key, network or real model")
    demo.add_argument("--name", default="offline-demo")
    check = sub.add_parser("validate", help="Validate private inputs locally without showing content")
    check.add_argument("--questions", type=Path, required=True)
    check.add_argument("--answers", type=Path)
    run = sub.add_parser("run", help="LIVE Swiss AI inference; writes private results")
    run.add_argument("--questions", type=Path, required=True)
    run.add_argument("--name", required=True)
    run.add_argument("--mode", choices=("baseline", "harness", "both"), default="baseline",
                     help="baseline (default); harness and both are disabled placeholders")
    run.add_argument("--model")
    run.add_argument("--budget", type=int, default=None,
                     help="Optional output-token cap (at least 512); default: provider/model limits only")
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    run.add_argument("--limit", type=int)
    run.add_argument("--vision", action="store_true", help="Confirm selected model supports image inputs")
    python_run = sub.add_parser("python-run", help="Separate LIVE Qwen solver with isolated Python and call monitoring")
    python_run.add_argument("--questions", type=Path, required=True)
    python_run.add_argument("--name", required=True)
    python_run.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    python_run.add_argument("--limit", type=int)
    python_run.add_argument("--vision", action="store_true", help="Confirm Qwen supports the selected question images")
    python_run.add_argument("--max-model-calls", type=int, default=8, help="Per question, including failed model turns (default: 8)")
    python_run.add_argument("--max-python-calls", type=int, default=6, help="Per question, including failed Python executions (default: 6)")
    python_run.add_argument("--budget", type=int, default=None, help="Optional output-token cap per Qwen turn (at least 512)")
    python_run.add_argument("--python-timeout", type=float, default=10, help="Wall seconds per Python execution (default: 10)")
    python_status = sub.add_parser("python-status", help="Show saved Qwen/Python counters without reading answers or credentials")
    python_status.add_argument("--name", required=True)
    exam_python_status = sub.add_parser("exam-python-status", help="Show aggregate Python exam failure categories and counters only")
    exam_python_status.add_argument("--run-id", required=True)
    compare_solvers = sub.add_parser("exam-compare-solvers", help="LIVE: compare Standard and Python once on one saved failed group; keep campaign results unchanged")
    compare_solvers.add_argument("--run-id", required=True)
    compare_solvers.add_argument("--question-id", required=True)
    compare_solvers.add_argument("--request-id", required=True, help="Unique UUID for this explicit comparison; reuse it to inspect, never replay")
    compare_status = sub.add_parser("exam-compare-solvers-status", help="Show content-free diagnostics for a saved Standard/Python comparison")
    compare_status.add_argument("--request-id", required=True)
    python_probe = sub.add_parser("exam-python-probe", help="LIVE: test Python solving once on a frozen Standard question or failed matching Python question; preserve saved results")
    python_probe.add_argument("--run-id", required=True)
    python_probe.add_argument("--question-id", required=True)
    python_probe.add_argument("--request-id", required=True, help="Unique UUID for this explicit test; reuse it to inspect, never replay")
    python_probe.add_argument("--model", choices=("SwissAI-Research/Qwen/Qwen3.8-27B",
                                                "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017"),
                              default="SwissAI-Research/Qwen/Qwen3.8-27B",
                              help="Solver for this isolated test only; saved campaign settings are unchanged")
    python_probe_status = sub.add_parser("exam-python-probe-status", help="Show content-free diagnostics for a saved single-question Python test")
    python_probe_status.add_argument("--request-id", required=True)
    python_demo = sub.add_parser("python-demo", help="Offline Qwen/Python workflow fixture; no model, credentials or network")
    python_demo.add_argument("--name", default="python-offline-demo")
    grade = sub.add_parser("evaluate", help="Local numeric grading or LIVE Swiss AI rubric grading")
    grade.add_argument("--run", type=Path, required=True)
    grade.add_argument("--answers", type=Path, required=True)
    grade.add_argument("--method", choices=("numeric", "rubric"), default="numeric")
    grade.add_argument("--questions", type=Path)
    grade.add_argument("--grader-model")
    grade.add_argument("--grader-budget", type=int, default=None,
                       help="Optional grader output-token cap (at least 512); default: provider/model limits only")
    grade.add_argument("--name", default="evaluation")
    grade.add_argument("--vision", action="store_true", help="Confirm selected grader supports image inputs")
    return p


def dispatch(args, root=ROOT):
    private, results = local_area(root, "private"), local_area(root, "results")
    if args.command == "init":
        initialize(root)
    elif args.command == "ui":
        if not 1024 <= args.port <= 65535:
            raise HarnessError("The local UI port must be 1024..65535.")
        from .ui_server import serve
        pdf_folder = args.pdf_folder
        if pdf_folder is None and not args.demo_only:
            pdf_folder = root.parent / "exams"
        options = {"pdf_folder": pdf_folder} if pdf_folder is not None else {}
        if args.solution_map is not None:
            options["solution_map"] = args.solution_map
        serve(root, port=args.port, demo_only=args.demo_only, exam_output=args.extractor_output, **options)
    elif args.command == "exam-run":
        from .exams import _exam_id
        from .ui_server import UIApp

        if Path(args.exam).name != args.exam or not args.exam.endswith(".md"):
            raise HarnessError("Pass the extracted Markdown filename including .md.")
        app = UIApp(root, exam_output=args.extractor_output)
        payload = {"exam_id": _exam_id(args.exam), "model": args.model, "solver_pipeline": args.solver}
        if args.course_chunks is not None:
            payload["course_chunks"] = args.course_chunks
        if getattr(args, "plan_verify", False):
            from .plan_verify import POLICY
            payload["plan_verify"] = POLICY
        if args.three_solvers:
            from .answer_selection import CANDIDATE_COUNT, POLICY
            payload["answer_selection"] = {"policy": POLICY, "candidate_count": CANDIDATE_COUNT}
        job_id = app.start_exam_run(payload)["job_id"]
        job = app.job(job_id)
        while job["status"] == "running":
            time.sleep(0.5)
            job = app.job(job_id)
        if job["status"] != "done":
            raise HarnessError(job.get("error") or "The exam run could not finish.")
        record = app.exam_store.run(job["run_id"])
        print(f"Saved run {record['id']} ({record['status']}).")
        if record["status"] != "ok":
            raise HarnessError(record.get("error") or "The exam has incomplete solver answers.")
    elif args.command == "models":
        client = make_client(root, "solver", model="model-list-only")
        for name in client.list_models():
            print(name)
    elif args.command == "demo":
        if not valid_id(args.name):
            raise HarnessError("Use a short alphanumeric run name.")
        output = confined(results / args.name, results)
        examples = root / "examples"
        questions = load_questions(examples / "questions.jsonl", examples)
        answers = load_answers(examples / "answers.jsonl", examples)
        run_experiment(DemoClient(), questions, output, ["baseline"], 4096, "synthetic_offline")
        evaluate_run(output, answers, "numeric")
        print("Offline fixture passed. Scripted results are in results/" + args.name + "/evaluation/; not measured model performance.")
    elif args.command == "validate":
        questions = load_questions(args.questions, private)
        if args.answers:
            answers = load_answers(args.answers, private)
            if not {q["id"] for q in questions} <= set(answers):
                raise HarnessError("Some question IDs are missing reference answers.")
        print("Input validation passed locally. No data was sent and no keys were read.")
    elif args.command in {"exam-compare-solvers", "exam-compare-solvers-status", "exam-python-probe", "exam-python-probe-status"}:
        from .solver_mode_comparison import comparison_status, run_comparison, python_probe_status, run_python_probe
        try:
            if args.command == "exam-compare-solvers-status":
                summary = comparison_status(root, args.request_id)
            elif args.command == "exam-python-probe-status":
                summary = python_probe_status(root, args.request_id)
            else:
                def comparison_client(model, request_started, *, temperature=0.0, reasoning_effort=None):
                    return make_client(root, "solver", model=model, temperature=temperature,
                                       reasoning_effort=reasoning_effort, request_started=request_started)
                runner = run_python_probe if args.command == "exam-python-probe" else run_comparison
                options = {"model": args.model} if args.command == "exam-python-probe" else {}
                summary = runner(root, args.run_id, args.question_id, args.request_id, comparison_client, **options)
        except HarnessError:
            raise
        except Exception:
            raise HarnessError("Could not complete the saved solver comparison. Check its content-free status before retrying.") from None
        print(json.dumps(summary, indent=2))
    elif args.command == "exam-python-status":
        from .exams import ExamStore, RUN_ID
        from .python_exam import python_run_status
        if not isinstance(args.run_id, str) or not RUN_ID.fullmatch(args.run_id):
            raise HarnessError("Select one valid saved Python exam run ID.")
        try:
            summary = python_run_status(ExamStore(root).run(args.run_id))
        except Exception:
            # Corrupt local records and loader errors must not disclose paths,
            # record contents or arbitrary exception messages through this CLI.
            raise HarnessError("Could not read Python run diagnostics.") from None
        print(json.dumps(summary, indent=2))
    elif args.command in {"python-run", "python-demo", "python-status"}:
        from .python_pipeline import pipeline_status, run_python_pipeline, validate_limits
        from .python_solver import QWEN_SOLVER_MODEL
        from .python_tool import PythonTool
        from .storage import digest

        if not valid_id(args.name):
            raise HarnessError("Use a short alphanumeric run name.")
        output = confined(results / args.name, results)
        if args.command == "python-status":
            print(json.dumps(pipeline_status(output), indent=2))
            return
        if output.exists():
            raise HarnessError("This run name already exists. Saved answers and counters will not be overwritten.")
        if args.command == "python-demo":
            question = {"id": "synthetic-force", "question": "A mass of 12 kg accelerates at 3 m/s^2. Find the force.", "split": "dev"}
            question["_sha256"] = digest(question)
            question["_content"] = [{"type": "text", "text": question["question"]}]
            class PythonDemoClient:
                model, temperature = QWEN_SOLVER_MODEL, 0.0
                def __init__(self):
                    self.turn = 0
                def complete(self, messages, max_tokens=None):
                    self.turn += 1
                    if self.turn > 1:
                        tool_result = json.loads(messages[-1]["content"].split("\n", 2)[1])
                        expected = "" if self.turn == 2 else "36"
                        if tool_result["status"] != "ok" or tool_result["stdout"].strip() != expected:
                            raise HarnessError("The synthetic Python session did not preserve the calculation.")
                    responses = ["<python>mass = 12\nacceleration = 3</python>",
                                 "<python>print(mass * acceleration)</python>",
                                 "F = ma = 12 × 3 = 36 N."]
                    return Completion(responses[self.turn - 1], 0, 0, "stop")
                # The offline demo returns complete scripted messages for both
                # transports and never opens a model connection.
                complete_stream = complete
            # A synthetic client makes zero HTTP attempts. Its three scripted
            # turns exercise state carried between two calls in one session.
            tool = PythonTool()
            if tool.check_available()["status"] != "ok":
                raise HarnessError("Isolated Python is unavailable; no model request was started.")
            summary = run_python_pipeline(lambda notify: PythonDemoClient(), [question], output,
                                          python_tool=tool, kind="synthetic_offline")
        else:
            validate_limits(args.max_model_calls, args.max_python_calls, args.budget)
            if args.limit is not None and args.limit < 1:
                raise HarnessError("Question limit must be positive.")
            tool = PythonTool(timeout_seconds=args.python_timeout)
            if tool.check_available()["status"] != "ok":
                raise HarnessError("Isolated Python is unavailable; no model request was started.")
            questions = load_questions(args.questions, private)
            questions = [q for q in questions if args.split == "all" or q.get("split", "dev") == args.split]
            if args.limit:
                questions = questions[:args.limit]
            if not questions:
                raise HarnessError("No questions match the selected split.")
            if any(q.get("images") for q in questions) and not args.vision:
                raise HarnessError("Confirm Qwen supports the selected images with --vision before running.")
            summary = run_python_pipeline(
                lambda notify: make_client(root, "solver", QWEN_SOLVER_MODEL, request_started=notify),
                questions, output, python_tool=tool, max_model_calls=args.max_model_calls,
                max_python_calls=args.max_python_calls, budget=args.budget)
        print(json.dumps({key: summary[key] for key in ("pipeline", "status", "counts", "usage", "elapsed_seconds")}, indent=2))
    elif args.command == "run":
        # Reject placeholder modes before reading inputs or credentials.
        if args.mode != "baseline":
            raise HarnessError(HARNESS_PLACEHOLDER_MESSAGE)
        if args.budget is not None and (type(args.budget) is not int or args.budget < 512):
            raise HarnessError("An optional output-token budget must be an integer of at least 512.")
        if not valid_id(args.name):
            raise HarnessError("Use a short alphanumeric run name.")
        if args.limit is not None and args.limit < 1:
            raise HarnessError("Question limit must be positive.")
        questions = load_questions(args.questions, private)
        questions = [q for q in questions if args.split == "all" or q.get("split", "dev") == args.split]
        if args.limit:
            questions = questions[:args.limit]
        if not questions:
            raise HarnessError("No questions match the selected split.")
        if any(q.get("images") for q in questions) and not args.vision:
            raise HarnessError("Image questions require a vision model; pass --vision after selecting one.")
        output = confined(results / args.name, results)
        client = make_client(root, "solver", args.model, args.temperature)
        run_experiment(client, questions, output, ["baseline"], args.budget)
        print("Run saved locally in results/" + args.name + ". Inspect statuses there before grading.")
    elif args.command == "evaluate":
        if args.grader_budget is not None and (type(args.grader_budget) is not int or args.grader_budget < 512):
            raise HarnessError("An optional grader output-token budget must be an integer of at least 512.")
        output = confined(args.run, results)
        answers = load_answers(args.answers, private)
        client, questions = None, None
        if args.method == "rubric":
            if not args.questions:
                raise HarnessError("Rubric grading requires the original --questions file.")
            questions = load_questions(args.questions, private)
            if any(q.get("images") for q in questions) and not args.vision:
                raise HarnessError("Image questions require a vision grader; select one and pass --vision.")
            client = make_client(root, "grader", args.grader_model)
        evaluate_run(output, answers, args.method, questions=questions, client=client,
                     grader_budget=args.grader_budget, evaluation_name=args.name)
        print("Evaluation saved inside the run directory. Keep all results private.")


def main():
    os.umask(0o077)
    args = parser().parse_args()
    try:
        dispatch(args)
    except (HarnessError, ClientError) as exc:
        print("Error: " + str(exc), file=sys.stderr)
        return 2
    except (OSError, UnicodeError, KeyError, TypeError, ValueError):
        # Never dump provider responses, credentials or exam data via tracebacks.
        print("Error: local file or format problem. Check paths and schemas; use a fresh run/evaluation name.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
