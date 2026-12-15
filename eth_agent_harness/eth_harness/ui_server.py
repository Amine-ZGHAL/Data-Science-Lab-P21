"""Loopback-only UI. No external assets, telemetry, or credential-bearing responses."""
from __future__ import annotations

import base64
import binascii
from datetime import datetime, timezone
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import threading
from urllib.parse import urlsplit

from .answer_formatter import FULL_RESPONSE_POLICY, POLICY as ANSWER_FORMATTING_POLICY
from .python_exam import PIPELINES as PYTHON_PIPELINES, expected_model
from .python_solver import PYTHON_SOLVER_POLICY, usable_solver_finish
from .solver_inputs import DEFAULT_SOLVER_INPUT_POLICY, validate_solver_input_policy
from .retry_models import BASE_QWEN_MODEL, QWEN_FP8_MODEL, effective_question_models, validate_override_ancestry
from .client import ClientError, Completion
from .question_controls import QuestionControls, job_scope
from .assessment_store import AssessmentStore, validate_settings
from .estimated_points import can_auto_group
from .exam_batches import BATCH_ASSESSMENT
from .run_deletion import delete_runs, validate_run_ids
from .run_solutions import RunSolutionStore
from .grade_acceptance import accept_grader_score as accept_saved_grader_score
from .exams import ExamStore, _exam_id, _no_symlinks, _read_text, validate_plan_verify
from .plan_verify import POLICY as PLAN_VERIFY_POLICY, summary as plan_verify_summary
from .pdf_pages import PdfLibrary
from .pdf_runs import prepare_pages, run_pages, validate_plan
from .grading_preparation import apply_joint_marking, prepare_marking
from .request_limiter import RateLimitedClient, RequestLimiter
from .shared_request_schedule import SharedRequestSchedule
from .grading_adapters import apply_test_answers, build_cases
from .grading_contracts import validate_materials
from .grading_pipeline import GradingPipeline, MAJORITY_PROMPT_VERSION, MajorityGradingPipeline
from .structured_exams import build_structured_cases, prepare_grading
from .experiment import evaluate_run, load_run, run_experiment
from .solver import HARNESS_PLACEHOLDER_MESSAGE
from .storage import (HarnessError, confined, load_answers, load_questions, local_area,
                      read_jsonl, read_record, strict_json, valid_id, write_new)

MAX_ACTIVE_JOBS = 4
PYTHON_GRADER_MODEL = "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017"
WEB_FILES = {"/": ("index.html", "text/html; charset=utf-8"),
             "/batch-results": ("batch-results.html", "text/html; charset=utf-8"),
             "/batch-results.js": ("batch-results.js", "text/javascript; charset=utf-8"),
             "/batch-results.css": ("batch-results.css", "text/css; charset=utf-8"),
             "/question-controls.js": ("question-controls.js", "text/javascript; charset=utf-8"),
             "/app.js": ("app.js", "text/javascript; charset=utf-8"),
             "/style.css": ("style.css", "text/css; charset=utf-8")}


def write_bytes_new(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


def write_row(path: Path, row: dict):
    write_bytes_new(path, (json.dumps(row, ensure_ascii=True, allow_nan=False) + "\n").encode())


def new_name(prefix: str) -> str:
    return prefix + "-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)


DEMO_EXAM = """# Synthetic mechanics exam
<!-- PDF page 1 -->
## Problem 1
An ideal cart has mass 12 kg and accelerates at 3 m/s².
(a) Find the net force in N.
(b) Find its kinetic energy at 2 m/s.
## Problem 2 — multiple choice
Which is the SI unit of force? A. kg  B. N  C. J  D. W
"""


class ExamDemoClient:
    model = "SCRIPTED-EXAM-DEMO"
    temperature = 0.0

    def complete(self, messages, max_tokens):
        answers = [
            {"id": "1a", "problem": "1", "subproblem": "a", "answer": "F = ma = 12 × 3 = 36 N.", "selected_option": None},
            {"id": "1b", "problem": "1", "subproblem": "b", "answer": "Kinetic energy = ½mv² = ½ × 12 × 2² = 24 J.", "selected_option": None},
            {"id": "2", "problem": "2", "subproblem": "", "answer": "B. The SI unit of force is the newton (N).", "selected_option": "B"},
        ]
        return Completion(json.dumps({"answers": answers}), 0, 0, "stop")


class UIApp:
    def __init__(self, root: Path, demo_only: bool = False, exam_output: Path | None = None,
                 pdf_folder: Path | None = None, solution_map: Path | None = None,
                 shared_solution_cache: Path | None = None):
        self.root = root.resolve()
        self.private = local_area(root, "private")
        self.results = local_area(root, "results")
        self.demo_only = demo_only
        self.shared_solution_cache = None if demo_only else shared_solution_cache
        self.token = secrets.token_urlsafe(32)
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}
        self._python_job_counts: dict[str, dict] = {}
        self._active: dict[str, None] = {}
        self._question_controls = QuestionControls()
        self._deleted_runs: set[str] = set()
        self._request_limiter = RequestLimiter(shared_schedule=None if demo_only else
            SharedRequestSchedule(self.private / "api-request-schedule.sqlite3"))
        self.pdf_library = PdfLibrary(None if demo_only else pdf_folder)
        self.solution_filename_map = {}
        if solution_map is not None and not demo_only:
            from .solution_pdf_preparation import load_solution_filename_map
            self.solution_filename_map = load_solution_filename_map(solution_map)
        if demo_only:
            # A separate invented catalog: never discover real extractor outputs.
            demo_root = confined(self.private / "exam-demo", self.private)
            demo_output = confined(demo_root / "source", demo_root)
            fixture = demo_output / "synthetic-mechanics.paddle.md"
            if not fixture.exists():
                write_bytes_new(fixture, DEMO_EXAM.encode())
            self.exam_store = ExamStore(demo_root, output_dir=demo_output)
        else:
            self.exam_store = ExamStore(self.root, output_dir=exam_output)
        self.assessment_store = AssessmentStore(self.exam_store.root)
        self.run_solution_store = RunSolutionStore(self.exam_store.root)
        self._batch_manager = None

    @property
    def batch_manager(self):
        # Lazy setup keeps ordinary UI startup and synthetic workflows offline.
        from .exam_batches import BatchManager
        with self._lock:
            if self._batch_manager is None:
                self._batch_manager = BatchManager(self)
            return self._batch_manager

    def _stage(self, job_id, stage):
        with self._lock:
            self._jobs[job_id]["stage"] = stage

    def _python_counts(self, job_id, event):
        """Aggregate concurrent group counters without any question content."""
        keys = ("model_calls", "http_attempts", "python_calls", "python_failures")
        if (not isinstance(event, dict) or not isinstance(event.get("question_id"), str)
                or any(type(event.get(key)) is not int or event[key] < 0 for key in keys)):
            raise HarnessError("Invalid Python call-monitor metadata.")
        with self._lock:
            groups = self._python_job_counts.setdefault(job_id, {})
            groups[event["question_id"]] = {key: event[key] for key in keys}
            self._jobs[job_id]["python_metrics"] = {
                key: sum(group[key] for group in groups.values()) for key in keys}

    def _python_solver_client(self, job_id, settings, *, check_isolation=True, solver_pipeline="qwen_python",
                              model_override=None, temperature=0.0):
        """Keep either Python solver inside the same process-wide request queue."""
        from .__main__ import make_client
        from .python_exam import make_python_exam_client, validate_python_settings
        from .python_tool import PythonTool
        validate_python_settings(settings)
        if model_override is not None and (solver_pipeline != "qwen_python" or model_override != QWEN_FP8_MODEL):
            raise HarnessError("Select the supported Qwen endpoint for this targeted retry.")
        tool = PythonTool()
        if check_isolation and tool.check_available()["status"] != "ok":
            raise HarnessError("Isolated Python is unavailable; no model request was started.")
        sampling = {"temperature": temperature} if temperature != 0.0 else {}
        client = self._limited_client(make_client(self.root, "solver", model=model_override or expected_model(solver_pipeline), **sampling), job_id)
        override = {"model_override": model_override} if model_override is not None else {}
        return make_python_exam_client(client, python_tool=tool,
                                       on_counts=lambda event: self._python_counts(job_id, event), **override)

    def _limited_client(self, client, job_id=None):
        def waiting():
            limits = self._request_limiter.snapshot()
            if limits["cooldown_seconds"] > 0:
                message = "Swiss AI requested a cooldown; queued for automatic retry"
            else:
                message = "Queued for the next API slot (normal pacing, not an API error)"
            self._stage(job_id, message)
        on_wait = waiting if job_id else None
        on_start = (lambda: self._stage(job_id, "Waiting for model response")) if job_id else None
        return RateLimitedClient(client, self._request_limiter, on_wait=on_wait, on_start=on_start)

    def _start(self, worker, *, kind="legacy", exam_id=None, run_id=None, model=None,
               source_run_id=None, retry_part=None, assessment_id=None, source_running=False):
        with self._lock:
            if run_id in self._deleted_runs or source_run_id in self._deleted_runs:
                raise HarnessError("This saved run was deleted. Refresh the history before starting another action.")
            if len(self._active) >= MAX_ACTIVE_JOBS:
                raise HarnessError("Four experiments are already running. Wait for one to finish before starting another.")
            active = [self._jobs[identifier] for identifier in self._active]
            if source_run_id is not None:
                if any(job.get("source_run_id") == source_run_id and job.get("retry_part") == retry_part
                       for job in active):
                    raise HarnessError("This part already has a retry in progress.")
                if source_running and any(job.get("exam_id") == exam_id and job.get("model") == model
                                          and job.get("kind") in {"exam", "pdf", "demo"}
                                          for job in active):
                    raise HarnessError("Wait for the current solver run to finish before retrying its parts.")
            if assessment_id is not None and any(job.get("kind") == "assessment" and job.get("run_id") == run_id
                                                 for job in active):
                raise HarnessError("Wait for the current assessment of this run to finish before retrying a grade.")
            # Keep only a bounded amount of job metadata; saved runs live on disk.
            if len(self._jobs) >= 50:
                finished = next((identifier for identifier, job in self._jobs.items()
                                 if job["status"] != "running"), None)
                if finished is not None:
                    self._jobs.pop(finished)
            job_id = secrets.token_hex(16)
            self._jobs[job_id] = {"id": job_id, "kind": kind, "exam_id": exam_id, "model": model,
                                  "status": "running", "stage": "Preparing experiment", "run_id": run_id}
            for key, value in (("source_run_id", source_run_id), ("retry_part", retry_part),
                               ("assessment_id", assessment_id)):
                if value is not None:
                    self._jobs[job_id][key] = value
            self._active[job_id] = None

        def perform():
            try:
                with job_scope(self._question_controls, job_id):
                    result = worker(job_id)
                final = {"status": "done", "stage": "Complete", "run_id": result["run_id"] if isinstance(result, dict) else result}
                if isinstance(result, dict) and "exam_id" in result:
                    final["exam_id"] = result["exam_id"]
                if isinstance(result, dict) and "assessment_id" in result:
                    final["assessment_id"] = result["assessment_id"]
            except (HarnessError, ClientError) as exc:
                final = {"status": "failed", "stage": "Stopped", "run_id": None, "error": str(exc)}
                from .preparation_diagnostics import PreparationFailure
                if isinstance(exc, PreparationFailure):
                    final["preparation_failure"] = dict(exc.diagnostic)
            except Exception:
                final = {"status": "failed", "stage": "Stopped", "run_id": None,
                         "error": "The local operation could not finish. Check input formats and local configuration."}
            self._question_controls.close_job(job_id)
            with self._lock:
                self._jobs[job_id].update(final)
                self._active.pop(job_id, None)
                self._python_job_counts.pop(job_id, None)

        try:
            threading.Thread(target=perform, name="local-harness-job", daemon=True).start()
        except RuntimeError:
            with self._lock:
                self._jobs[job_id].update(status="failed", stage="Stopped", error="The local worker could not start.")
                self._active.pop(job_id, None)
            raise HarnessError("The local worker could not start. Try again after another experiment finishes.") from None
        return {"job_id": job_id}

    def job(self, identifier):
        with self._lock:
            if identifier not in self._jobs:
                raise HarnessError("Job not found. Reload saved experiments if the server restarted.")
            result = dict(self._jobs[identifier])
        result["question_controls"] = self._question_controls.snapshot(identifier)
        return result

    def control_question(self, payload):
        """Control one live question, without loading or changing saved results."""
        accept_received = isinstance(payload, dict) and payload.get("action") == "accept_received"
        fields = {"job_id", "control_id", "action", "revision"}
        if accept_received:
            fields.add("request_id")
        if (not isinstance(payload, dict)
                or set(payload) != fields
                or not valid_id(payload.get("job_id"))
                or not valid_id(payload.get("control_id"))
                or (accept_received and not valid_id(payload.get("request_id")))
                or payload.get("action") not in ("stop", "restart", "accept_received")
                or type(payload.get("revision")) is not int or payload["revision"] < 0):
            raise HarnessError("Select a current question and a supported action.")
        with self._lock:
            if payload["job_id"] not in self._active:
                raise HarnessError("This job has finished. Refresh its results.")
        # Socket cancellation happens outside the job lock so other jobs and
        # their progress/status requests continue normally.
        self._question_controls.action(payload["job_id"], payload["control_id"],
                                       payload["action"], payload["revision"], request_id=payload.get("request_id"))
        return {"job_id": payload["job_id"],
                "question_controls": self._question_controls.snapshot(payload["job_id"])}

    def _run_path(self, identifier):
        if not valid_id(identifier):
            raise HarnessError("Invalid experiment identifier.")
        return confined(self.results / identifier, self.results)

    def _input_path(self, run: Path):
        metadata_path = run / "ui.json"
        if not metadata_path.exists():
            return None
        metadata = read_record(confined(metadata_path, run))
        value = metadata.get("question_file")
        if not isinstance(value, str) or Path(value).is_absolute() or ".." in Path(value).parts:
            raise HarnessError("Invalid local question snapshot.")
        return confined(self.private / value, self.private)

    def status(self):
        """Operational metadata only; never reads catalog, results or credentials."""
        with self._lock:
            return {"demo_only": self.demo_only, "busy": bool(self._active), "can_delete_runs": True,
                    "can_attach_solution_pages": True,
                    "shared_solution_preparation": self.shared_solution_cache is not None,
                    "can_accept_grader_score": True,
                    "markdown_solver_mode": "numbered_groups",
                    "markdown_answer_formatting": FULL_RESPONSE_POLICY,
                    "answer_selection_available": True,
                    "plan_verify": PLAN_VERIFY_POLICY,
                    "plan_verify_python": True,
                    "can_control_questions": True,
                    "python_solver_available": True,
                    "python_solver_policy": PYTHON_SOLVER_POLICY,
                    "python_solver_model": "SwissAI-Research/Qwen/Qwen3.8-27B",
                    "python_solver_pipelines": {pipeline: expected_model(pipeline) for pipeline in sorted(PYTHON_PIPELINES)},
                    "active_job": next(iter(self._active), None),
                    "active_jobs": [{**self._jobs[identifier],
                                     "question_controls": self._question_controls.snapshot(identifier)}
                                    for identifier in self._active],
                    "max_active_jobs": MAX_ACTIVE_JOBS,
                    "rate_limit": self._request_limiter.snapshot()}

    def state(self):
        exams = self.exam_store.catalog()
        return {**self.status(), "exams": exams,
                "warnings": list(self.exam_store.history_warnings)}

    def exam_detail(self, identifier):
        # The exam page displays structured previews. Markdown diagrams are
        # loaded when preparing a run and displayed with the saved results.
        exam = self.exam_store.exam(identifier, include_markdown_images=False)
        if not self.demo_only and exam.get("available") and exam.get("structured_questions") is None and exam.get("source_mode") != "pdf_pages":
            from .course_retrieval import list_course_files
            exam["course_chunk_files"] = list_course_files(self.root)
        return exam

    def pdf_state(self):
        library = self.pdf_library
        return {"folder": str(library.root) if library.root else "",
                "documents": library.catalog()}

    def set_pdf_folder(self, payload):
        if self.demo_only:
            raise HarnessError("Direct PDF runs are disabled in demo-only mode.")
        if (not isinstance(payload, dict) or set(payload) != {"folder"}
                or not isinstance(payload["folder"], str) or not payload["folder"].strip()
                or len(payload["folder"]) > 4096 or "\x00" in payload["folder"]):
            raise HarnessError("Enter one existing local folder containing PDF exams and solutions.")
        with self._lock:
            library = PdfLibrary(Path(payload["folder"]).expanduser())
            documents = library.catalog()
            self.pdf_library = library
        return {"folder": str(library.root), "documents": documents}

    def _pdf_plan_path(self, identifier):
        if not isinstance(identifier, str) or not re.fullmatch(r"pdf_[0-9a-f]{32}", identifier):
            raise HarnessError("Select a PDF from the configured folder.")
        path = self.root / "results" / "pdf_plans" / (identifier + ".json")
        _no_symlinks(path)
        return path

    def pdf_document(self, identifier):
        document = self.pdf_library.document(identifier)
        path = self._pdf_plan_path(identifier)
        plan, warnings = None, []
        if path.exists():
            try:
                saved = strict_json(_read_text(path, None))
                plan = validate_plan(saved["plan"])
                if plan["document_id"] != identifier:
                    raise HarnessError("Saved PDF page groups belong to another document.")
                if saved.get("document_sha256") != document["sha256"]:
                    warnings.append("The PDF changed since these page groups were saved. Check the selected pages locally.")
            except (HarnessError, KeyError, ValueError, TypeError):
                warnings.append("Saved PDF page groups could not be loaded; the original file was preserved.")
                plan = None
        return {**document, "plan": plan, "warnings": warnings}

    def pdf_preview(self, payload):
        if (not isinstance(payload, dict) or set(payload) != {"document_id", "pages"}):
            raise HarnessError("Select one PDF and its page numbers to preview.")
        return {"images": self.pdf_library.render(payload["document_id"], payload["pages"])}

    def save_pdf_plan(self, payload):
        if self.demo_only:
            raise HarnessError("Direct PDF page groups are disabled in demo-only mode.")
        plan = validate_plan(payload)
        library = self.pdf_library
        document = library.document(plan["document_id"])
        solution = library.document(plan["solution_document_id"]) if plan["solution_document_id"] else None
        plan = validate_plan(plan, document, solution)
        path = self._pdf_plan_path(document["id"])
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        _no_symlinks(path)
        temporary = path.with_name("." + secrets.token_hex(16) + ".tmp")
        try:
            write_bytes_new(temporary, (json.dumps({"plan": plan, "document_sha256": document["sha256"],
                                                  "solution_sha256": solution["sha256"] if solution else None}, ensure_ascii=True) + "\n").encode())
            _no_symlinks(path)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return {"plan": plan}

    def start_pdf_run(self, payload):
        if self.demo_only:
            raise HarnessError("Direct PDF runs are disabled in demo-only mode.")
        required = {"document_id", "solution_document_id", "batches", "model"}
        if not isinstance(payload, dict) or not required <= set(payload) or set(payload) - required - {"reasoning_effort"}:
            raise HarnessError("A PDF run needs an exam, optional solution document, page groups and a solver model.")
        validate_settings(payload["model"], None, allow_default=True)
        effort = payload.get("reasoning_effort")
        if effort is not None and effort not in ("low", "high", "max"):
            raise HarnessError("Choose provider default, low, high or max reasoning effort.")
        plan = validate_plan({key: payload[key] for key in ("document_id", "solution_document_id", "batches")})
        library = self.pdf_library

        def worker(job_id):
            from .__main__ import make_client
            prepared = prepare_pages(library, plan, progress=lambda stage: self._stage(job_id, stage))
            options = {"reasoning_effort": effort} if effort is not None else {}
            client = self._limited_client(make_client(self.root, "solver", model=payload["model"].strip() or None, **options), job_id)
            run_id = run_pages(self.exam_store, prepared, client, progress=lambda stage: self._stage(job_id, stage))
            return {"run_id": run_id, "exam_id": self.exam_store.run(run_id)["exam_id"]}

        return self._start(worker, kind="pdf", exam_id=_exam_id(plan["document_id"] + ".pdf.pages.md"),
                           model=payload["model"].strip() or None)

    def exam_run_detail(self, identifier):
        run = self.exam_store.run(identifier)
        return {**run, **plan_verify_summary(run)}

    def run_solution_pages(self, identifier):
        run = self.exam_store.run(identifier)
        selection = self.run_solution_store.selection(run)
        if (not self.demo_only and not selection["assignments"]
                and run.get("answer_formatting_policy") == FULL_RESPONSE_POLICY):
            from .solution_pdf_preparation import matching_solution_pdf
            try:
                matched = matching_solution_pdf(run, self.pdf_library, self.solution_filename_map)
            except HarnessError:
                # Manual pages and text references are available without a matching file.
                pass
            else:
                selection["matching_official_pdf"] = matched["filename"]
        return selection

    def run_solution_page_setups(self, identifier):
        run = self.exam_store.run(identifier)
        if run["status"] not in {"ok", "truncated"} or not run["answers"]:
            raise HarnessError("Choose a completed run with answers before loading solution pages.")
        setups = []
        for summary in self.exam_store.exam_run_summaries(run["exam_id"]):
            if (summary["id"] == identifier or summary["exam_sha256"] != run["exam_sha256"]
                    or summary["status"] not in {"ok", "truncated"}):
                continue
            try:
                if summary["source_mode"] != "pdf_pages" and not self.run_solution_store.has_saved_pages(summary):
                    continue
                source = self.exam_store.run(summary["id"])
                selection = self.run_solution_store.reusable_selection(run, source)
            except HarnessError:
                continue
            if selection is not None:
                setups.append({**selection, "source_run_id": source["id"],
                               "model": source["model"], "created_at": source["created_at"]})
        return {"setups": setups}

    def save_run_solution_pages(self, payload):
        if self.demo_only:
            raise HarnessError("Saving solution PDF pages is disabled in synthetic demo mode.")
        required = {"run_id", "document_id", "assignments"}
        if (not isinstance(payload, dict) or not required <= payload.keys()
                or payload.keys() - required - {"document_sha256"}):
            raise HarnessError("Select a saved run, a solution PDF and pages for its answers.")
        with self._lock:
            run = self.exam_store.run(payload["run_id"])
            if run["id"] in self._deleted_runs:
                raise HarnessError("This saved run was deleted. Refresh the history before attaching solutions.")
            active = [self._jobs[identifier] for identifier in self._active]
            if any(job.get("run_id") == run["id"] or job.get("source_run_id") == run["id"]
                   for job in active):
                raise HarnessError("Wait for this run's solving or grading to finish before changing its solution pages.")
            return self.run_solution_store.save(run, self.pdf_library,
                                                {key: value for key, value in payload.items() if key != "run_id"})

    def delete_exam_runs(self, payload):
        if not isinstance(payload, dict) or set(payload) != {"run_ids"}:
            raise HarnessError("Select the saved exam runs to delete.")
        identifiers = validate_run_ids(payload["run_ids"])
        selected = set(identifiers)
        # Serialize deletion with job admission and local manual grade saves.
        # A queued action holding an older snapshot cannot recreate a deleted run.
        with self._lock:
            active = [self._jobs[identifier] for identifier in self._active]
            if any(job.get("run_id") in selected or job.get("source_run_id") in selected for job in active):
                raise HarnessError("Wait for the selected run's solving or grading to finish before deleting it.")
            solver_jobs = [job for job in active if job.get("kind") in {"exam", "pdf", "demo"}]
            if solver_jobs:
                for identifier in identifiers:
                    try:
                        record = self.exam_store.run(identifier)
                    except HarnessError:
                        if any(job.get("run_id") is None for job in solver_jobs):
                            raise HarnessError("Wait for the current solver run to finish before deleting an unreadable record.") from None
                        continue
                    if (record["status"] == "running"
                            and any(job.get("exam_id") == record["exam_id"] for job in solver_jobs)):
                        raise HarnessError("Wait for the selected run's solver to finish before deleting it.")
            result = delete_runs(self.exam_store, self.assessment_store, identifiers)
            self._deleted_runs.update(result["deleted_ids"])
            return {"deleted_run_ids": result["deleted_ids"], "deleted_assessments": result["assessment_count"],
                    "warnings": result.get("warnings", [])}

    def exam_assessments(self, identifier, *, latest_only=False):
        from .exam_scoring import unanswered_report_score
        run = self.exam_store.run(identifier)
        history = self.assessment_store.for_run(run, latest_only=latest_only)
        for assessment in history["assessments"]:
            report = unanswered_report_score(assessment)
            if report is not None:
                assessment["report_score"] = report
        try:
            bundle = self.exam_store.structured_bundle_for_run(run)
            plan = prepare_grading(run, bundle) if bundle is not None else None
        except HarnessError as exc:
            # Saved assessments remain reviewable when a current import needs
            # correcting. Starting another grade still validates the source.
            history["structured"] = {"available": False, "warnings": [str(exc)]}
            history["warnings"].append(str(exc))
            return history
        if bundle is not None:
            # Structured references are the default; same-run user edits may be
            # restored from its latest assessment without mixing other runs.
            latest = next((record for record in history["assessments"]
                           if record.get("kind", "grading") != "test"), None)
            previous = {item["answer_id"]: item for item in latest["materials"]} if latest else {}
            history["materials"] = [previous.get(item["answer_id"], item) for item in plan["materials"]]
            history["structured"] = {"available": True, "bundle_id": bundle["questions"]["exam_id"],
                                     "question_count": len(plan["inventory"]),
                                     "missing_count": sum(item["answer_id"] is None for item in plan["inventory"]),
                                     "warnings": plan["warnings"]}
        return history

    def exam_grading_setups(self, identifier, assessment_id=None):
        run = self.exam_store.run(identifier)
        if run["status"] not in {"ok", "truncated"} or not run["answers"]:
            raise HarnessError("Choose a completed run with answers before reusing a grading setup.")
        return self.assessment_store.grading_setups(run, assessment_id)

    def _finish_official_assessment(self, job_id, run, assessment, pipeline):
        """Use the same job and grader for a scoring-only child of the saved grade."""
        if not can_auto_group(assessment):
            return assessment
        if run.get("execution_mode") == "markdown_subquestions":
            from .solver_retry_policy import continuous_retry_candidates
            if any(item["eligible"] for item in continuous_retry_candidates(run)):
                return assessment
        self._stage(job_id, "Estimating missing subquestion weights within printed totals")
        try:
            return self.assessment_store.resolve_points(
                assessment["id"], run, pipeline, known_totals_only=True,
                progress=lambda stage: self._stage(job_id, stage))
        except (HarnessError, ClientError):
            # Keep the original grade visible and a manual retry available.
            with self._lock:
                self._jobs[job_id]["error"] = (
                    "Automatic point estimation could not finish. The original assessment is saved.")
            return assessment

    def start_exam_assessment(self, payload):
        if self.demo_only:
            raise HarnessError("Live assessment is disabled in the synthetic demo.")
        required = {"run_id", "model"}
        if (not isinstance(payload, dict) or not required <= set(payload)
                or set(payload) - required - {"budget", "materials", "test_answers", "solution_pdf"}):
            raise HarnessError("Assessment requires a saved run, grader model and selected answer materials.")
        use_solution_pdf = payload.get("solution_pdf", False)
        if type(use_solution_pdf) is not bool:
            raise HarnessError("Choose whether to use the matching official solution PDF.")
        model, budget = payload["model"], payload.get("budget")
        validate_settings(model, budget, allow_default=True)
        run = self.exam_store.run(payload["run_id"])
        if run.get("solver_pipeline") in PYTHON_PIPELINES:
            if model.strip() not in {"", PYTHON_GRADER_MODEL}:
                raise HarnessError("The Python pipeline keeps DeepSeek as its grader.")
            if "solution_pdf" in payload and not use_solution_pdf:
                raise HarnessError("The Python pipeline keeps official solution PDF references for grading.")
            model, use_solution_pdf = PYTHON_GRADER_MODEL, True
        elif run.get("answer_formatting_policy") == FULL_RESPONSE_POLICY and not model.strip():
            model = PYTHON_GRADER_MODEL
        if run["status"] == "running":
            raise HarnessError("Wait for this exam run to finish before grading its answers.")
        bundle = self.exam_store.structured_bundle_for_run(run)
        plan = prepare_grading(run, bundle) if bundle is not None else None
        materials = validate_materials(payload.get("materials", plan["materials"] if plan else None))
        cases = (build_structured_cases(run, materials, bundle["questions"]) if plan else build_cases(run, materials))
        cases = self.run_solution_store.apply(run, cases)
        is_test = "test_answers" in payload
        # Capture ownership before starting the worker. Batches queue their own
        # durable scoring phase after any outstanding grade and solver retries.
        estimate = not is_test and not BATCH_ASSESSMENT.get()
        if is_test:
            cases = apply_test_answers(cases, payload["test_answers"])
        if plan is not None:
            supplied = {item["answer_id"]: item for item in materials}
            for item in plan["inventory"]:
                material = supplied.get(item["answer_id"])
                if material is not None:
                    item["rubric_max_points"] = (sum(criterion["max_points"] for criterion in material["rubric"])
                                                  if material["rubric"] else None)

        def worker(job_id):
            from .__main__ import make_client
            self._stage(job_id, "Preparing custom answers for a grader test" if is_test
                        else "Preparing the selected answers for majority grading")
            client = self._limited_client(make_client(self.root, "grader", model=model.strip() or None), job_id)
            grading_materials, grading_cases = materials, cases
            marking = None
            if use_solution_pdf:
                from .solution_pdf_preparation import prepare_run_solution_pdf, apply_run_solution_pdf
                combined = run.get("answer_formatting_policy") == FULL_RESPONSE_POLICY
                solution = prepare_run_solution_pdf(
                    self.root, run, self.pdf_library,
                    lambda: self._limited_client(make_client(self.root, "structuring"), job_id),
                    progress=lambda stage: self._stage(job_id, stage),
                    **({"shared_cache": self.shared_solution_cache} if self.shared_solution_cache is not None else {}),
                    **({"combined": True} if combined else {}),
                    **({"filename_map": self.solution_filename_map} if self.solution_filename_map else {}))
                if combined:
                    from .solution_pdf_preparation import read_joint_marking
                    marking = read_joint_marking(self.root, run)
                    if marking is None and not solution["reused"]:
                        raise HarnessError("The official solution split is missing its printed points.")
                grading_cases = apply_run_solution_pdf(self.root, run, grading_cases)
                grading_materials = [{**material, "reference_solution": ""}
                                     for material in grading_materials]
            inventory = plan["inventory"] if plan else None
            metadata = {}
            if marking is not None:
                prepared = apply_joint_marking(grading_materials, grading_cases, inventory, marking,
                                               reused=solution["reused"])
            else:
                # Question-only materials and frozen crop-only maps retain their original reader.
                prepared = prepare_marking(run, grading_materials, grading_cases, inventory, client,
                                           questions=bundle["questions"] if bundle else None,
                                           **({"shared_cache": self.shared_solution_cache} if self.shared_solution_cache is not None else {}),
                                           progress=lambda stage: self._stage(job_id, stage))
            grading_materials, grading_cases = prepared["materials"], prepared["cases"]
            inventory = prepared["inventory"]
            if prepared["marking"] is not None:
                metadata["printed_marking"] = prepared["marking"]
            pipeline = MajorityGradingPipeline(client, budget=budget)
            assessment = self.assessment_store.assess(run, grading_materials, pipeline,
                                        progress=lambda stage: self._stage(job_id, stage),
                                        cases=grading_cases, inventory=inventory,
                                        kind="test" if is_test else "grading", **metadata)
            if estimate:
                assessment = self._finish_official_assessment(job_id, run, assessment, pipeline)
            return {"run_id": run["id"], "assessment_id": assessment["id"]}

        return self._start(worker, kind="assessment", exam_id=run["exam_id"], run_id=run["id"], model=model.strip() or None)

    def point_resolution_diagnostics(self, identifier):
        """Expose fixed eligibility categories without any saved exam content."""
        from .estimated_points import diagnose_grouping
        return diagnose_grouping(self.assessment_store.get(identifier))

    def resolve_exam_points(self, payload):
        """Explicit estimated allocations and whole-parent scoring from saved inputs."""
        if self.demo_only:
            raise HarnessError("Live assessment is disabled in the synthetic demo.")
        if (not isinstance(payload, dict) or "assessment_id" not in payload
                or set(payload) - {"assessment_id", "known_totals_only"}
                or ("known_totals_only" in payload and
                    (not BATCH_ASSESSMENT.get() or payload["known_totals_only"] is not True))):
            raise HarnessError("Select one saved assessment with unresolved point allocations.")
        parent = self.assessment_store.get(payload["assessment_id"])
        run = self.exam_store.run(parent["run_id"])
        known_totals_only = payload.get("known_totals_only", False)
        if known_totals_only and not can_auto_group(parent):
            raise HarnessError("No eligible printed parent total is available for automatic point estimation.")
        self.assessment_store.point_resolution_source(parent["id"], run)

        def worker(job_id):
            from .__main__ import make_client
            self._stage(job_id, "Preparing estimated allocations for unresolved parent questions")
            client = self._limited_client(make_client(self.root, "grader", model=parent["model"]), job_id)
            pipeline_class = MajorityGradingPipeline if parent["prompt_version"] == MAJORITY_PROMPT_VERSION else GradingPipeline
            pipeline = pipeline_class(client, budget=parent["budget"])
            assessment = self.assessment_store.resolve_points(parent["id"], run, pipeline,
                                        known_totals_only=known_totals_only,
                                        progress=lambda stage: self._stage(job_id, stage))
            return {"run_id": run["id"], "assessment_id": assessment["id"]}

        phase_started_at = datetime.now(timezone.utc).isoformat()
        result = self._start(worker, kind="assessment", exam_id=run["exam_id"], run_id=run["id"],
                             model=parent["model"], assessment_id=parent["id"])
        if self._batch_manager is not None and not BATCH_ASSESSMENT.get():
            self._batch_manager.bind_point_resolution(parent["id"], result["job_id"], phase_started_at)
        return result

    def retry_exam_assessment(self, payload):
        if self.demo_only:
            raise HarnessError("Live assessment is disabled in the synthetic demo.")
        if (not isinstance(payload, dict) or "assessment_id" not in payload
                or set(payload) - {"assessment_id", "question_id"}):
            raise HarnessError("Select one saved assessment to retry.")
        options = {"question_id": payload["question_id"]} if "question_id" in payload else {}
        if "question_id" in payload and not isinstance(payload["question_id"], str):
            raise HarnessError("Select one answer to grade again.")
        parent = self.assessment_store.retryable(payload["assessment_id"], **options)
        # Confirm its solver snapshot remains available for the results screen.
        run = self.exam_store.run(parent["run_id"])
        # can_auto_group checks the frozen official materials and all substantive grades.
        estimate = not BATCH_ASSESSMENT.get() and parent.get("kind", "grading") == "grading"

        def worker(job_id):
            from .__main__ import make_client
            self._stage(job_id, "Retrying only grade " + options["question_id"] if options
                        else "Preparing failed or unfinished answers for retry")
            client = self._limited_client(make_client(self.root, "grader", model=parent["model"]), job_id)
            pipeline_class = MajorityGradingPipeline if parent["prompt_version"] == MAJORITY_PROMPT_VERSION else GradingPipeline
            pipeline = pipeline_class(client)
            assessment = self.assessment_store.retry(parent["id"], pipeline,
                                       progress=lambda stage: self._stage(job_id, stage), **options)
            if estimate:
                assessment = self._finish_official_assessment(job_id, run, assessment, pipeline)
            return {"run_id": parent["run_id"], "assessment_id": assessment["id"]}

        return self._start(worker, kind="assessment", exam_id=parent["exam_id"], run_id=parent["run_id"],
                           model=parent["model"], assessment_id=parent["id"], retry_part=options or None)

    def continue_exam_assessment(self, payload):
        """Continue an official assessment after targeted descendant solver retries."""
        from copy import deepcopy
        from .grading_preparation import _criterion

        if self.demo_only:
            raise HarnessError("Live assessment is disabled in the synthetic demo.")
        if not isinstance(payload, dict) or set(payload) != {"run_id", "assessment_id"}:
            raise HarnessError("Select one saved descendant run and its previous assessment.")
        parent = self.assessment_store.get(payload["assessment_id"])
        run = self.exam_store.run(payload["run_id"])
        if parent.get("grouped_scoring") is not None:
            raise HarnessError("Grouped parent grading cannot be continued with changed solver answers; create a new assessment.")
        source = self.exam_store.run(parent["run_id"])
        if (parent["status"] == "running" or parent.get("kind", "grading") != "grading"
                or run["status"] == "running" or run["id"] == source["id"]
                or source.get("execution_mode") != "markdown_subquestions"
                or "grading_context" not in parent
                or parent["prompt_version"] != MAJORITY_PROMPT_VERSION):
            raise HarnessError("Continue a finished official assessment after targeted Markdown solver retries.")
        frozen = ("exam_id", "exam_sha256", "exam_filename", "exam_markdown", "model", "reasoning_effort",
                  "source_mode", "execution_mode", "markdown_split", "subquestion_plan", "markdown_question_images",
                  "solver_questions", "question_images", "answer_formatting_policy", "formatter_model", "requested_subquestion_policy",
                  "solver_pipeline", "python_settings", "python_policy", "answer_selection", "plan_verify", "solver_input_policy",
                  "course_retrieval", "course_passages")
        current, seen = run, set()
        while current["id"] != source["id"]:
            if (current["id"] in seen or len(seen) >= 10000 or not current.get("parent_id")
                    or any(current.get(key) != source.get(key) for key in frozen)):
                raise HarnessError("The solver retry is not a matching descendant of the assessed frozen run.")
            seen.add(current["id"])
            ancestor = self.exam_store.run(current["parent_id"])
            if current.get("question_model_overrides") or ancestor.get("question_model_overrides"):
                validate_override_ancestry(ancestor, current)
            current = ancestor
        old_answers = {item["id"]: item for item in source["answers"]}
        new_answers = {item["id"]: item for item in run["answers"]}
        successful = {answer["id"] for item in source.get("markdown_results", []) if item["status"] == "ok"
                      for answer in item["answers"]}
        if any(new_answers.get(identifier) != old_answers[identifier] for identifier in successful):
            raise HarnessError("A solver retry changed previously successful answers; their saved grades cannot be reused.")
        for case in parent["cases"]:
            answer = old_answers.get(case["question_id"])
            if (answer is None or case["answer"] != {"text": answer["answer"], "selected_option": answer["selected_option"]}
                    or not case.get("reference_images") or case["reference_solution"]):
                raise HarnessError("The previous assessment does not match its saved answers and official solution crops.")
        plan = prepare_grading(run, {"questions": run["solver_questions"]})
        previous_inventory = {item["question_id"]: item for item in parent["grading_context"]["inventory"]}
        if set(previous_inventory) != {item["question_id"] for item in plan["inventory"]}:
            raise HarnessError("The continued assessment must retain its exact original question inventory.")
        inventory = []
        for item in plan["inventory"]:
            previous = previous_inventory[item["question_id"]]
            if any(item[key] != previous[key] for key in ("problem", "subproblem")):
                raise HarnessError("The continued assessment changed its saved question labels.")
            updated = {**deepcopy(previous), "answer_id": item["answer_id"]}
            if "solver_status" in item:
                updated["solver_status"] = item["solver_status"]
            inventory.append(updated)
        marking = {question["question_id"]: (question, batch)
                   for batch in parent.get("printed_marking", {}).get("batches", []) if batch["supported"]
                   for question in batch["questions"] if question["max_points"] is not None}
        by_answer = {item["answer_id"]: item for item in inventory if item["answer_id"] is not None}
        old_materials = {item["answer_id"]: item for item in parent["materials"]}
        materials = []
        for material in plan["materials"]:
            if material["answer_id"] in old_materials:
                materials.append(deepcopy(old_materials[material["answer_id"]]))
                continue
            material = {**material, "reference_solution": ""}
            expected = by_answer[material["answer_id"]]
            printed = marking.get(expected["question_id"])
            if printed is not None and expected["max_points"] == printed[0]["max_points"]:
                material["rubric"] = [_criterion(*printed)]
            materials.append(material)
        cases = build_structured_cases(run, materials, run["solver_questions"])
        estimate = not BATCH_ASSESSMENT.get()

        def worker(job_id):
            from .__main__ import make_client
            from .solution_pdf_preparation import apply_run_solution_pdf, continue_run_solution_pdf
            self._stage(job_id, "Reusing saved grades and official solution crops for recovered answers")
            original_cases = apply_run_solution_pdf(self.root, source, parent["cases"])
            if original_cases != parent["cases"]:
                raise HarnessError("The saved assessment references differ from its frozen official solution map.")
            continued_cases = continue_run_solution_pdf(self.root, source, run, cases)
            client = self._limited_client(make_client(self.root, "grader", model=parent["model"]), job_id)
            pipeline = MajorityGradingPipeline(client)
            assessment = self.assessment_store.continue_run(
                parent["id"], run, materials, continued_cases, inventory, pipeline,
                progress=lambda stage: self._stage(job_id, stage))
            if estimate:
                assessment = self._finish_official_assessment(job_id, run, assessment, pipeline)
            return {"run_id": run["id"], "assessment_id": assessment["id"]}

        return self._start(worker, kind="assessment", exam_id=run["exam_id"], run_id=run["id"],
                           model=parent["model"], assessment_id=parent["id"])

    def retry_exam_run(self, payload):
        if self.demo_only:
            raise HarnessError("Live solver retries are disabled in the synthetic demo.")
        if (not isinstance(payload, dict)
                or set(payload) not in ({"run_id", "question_id"}, {"run_id", "batch_id"},
                                       {"run_id", "question_id", "model_override"})):
            raise HarnessError("Select one saved run and one failed question or page group to retry.")
        field = "question_id" if "question_id" in payload else "batch_id"
        if not isinstance(payload[field], str):
            raise HarnessError("Select one failed question or page group to retry.")
        part = {field: payload[field]}
        override = {"model_override": payload["model_override"]} if "model_override" in payload else {}
        if override and payload["model_override"] not in (BASE_QWEN_MODEL, QWEN_FP8_MODEL):
            raise HarnessError("Select the supported Qwen endpoint for this targeted retry.")
        parent = self.exam_store.retryable_run(payload["run_id"], **part, **override)
        inherited = effective_question_models(parent, payload[field]) if field == "question_id" else {}
        solver_model = payload.get("model_override") or inherited.get("solver_model") or parent["model"]
        formatter_model = payload.get("model_override") or inherited.get("formatter_model") or parent.get("formatter_model")
        selection = None
        if "answer_selection" in parent:
            from .answer_selection import validate_answer_selection
            selection = validate_answer_selection(parent["answer_selection"])
        formatting_only = False
        if parent.get("solver_pipeline") in PYTHON_PIPELINES and field == "question_id":
            selected = next((item for item in parent.get("markdown_results", [])
                             if item["question_id"] == payload[field]), {})
            frozen = selected.get("solver_request") or {}
            if (parent.get("answer_formatting_policy") == ANSWER_FORMATTING_POLICY
                    and frozen.get("status") == "ok" and usable_solver_finish(frozen)
                    and frozen.get("raw_response", "").strip()):
                from .markdown_subquestion_runs import retry_affected_ids
                # Descendant work may need Python even if this answer is saved.
                formatting_only = retry_affected_ids(parent, payload[field]) == {payload[field]}

        def worker(job_id):
            from .__main__ import make_client
            self._stage(job_id, "Preparing the saved question for retry" if field == "question_id"
                        else "Preparing the saved page group for retry")
            options = {"reasoning_effort": parent["reasoning_effort"]} if parent.get("reasoning_effort") else {}
            if selection is not None:
                options["temperature"] = selection["candidate_temperature"]
            if parent.get("solver_pipeline") in PYTHON_PIPELINES:
                probe = {"check_isolation": False} if formatting_only else {}
                if selection is not None:
                    probe["temperature"] = selection["candidate_temperature"]
                if parent["solver_pipeline"] != "qwen_python":
                    probe["solver_pipeline"] = parent["solver_pipeline"]
                if solver_model != parent["model"]:
                    probe["model_override"] = solver_model
                client = self._python_solver_client(job_id, parent["python_settings"], **probe)
            else:
                client = self._limited_client(make_client(self.root, "solver", model=parent["model"], **options), job_id)
            formatting = {}
            if parent.get("answer_formatting_policy") == ANSWER_FORMATTING_POLICY:
                def formatter_factory():
                    return self._limited_client(make_client(self.root, "formatter", model=formatter_model), job_id)
                formatting["formatter_factory"] = formatter_factory
            if selection is not None:
                def judge_factory():
                    return self._limited_client(make_client(self.root, "judge", model=client.model), job_id)
                formatting["judge_factory"] = judge_factory
            identifier = self.exam_store.retry_run(parent["id"], client,
                                                  progress=lambda stage: self._stage(job_id, stage),
                                                  **formatting, **part, **override)
            return {"run_id": identifier, "exam_id": parent["exam_id"]}

        return self._start(worker, kind="pdf" if field == "batch_id" else "exam", exam_id=parent["exam_id"],
                           run_id=parent["id"], model=solver_model, source_run_id=parent["id"],
                           retry_part=part, source_running=parent["status"] == "running")

    def retry_exam_preparation(self, payload):
        """Continue the same frozen exam only when no solver work exists yet."""
        if self.demo_only:
            raise HarnessError("Live preparation retries are disabled in the synthetic demo.")
        if not isinstance(payload, dict) or set(payload) != {"run_id"}:
            raise HarnessError("Select one saved exam preparation to recover.")
        parent = self.exam_store.retryable_preparation(payload["run_id"])

        def worker(job_id):
            from .__main__ import make_client
            options = {"reasoning_effort": parent["reasoning_effort"]} if parent.get("reasoning_effort") else {}
            selection = parent.get("answer_selection")
            if selection:
                options["temperature"] = selection["candidate_temperature"]
            if parent.get("solver_pipeline") in PYTHON_PIPELINES:
                kwargs = {"solver_pipeline": parent["solver_pipeline"]}
                if selection:
                    kwargs["temperature"] = selection["candidate_temperature"]
                client = self._python_solver_client(job_id, parent["python_settings"], **kwargs)
            else:
                client = self._limited_client(make_client(self.root, "solver", model=parent["model"], **options), job_id)
            def preparation_factory():
                return self._limited_client(make_client(self.root, "structuring"), job_id)
            def formatter_factory():
                return self._limited_client(make_client(self.root, "formatter", model=parent["formatter_model"]), job_id)
            def judge_factory():
                return self._limited_client(make_client(self.root, "judge", model=parent["model"]), job_id)
            identifier = self.exam_store.retry_preparation(parent["id"], client,
                preparation_factory=preparation_factory,
                formatter_factory=formatter_factory if parent.get("formatter_model") else None,
                judge_factory=judge_factory if selection else None,
                progress=lambda stage: self._stage(job_id, stage))
            return {"run_id": identifier, "exam_id": parent["exam_id"]}

        return self._start(worker, kind="exam", exam_id=parent["exam_id"], model=parent["model"],
                           run_id=parent["id"], source_run_id=parent["id"],
                           retry_part={"preparation": True})

    def start_exam_run(self, payload, *, python_policy=None,
                       solver_input_policy=DEFAULT_SOLVER_INPUT_POLICY):
        if self.demo_only:
            raise HarnessError("Live runs are disabled in the synthetic demo. Use Run demo.")
        validate_solver_input_policy(solver_input_policy)
        required = {"exam_id", "model"}
        if (not isinstance(payload, dict) or not required <= set(payload)
                or set(payload) - required - {"reasoning_effort", "budget", "solver_pipeline", "python_settings", "answer_selection", "plan_verify", "course_chunks"}):
            raise HarnessError("An exam run accepts an exam, model, output budget, reasoning effort and optional Python settings.")
        if not valid_id(payload["exam_id"]):
            raise HarnessError("Select an available extracted exam.")
        model, budget = payload["model"], payload.get("budget")
        if not isinstance(model, str) or len(model) > 512:
            raise HarnessError("Select a valid model ID.")
        if budget is not None and (type(budget) is not int or budget < 512):
            raise HarnessError("An optional output-token budget must be an integer of at least 512.")
        effort = payload.get("reasoning_effort")
        if effort is not None and (not isinstance(effort, str) or effort not in ("low", "high", "max")):
            raise HarnessError("Choose provider default, low, high or max reasoning effort.")
        solver_pipeline = payload.get("solver_pipeline", "baseline")
        if not isinstance(solver_pipeline, str) or solver_pipeline not in ({"baseline"} | PYTHON_PIPELINES):
            raise HarnessError("Select the standard solver, Qwen with Python, or DeepSeek with Python.")
        selection = None
        if "answer_selection" in payload:
            from .answer_selection import validate_answer_selection
            selection = validate_answer_selection(payload["answer_selection"])
        python_options = {}
        if solver_pipeline in PYTHON_PIPELINES:
            from .python_exam import validate_python_settings
            from .python_solver import PYTHON_SOLVER_POLICIES, PYTHON_SOLVER_POLICY
            python_policy = PYTHON_SOLVER_POLICY if python_policy is None else python_policy
            if not isinstance(python_policy, str) or python_policy not in PYTHON_SOLVER_POLICIES:
                raise HarnessError("Invalid frozen Python execution policy.")
            if solver_input_policy is not None and python_policy != PYTHON_SOLVER_POLICY:
                raise HarnessError("Compact Python inputs require the current Python execution policy.")
            selected_model = expected_model(solver_pipeline)
            if model.strip() not in {"", selected_model} or effort is not None:
                raise HarnessError("Use the selected Python pipeline model with provider-default reasoning.")
            model = selected_model
            python_options = {"solver_pipeline": solver_pipeline,
                              "python_settings": validate_python_settings(payload.get("python_settings")),
                              "python_policy": python_policy}
        elif "python_settings" in payload or python_policy is not None:
            raise HarnessError("Python call limits require a Python solver pipeline.")
        exam = self.exam_store.exam(payload["exam_id"])
        plan_verify = validate_plan_verify({**payload, **python_options}, exam)
        course_options = {}
        if "course_chunks" in payload:
            from .course_retrieval import valid_course_filename
            if (not valid_course_filename(payload["course_chunks"]) or exam.get("structured_questions") is not None
                    or exam.get("source_mode") == "pdf_pages"):
                raise HarnessError("Select a Markdown exam and a course chunks JSONL file.")
            course_options["course_chunks"] = payload["course_chunks"]
        if not exam.get("available", True):
            raise HarnessError("This extracted exam is no longer available for a new run.")
        if exam.get("image_error"):
            raise HarnessError(exam["image_error"])
        if (solver_pipeline in PYTHON_PIPELINES or selection is not None) and exam.get("structured_questions") is not None:
            raise HarnessError("Select a Markdown exam to use numbered questions with Python.")

        def worker(job_id):
            from .__main__ import make_client
            self._stage(job_id, "Preparing saved questions" if exam.get("structured_questions") is not None
                        else "Preparing a reusable Markdown question split")
            options = {"reasoning_effort": effort} if effort is not None else {}
            if selection is not None:
                options["temperature"] = selection["candidate_temperature"]
            if solver_pipeline in PYTHON_PIPELINES:
                selected = {"solver_pipeline": solver_pipeline} if solver_pipeline != "qwen_python" else {}
                if selection is not None:
                    selected["temperature"] = selection["candidate_temperature"]
                client = self._python_solver_client(job_id, python_options["python_settings"], **selected)
            else:
                client = self._limited_client(make_client(self.root, "solver", model=model.strip() or None, **options), job_id)
            # Construct a structuring client only when split or dependency planning is needed.
            def preparation_factory():
                return self._limited_client(make_client(self.root, "structuring"), job_id)
            selection_options = {"plan_verify": plan_verify} if plan_verify is not None else {}
            if selection is not None:
                def judge_factory():
                    return self._limited_client(make_client(self.root, "judge", model=client.model), job_id)
                selection_options = {"answer_selection": selection, "judge_factory": judge_factory}
            return self.exam_store.run_exam(payload["exam_id"], client, budget,
                                           progress=lambda stage: self._stage(job_id, stage),
                                           per_question=True, markdown_groups=True, markdown_subquestions=True,
                                           markdown_numbered_groups=True,
                                           solver_input_policy=solver_input_policy,
                                           preparation_factory=preparation_factory,
                                           **python_options, **selection_options,
                                           **course_options)

        return self._start(worker, kind="exam", exam_id=payload["exam_id"], model=model.strip() or None)

    def start_exam_demo(self):
        if not self.demo_only:
            raise HarnessError("The synthetic exam demo is available only in demo-only mode.")
        identifier = self.exam_store.catalog()[0]["id"]

        def worker(job_id):
            self._stage(job_id, "Preparing scripted baseline answers — no model or network")
            return self.exam_store.run_exam(identifier, ExamDemoClient())

        return self._start(worker, kind="demo", exam_id=identifier)

    def accept_grader_score(self, payload):
        if (not isinstance(payload, dict)
                or set(payload) != {"run_id", "assessment_id", "revision"}
                or not isinstance(payload["run_id"], str)
                or not isinstance(payload["assessment_id"], str)
                or type(payload["revision"]) is not int or payload["revision"] < 0):
            raise HarnessError("Select a saved grader assessment and the current grading revision.")
        with self._lock:
            if payload["run_id"] in self._deleted_runs:
                raise HarnessError("This saved run was deleted. Refresh the history before accepting a grader score.")
            run = self.exam_store.run(payload["run_id"])
            active = [self._jobs[identifier] for identifier in self._active]
            if run["status"] == "running" or any(
                    job.get("run_id") == run["id"] or job.get("source_run_id") == run["id"]
                    for job in active):
                raise HarnessError("Wait for this run's solving or grading to finish before accepting its score.")
            # Only IDs and a revision cross the UI boundary. The saved assessment
            # supplies every mark; accepting it makes no model or credential call.
            return accept_saved_grader_score(self.exam_store, self.assessment_store, **payload)

    def manual_grade(self, payload):
        if not isinstance(payload, dict) or set(payload) != {"run_id", "revision", "finalized", "items"}:
            raise HarnessError("Manual grading accepts marks and notes for one saved run only.")
        identifier = payload["run_id"]
        if not valid_id(identifier):
            raise HarnessError("Select a saved exam run.")
        # Saving marks never constructs an API client or reads credentials.
        with self._lock:
            if self.exam_store.run(identifier)["status"] == "running":
                raise HarnessError("Wait for this exam run to finish before saving manual marks.")
            return self.exam_store.save_grades(identifier, {key: payload[key] for key in ("revision", "finalized", "items")})

    def legacy_state(self):
        """Retained for legacy run compatibility; not used by the exam interface."""
        runs = []
        if self.results.exists():
            candidates = [p for p in self.results.iterdir() if not p.is_symlink() and p.is_dir() and valid_id(p.name)]
            for path in sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)[:100]:
                try:
                    manifest, _ = load_run(path)
                    if self.demo_only and manifest["kind"] != "synthetic_offline":
                        continue
                    title = "Saved experiment"
                    question_path = self._input_path(path)
                    if question_path:
                        title = str(read_jsonl(question_path)[0]["question"])[:100]
                    elif manifest["kind"] == "synthetic_offline":
                        title = "Synthetic grading example"
                    else:
                        title = str(manifest["questions"][0]["id"])
                    runs.append({"id": path.name, "title": title, "created_at": manifest["created_at"],
                                 "model": manifest["solver_model"], "kind": manifest["kind"],
                                 "modes": manifest["modes"], "question_count": len(manifest["questions"])})
                except (OSError, ValueError, TypeError, KeyError):
                    # A partial or invalid run is never presented as a complete result.
                    continue
        return {**self.status(), "runs": runs}

    def detail(self, identifier):
        path = self._run_path(identifier)
        manifest, records = load_run(path)
        if self.demo_only and manifest["kind"] != "synthetic_offline":
            raise HarnessError("Demo mode only opens synthetic experiments.")
        question_path = self._input_path(path)
        question, images = None, []
        if question_path:
            questions = load_questions(question_path, self.private)
            if len(questions) == 1:
                question = questions[0]["question"]
                images = [p["image_url"]["url"] for p in questions[0]["_content"] if p["type"] == "image_url"]
        evaluations = []
        for folder in sorted(path.iterdir()):
            if folder.is_symlink() or not folder.is_dir() or not valid_id(folder.name):
                continue
            report_path = folder / "report.json"
            if not report_path.exists():
                continue
            report = read_record(confined(report_path, path))
            grades = []
            for record in records:
                grade_path = folder / f"{record['mode']}--{record['id']}.json"
                if grade_path.exists():
                    grades.append(read_record(confined(grade_path, path)))
            evaluations.append({"name": folder.name, "report": report, "grades": grades})
        evaluations.sort(key=lambda item: item["report"].get("created_at", ""))
        public_manifest = {key: manifest[key] for key in ("created_at", "solver_model", "kind", "total_output_token_budget", "modes")}
        return {"id": identifier, "question": question, "images": images, "manifest": public_manifest,
                "records": records, "evaluations": evaluations, "can_grade": question_path is not None and len(manifest["questions"]) == 1}

    def models(self):
        if self.demo_only:
            raise HarnessError("Model discovery is disabled in offline demo mode.")
        from .__main__ import make_client
        return {"models": self._limited_client(make_client(self.root, "solver", model="model-list-only")).list_models()}

    def _prepare_input(self, identifier, question, images):
        directory = confined(self.private / "ui" / identifier, self.private)
        directory.mkdir(parents=True, mode=0o700, exist_ok=False)
        filenames = []
        for index, (extension, data) in enumerate(images):
            filename = f"figure-{index + 1}.{extension}"
            write_bytes_new(directory / filename, data)
            filenames.append(filename)
        question_path = directory / "questions.jsonl"
        write_row(question_path, {"id": "chat-question", "question": question, "images": filenames, "split": "dev"})
        return question_path, load_questions(question_path, self.private)

    @staticmethod
    def _images(items):
        if not isinstance(items, list) or len(items) > 8:
            raise HarnessError("Attach up to eight PNG or JPEG question figures.")
        images = []
        for item in items:
            if not isinstance(item, dict) or set(item) != {"data"} or not isinstance(item["data"], str):
                raise HarnessError("Invalid image attachment.")
            match = re.fullmatch(r"data:image/(png|jpeg);base64,([A-Za-z0-9+/=]+)", item["data"])
            if not match:
                raise HarnessError("Only inline PNG and JPEG images are accepted.")
            try:
                data = base64.b64decode(match.group(2), validate=True)
            except (ValueError, binascii.Error):
                raise HarnessError("Invalid image encoding.") from None
            if len(data) > 8_000_000 or not data:
                raise HarnessError("Each image must be smaller than 8 MB.")
            extension = "png" if match.group(1) == "png" else "jpg"
            prefix = b"\x89PNG\r\n\x1a\n" if extension == "png" else b"\xff\xd8\xff"
            if not data.startswith(prefix):
                raise HarnessError("The image format does not match its content.")
            images.append((extension, data))
        return images

    def start_run(self, payload):
        if self.demo_only:
            raise HarnessError("Live inference is disabled in offline demo mode. Use the synthetic demo.")
        required = {"question", "mode", "model", "vision", "images"}
        if (not isinstance(payload, dict) or not required <= set(payload)
                or set(payload) - required - {"budget"}):
            raise HarnessError("Run requests may contain questions and settings only, never reference answers or rubrics.")
        question, mode, model = (payload[k] for k in ("question", "mode", "model"))
        budget = payload.get("budget")
        if not isinstance(question, str) or not question.strip():
            raise HarnessError("Enter a nonempty question.")
        if mode != "baseline":
            raise HarnessError(HARNESS_PLACEHOLDER_MESSAGE)
        if not isinstance(model, str) or len(model) > 512:
            raise HarnessError("Select a valid model ID.")
        if budget is not None and (type(budget) is not int or budget < 512):
            raise HarnessError("An optional output-token budget must be an integer of at least 512.")
        if type(payload["vision"]) is not bool:
            raise HarnessError("Invalid vision setting.")
        images = self._images(payload["images"])
        if images and not payload["vision"]:
            raise HarnessError("Select a vision-capable model and enable vision to use figures.")

        def worker(job_id):
            from .__main__ import make_client
            client = self._limited_client(make_client(self.root, "solver", model=model.strip() or None), job_id)
            identifier = new_name("chat")
            question_path, questions = self._prepare_input(identifier, question, images)
            traced = self._progress_client(client, job_id)
            run_experiment(traced, questions, self._run_path(identifier), ["baseline"], budget)
            write_new(self._run_path(identifier) / "ui.json", {"question_file": question_path.relative_to(self.private).as_posix()})
            return identifier

        return self._start(worker)

    def _progress_client(self, client, job_id):
        app = self

        class ProgressClient:
            model = client.model
            temperature = client.temperature

            def complete(self, messages, max_tokens):
                system = messages[0]["content"]
                if "provisional engineering answer grader" in system:
                    stage = "Grading answers against the rubric"
                elif "restricted numerical calculator" in system:
                    stage = "Harness placeholder · planning equations"
                elif "local calculator results" in system:
                    stage = "Harness placeholder · checking the final answer"
                else:
                    stage = "Baseline · solving the question"
                app._stage(job_id, stage)
                return client.complete(messages, max_tokens=max_tokens)

        progress = ProgressClient()
        stream = getattr(client, "complete_json", None)
        if callable(stream):
            def complete_json(messages, max_tokens=None, *, validate):
                app._stage(job_id, "Grading answers against the rubric")
                return stream(messages, max_tokens=max_tokens, validate=validate)
            progress.complete_json = complete_json
        return progress

    def start_demo(self):
        def worker(job_id):
            from .__main__ import DemoClient
            identifier = new_name("demo")
            question = "An ideal cart of mass 12 kg accelerates at 3 m/s^2. What is the net force? Give the result in N and explain the governing equation."
            question_path, questions = self._prepare_input(identifier, question, [])
            run_experiment(self._progress_client(DemoClient(), job_id), questions, self._run_path(identifier),
                           ["baseline"], None, "synthetic_offline")
            write_new(self._run_path(identifier) / "ui.json", {"question_file": question_path.relative_to(self.private).as_posix()})
            reference = {"chat-question": {"id": "chat-question", "numeric": {"value": 36, "unit": "N", "atol": 0.01, "rtol": 0}}}
            evaluate_run(self._run_path(identifier), reference, "numeric")
            return identifier

        return self._start(worker)

    def start_grade(self, payload):
        allowed = {"run_id", "method", "numeric", "reference_answer", "rubric", "grader_model", "vision"}
        if not isinstance(payload, dict) or set(payload) - allowed or not {"run_id", "method"} <= set(payload):
            raise HarnessError("Invalid grading request.")
        identifier, method = payload["run_id"], payload["method"]
        run = self._run_path(identifier)
        manifest, _ = load_run(run)
        if self.demo_only and (method == "rubric" or manifest["kind"] != "synthetic_offline"):
            raise HarnessError("Only local synthetic numeric grading is available in demo mode.")
        if method not in {"numeric", "rubric"}:
            raise HarnessError("Select numeric or rubric grading.")
        if len(manifest["questions"]) != 1 or self._input_path(run) is None:
            raise HarnessError("Use the command-line evaluator for saved batch experiments.")
        if type(payload.get("vision", False)) is not bool:
            raise HarnessError("Invalid grader vision setting.")
        grader_model = payload.get("grader_model", "")
        if not isinstance(grader_model, str) or len(grader_model) > 512:
            raise HarnessError("Select a valid grader model ID.")
        row = {"id": manifest["questions"][0]["id"]}
        if method == "numeric":
            row["numeric"] = payload.get("numeric")
        else:
            row["rubric"] = payload.get("rubric")
            row["reference_answer"] = payload.get("reference_answer", "")

        def worker(job_id):
            from .__main__ import make_client
            self._stage(job_id, "Preparing separate grading")
            question_path = self._input_path(run)
            reference_path = confined(question_path.parent / (new_name("references") + ".jsonl"), self.private)
            write_row(reference_path, row)
            references = load_answers(reference_path, self.private)
            client, questions = None, None
            if method == "rubric":
                questions = load_questions(question_path, self.private)
                if any(q.get("images") for q in questions) and not payload.get("vision", False):
                    raise HarnessError("Enable vision and select a vision-capable grader for this question.")
                client = self._progress_client(self._limited_client(make_client(self.root, "grader", model=grader_model.strip() or None), job_id), job_id)
            evaluate_run(run, references, method, questions=questions, client=client, evaluation_name=new_name("grade"))
            return identifier

        return self._start(worker)


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        # Suppress tracebacks, request bodies and client identifiers.
        pass

    def server_close(self):
        manager = getattr(getattr(self, "app", None), "_batch_manager", None)
        if manager is not None:
            manager.close()
        super().server_close()


DEFAULT_SHARED_SOLUTION_CACHE = Path(__file__).resolve().parents[1] / "private" / "solution_preparations"


def make_server(root: Path, port=8765, demo_only=False, exam_output=None, pdf_folder=None,
                solution_map=None, shared_solution_cache=DEFAULT_SHARED_SOLUTION_CACHE) -> LocalServer:
    app = UIApp(root, demo_only, exam_output=exam_output, pdf_folder=pdf_folder,
                solution_map=solution_map, shared_solution_cache=shared_solution_cache)

    class Handler(BaseHTTPRequestHandler):
        server_version = "LocalHarness"
        sys_version = ""

        def log_message(self, *args):
            pass

        def setup(self):
            super().setup()
            self.connection.settimeout(20)

        def _send(self, status, data, mime="application/json; charset=utf-8"):
            if not isinstance(data, bytes):
                data = json.dumps(data, ensure_ascii=True, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)

        def _authorize(self, api):
            expected = f"127.0.0.1:{self.server.server_port}"
            if self.headers.get("Host") != expected:
                raise HarnessError("Open this app using its 127.0.0.1 address.")
            origin = self.headers.get("Origin")
            if origin is not None and origin != "http://" + expected:
                raise HarnessError("Cross-origin requests are not allowed.")
            if self.headers.get("Sec-Fetch-Site") == "cross-site":
                raise HarnessError("Cross-site requests are not allowed.")
            if api and not secrets.compare_digest(self.headers.get("X-UI-Token", ""), app.token):
                raise HarnessError("Refresh this local app to restore its session.")

        def do_GET(self):
            try:
                parsed = urlsplit(self.path)
                if parsed.query or parsed.netloc or parsed.fragment:
                    raise HarnessError("Use a local route without query parameters.")
                path = parsed.path
                self._authorize(path.startswith("/api/"))
                if path in WEB_FILES:
                    filename, mime = WEB_FILES[path]
                    data = (Path(__file__).parent / "web" / filename).read_bytes()
                    if filename in {"index.html", "batch-results.html"}:
                        data = data.replace(b"__UI_TOKEN__", app.token.encode("ascii"))
                    self._send(200, data, mime)
                elif path == "/api/state":
                    self._send(200, app.state())
                elif path == "/api/status":
                    self._send(200, app.status())
                elif path.startswith("/api/assessment-point-resolution-candidates/"):
                    self._send(200, app.point_resolution_diagnostics(
                        path.removeprefix("/api/assessment-point-resolution-candidates/")))
                elif path == "/api/exam-batches":
                    self._send(200, {"batches": app.batch_manager.list()})
                elif path.startswith("/api/exam-batches-solver-retry-candidates/"):
                    self._send(200, app.batch_manager.solver_retry_candidates(
                        path.removeprefix("/api/exam-batches-solver-retry-candidates/")))
                elif path.startswith("/api/exam-batches/"):
                    self._send(200, app.batch_manager.get(path.removeprefix("/api/exam-batches/")))
                elif path == "/api/pdf-library":
                    self._send(200, app.pdf_state())
                elif path.startswith("/api/pdf-documents/"):
                    self._send(200, app.pdf_document(path.removeprefix("/api/pdf-documents/")))
                elif path.startswith("/api/exams/"):
                    self._send(200, app.exam_detail(path.removeprefix("/api/exams/")))
                elif path.startswith("/api/exam-runs/"):
                    self._send(200, app.exam_run_detail(path.removeprefix("/api/exam-runs/")))
                elif path.startswith("/api/run-solution-pages/"):
                    self._send(200, app.run_solution_pages(path.removeprefix("/api/run-solution-pages/")))
                elif path.startswith("/api/run-solution-page-setups/"):
                    identifier = path.removeprefix("/api/run-solution-page-setups/")
                    self._send(200, app.run_solution_page_setups(identifier))
                elif path.startswith("/api/exam-grading-setups/"):
                    identifier, separator, assessment_id = path.removeprefix("/api/exam-grading-setups/").partition("/")
                    self._send(200, app.exam_grading_setups(identifier, assessment_id if separator else None))
                elif path.startswith("/api/exam-assessments/"):
                    identifier = path.removeprefix("/api/exam-assessments/")
                    latest_only = identifier.endswith("/latest")
                    self._send(200, app.exam_assessments(identifier.removesuffix("/latest"), latest_only=latest_only))
                elif re.fullmatch(r"/api/jobs/[a-f0-9]{32}", path):
                    self._send(200, app.job(path.rsplit("/", 1)[1]))
                elif path.startswith("/api/runs/"):
                    self._send(200, app.detail(path.removeprefix("/api/runs/")))
                elif path == "/favicon.ico":
                    self._send(204, b"", "image/x-icon")
                else:
                    self._send(404, {"error": "Page not found."})
            except (HarnessError, ClientError) as exc:
                self._send(400, {"error": str(exc)})
            except Exception:
                self._send(400, {"error": "This local result could not be opened. Check its files locally."})

        def do_POST(self):
            try:
                self._authorize(True)
                if self.headers.get("Content-Type", "").split(";", 1)[0] != "application/json":
                    raise HarnessError("Send a JSON request.")
                if self.headers.get("Transfer-Encoding") or self.headers.get("Content-Encoding", "identity") != "identity":
                    raise HarnessError("Encoded request bodies are not accepted.")
                try:
                    length = int(self.headers.get("Content-Length", ""))
                except ValueError:
                    raise HarnessError("Invalid request length.") from None
                if length <= 0:
                    raise HarnessError("Invalid request length.")
                data = self.rfile.read(length)
                if len(data) != length:
                    raise HarnessError("Incomplete request.")
                payload = strict_json(data.decode("utf-8"))
                if self.path == "/api/exam-batches":
                    from .exam_batches import creation_reference_policy
                    creation_reference_policy(payload)
                    result = app.batch_manager.create(payload)
                elif self.path == "/api/exam-batches-resume":
                    if not isinstance(payload, dict) or set(payload) != {"batch_id"}:
                        raise HarnessError("Select a saved batch to resume its queued experiments.")
                    result = app.batch_manager.resume(payload["batch_id"])
                elif self.path == "/api/exam-batches-grading-retries":
                    if not isinstance(payload, dict) or set(payload) != {"batch_id"}:
                        raise HarnessError("Select a saved batch to keep retrying unresolved grades.")
                    result = app.batch_manager.enable_continuous_grading(payload["batch_id"])
                elif self.path == "/api/exam-batches-solver-retry-policy":
                    if (not isinstance(payload, dict) or set(payload) != {"batch_id", "solver_retry_policy"}
                            or payload["solver_retry_policy"] != "until_solved_except_504"):
                        raise HarnessError("Select a saved batch and the retry-until-solved-except-504 policy.")
                    result = app.batch_manager.enable_continuous_solving(payload)
                elif self.path == "/api/exam-batches-solver-retry-limit":
                    result = app.batch_manager.set_solver_retry_limit(payload)
                elif self.path == "/api/exam-batches-solutions":
                    if not isinstance(payload, dict) or set(payload) != {"batch_id"}:
                        raise HarnessError("Select a saved batch to grade with its official solution PDFs.")
                    result = app.batch_manager.use_solution_pdfs(payload["batch_id"])
                elif self.path == "/api/exam-batches-solver-recovery":
                    if not isinstance(payload, dict) or set(payload) != {"batch_id", "item_ids"}:
                        raise HarnessError("Select the interrupted batch entries whose unfinished solving should resume.")
                    result = app.batch_manager.retry_unfinished_solving(payload)
                elif self.path == "/api/exam-batches-solver-retries":
                    if not isinstance(payload, dict) or set(payload) != {"batch_id", "request_id"}:
                        raise HarnessError("Select a saved batch and a retry request identifier for its non-504 solver failures.")
                    result = app.batch_manager.authorize_solver_retries(payload)
                elif self.path == "/api/exam-batches-solver-missing":
                    if not isinstance(payload, dict) or set(payload) != {"batch_id", "item_id", "question_ids", "request_id"}:
                        raise HarnessError("Select one saved batch entry and its unattempted subquestions to resume.")
                    result = app.batch_manager.authorize_missing_solving(payload)
                elif self.path == "/api/exam-batches-solver-diagnostics":
                    if (not isinstance(payload, dict) or set(payload) not in
                            ({"batch_id", "item_id", "question_ids", "request_id"},
                             {"batch_id", "item_id", "question_ids", "request_id", "model_override"})
                            or ("model_override" in payload and payload["model_override"] not in
                                (BASE_QWEN_MODEL, QWEN_FP8_MODEL))):
                        raise HarnessError("Select one saved batch entry and its failed solver groups for a diagnostic retry.")
                    result = app.batch_manager.authorize_diagnostic_solving(payload)
                elif self.path == "/api/exam-batches-retry-unfinished":
                    if not isinstance(payload, dict) or set(payload) != {"batch_id", "item_ids"}:
                        raise HarnessError("Select the interrupted batch entries whose unfinished grades should resume.")
                    result = app.batch_manager.retry_unfinished_grading(payload)
                elif self.path == "/api/exam-batches-retry-failed":
                    if not isinstance(payload, dict) or set(payload) != {"batch_id", "item_ids"}:
                        raise HarnessError("Select the batch entries whose failed grades should retry.")
                    result = app.batch_manager.retry_failed_grading(payload)
                elif self.path == "/api/exam-batches-point-resolution":
                    if not isinstance(payload, dict) or set(payload) != {"batch_id", "item_ids"}:
                        raise HarnessError("Select a campaign and its entries with unresolved point allocations.")
                    result = app.batch_manager.resolve_points(payload)
                elif self.path == "/api/pdf-folder":
                    result = app.set_pdf_folder(payload)
                elif self.path == "/api/pdf-preview":
                    result = app.pdf_preview(payload)
                elif self.path == "/api/pdf-plan":
                    result = app.save_pdf_plan(payload)
                elif self.path == "/api/run-solution-pages":
                    result = app.save_run_solution_pages(payload)
                elif self.path == "/api/pdf-run":
                    result = app.start_pdf_run(payload)
                elif self.path == "/api/exam-run":
                    result = app.start_exam_run(payload)
                elif self.path == "/api/exam-run-retry":
                    result = app.retry_exam_run(payload)
                elif self.path == "/api/question-control":
                    result = app.control_question(payload)
                elif self.path == "/api/exam-runs-delete":
                    result = app.delete_exam_runs(payload)
                elif self.path == "/api/manual-grade":
                    result = app.manual_grade(payload)
                elif self.path == "/api/exam-assessment-accept":
                    result = app.accept_grader_score(payload)
                elif self.path == "/api/exam-assess":
                    result = app.start_exam_assessment(payload)
                elif self.path == "/api/exam-assess-retry":
                    result = app.retry_exam_assessment(payload)
                elif self.path == "/api/assessment-point-resolution":
                    result = app.resolve_exam_points(payload)
                elif self.path == "/api/exam-demo" and payload == {}:
                    result = app.start_exam_demo()
                elif self.path == "/api/run":
                    result = app.start_run(payload)
                elif self.path == "/api/grade":
                    result = app.start_grade(payload)
                elif self.path == "/api/demo" and payload == {}:
                    result = app.start_demo()
                elif self.path == "/api/models" and payload == {}:
                    result = app.models()
                else:
                    raise HarnessError("Unknown action or invalid request.")
                self._send(200, result)
            except (HarnessError, ClientError) as exc:
                self._send(400, {"error": str(exc)})
            except Exception:
                self._send(400, {"error": "The request could not be processed. No provider details are exposed."})

    server = LocalServer(("127.0.0.1", port), Handler)
    server.app = app
    return server


def serve(root: Path, port=8765, demo_only=False, exam_output=None, pdf_folder=None, solution_map=None):
    if type(port) is not int or not 1024 <= port <= 65535:
        raise HarnessError("Choose a local port from 1024 to 65535.")
    try:
        options = {"pdf_folder": pdf_folder} if pdf_folder is not None else {}
        if solution_map is not None:
            options["solution_map"] = solution_map
        server = make_server(root, port, demo_only, exam_output=exam_output, **options)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        alternative = port + 1 if port < 65535 else port - 1
        raise HarnessError(
            f"Port {port} is already in use. Stop the existing server first, "
            f"or start this UI with --port {alternative}.") from None
    print(f"Local exam UI: http://127.0.0.1:{server.server_port}", flush=True)
    print("Offline demo mode." if demo_only else "No API requests occur until you choose a live action in the UI.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
