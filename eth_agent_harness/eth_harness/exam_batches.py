"""Persistent, aggregate-only campaigns using the UI's existing job scheduler.

This coordinator never creates a model client. Every solve and assessment goes
through UIApp, so manual work and campaigns share concurrency and rate limits.
An uncertain launch is never retried automatically after a process restart.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import threading
import uuid

from .exams import EXAM_ID, RUN_ID, _no_symlinks, _read_text
from .python_solver import PYTHON_SOLVER_POLICY, QWEN_SOLVER_MODEL
from .storage import HarnessError, strict_json


BATCH_ID = re.compile(r"batch_[0-9a-f]{32}\Z")
ACTIVE = {"starting_solver", "solving", "starting_grader", "grading"}
PENDING = {"queued", "queued_grading"}
TERMINAL = {"complete", "partial", "failed", "interrupted"}
MAX_QUESTION_ATTEMPTS = 3  # Initial request plus two authorized failure retries.
SCORE_FIELDS = {
    "status", "label", "policy", "points", "max_points", "percent", "total",
    "graded_count", "missing_count", "failed_count", "unassessable_count",
    "pending_count", "conflict_count", "points_are_subtotal", "review_required", "warnings",
}
RECORD_FIELDS = {"schema_version", "id", "name", "created_at", "updated_at", "status",
                 "exams", "models", "grader_model", "items", "summary", "reference_policy", "grading_retry_policy", "solver_retry_requests"}
ITEM_FIELDS = {"id", "exam_id", "exam_sha256", "model", "status", "job_id", "run_id", "assessment_id",
               "solver", "grading", "score", "human_score", "error", "started_at", "finished_at",
               "_known_assessments", "_phase_started_at", "_retry_affected", "retry_phase", "retry_question_id",
               "attempts", "solver_attempt_counts", "grading_attempt_counts",
               "grading_reference_policy", "grading_history", "_grading_recovery_targets", "retry_not_before",
               "_solver_recovery_targets", "_solver_recovery_receipts", "solver_retry_allowances", "_solver_retry"}
REFERENCE_POLICIES = {"available_materials", "solution_pdf"}
GRADING_RETRY_POLICIES = {"bounded", "until_graded"}
CREATE_FIELDS = {"name", "exam_ids", "models", "grader_model"}
REASONING_CONFIG_FIELDS = {"reasoning_effort"}
SOLVER_PROVENANCE_FIELDS = {"execution_mode", "answer_formatting_policy", "formatter_model", "subquestion_policy"}
PYTHON_CONFIG_FIELDS = {"solver_pipeline", "python_settings"}
PYTHON_SUMMARY_FIELDS = PYTHON_CONFIG_FIELDS | {"python_policy", "python_counts"}
PYTHON_COUNTERS = {"model_calls", "http_attempts", "python_calls", "python_failures"}
PYTHON_GRADER_MODEL = "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017"
SOLVER_START_ERROR = "The solver could not start. Check exam availability and model configuration."
GRADING_HISTORY_FIELDS = {"reference_policy", "assessment_id", "grading", "score", "human_score",
                          "attempts", "attempt_counts"}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _text(value, *, empty=False):
    return (isinstance(value, str) and (empty or bool(value.strip()))
            and not any(ord(char) < 32 for char in value))


def _uuid(value):
    try:
        return isinstance(value, str) and str(uuid.UUID(value)) == value
    except (ValueError, TypeError, AttributeError):
        return False


def _python_settings(payload):
    """Return validated opt-in settings; old campaigns remain baseline-shaped."""
    pipeline = payload.get("solver_pipeline", "baseline")
    if pipeline not in ("baseline", "qwen_python"):
        raise HarnessError("Select the baseline or Qwen Python solver pipeline.")
    if pipeline == "baseline":
        if "python_settings" in payload:
            raise HarnessError("Python limits require the Qwen Python pipeline.")
        return None
    settings = payload.get("python_settings", {"max_model_calls": 8, "max_python_calls": 6})
    if (not isinstance(settings, dict) or set(settings) != {"max_model_calls", "max_python_calls"}
            or type(settings["max_model_calls"]) is not int or not 1 <= settings["max_model_calls"] <= 100
            or type(settings["max_python_calls"]) is not int or not 0 <= settings["max_python_calls"] <= 100):
        raise HarnessError("Use 1..100 model calls and 0..100 Python calls per numbered question.")
    return deepcopy(settings)


def _validate_python_campaign(payload):
    settings = _python_settings(payload)
    if settings is not None and (payload.get("models") != [QWEN_SOLVER_MODEL]
                                 or payload.get("grader_model") != PYTHON_GRADER_MODEL
                                 or payload.get("reference_policy", "solution_pdf") != "solution_pdf"):
        raise HarnessError("Qwen Python campaigns require Qwen as solver, DeepSeek as grader and official solution PDFs.")
    return settings


def _reasoning_effort(payload):
    """Validate an optional Standard solver setting without changing old records."""
    effort = payload.get("reasoning_effort")
    if effort is None:
        return None
    if not isinstance(effort, str) or effort not in ("low", "high", "max"):
        raise HarnessError("Choose provider default, low, high or max reasoning effort.")
    if payload.get("solver_pipeline", "baseline") != "baseline":
        raise HarnessError("The Python pipeline uses provider-default reasoning.")
    models = payload.get("models")
    if (not isinstance(models, list) or not models
            or any(not isinstance(model, str)
                   or model.rsplit("/", 1)[-1].casefold() not in {"glm-5.3", "glm-5.3-flash"}
                   for model in models)):
        raise HarnessError("Explicit reasoning effort requires GLM-5.3 or GLM-5.3-Flash solvers.")
    return effort


def creation_reference_policy(payload):
    """Validate the creation envelope without loading exams or starting work."""
    if (not isinstance(payload, dict)
            or not CREATE_FIELDS <= set(payload)
            or not set(payload) <= CREATE_FIELDS | {"reference_policy", "grading_retry_policy"} | PYTHON_CONFIG_FIELDS | REASONING_CONFIG_FIELDS):
        raise HarnessError("Select a campaign name, available exams, distinct models and a grader model.")
    settings = _validate_python_campaign(payload)
    _reasoning_effort(payload)
    policy = payload.get("reference_policy", "solution_pdf" if settings is not None else "available_materials")
    if not isinstance(policy, str) or policy not in REFERENCE_POLICIES:
        raise HarnessError("Select available materials or official solution PDFs for campaign grading.")
    retry_policy = payload.get("grading_retry_policy", "until_graded")
    if not isinstance(retry_policy, str) or retry_policy not in GRADING_RETRY_POLICIES:
        raise HarnessError("Select bounded grading retries or retry until every answer is graded.")
    return policy


def _usage(records):
    return {key: (sum(record.get("usage", {}).get(key, 0) for record in records)
                  if all(record.get("usage", {}).get(key) is not None for record in records) else None)
            for key in ("input_tokens", "output_tokens")}


def _solver_summary(run):
    parts = run.get("markdown_results", run.get("question_results", run.get("batch_results", [])))
    inventory = (run.get("solver_questions") or run.get("structured_questions") or {}).get("questions", [])
    if not inventory and run.get("execution_mode") == "markdown_questions":
        inventory = (run.get("markdown_split") or {}).get("questions", [])
    statuses = Counter(part.get("status") for part in parts)
    missing_answers = {identifier for part in parts for identifier in
                       (part.get("formatting") or {}).get("missing_answer_ids", [])}
    blocked_count = sum(bool(part.get("blocked_by")) for part in parts)
    plan = run.get("subquestion_plan") or {}
    if plan.get("policy") == "markdown-numbered-groups-v1":
        # The UI denominator is the grading inventory. One solver request can
        # now produce several child answers, so count those children here too.
        statuses = Counter("missing" if identifier in missing_answers else status
                           for identifier, status in run.get("markdown_question_statuses", {}).items())
        blocked = {part["question_id"] for part in parts if part.get("blocked_by")}
        blocked_count = sum(len(question["answer_labels"]) for question in plan["questions"]
                            if question["id"] in blocked)
    summary = {"status": run["status"], "answer_count": sum(answer["id"] not in missing_answers for answer in run.get("answers", [])),
            "execution_mode": run.get("execution_mode"),
            "answer_formatting_policy": run.get("answer_formatting_policy"),
            "formatter_model": run.get("formatter_model"), "subquestion_policy": plan.get("policy"),
            "question_count": len(inventory) or len(parts) or None,
            "completed_count": statuses["ok"] if parts else len(run.get("answers", [])),
            "failed_count": sum(count for status, count in statuses.items() if status not in {"ok", "running", "pending"}),
            "blocked_count": blocked_count,
            "usage": {key: run.get("usage", {}).get(key) for key in ("input_tokens", "output_tokens")},
            "latency_seconds": run.get("latency_seconds"), "api_calls": run.get("api_calls")}
    if run.get("solver_pipeline") == "qwen_python":
        summary.update({key: deepcopy(run.get(key)) for key in PYTHON_SUMMARY_FIELDS})
        _validate_python_summary(summary, _python_settings(run))
    if run.get("reasoning_effort") is not None:
        summary["reasoning_effort"] = run["reasoning_effort"]
    return summary


def _validate_python_summary(solver, settings):
    if (solver.get("solver_pipeline") != "qwen_python" or solver.get("python_settings") != settings
            or solver.get("python_policy") != PYTHON_SOLVER_POLICY
            or not isinstance(solver.get("python_counts"), dict)
            or set(solver["python_counts"]) != PYTHON_COUNTERS
            or any(type(value) is not int or value < 0 for value in solver["python_counts"].values())
            or solver.get("execution_mode") != "markdown_subquestions"
            or solver.get("answer_formatting_policy") != "verbatim-answer-format-v1"
            or solver.get("formatter_model") != QWEN_SOLVER_MODEL):
        raise HarnessError("Invalid campaign Python solver provenance or counters.")
    # A failed splitter has no numbered plan yet. Keep that genuine failed
    # preparation visible, while requiring a plan for any solver activity.
    preparation_failed = (solver.get("status") == "failed"
                          and solver.get("subquestion_policy") is None
                          and solver.get("question_count") is None
                          and all(solver.get(key) == 0 for key in
                                  ("answer_count", "completed_count", "failed_count", "blocked_count"))
                          and not any(solver["python_counts"].values()))
    if solver.get("subquestion_policy") != "markdown-numbered-groups-v1" and not preparation_failed:
        raise HarnessError("Invalid campaign Python solver provenance or counters.")


def _python_attempt_counts(run, parts, *, selected=False):
    if not selected:
        return deepcopy(run["python_counts"])
    counts = dict.fromkeys(PYTHON_COUNTERS, 0)
    for part in parts:
        if part.get("solver_reused"):
            continue
        values = ((part.get("solver_request") or {}).get("python_metrics") or {}).get("counts")
        if (not isinstance(values, dict) or set(values) != PYTHON_COUNTERS
                or any(type(value) is not int or value < 0 for value in values.values())):
            raise HarnessError("Python retry counters are unavailable for the selected solver work.")
        for key in counts:
            counts[key] += values[key]
    return counts


def _check_solver_pipeline(record, run):
    settings = _python_settings(record)
    if settings is not None:
        _validate_python_summary(_solver_summary(run), settings)
    elif run.get("solver_pipeline", "baseline") != "baseline":
        raise HarnessError("The saved solver pipeline does not match this campaign.")
    if run.get("reasoning_effort") != record.get("reasoning_effort"):
        raise HarnessError("The saved solver reasoning effort does not match this campaign.")


def _new_solver_requests(parts):
    """Count only calls made in this attempt, including answer formatting."""
    requests = []
    for part in parts:
        if "solver_request" not in part:
            requests.append(part)
            continue
        if not part.get("solver_reused"):
            requests.append(part["solver_request"])
        if part.get("formatting") is not None:
            requests.append(part["formatting"])
    return requests


def _grading_summary(record):
    results = record.get("results", [])
    requests = [*results, *record.get("printed_marking", {}).get("batches", [])]
    summary = record.get("summary", {})
    return {"status": record["status"], "model": record["model"],
            "completed_count": summary.get("completed", 0), "failed_count": summary.get("failed", 0),
            "total": summary.get("total", len(results)), "usage": _usage(requests),
            "latency_seconds": sum(item.get("latency_seconds", 0) for item in requests),
            "api_calls": sum(item.get("api_calls", 0) for item in requests),
            "modes": dict(Counter(item.get("mode", "unknown") for item in results)),
            "reference_count": sum(bool(case.get("reference_solution") or case.get("reference_images"))
                                   for case in record.get("cases", [])),
            "rubric_count": sum(bool(case.get("rubric")) for case in record.get("cases", [])),
            "voting_policy": record.get("prompt_version")}


class BatchManager:
    def __init__(self, app, *, poll_interval=1.0, autostart=True):
        self.app = app
        self.area = Path(app.results) / "exam_batches"
        self.poll_interval = poll_interval
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread = None
        self._records = {}
        self.warnings = []
        self._load()
        if autostart:
            self.start()

    def start(self):
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._serve, name="exam-batch-coordinator", daemon=True)
            self._thread.start()

    def close(self):
        """Stop scheduling; already running UI jobs are deliberately untouched."""
        self._stop.set()
        self._wake.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2)

    def _serve(self):
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:
                # No exception bodies or model data enter the report. A write
                # failure stops launches until a subsequent successful tick.
                self.warnings = ["The campaign coordinator could not update local progress."]
            self._wake.wait(self.poll_interval)
            self._wake.clear()

    def _path(self, identifier):
        if not isinstance(identifier, str) or not BATCH_ID.fullmatch(identifier):
            raise HarnessError("Invalid exam campaign identifier.")
        path = self.area / (identifier + ".json")
        _no_symlinks(path)
        return path

    def _load(self):
        _no_symlinks(self.area)
        if not self.area.exists():
            return
        for path in sorted(self.area.iterdir()):
            if path.is_symlink() or path.suffix != ".json" or not BATCH_ID.fullmatch(path.stem):
                continue
            try:
                record = strict_json(_read_text(path, None))
                self._migrate(record)
                self._validate(record, path.stem)
                for item in record["items"]:
                    if item["status"] in ACTIVE:
                        item.update(status="interrupted", error="The server restarted during this operation. It was not repeated automatically.",
                                    finished_at=_now())
                self._records[record["id"]] = record
                self._save(record)
            except (HarnessError, OSError, TypeError, ValueError, KeyError):
                self.warnings = ["Some campaign records could not be loaded. Their files were preserved locally."]

    @staticmethod
    def _migrate(record):
        """Old campaigns retain their existing assessment context and budgets."""
        if isinstance(record, dict) and record.get("schema_version") == 1:
            record.setdefault("reference_policy", "available_materials")
            record.setdefault("grading_retry_policy", "bounded")
            record.setdefault("solver_retry_requests", [])
            for item in record.get("items", []):
                if isinstance(item, dict):
                    item.setdefault("grading_reference_policy", "available_materials")
                    item.setdefault("grading_history", [])
                    item.setdefault("_grading_recovery_targets", [])
                    item.setdefault("_solver_recovery_targets", [])
                    item.setdefault("_solver_recovery_receipts", [])
                    item.setdefault("solver_retry_allowances", {})
                    item.setdefault("_solver_retry", None)
                    item.setdefault("retry_not_before", None)
                    if isinstance(item.get("solver"), dict):
                        for key in SOLVER_PROVENANCE_FIELDS:
                            item["solver"].setdefault(key, None)

    @staticmethod
    def _validate(record, identifier):
        if (not isinstance(record, dict) or not RECORD_FIELDS <= set(record)
                or set(record) - RECORD_FIELDS - REASONING_CONFIG_FIELDS not in (set(), PYTHON_CONFIG_FIELDS)
                or record.get("id") != identifier
                or record.get("schema_version") != 1 or not _text(record.get("name"))
                or not isinstance(record.get("items"), list) or not record["items"]
                or not isinstance(record.get("exams"), list) or not isinstance(record.get("models"), list)
                or record.get("reference_policy") not in REFERENCE_POLICIES
                or record.get("grading_retry_policy") not in GRADING_RETRY_POLICIES):
            raise HarnessError("Invalid campaign record.")
        python_settings = _validate_python_campaign(record)
        reasoning_effort = _reasoning_effort(record)
        if PYTHON_CONFIG_FIELDS <= set(record) and python_settings is None:
            raise HarnessError("Only Python campaigns may persist Python settings.")
        receipts = record["solver_retry_requests"]
        if not isinstance(receipts, list):
            raise HarnessError("Invalid explicit solver retry history.")
        request_ids = set()
        for receipt in receipts:
            if (not isinstance(receipt, dict) or set(receipt) != {"request_id", "created_at", "item_ids"}
                    or not _uuid(receipt["request_id"]) or receipt["request_id"] in request_ids
                    or not _text(receipt["created_at"]) or not isinstance(receipt["item_ids"], list)
                    or len(set(receipt["item_ids"])) != len(receipt["item_ids"])
                    or any(not _text(value) for value in receipt["item_ids"])):
                raise HarnessError("Invalid explicit solver retry receipt.")
            request_ids.add(receipt["request_id"])
        pairs = set()
        for exam in record["exams"]:
            if not isinstance(exam, dict) or set(exam) != {"exam_id", "label"} or not _text(exam["label"]):
                raise HarnessError("Invalid campaign exam metadata.")
        exam_ids = {exam["exam_id"] for exam in record["exams"]}
        if (any(not isinstance(value, str) or not EXAM_ID.fullmatch(value) for value in exam_ids)
                or any(not _text(model) for model in record["models"])
                or not _text(record.get("grader_model"), empty=True)):
            raise HarnessError("Invalid campaign selection.")
        for item in record["items"]:
            if (not isinstance(item, dict) or set(item) != ITEM_FIELDS
                    or item["status"] not in ACTIVE | PENDING | TERMINAL
                    or item["exam_id"] not in exam_ids or item["model"] not in record["models"]
                    or (item["exam_id"], item["model"]) in pairs):
                raise HarnessError("Invalid campaign operation.")
            pairs.add((item["exam_id"], item["model"]))
            if item["score"] is not None and (not isinstance(item["score"], dict) or set(item["score"]) - SCORE_FIELDS):
                raise HarnessError("Campaign scores may contain aggregate metadata only.")
            if (item["retry_phase"] not in {None, "solver", "grading"}
                    or not isinstance(item["attempts"], dict) or set(item["attempts"]) != {"solver", "grading"}
                    or not isinstance(item["_retry_affected"], list)):
                raise HarnessError("Invalid campaign retry metadata.")
            if (item["grading_reference_policy"] not in REFERENCE_POLICIES
                    or not isinstance(item["grading_history"], list)):
                raise HarnessError("Invalid campaign reference metadata.")
            recovery = item["_grading_recovery_targets"]
            if (not isinstance(recovery, list) or any(not _text(value) for value in recovery)
                    or len(set(recovery)) != len(recovery)):
                raise HarnessError("Invalid campaign grading recovery targets.")
            recovery = item["_solver_recovery_targets"]
            receipts = item["_solver_recovery_receipts"]
            if (not isinstance(recovery, list) or any(not _text(value) for value in recovery)
                    or len(set(recovery)) != len(recovery) or not isinstance(receipts, list)):
                raise HarnessError("Invalid campaign solver recovery metadata.")
            phases = set()
            for receipt in receipts:
                if (not isinstance(receipt, dict) or set(receipt) != {"run_id", "phase_started_at"}
                        or not isinstance(receipt["run_id"], str) or not RUN_ID.fullmatch(receipt["run_id"])
                        or not _text(receipt["phase_started_at"]) or receipt["phase_started_at"] in phases):
                    raise HarnessError("Invalid campaign solver recovery receipt.")
                try:
                    if datetime.fromisoformat(receipt["phase_started_at"]).tzinfo is None:
                        raise ValueError
                except ValueError:
                    raise HarnessError("Invalid campaign solver recovery receipt.") from None
                phases.add(receipt["phase_started_at"])
            if item["retry_not_before"] is not None:
                if not _text(item["retry_not_before"]):
                    raise HarnessError("Invalid campaign retry time.")
                try:
                    if datetime.fromisoformat(item["retry_not_before"]).tzinfo is None:
                        raise ValueError
                except ValueError:
                    raise HarnessError("Invalid campaign retry time.") from None
            for old in item["grading_history"]:
                if (not isinstance(old, dict) or set(old) != GRADING_HISTORY_FIELDS
                        or old["reference_policy"] not in REFERENCE_POLICIES):
                    raise HarnessError("Invalid previous campaign grading metadata.")
                # Apply the same aggregate-only validation to archived reports.
                archived = deepcopy(item)
                archived.update(grading=old["grading"], score=old["score"], human_score=old["human_score"],
                                grading_attempt_counts=old["attempt_counts"], grading_history=[])
                archived["attempts"]["grading"] = old["attempts"]
                snapshot = deepcopy(record)
                snapshot["items"] = [archived]
                snapshot["exams"] = [exam for exam in record["exams"] if exam["exam_id"] == item["exam_id"]]
                snapshot["models"] = [item["model"]]
                BatchManager._validate(snapshot, identifier)
            allowances = item["solver_retry_allowances"]
            if (not isinstance(allowances, dict) or any(not _text(key) or type(value) is not int or value < 1
                                                       for key, value in allowances.items())):
                raise HarnessError("Invalid explicit solver retry allowances.")
            state = item["_solver_retry"]
            if state is not None:
                if (not isinstance(state, dict) or set(state) != {"request_id", "remaining", "ceilings", "assessment_id"}
                        or state["request_id"] not in request_ids
                        or not isinstance(state["remaining"], list)
                        or any(not _text(value) for value in state["remaining"])
                        or len(set(state["remaining"])) != len(state["remaining"])
                        or not isinstance(state["ceilings"], dict)
                        or any(not _text(key) or type(value) is not int or value < 1
                               or value > MAX_QUESTION_ATTEMPTS + allowances.get(key, 0)
                               for key, value in state["ceilings"].items())
                        or not set(state["remaining"]) <= set(state["ceilings"])
                        or (state["assessment_id"] is not None and not _text(state["assessment_id"]))):
                    raise HarnessError("Invalid authorized solver retry state.")
            for phase in ("solver", "grading"):
                counts = item[phase + "_attempt_counts"]
                bounded = phase == "solver" or record["grading_retry_policy"] == "bounded"
                if (not isinstance(counts, dict) or any(not _text(key) or type(value) is not int
                        or value < 1 or (bounded and value > MAX_QUESTION_ATTEMPTS + (allowances.get(key, 0) if phase == "solver" else 0))
                        for key, value in counts.items())):
                    raise HarnessError("Invalid campaign attempt counts.")
                if not isinstance(item["attempts"][phase], list):
                    raise HarnessError("Invalid campaign attempt history.")
                for attempt in item["attempts"][phase]:
                    fields = {"run_id" if phase == "solver" else "assessment_id", "question_id", "question_ids",
                              "status", "usage", "latency_seconds", "api_calls"}
                    if phase == "solver" and python_settings is not None:
                        fields |= {"python_counts"}
                    if not isinstance(attempt, dict) or set(attempt) != fields:
                        raise HarnessError("Campaign attempts may contain aggregate metadata only.")
                    if phase == "solver" and python_settings is not None:
                        counts = attempt["python_counts"]
                        if (not isinstance(counts, dict) or set(counts) != PYTHON_COUNTERS
                                or any(type(value) is not int or value < 0 for value in counts.values())):
                            raise HarnessError("Campaign Python attempts may contain numeric counters only.")
            for key, fields in (("solver", {"status", "answer_count", "question_count", "completed_count", "failed_count", "blocked_count", "usage", "latency_seconds", "api_calls"} | SOLVER_PROVENANCE_FIELDS),
                                ("grading", {"status", "model", "completed_count", "failed_count", "total", "usage", "latency_seconds", "api_calls", "modes", "voting_policy", "reference_count", "rubric_count"}),
                                ("human_score", {"finalized", "points", "max_points", "percent"})):
                if key == "solver" and python_settings is not None:
                    fields |= PYTHON_SUMMARY_FIELDS
                if key == "solver" and isinstance(item[key], dict) and "reasoning_effort" in item[key]:
                    fields |= REASONING_CONFIG_FIELDS
                if item[key] is not None and (not isinstance(item[key], dict) or set(item[key]) != fields):
                    raise HarnessError("Campaign reports may contain aggregate metadata only.")
            if item["solver"] is not None and any(
                    value is not None and (not _text(value) or len(value) > 512)
                    for key in SOLVER_PROVENANCE_FIELDS for value in (item["solver"][key],)):
                raise HarnessError("Invalid campaign solver provenance.")
            if item["solver"] is not None and item["solver"].get("reasoning_effort") != reasoning_effort:
                raise HarnessError("Invalid campaign solver reasoning provenance.")
            if python_settings is not None and item["solver"] is not None:
                _validate_python_summary(item["solver"], python_settings)
        if pairs != {(exam, model) for exam in exam_ids for model in record["models"]}:
            raise HarnessError("The campaign matrix is incomplete.")

    def _save(self, record):
        self._refresh(record)
        self._validate(record, record["id"])
        path = self._path(record["id"])
        temporary = self.area / ("." + uuid.uuid4().hex + ".tmp")
        try:
            self.area.mkdir(parents=True, exist_ok=True, mode=0o700)
            _no_symlinks(self.area)
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(record, stream, ensure_ascii=True, allow_nan=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        except OSError:
            raise HarnessError("Cannot save the exam campaign locally.") from None
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _refresh(record):
        counts = Counter(item["status"] for item in record["items"])
        record["summary"] = {"total": len(record["items"]),
                             "pending": sum(counts[key] for key in PENDING),
                             "active": sum(counts[key] for key in ACTIVE),
                             "completed": counts["complete"], "partial": counts["partial"],
                             "failed": counts["failed"], "interrupted": counts["interrupted"]}
        record["status"] = ("running" if record["summary"]["pending"] + record["summary"]["active"] else
                            "complete" if counts["complete"] == len(record["items"]) else
                            "interrupted" if counts["interrupted"] else "partial")
        record["updated_at"] = _now()

    @staticmethod
    def _public(record):
        result = deepcopy(record)
        for item in result["items"]:
            item.pop("_known_assessments")
            item.pop("_phase_started_at")
            item.pop("_retry_affected")
            item.pop("_grading_recovery_targets")
            item.pop("_solver_recovery_targets")
            item.pop("_solver_recovery_receipts")
            item.pop("_solver_retry")
        return result

    def create(self, payload):
        if getattr(self.app, "demo_only", False):
            raise HarnessError("Live campaigns are disabled in the synthetic demo.")
        reference_policy = creation_reference_policy(payload)
        if (not _text(payload["name"]) or not _text(payload["grader_model"], empty=True)
                or len(payload["grader_model"]) > 512
                or not isinstance(payload["exam_ids"], list) or not payload["exam_ids"]
                or not isinstance(payload["models"], list) or not payload["models"]
                or any(not isinstance(value, str) or not EXAM_ID.fullmatch(value) for value in payload["exam_ids"])
                or any(not _text(model) or len(model) > 512 for model in payload["models"])
                or len(set(payload["exam_ids"])) != len(payload["exam_ids"])
                or len(set(payload["models"])) != len(payload["models"])):
            raise HarnessError("Select a campaign name, available exams, distinct models and a grader model.")
        catalog = {item["id"]: item for item in self.app.exam_store.catalog() if item.get("available", True)}
        if any(identifier not in catalog for identifier in payload["exam_ids"]):
            raise HarnessError("Every campaign exam must still be available in the extractor output.")
        created = _now()
        record = {"schema_version": 1, "id": "batch_" + uuid.uuid4().hex,
                  "name": payload["name"].strip(), "created_at": created, "updated_at": created,
                  "status": "running", "models": list(payload["models"]), "grader_model": payload["grader_model"],
                  "reference_policy": reference_policy,
                  "grading_retry_policy": payload.get("grading_retry_policy", "until_graded"), "solver_retry_requests": [],
                  "exams": [{"exam_id": identifier, "label": catalog[identifier].get("title") or identifier}
                            for identifier in payload["exam_ids"]], "items": [], "summary": {}}
        python_settings = _python_settings(payload)
        if python_settings is not None:
            record.update(solver_pipeline="qwen_python", python_settings=python_settings)
        reasoning_effort = _reasoning_effort(payload)
        if reasoning_effort is not None:
            record["reasoning_effort"] = reasoning_effort
        # Complete different exams first so their reusable split plans can be
        # shared by later models without competing preparations of one exam.
        for model in payload["models"]:
            for identifier in payload["exam_ids"]:
                record["items"].append({"id": uuid.uuid4().hex, "exam_id": identifier, "exam_sha256": None, "model": model,
                                        "status": "queued", "job_id": None, "run_id": None, "assessment_id": None,
                                        "solver": None, "grading": None, "score": None, "human_score": None,
                                        "error": None, "started_at": None, "finished_at": None,
                                        "_known_assessments": [], "_phase_started_at": None,
                                        "_retry_affected": [], "retry_phase": None, "retry_question_id": None,
                                        "attempts": {"solver": [], "grading": []},
                                        "solver_attempt_counts": {}, "grading_attempt_counts": {},
                                        "grading_reference_policy": reference_policy, "grading_history": [],
                                        "_grading_recovery_targets": [], "retry_not_before": None,
                                        "_solver_recovery_targets": [], "_solver_recovery_receipts": [],
                                        "solver_retry_allowances": {}, "_solver_retry": None})
        with self._lock:
            self._save(record)
            self._records[record["id"]] = record
            self._wake.set()
            return self._public(record)

    def list(self):
        with self._lock:
            return [self._public(record) for record in sorted(self._records.values(), key=lambda row: row["created_at"], reverse=True)]

    def get(self, identifier):
        self._path(identifier)
        with self._lock:
            if identifier not in self._records:
                raise HarnessError("Exam campaign not found.")
            return self._public(self._records[identifier])

    def resume(self, identifier):
        """Resume queued work only; ambiguous interrupted operations stay visible."""
        result = self.get(identifier)
        self.start()
        self._wake.set()
        return result

    def solver_retry_candidates(self, identifier):
        """Return only IDs, fixed diagnostic categories and eligibility counts."""
        self._path(identifier)
        with self._lock:
            if identifier not in self._records:
                raise HarnessError("Exam campaign not found.")
            return self._solver_retry_candidates(self._records[identifier])

    def _solver_retry_candidates(self, record):
        from .solver_retry_policy import retry_candidates
        active = self.app.status().get("active_jobs", [])
        items = []
        for item in record["items"]:
            candidates, unavailable = [], None
            if item["run_id"]:
                try:
                    candidates = retry_candidates(self._run(item))
                except (HarnessError, KeyError, TypeError, ValueError):
                    unavailable = "invalid_checkpoint"
            else:
                unavailable = "missing_checkpoint"
            waiting = (item["status"] not in {"complete", "partial", "failed"}
                       or item["_solver_retry"] is not None or self._solver_conflict(item, active))
            for candidate in candidates:
                if candidate["eligible"] and waiting:
                    reason = ("unfinished_authorized_retry" if item["_solver_retry"] is not None
                              and item["status"] in TERMINAL else "active_work")
                    candidate.update(eligible=False, excluded_reason=reason)
            items.append({"item_id": item["id"], "exam_id": item["exam_id"], "model": item["model"],
                          "run_id": item["run_id"], "status": item["status"], "unavailable": unavailable,
                          "candidates": candidates})
        categories = Counter(candidate["excluded_reason"] or "eligible"
                             for item in items for candidate in item["candidates"])
        return {"batch_id": record["id"], "items": items, "summary": dict(categories)}

    def authorize_solver_retries(self, payload):
        """Grant one additional non-504 failure attempt without resetting history.

        The explicit request selects all currently safe terminal entries. Every
        selected root and dependency has a frozen one-attempt ceiling. Active
        work, unknown failures, omitted answers and successful work are excluded.
        """
        if (not isinstance(payload, dict) or set(payload) != {"batch_id", "request_id"}
                or not _uuid(payload["request_id"])):
            raise HarnessError("Select a campaign and a unique retry request ID.")
        identifier, request_id = payload["batch_id"], payload["request_id"]
        self._path(identifier)
        with self._lock:
            if identifier not in self._records:
                raise HarnessError("Exam campaign not found.")
            current = self._records[identifier]
            if any(receipt["request_id"] == request_id for receipt in current["solver_retry_requests"]):
                return self._public(current)
            record = deepcopy(current)
            metadata = self._solver_retry_candidates(record)
            by_id = {item["id"]: item for item in record["items"]}
            selected = []
            for entry in metadata["items"]:
                roots = [candidate for candidate in entry["candidates"] if candidate["eligible"]]
                if not roots:
                    continue
                item = by_id[entry["item_id"]]
                if item["assessment_id"]:
                    assessment = self.app.assessment_store.get(item["assessment_id"])
                    if (assessment["run_id"] != item["run_id"] or assessment["status"] == "running"
                            or assessment.get("kind", "grading") != "grading"
                            or (record["grader_model"] and assessment["model"] != record["grader_model"])):
                        raise HarnessError("Wait for a valid finished assessment before retrying this solver.")
                targets = {target for root in roots for target in root["affected_question_ids"]}
                ceilings = {target: item["solver_attempt_counts"].get(target, 0) + 1 for target in targets}
                for target, ceiling in ceilings.items():
                    allowance = max(0, ceiling - MAX_QUESTION_ATTEMPTS)
                    if allowance:
                        item["solver_retry_allowances"][target] = max(
                            allowance, item["solver_retry_allowances"].get(target, 0))
                item["_solver_retry"] = {"request_id": request_id,
                                          "remaining": [root["question_id"] for root in roots],
                                          "ceilings": ceilings, "assessment_id": item["assessment_id"]}
                item["_solver_recovery_targets"] = []
                self._clear_retry(item)
                if not self._queue_solver_retry(item, self._run(item)):
                    raise HarnessError("The selected failure no longer has a safe retry.")
                item.update(error=None, finished_at=None)
                selected.append(item["id"])
            record["solver_retry_requests"].append({"request_id": request_id, "created_at": _now(),
                                                     "item_ids": selected})
            self._save(record)
            self._records[identifier] = record
            self._wake.set()
            return self._public(record)

    def authorize_missing_solving(self, payload):
        """Authorize only selected, genuinely unattempted groups in one entry.

        This does not reinterpret unknown failures as missing work. The existing
        explicit continuation state freezes a one-attempt ceiling and preserves
        the original assessment for incremental grading of newly saved answers.
        """
        if (not isinstance(payload, dict)
                or set(payload) != {"batch_id", "item_id", "question_ids", "request_id"}
                or not _uuid(payload["request_id"]) or not _text(payload["item_id"])
                or not isinstance(payload["question_ids"], list) or not payload["question_ids"]
                or any(not _text(value) for value in payload["question_ids"])
                or len(set(payload["question_ids"])) != len(payload["question_ids"])):
            raise HarnessError("Select one campaign entry, distinct missing groups and a unique request ID.")
        identifier, request_id = payload["batch_id"], payload["request_id"]
        self._path(identifier)
        with self._lock:
            if identifier not in self._records:
                raise HarnessError("Exam campaign not found.")
            current = self._records[identifier]
            for receipt in current["solver_retry_requests"]:
                if receipt["request_id"] == request_id:
                    if receipt["item_ids"] != [payload["item_id"]]:
                        raise HarnessError("This retry request already belongs to another selection.")
                    return self._public(current)
            record = deepcopy(current)
            item = next((entry for entry in record["items"] if entry["id"] == payload["item_id"]), None)
            if item is None:
                raise HarnessError("Select a solver entry from this campaign.")
            if (item["status"] not in {"complete", "partial", "failed"} or item["_solver_retry"] is not None
                    or item["retry_phase"] is not None or self._solver_conflict(item, self.app.status().get("active_jobs", []))):
                raise HarnessError("Wait for this entry's current work before continuing missing groups.")
            run = self._run(item)
            if (run["status"] == "running" or not item["exam_sha256"]
                    or run.get("exam_sha256") != item["exam_sha256"]):
                raise HarnessError("Missing groups require a finished matching frozen solver checkpoint.")
            from .solver_retry_policy import unattempted_retry_candidates
            candidates = {row["question_id"]: row for row in unattempted_retry_candidates(run)}
            selected = set(payload["question_ids"])
            if not selected <= set(candidates):
                raise HarnessError("Select only unattempted groups without saved results or answers.")
            questions = run["subquestion_plan"]["questions"]
            statuses = {part["question_id"]: part["status"] for part in run["markdown_results"]}
            if (any(item["solver_attempt_counts"].get(target, 0) != 0 for target in selected)
                    or any(not set(candidates[target]["affected_question_ids"]) <= selected for target in selected)
                    or any(dependency not in selected and statuses.get(dependency) != "ok"
                           for question in questions if question["id"] in selected for dependency in question["depends_on"])):
                raise HarnessError("The missing-group selection would repeat or depend on excluded work.")
            by_id = {question["id"]: question for question in questions}
            roots = [target for target in selected if not selected.intersection(by_id[target]["depends_on"])]
            closures = [set(candidates[root]["affected_question_ids"]) for root in roots]
            if (not closures or set.union(*closures) != selected
                    or any(dependency not in affected and statuses.get(dependency) != "ok"
                           for affected in closures for target in affected for dependency in by_id[target]["depends_on"])):
                # Each targeted retry executes its complete dependency closure.
                # A shared descendant cannot wait on another missing root that
                # is outside that operation's execution set.
                raise HarnessError("The missing groups require prerequisites outside a safe targeted continuation.")
            if not item["assessment_id"] or record["reference_policy"] != "solution_pdf":
                raise HarnessError("Continue missing groups from their saved official assessment.")
            assessment = self.app.assessment_store.get(item["assessment_id"])
            if (assessment["run_id"] != item["run_id"] or assessment["status"] == "running"
                    or assessment.get("kind", "grading") != "grading"
                    or (record["grader_model"] and assessment["model"] != record["grader_model"])):
                raise HarnessError("Wait for a valid finished assessment before continuing missing groups.")
            item["_solver_retry"] = {"request_id": request_id,
                                      "remaining": [question["id"] for question in questions if question["id"] in selected],
                                      "ceilings": {target: 1 for target in selected},
                                      "assessment_id": item["assessment_id"]}
            item["_solver_recovery_targets"] = []
            self._clear_retry(item)
            if not self._queue_solver_retry(item, run):
                raise HarnessError("The missing groups no longer have a safe continuation.")
            item.update(error=None, finished_at=None)
            record["solver_retry_requests"].append({"request_id": request_id, "created_at": _now(),
                                                     "item_ids": [item["id"]]})
            self._save(record)
            self._records[identifier] = record
            self._wake.set()
            return self._public(record)

    def retry_unfinished_solving(self, payload):
        """Adopt an interrupted solver checkpoint and continue only unresolved work.

        The saved launch phase identifies a unique root or targeted child run.
        Receipts make repeated recovery requests harmless. Missing responses are
        not assigned invented request counts; a later continuation retains all
        recorded attempts and uses the same frozen inputs and solver settings.
        """
        if (not isinstance(payload, dict) or set(payload) != {"batch_id", "item_ids"}
                or not isinstance(payload["item_ids"], list) or not payload["item_ids"]
                or any(not _text(value) for value in payload["item_ids"])
                or len(set(payload["item_ids"])) != len(payload["item_ids"])):
            raise HarnessError("Select a campaign and distinct interrupted solver entries.")
        identifier = payload["batch_id"]
        self._path(identifier)
        with self._lock:
            if identifier not in self._records:
                raise HarnessError("Exam campaign not found.")
            record = deepcopy(self._records[identifier])
            by_id = {item["id"]: item for item in record["items"]}
            if any(value not in by_id for value in payload["item_ids"]):
                raise HarnessError("Select solver entries from this campaign.")
            active = self.app.status().get("active_jobs", [])
            history, changed = None, False
            for value in payload["item_ids"]:
                item = by_id[value]
                phase = item["_phase_started_at"]
                receipts = item["_solver_recovery_receipts"]
                if receipts and (item["status"] != "interrupted"
                                 or any(receipt["phase_started_at"] == phase for receipt in receipts)):
                    if (item["status"] == "failed" and item["job_id"] is None
                            and item["retry_phase"] == "solver" and item["error"] == SOLVER_START_ERROR
                            and any(receipt["run_id"] == item["run_id"] for receipt in receipts)):
                        if self._solver_conflict(item, active):
                            raise HarnessError("Wait for the matching active solver job before resuming this checkpoint.")
                        target = item["retry_question_id"]
                        if not self._queue_solver_retry(item, self._run(item)) or item["retry_question_id"] != target:
                            raise HarnessError("The saved recovery target is no longer available for the same continuation.")
                        item.update(error=None, finished_at=None)
                        changed = True
                    continue
                if (item["status"] != "interrupted" or not phase
                        or item["retry_phase"] == "grading" or (item["assessment_id"] and item["_solver_retry"] is None)):
                    raise HarnessError("Only interrupted solver entries can resume saved answers.")
                if any((job.get("exam_id") == item["exam_id"] and job.get("model") == item["model"])
                       or (item["run_id"] and item["run_id"] in
                           {job.get("run_id"), job.get("source_run_id")}) for job in active):
                    raise HarnessError("Stop the active solver job before recovering its checkpoint.")
                try:
                    start = datetime.fromisoformat(phase)
                    end = datetime.fromisoformat(item["finished_at"])
                    if start.tzinfo is None or end.tzinfo is None:
                        raise ValueError
                except (ValueError, TypeError):
                    raise HarnessError("The interrupted solver launch time is unavailable.") from None
                if history is None:
                    history = self.app.exam_store._history()
                retry = item["retry_phase"] == "solver"
                matches = []
                for candidate in history:
                    if candidate.get("exam_id") != item["exam_id"] or candidate.get("model") != item["model"]:
                        continue
                    if candidate.get("reasoning_effort") != record.get("reasoning_effort"):
                        continue
                    if retry:
                        if (candidate.get("parent_id") != item["run_id"]
                                or candidate.get("retried_part") != {"question_id": item["retry_question_id"]}):
                            continue
                    elif candidate.get("parent_id") or (item["run_id"] and candidate.get("id") != item["run_id"]):
                        continue
                    try:
                        created = datetime.fromisoformat(candidate["created_at"])
                        if created.tzinfo is not None and start <= created <= end:
                            matches.append(candidate["id"])
                    except (KeyError, TypeError, ValueError):
                        continue
                if len(matches) != 1:
                    raise HarnessError("No unique saved solver checkpoint matches this interrupted launch.")
                run = self.app.exam_store.run(matches[0])
                _check_solver_pipeline(record, run)
                if (run.get("execution_mode") != "markdown_subquestions"
                        or not (run.get("subquestion_plan") or {}).get("questions")
                        or run.get("markdown_preflight_error")):
                    raise HarnessError("Recovery requires a saved Markdown subquestion plan and inputs.")
                if item["exam_sha256"] and run.get("exam_sha256") != item["exam_sha256"]:
                    raise HarnessError("The solver checkpoint does not match the campaign's frozen exam.")
                if any(job.get("run_id") == run["id"] or job.get("source_run_id") == run["id"] for job in active):
                    raise HarnessError("Stop the active solver job before recovering its checkpoint.")
                questions = run["subquestion_plan"]["questions"]
                plan_ids = {question["id"] for question in questions}
                scope = set(item["_retry_affected"]) if retry else plan_ids
                if not scope or not scope <= plan_ids:
                    raise HarnessError("The interrupted solver targets cannot be identified unambiguously.")
                parts = {part["question_id"]: part for part in run["markdown_results"]}
                unresolved = [question["id"] for question in questions
                              if question["id"] in scope and parts.get(question["id"], {}).get("status") != "ok"]
                new_parts = set(parts) & scope
                if retry:
                    parent = self._run(item)
                    previous = {part["question_id"]: part for part in parent["markdown_results"]}
                    # A newly created child briefly contains copied parent results
                    # before its first execution checkpoint. Those are not new calls.
                    new_parts = {key for key in new_parts if parts[key] != previous.get(key)}
                if not any(attempt["run_id"] == run["id"] for attempt in item["attempts"]["solver"]):
                    self._record_solver_attempt(item, run, new_part_ids=new_parts,
                                                interrupted=run["status"] == "running")
                else:
                    self._clear_retry(item)
                item.update(run_id=run["id"], exam_sha256=run.get("exam_sha256"),
                            job_id=None, error=None, finished_at=None,
                            _solver_recovery_targets=unresolved)
                receipts.append({"run_id": run["id"], "phase_started_at": phase})
                if not self._queue_solver_retry(item, run):
                    if run["status"] == "running":
                        raise HarnessError("No unfinished solver target has a safe continuation within its remaining attempts.")
                    if run.get("answers"):
                        item["status"] = "queued_grading"
                    else:
                        item.update(status="failed", error="The solver returned no usable answers to grade.", finished_at=_now())
                changed = True
            if changed:
                self._save(record)
                self._records[identifier] = record
                self._wake.set()
            return self._public(self._records[identifier])

    def enable_continuous_grading(self, identifier):
        """Keep unresolved grading cases retrying without repeating saved grades.

        The switch is durable and idempotent. Running jobs keep their current
        work; their next reconciliation observes the new policy. Only terminal
        grading checkpoints are requeued here, never a solver or a fresh pass.
        """
        self._path(identifier)
        with self._lock:
            if identifier not in self._records:
                raise HarnessError("Exam campaign not found.")
            record = deepcopy(self._records[identifier])
            changed = record["grading_retry_policy"] != "until_graded"
            record["grading_retry_policy"] = "until_graded"
            active_runs = {job.get("run_id") for job in self.app.status().get("active_jobs", [])}
            for item in record["items"]:
                if (item["status"] not in {"partial", "failed", "complete"}
                        or not item["run_id"] or not item["assessment_id"]
                        or item["run_id"] in active_runs):
                    continue
                self._run(item)
                assessment = self.app.assessment_store.get(item["assessment_id"])
                if (assessment["run_id"] != item["run_id"] or assessment.get("kind", "grading") != "grading"
                        or (record["grader_model"] and assessment["model"] != record["grader_model"])):
                    raise HarnessError("The saved grading checkpoint does not belong to this campaign.")
                if self._queue_grading_retry(item, assessment, policy="until_graded"):
                    changed = True
            if changed:
                self._save(record)
                self._records[identifier] = record
                self._wake.set()
            return self._public(self._records[identifier])

    def retry_unfinished_grading(self, payload):
        """Recover unfinished grading without replacing substantive saved grades.

        A targeted child can still contain its parent's failed result while its
        replacement is in flight. Adopt each uniquely matched child once; a
        later interruption may recover a newer child without resetting history.
        The existing retry worker copies the frozen reference inputs and saved
        grades; each subsequent child is adopted by this campaign as usual.
        """
        if (not isinstance(payload, dict) or set(payload) != {"batch_id", "item_ids"}
                or not isinstance(payload["item_ids"], list) or not payload["item_ids"]
                or any(not _text(value) for value in payload["item_ids"])
                or len(set(payload["item_ids"])) != len(payload["item_ids"])):
            raise HarnessError("Select a campaign and distinct interrupted grading entries.")
        identifier = payload["batch_id"]
        self._path(identifier)
        with self._lock:
            if identifier not in self._records:
                raise HarnessError("Exam campaign not found.")
            record = deepcopy(self._records[identifier])
            by_id = {item["id"]: item for item in record["items"]}
            if any(value not in by_id for value in payload["item_ids"]):
                raise HarnessError("Select grading entries from this campaign.")
            active = self.app.status().get("active_jobs", [])
            changed = False
            for value in payload["item_ids"]:
                item = by_id[value]
                if item["_grading_recovery_targets"] and item["status"] != "interrupted":
                    continue  # Already accepted, including while a child is running.
                if (item["status"] != "interrupted" or not item["run_id"]
                        or not item["_phase_started_at"] or item["retry_phase"] == "solver"):
                    raise HarnessError("Only interrupted grading entries can recover unfinished answers.")
                if any(job.get("run_id") == item["run_id"] for job in active):
                    raise HarnessError("Stop the active grading job before recovering its unfinished answers.")
                assessment = self._assessment(record, item, {})
                if assessment["status"] != "running":
                    raise HarnessError("The interrupted grading checkpoint is already finished.")
                results = {result["question_id"]: result for result in assessment.get("results", [])}
                missing = [case["question_id"] for case in assessment["cases"]
                           if case["question_id"] not in results]
                target = item["retry_question_id"] if item["retry_phase"] == "grading" else None
                new_result_ids = None
                if target is not None:
                    if target not in {case["question_id"] for case in assessment["cases"]}:
                        raise HarnessError("The interrupted grading target is absent from its saved inputs.")
                    previous = self.app.assessment_store.get(item["assessment_id"])
                    frozen_fields = ("cases", "materials", "input_sha256", "grading_context", "printed_marking")
                    if any(assessment.get(field) != previous.get(field) for field in frozen_fields):
                        raise HarnessError("The interrupted grading retry changed its frozen inputs.")
                    old_results = {result["question_id"]: result for result in previous.get("results", [])}
                    if ({key: value for key, value in results.items() if key != target}
                            != {key: value for key, value in old_results.items() if key != target}):
                        raise HarnessError("The interrupted grading retry changed unrelated saved grades.")
                    result = results.get(target)
                    if (result is not None and result.get("status") != "failed"
                            and result.get("verdict") != "unassessable"):
                        raise HarnessError("The interrupted grading target already has a substantive saved grade.")
                    # The worker copies old results before requesting a fresh
                    # verdict. An unchanged copy is not a new usage checkpoint.
                    new_result_ids = {target} if result is not None and result != old_results.get(target) else set()
                    missing = [target]
                elif not missing:
                    raise HarnessError("This grading checkpoint has no unfinished answers.")
                if any(attempt["assessment_id"] == assessment["id"] for attempt in item["attempts"]["grading"]):
                    raise HarnessError("This grading checkpoint has already been accounted for.")
                self._record_grading_attempt(item, assessment, new_result_ids=new_result_ids, interrupted=True)
                # Pending model calls have no result/usage checkpoint. Count
                # their interrupted pass conservatively without inventing
                # usage or API-call totals for requests that never returned.
                for question_id in missing:
                    recorded = question_id in item["attempts"]["grading"][-1]["question_ids"]
                    count = item["grading_attempt_counts"].get(question_id, 0) + (0 if recorded else 1)
                    if record["grading_retry_policy"] == "bounded" and count >= MAX_QUESTION_ATTEMPTS:
                        raise HarnessError("An unfinished answer has no grading retries remaining.")
                    item["grading_attempt_counts"][question_id] = count
                    if not recorded:
                        item["attempts"]["grading"][-1]["question_ids"].append(question_id)
                item["assessment_id"] = assessment["id"]
                item["_grading_recovery_targets"] = list(dict.fromkeys([*item["_grading_recovery_targets"], *missing]))
                score = assessment.get("exam_score")
                item["score"] = {key: deepcopy(value) for key, value in score.items()
                                 if key in SCORE_FIELDS} if score else None
                item.update(job_id=None, error=None, finished_at=None)
                if not self._queue_grading_retry(item, assessment, policy=record["grading_retry_policy"], target_id=target):
                    raise HarnessError("This interrupted grade has no eligible continuation under its retry policy.")
                changed = True
            if changed:
                self._save(record)
                self._records[identifier] = record
                self._wake.set()
            return self._public(self._records[identifier])

    def retry_failed_grading(self, payload):
        """Retry saved failures in selected entries without resetting attempts.

        This explicit action may replace an earlier missing-only recovery scope.
        It always starts from the campaign's latest saved assessment, so completed
        grades and the frozen official references flow into each retry child.
        """
        if (not isinstance(payload, dict) or set(payload) != {"batch_id", "item_ids"}
                or not isinstance(payload["item_ids"], list) or not payload["item_ids"]
                or any(not _text(value) for value in payload["item_ids"])
                or len(set(payload["item_ids"])) != len(payload["item_ids"])):
            raise HarnessError("Select a campaign and distinct entries with failed grades.")
        identifier = payload["batch_id"]
        self._path(identifier)
        with self._lock:
            if identifier not in self._records:
                raise HarnessError("Exam campaign not found.")
            record = deepcopy(self._records[identifier])
            by_id = {item["id"]: item for item in record["items"]}
            if any(value not in by_id for value in payload["item_ids"]):
                raise HarnessError("Select grading entries from this campaign.")
            active = self.app.status().get("active_jobs", [])
            changed = False
            for value in payload["item_ids"]:
                item = by_id[value]
                if not item["run_id"] or not item["assessment_id"]:
                    raise HarnessError("This campaign entry has no saved grading checkpoint.")
                self._run(item)
                assessment = self.app.assessment_store.get(item["assessment_id"])
                if (assessment["run_id"] != item["run_id"] or assessment.get("kind", "grading") != "grading"
                        or (record["grader_model"] and assessment["model"] != record["grader_model"])
                        or assessment["status"] == "running"):
                    raise HarnessError("The saved assessment does not belong to a finished campaign grading pass.")
                failed = [result["question_id"] for result in assessment.get("results", [])
                          if result.get("status") == "failed"]
                scope = item["_grading_recovery_targets"]
                if (item["status"] in {"queued_grading", "starting_grader", "grading"}
                        and item["retry_phase"] == "grading" and scope and failed
                        and item["retry_question_id"] in scope and set(failed).issubset(scope)):
                    # The same saved failures are already queued or running.
                    continue
                if item["status"] not in {"partial", "failed", "complete"}:
                    raise HarnessError("Wait for this campaign grading entry to finish before retrying failed grades.")
                if any(job.get("run_id") == item["run_id"] for job in active):
                    raise HarnessError("Wait for the active grading job before retrying its failed grades.")
                if not failed:
                    raise HarnessError("This campaign entry has no failed grades to retry.")
                counts = item["grading_attempt_counts"]
                if any(counts.get(question_id, 0) < 1 for question_id in failed):
                    raise HarnessError("A failed grade has no recorded attempt history; it cannot be retried safely.")
                if (record["grading_retry_policy"] == "bounded"
                        and any(counts[question_id] >= MAX_QUESTION_ATTEMPTS for question_id in failed)):
                    raise HarnessError("A failed answer has no grading retries remaining.")
                item["_grading_recovery_targets"] = failed
                item.update(job_id=None, error=None, finished_at=None)
                self._queue_grading_retry(item, assessment, policy=record["grading_retry_policy"])
                changed = True
            if changed:
                self._save(record)
                self._records[identifier] = record
                self._wake.set()
            return self._public(self._records[identifier])

    def use_solution_pdfs(self, identifier):
        """Regrade saved answers with matching official PDFs, preserving history.

        The policy switch is explicit and idempotent. It cannot interrupt live
        work, repeat solving, or replenish a solver's per-question retry budget.
        """
        self._path(identifier)
        with self._lock:
            if identifier not in self._records:
                raise HarnessError("Exam campaign not found.")
            current = self._records[identifier]
            if current["reference_policy"] == "solution_pdf":
                return self._public(current)
            if any(item["status"] not in TERMINAL for item in current["items"]):
                raise HarnessError("Wait for this campaign to finish before changing its grading references.")
            record = deepcopy(current)
            record["reference_policy"] = "solution_pdf"
            for item in record["items"]:
                if item["assessment_id"] or item["attempts"]["grading"] or item["score"]:
                    item["grading_history"].append({
                        "reference_policy": item["grading_reference_policy"],
                        "assessment_id": item["assessment_id"], "grading": deepcopy(item["grading"]),
                        "score": deepcopy(item["score"]), "human_score": deepcopy(item["human_score"]),
                        "attempts": deepcopy(item["attempts"]["grading"]),
                        "attempt_counts": deepcopy(item["grading_attempt_counts"]),
                    })
                item.update(grading_reference_policy="solution_pdf", assessment_id=None, grading=None,
                            score=None, human_score=None, grading_attempt_counts={}, _known_assessments=[],
                            _grading_recovery_targets=[])
                item["attempts"]["grading"] = []
                self._clear_retry(item)
                if item["run_id"]:
                    run = self._run(item)
                    if run["status"] != "running" and run.get("answers"):
                        item.update(status="queued_grading", job_id=None, error=None, finished_at=None)
            self._save(record)
            self._records[identifier] = record
            self._wake.set()
            return self._public(record)

    def _run(self, item):
        run = self.app.exam_store.run(item["run_id"])
        if run["exam_id"] != item["exam_id"] or run["model"] != item["model"]:
            raise HarnessError("The saved run does not belong to this campaign operation.")
        return run

    def _assessment(self, record, item, job):
        if job.get("assessment_id") and job["assessment_id"] not in item["_known_assessments"]:
            assessment = self.app.assessment_store.get(job["assessment_id"])
        else:
            history = self.app.assessment_store.for_run(self._run(item))["assessments"]
            matches = [entry for entry in history if entry["id"] not in item["_known_assessments"]
                       and entry.get("kind", "grading") == "grading"
                       and entry["created_at"] >= item["_phase_started_at"]
                       and (not record["grader_model"] or entry["model"] == record["grader_model"])]
            if len(matches) != 1:
                raise HarnessError("No unambiguous saved assessment was found.")
            assessment = matches[0]
        if (assessment["run_id"] != item["run_id"]
                or (record["grader_model"] and assessment["model"] != record["grader_model"])
                or (item["retry_phase"] == "grading" and assessment.get("parent_id") != item["assessment_id"])
                or (item["_solver_retry"] and item["retry_phase"] is None
                    and item["_solver_retry"]["assessment_id"] is not None
                    and assessment.get("parent_id") != item["_solver_retry"]["assessment_id"])):
            raise HarnessError("The saved assessment does not belong to this campaign operation.")
        return assessment

    @staticmethod
    def _clear_retry(item):
        item.update(retry_phase=None, retry_question_id=None, _retry_affected=[], retry_not_before=None)

    def _record_solver_attempt(self, item, run, *, new_part_ids=None, interrupted=False):
        parts = run.get("markdown_results", run.get("question_results", []))
        retry = item["retry_phase"] == "solver"
        requested = [part for part in parts if part.get("api_calls", 0) > 0
                     and (not retry or part["question_id"] in item["_retry_affected"])
                     and (new_part_ids is None or part["question_id"] in new_part_ids)]
        python_counts = (_python_attempt_counts(run, requested, selected=retry or new_part_ids is not None)
                         if run.get("solver_pipeline") == "qwen_python" else None)
        new_requests = _new_solver_requests(requested)
        previous_parts = {}
        if retry and any(part.get("solver_reused") for part in requested):
            parent = self.app.exam_store.run(run["parent_id"])
            previous_parts = {part["question_id"]: part for part in parent.get("markdown_results", [])}
        for part in requested:
            identifier = part["question_id"]
            previous = previous_parts.get(identifier, {})
            if (part.get("solver_reused") and previous.get("solver_request")
                    and previous.get("formatting") is None):
                # The solver result was already checkpointed/accounted for;
                # finishing its interrupted adapter is not another solve.
                continue
            item["solver_attempt_counts"][identifier] = item["solver_attempt_counts"].get(identifier, 0) + 1
        previous_latency = item["solver"]["latency_seconds"] if item["solver"] else 0
        item["attempts"]["solver"].append({"run_id": run["id"], "question_id": item["retry_question_id"],
                                            "question_ids": [part["question_id"] for part in requested],
                                            "status": "interrupted" if interrupted else run["status"],
                                            "usage": {"input_tokens": None, "output_tokens": None} if interrupted
                                            else _usage(new_requests) if retry else deepcopy(run.get("usage", {})),
                                            "api_calls": sum(part["api_calls"] for part in new_requests) if retry else run.get("api_calls", 0),
                                            "latency_seconds": max(0, run.get("latency_seconds", 0) - (previous_latency or 0))})
        if python_counts is not None:
            item["attempts"]["solver"][-1]["python_counts"] = python_counts
        item["solver"] = _solver_summary(run)
        item["solver"].update(usage=_usage(item["attempts"]["solver"]),
                               api_calls=sum(attempt["api_calls"] for attempt in item["attempts"]["solver"]))
        if run.get("solver_pipeline") == "qwen_python":
            item["solver"]["python_counts"] = {
                key: sum(attempt["python_counts"][key] for attempt in item["attempts"]["solver"])
                for key in PYTHON_COUNTERS}
        self._clear_retry(item)

    @staticmethod
    def _queue_solver_retry(item, run):
        explicit = item.get("_solver_retry")
        if explicit is not None:
            from .solver_retry_policy import retry_candidates, unattempted_retry_candidates
            eligible = {row["question_id"]: row for row in retry_candidates(run) if row["eligible"]}
            # Existing non-504 requests cannot select absent groups. A separate
            # missing-group authorization freezes their zero-count ceiling at 1.
            statuses = {part["question_id"]: part["status"] for part in run.get("markdown_results", [])}
            questions = {question["id"]: question for question in (run.get("subquestion_plan") or {}).get("questions", [])}
            for row in unattempted_retry_candidates(run):
                affected = row["affected_question_ids"]
                if (all(explicit["ceilings"].get(target) == 1 and item["solver_attempt_counts"].get(target, 0) == 0
                        for target in affected)
                        and all(dependency in affected or statuses.get(dependency) == "ok"
                                for target in affected for dependency in questions[target]["depends_on"])):
                    eligible[row["question_id"]] = row
            while explicit["remaining"]:
                identifier = explicit["remaining"].pop(0)
                candidate = eligible.get(identifier)
                if candidate is None:
                    continue
                affected = candidate["affected_question_ids"]
                if any(target not in explicit["ceilings"] or item["solver_attempt_counts"].get(target, 0)
                       >= explicit["ceilings"][target] for target in affected):
                    continue
                item.update(status="queued", job_id=None, retry_phase="solver", retry_question_id=identifier,
                            _retry_affected=affected, retry_not_before=None)
                return True
            return False
        if run.get("execution_mode") not in {"markdown_subquestions", "markdown_questions", "per_question"}:
            return False
        if run.get("markdown_preflight_error"):
            return False
        parts = run.get("markdown_results", run.get("question_results", []))
        recovery = set(item.get("_solver_recovery_targets", []))
        candidates = parts
        if recovery and run.get("execution_mode") == "markdown_subquestions":
            by_id = {part["question_id"]: part for part in parts}
            candidates = [by_id.get(question["id"], {"question_id": question["id"], "status": "pending"})
                          for question in run["subquestion_plan"]["questions"] if question["id"] in recovery]
            candidates += [part for part in parts if part["question_id"] not in recovery]
        for part in candidates:
            identifier = part.get("question_id")
            missing = identifier in recovery and part.get("status") == "pending"
            frozen = part.get("solver_request") or {}
            formatting_only = (identifier in recovery and run.get("answer_formatting_policy")
                               and part.get("formatting") is None and frozen.get("status") == "ok"
                               and frozen.get("finish_reason") == "stop" and bool(frozen.get("raw_response", "").strip()))
            if (not identifier or (not missing and part.get("status") not in {"failed", "truncated", "invalid_output"})
                    or part.get("blocked_by") or (not missing and part.get("api_calls", 0) == 0)
                    or (not formatting_only and item["solver_attempt_counts"].get(identifier, 0) >= MAX_QUESTION_ATTEMPTS)):
                continue
            affected = {identifier}
            if run.get("execution_mode") == "markdown_subquestions":
                from .markdown_subquestion_runs import retry_affected_ids
                affected = retry_affected_ids(run, identifier)
                plan = run["subquestion_plan"]["questions"]
                target = next(question for question in plan if question["id"] == identifier)
                statuses = {result["question_id"]: result["status"] for result in parts}
                if any(statuses.get(dependency) != "ok" for dependency in target["depends_on"]):
                    continue
                if recovery and any(statuses.get(target_id) == "ok" for target_id in affected):
                    continue  # Recovery must never replace a saved successful answer.
            # One root retry can also request descendants. Never exceed another
            # question's retry allowance as a side effect of that operation.
            if any(item["solver_attempt_counts"].get(target, 0) >= MAX_QUESTION_ATTEMPTS
                   for target in affected if not (formatting_only and target == identifier)):
                continue
            item.update(status="queued", job_id=None, retry_phase="solver", retry_question_id=identifier,
                        _retry_affected=sorted(affected))
            return True
        return False

    def _record_grading_attempt(self, item, assessment, *, policy="bounded", new_result_ids=None, interrupted=False):
        continuation = "new_result_ids" in assessment
        retry = item["retry_phase"] == "grading"
        if continuation and not retry and new_result_ids is None:
            new_result_ids = set(assessment["new_result_ids"])
        results = [result for result in assessment.get("results", [])
                   if (not retry or result["question_id"] == item["retry_question_id"])
                   and (new_result_ids is None or result["question_id"] in new_result_ids)]
        attempted = [result["question_id"] for result in results if result.get("question_id")]
        if policy == "until_graded":
            # Missing checkpoints count as an attempted pass too, but no token
            # usage or request totals are invented for unreturned responses.
            attempted = ([item["retry_question_id"]] if retry else list(dict.fromkeys(
                [*attempted, *(case["question_id"] for case in assessment.get("cases", [])
                              if case.get("question_id") and (new_result_ids is None
                                                              or case["question_id"] in new_result_ids))])))
        for identifier in attempted:
            item["grading_attempt_counts"][identifier] = item["grading_attempt_counts"].get(identifier, 0) + 1
        requests = results if retry or continuation else [*results, *assessment.get("printed_marking", {}).get("batches", [])]
        item["attempts"]["grading"].append({"assessment_id": assessment["id"], "question_id": item["retry_question_id"],
                                             "question_ids": attempted,
                                             "status": "interrupted" if interrupted else assessment["status"],
                                             "usage": {"input_tokens": None, "output_tokens": None} if interrupted else _usage(requests),
                                             "api_calls": sum(result.get("api_calls", 0) for result in requests),
                                             "latency_seconds": sum(result.get("latency_seconds", 0) for result in requests)})
        item["grading"] = _grading_summary(assessment)
        item["grading"].update(usage=_usage(item["attempts"]["grading"]),
                                api_calls=sum(attempt["api_calls"] for attempt in item["attempts"]["grading"]),
                                latency_seconds=sum(attempt["latency_seconds"] for attempt in item["attempts"]["grading"]))
        self._clear_retry(item)

    @staticmethod
    def _queue_grading_retry(item, assessment, *, policy="bounded", target_id=None):
        results = {result.get("question_id"): result for result in assessment.get("results", [])}
        continuous = policy == "until_graded"
        targets = (list(dict.fromkeys([*(case["question_id"] for case in assessment.get("cases", [])
                                        if case.get("question_id")), *results])) if continuous
                   else item.get("_grading_recovery_targets") or list(results))
        if continuous:
            targets.sort(key=lambda identifier: item["grading_attempt_counts"].get(identifier, 0))
        if target_id is not None:
            targets = [identifier for identifier in targets if identifier == target_id]
        for identifier in targets:
            result = results.get(identifier)
            count = item["grading_attempt_counts"].get(identifier, 0)
            unresolved = (result is None or result.get("status") == "failed"
                          or (continuous and result.get("verdict") == "unassessable"))
            if identifier and unresolved and (continuous or count < MAX_QUESTION_ATTEMPTS):
                ready = None
                if continuous:
                    delay = min(60, 5 * 2 ** min(4, max(0, count - 1)))
                    ready = (datetime.fromisoformat(_now()) + timedelta(seconds=delay)).isoformat()
                item.update(status="queued_grading", job_id=None, retry_phase="grading",
                            retry_question_id=identifier, _retry_affected=[identifier],
                            retry_not_before=ready, error=None, finished_at=None)
                return True
        return False

    def _finish(self, record, item, job):
        if item["status"] == "solving":
            if not job.get("run_id"):
                item.update(status="failed", error="The solver job failed before returning a saved run.", finished_at=_now())
                return
            parent_id = item["run_id"]
            item["run_id"] = job["run_id"]
            run = self._run(item)
            _check_solver_pipeline(record, run)
            if item["retry_phase"] == "solver" and run.get("parent_id") != parent_id:
                raise HarnessError("The solver retry did not return a child of the expected run.")
            item["exam_sha256"] = run.get("exam_sha256")
            self._record_solver_attempt(item, run)
            if run["status"] == "running":
                item.update(status="interrupted", error="The saved solver run is unfinished; it was not repeated automatically.", finished_at=_now())
            elif self._queue_solver_retry(item, run):
                return
            elif run.get("answers"):
                item.update(status="queued_grading", job_id=None)
            else:
                item.update(status="failed", error="The solver returned no usable answers to grade.", finished_at=_now())
                item["_solver_retry"] = None
        else:
            assessment = self._assessment(record, item, job)
            item["assessment_id"] = assessment["id"]
            self._record_grading_attempt(item, assessment, policy=record["grading_retry_policy"])
            if item["_solver_retry"] is not None:
                item["_solver_retry"] = None
            score = assessment.get("exam_score")
            item["score"] = {key: deepcopy(value) for key, value in score.items() if key in SCORE_FIELDS} if score else None
            run = self._run(item)
            manual = run.get("grading", {})
            summary = manual.get("summary", {})
            item["human_score"] = {"finalized": bool(manual.get("finalized")),
                                    **{key: summary.get(key) for key in ("points", "max_points", "percent")}}
            if assessment["status"] == "running" and record["grading_retry_policy"] == "bounded":
                item.update(status="interrupted", error="The saved assessment is unfinished; it was not repeated automatically.")
            elif self._queue_grading_retry(item, assessment, policy=record["grading_retry_policy"]):
                return
            elif assessment["status"] == "running":
                item.update(status="interrupted", error="The saved assessment is unfinished; it was not repeated automatically.")
            elif score and score.get("status") == "complete" and run["status"] == "ok":
                item.update(status="complete", error=None)
            else:
                item.update(status="partial", error="Some answers or grades are missing. Displayed points are provisional.")
            item["finished_at"] = _now()

    def _capacity(self):
        status = self.app.status()
        return len(status.get("active_jobs", [])) < status.get("max_active_jobs", 4)

    @staticmethod
    def _solver_conflict(item, active):
        return any((job.get("exam_id") == item["exam_id"] and job.get("model") == item["model"])
                   or (item["run_id"] and item["run_id"] in
                       {job.get("run_id"), job.get("source_run_id")}) for job in active)

    def _launch(self, record, item):
        grading = item["status"] == "queued_grading"
        if grading:
            try:
                item["_known_assessments"] = [entry["id"] for entry in self.app.assessment_store.for_run(self._run(item))["assessments"]]
            except (HarnessError, KeyError, TypeError, ValueError):
                item.update(status="failed", error="The saved run or assessment history could not be loaded for grading.", finished_at=_now())
                self._save(record)
                return
        item.update(status="starting_grader" if grading else "starting_solver", _phase_started_at=_now())
        if item["started_at"] is None:
            item["started_at"] = _now()
        self._save(record)  # The launch intent is durable before any live call.
        try:
            if item["run_id"]:
                _check_solver_pipeline(record, self._run(item))
            if item["retry_phase"] == "solver":
                result = self.app.retry_exam_run({"run_id": item["run_id"], "question_id": item["retry_question_id"]})
            elif item["retry_phase"] == "grading":
                result = self.app.retry_exam_assessment({"assessment_id": item["assessment_id"], "question_id": item["retry_question_id"]})
            elif grading and item["_solver_retry"] and item["_solver_retry"]["assessment_id"]:
                result = self.app.continue_exam_assessment({"run_id": item["run_id"],
                                                           "assessment_id": item["_solver_retry"]["assessment_id"]})
            else:
                assessment_payload = {"run_id": item["run_id"], "model": record["grader_model"]}
                if record["reference_policy"] == "solution_pdf":
                    assessment_payload["solution_pdf"] = True
                solver_payload = {"exam_id": item["exam_id"], "model": item["model"]}
                if record.get("solver_pipeline") == "qwen_python":
                    solver_payload.update(solver_pipeline="qwen_python", python_settings=deepcopy(record["python_settings"]))
                if record.get("reasoning_effort") is not None:
                    solver_payload["reasoning_effort"] = record["reasoning_effort"]
                result = (self.app.start_exam_assessment(assessment_payload)
                          if grading else self.app.start_exam_run(solver_payload))
        except HarnessError:
            if (not self._capacity() or (item["retry_phase"] == "solver"
                    and self._solver_conflict(item, self.app.status().get("active_jobs", [])))):
                # A manual request can take the last slot after our check. UIApp
                # rejects it before spawning a worker, so this is safe to queue.
                item.update(status="queued_grading" if grading else "queued", job_id=None)
            else:
                item.update(status="failed", error="The assessment could not start. Check the run's grading materials and model configuration."
                            if grading else SOLVER_START_ERROR, finished_at=_now())
        except Exception:
            item.update(status="interrupted", error="The operation could not be confirmed. It was not repeated automatically.", finished_at=_now())
        else:
            item.update(status="grading" if grading else "solving", job_id=result["job_id"])
        self._save(record)

    def tick(self):
        """Reconcile completed jobs, then fill available UI slots exactly once."""
        with self._lock:
            records = sorted(self._records.values(), key=lambda record: record["created_at"])
            for record in records:
                for item in record["items"]:
                    if item["status"] not in {"solving", "grading"}:
                        continue
                    try:
                        job = self.app.job(item["job_id"])
                    except HarnessError:
                        item.update(status="interrupted", error="The live job is no longer available. It was not repeated automatically.", finished_at=_now())
                    else:
                        if job["status"] == "running":
                            continue
                        try:
                            self._finish(record, item, job)
                        except (HarnessError, KeyError, TypeError, ValueError):
                            item.update(status="failed", error="The operation did not produce an unambiguous, valid saved result.", finished_at=_now())
                    self._save(record)
            # Initial grades and new solves get a turn before continuous
            # retries. Within retries, least-attempt targets go first so a
            # persistently failing answer cannot occupy every available slot.
            candidates = [(record, item) for record in records for item in record["items"]
                          if item["status"] in PENDING]
            def priority(pair):
                record, item = pair
                continuous = record["grading_retry_policy"] == "until_graded" and item["retry_phase"] == "grading"
                return (2 if continuous else 0 if item["status"] == "queued_grading" else 1,
                        item["grading_attempt_counts"].get(item["retry_question_id"], 0) if continuous else 0)
            for record, item in sorted(candidates, key=priority):
                if self._stop.is_set() or not self._capacity():
                    return
                if item["retry_not_before"] and _now() < item["retry_not_before"]:
                    continue
                self._launch(record, item)
