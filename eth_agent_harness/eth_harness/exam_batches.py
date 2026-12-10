"""Persistent, aggregate-only campaigns using the UI's existing job scheduler.

This coordinator never creates a model client. Every solve and assessment goes
through UIApp, so manual work and campaigns share concurrency and rate limits.
An uncertain launch is never retried automatically after a process restart.
"""
from __future__ import annotations

from collections import Counter
from contextvars import ContextVar
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import threading
import uuid

from .answer_formatter import FULL_RESPONSE_POLICY, POLICY as LEGACY_FORMATTER_POLICY
from .exams import EXAM_ID, RUN_ID, _no_symlinks, _read_text, validate_plan_verify
from .exam_scoring import unanswered_report_score
from . import plan_verify as verification
from .python_exam import PIPELINES as PYTHON_PIPELINES, expected_model as python_solver_model
from .python_solver import (LEGACY_PYTHON_SOLVER_POLICY, PYTHON_SOLVER_POLICIES,
                            PYTHON_SOLVER_POLICY, QWEN_SOLVER_MODEL, usable_solver_finish)
from .retry_models import (BASE_QWEN_MODEL, QWEN_FP8_MODEL, override_models, validate_override_ancestry,
                           validate_question_model_overrides, validate_retry_model_override)
from .storage import HarnessError, finite_number, strict_json
from .solver_inputs import DEFAULT_SOLVER_INPUT_POLICY, validate_solver_input_policy


BATCH_ID = re.compile(r"batch_[0-9a-f]{32}\Z")
# UIApp captures this at admission. Only the coordinator advances batch grades.
BATCH_ASSESSMENT = ContextVar("batch_assessment", default=False)
ACTIVE = {"starting_solver", "solving", "starting_grader", "grading"}
PENDING = {"queued", "queued_grading"}
TERMINAL = {"complete", "partial", "failed", "interrupted"}
MAX_QUESTION_ATTEMPTS = 3  # Initial request plus two authorized failure retries.
SCORE_FIELDS = {
    "status", "label", "policy", "points", "max_points", "percent", "total",
    "graded_count", "missing_count", "failed_count", "unassessable_count",
    "pending_count", "conflict_count", "points_are_subtotal", "review_required", "warnings",
    "scoring_basis", "estimated_group_count", "grouped_parent_count", "original_question_count", "estimated_total_count",
}
RECORD_FIELDS = {"schema_version", "id", "name", "created_at", "updated_at", "status",
                 "exams", "models", "grader_model", "items", "summary", "reference_policy", "grading_retry_policy", "solver_retry_policy", "solver_retry_requests"}
ITEM_FIELDS = {"id", "exam_id", "exam_sha256", "model", "status", "job_id", "run_id", "assessment_id",
               "solver", "grading", "score", "human_score", "error", "started_at", "finished_at",
               "_known_assessments", "_phase_started_at", "_retry_affected", "retry_phase", "retry_question_id",
               "attempts", "solver_attempt_counts", "grading_attempt_counts",
               "grading_reference_policy", "grading_history", "_grading_recovery_targets", "retry_not_before",
               "_solver_recovery_targets", "_solver_recovery_receipts", "solver_retry_allowances", "_solver_retry",
               "_grading_preparation_recovered", "_grading_preparation_retry_count", "_continuous_solver"}
REFERENCE_POLICIES = {"available_materials", "solution_pdf"}
GRADING_RETRY_POLICIES = {"bounded", "until_graded"}
CONTINUOUS_SOLVER_RETRY_POLICY = "until_solved_except_504"
SOLVER_RETRY_POLICIES = {"bounded", CONTINUOUS_SOLVER_RETRY_POLICY}
CREATE_FIELDS = {"name", "exam_ids", "models", "grader_model"}
REASONING_CONFIG_FIELDS = {"reasoning_effort"}
STRATEGY_CONFIG_FIELDS = {"answer_selection", "plan_verify"}
VERIFY_SUMMARY_FIELDS = {"plan_verify", "plan_verify_counts"}
INPUT_CONFIG_FIELDS = {"solver_input_policy"}
SELECTION_SUMMARY_FIELDS = {"answer_selection", "answer_selection_counts"}
SELECTION_COUNT_FIELDS = {"groups", "selected_groups", "successful_candidates", "candidate_attempts",
                          "judge_calls", "solver_api_calls", "judge_api_calls"}
SOLVER_PROVENANCE_FIELDS = {"execution_mode", "answer_formatting_policy", "formatter_model", "subquestion_policy"}
PYTHON_CONFIG_FIELDS = {"solver_pipeline", "python_settings"}
PYTHON_SUMMARY_FIELDS = PYTHON_CONFIG_FIELDS | {"python_policy", "python_counts"}
PYTHON_COUNTERS = {"model_calls", "http_attempts", "python_calls", "python_failures"}
QUESTION_MODEL_FIELDS = {"question_model_overrides"}
PYTHON_GRADER_MODEL = "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017"
SOLVER_START_ERROR = "The solver could not start. Check exam availability and model configuration."
GRADING_HISTORY_FIELDS = {"reference_policy", "assessment_id", "grading", "score", "human_score",
                          "attempts", "attempt_counts"}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _text(value, *, empty=False):
    return (isinstance(value, str) and (empty or bool(value.strip()))
            and not any(ord(char) < 32 for char in value))


def _validate_solver_retry_limit(record):
    if "solver_retry_limit" in record:
        limit = record["solver_retry_limit"]
        if type(limit) is not int or limit < 0:
            raise HarnessError("The per-question solver retry limit must be a nonnegative integer.")


def _within_solver_limit(item, affected, limit):
    # The first recorded attempt is the initial solve. Historical counts can
    # exceed a newly lowered absolute limit. Prospective caps have a frozen
    # starting count per question; a new question still gets its initial solve.
    baseline = item.get("solver_retry_baseline", {})
    return limit is None or all(item["solver_attempt_counts"].get(q, 0) < baseline.get(q, 1) + limit
                                for q in affected)


def _solver_retry_baseline(counts, status, phase, affected):
    baseline = {question: max(1, count) for question, count in counts.items()}
    if phase == "solver" and status in {"solving", "starting_solver"}:
        for question in affected:
            baseline[question] = max(1, counts.get(question, 0) + 1)
    return baseline


def _uuid(value):
    try:
        return isinstance(value, str) and str(uuid.UUID(value)) == value
    except (ValueError, TypeError, AttributeError):
        return False


def _validate_model_selection(record, selection):
    """Keep endpoint changes within the one explicitly authorized Python group."""
    if "model_override" not in selection:
        return
    if record.get("plan_verify") is not None:
        raise HarnessError("A plan-and-verify retry must use the original solver endpoint.")
    if (not isinstance(selection["model_override"], str)
            or selection["model_override"] not in {QWEN_FP8_MODEL, BASE_QWEN_MODEL}
            or len(selection["question_ids"]) != 1
            or record.get("models") != [BASE_QWEN_MODEL]
            or record.get("solver_pipeline") != "qwen_python"
            or record.get("python_policy") != "qwen-python-persistent-v3"):
        raise HarnessError("Model overrides require one selected Qwen Python v3 group and a supported Qwen endpoint.")


def _validate_summary_model_overrides(record, item, solver):
    """Expose fixed endpoint metadata only, backed by a saved authorization."""
    if "question_model_overrides" not in solver:
        return
    overrides = solver["question_model_overrides"]
    if (not isinstance(overrides, dict) or not overrides
            or any(not _text(question_id) or value not in (
                       override_models(solver, QWEN_FP8_MODEL),
                       override_models(solver, BASE_QWEN_MODEL))
                   for question_id, value in overrides.items())):
        raise HarnessError("Invalid campaign per-question model provenance.")
    authorized = {
        (question_id, selection["model_override"])
        for receipt in record["solver_retry_requests"]
        for selection in [receipt.get("diagnostic_selection", {})]
        if selection.get("item_id") == item["id"]
        and selection.get("model_override") in (QWEN_FP8_MODEL, BASE_QWEN_MODEL)
        for question_id in selection.get("question_ids", [])
    }
    if not {(question_id, value["solver_model"]) for question_id, value in overrides.items()} <= authorized:
        raise HarnessError("Per-question model provenance requires its exact saved retry authorization.")
    for question_id, value in overrides.items():
        _validate_model_selection(record, {"model_override": value["solver_model"], "question_ids": [question_id]})


def _answer_selection(payload):
    if "answer_selection" not in payload:
        return None
    from .answer_selection import validate_answer_selection
    return validate_answer_selection(payload["answer_selection"])


def _validate_selection_summary(solver, configuration):
    if solver.get("answer_selection") != configuration:
        raise HarnessError("The saved answer-selection policy does not match this campaign.")
    if configuration is None:
        if any(key in solver for key in SELECTION_SUMMARY_FIELDS):
            raise HarnessError("Unexpected answer-selection metadata in a single-solver campaign.")
        return
    from .answer_selection import validate_answer_selection
    validate_answer_selection(configuration)
    counts = solver.get("answer_selection_counts")
    if (not isinstance(counts, dict) or set(counts) != SELECTION_COUNT_FIELDS
            or any(type(value) is not int or value < 0 for value in counts.values())
            or counts["selected_groups"] > counts["groups"]
            or counts["successful_candidates"] > 3 * counts["groups"]
            or counts["candidate_attempts"] < counts["successful_candidates"]
            or counts["successful_candidates"] < counts["selected_groups"]):
        raise HarnessError("Answer-selection reports may contain valid aggregate counters only.")


def _python_settings(payload):
    """Return validated opt-in settings; old campaigns remain baseline-shaped."""
    pipeline = payload.get("solver_pipeline", "baseline")
    if not isinstance(pipeline, str) or pipeline not in {"baseline", *PYTHON_PIPELINES}:
        raise HarnessError("Select the baseline or a supported Python solver pipeline.")
    if pipeline == "baseline":
        if "python_settings" in payload:
            raise HarnessError("Python limits require a Python solver pipeline.")
        return None
    settings = payload.get("python_settings", {"max_model_calls": 8, "max_python_calls": 6})
    if (not isinstance(settings, dict) or set(settings) != {"max_model_calls", "max_python_calls"}
            or type(settings["max_model_calls"]) is not int or not 1 <= settings["max_model_calls"] <= 100
            or type(settings["max_python_calls"]) is not int or not 0 <= settings["max_python_calls"] <= 100):
        raise HarnessError("Use 1..100 model calls and 0..100 Python calls per numbered question.")
    return deepcopy(settings)


def _validate_python_campaign(payload):
    settings = _python_settings(payload)
    if settings is not None:
        policy = _python_policy(payload)
        if payload.get("solver_input_policy") is not None and policy != PYTHON_SOLVER_POLICY:
            raise HarnessError("Compact Python inputs require the current Python execution policy.")
    elif "python_policy" in payload:
        raise HarnessError("Python execution policy requires a Python solver pipeline.")
    if settings is not None and (payload.get("models") != [python_solver_model(payload["solver_pipeline"])]
                                 or payload.get("grader_model") != PYTHON_GRADER_MODEL
                                 or payload.get("reference_policy", "solution_pdf") != "solution_pdf"):
        raise HarnessError("Python campaigns require their matching solver, DeepSeek as grader and official solution PDFs.")
    return settings


def _python_policy(record):
    """Old unstarted campaigns keep the execution behavior they were created for."""
    policy = record.get("python_policy", LEGACY_PYTHON_SOLVER_POLICY)
    if not isinstance(policy, str) or policy not in PYTHON_SOLVER_POLICIES:
        raise HarnessError("Invalid campaign Python execution policy.")
    return policy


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
            or not set(payload) <= CREATE_FIELDS | {"reference_policy", "grading_retry_policy", "solver_retry_policy", "solver_retry_limit"} | PYTHON_CONFIG_FIELDS | REASONING_CONFIG_FIELDS | STRATEGY_CONFIG_FIELDS):
        raise HarnessError("Select a campaign name, available exams, distinct models and a grader model.")
    _validate_solver_retry_limit(payload)
    settings = _validate_python_campaign(payload)
    _reasoning_effort(payload)
    _answer_selection(payload)
    validate_plan_verify({"python_policy": PYTHON_SOLVER_POLICY, **payload})
    policy = payload.get("reference_policy", "solution_pdf" if settings is not None else "available_materials")
    if not isinstance(policy, str) or policy not in REFERENCE_POLICIES:
        raise HarnessError("Select available materials or official solution PDFs for campaign grading.")
    retry_policy = payload.get("grading_retry_policy", "until_graded")
    if not isinstance(retry_policy, str) or retry_policy not in GRADING_RETRY_POLICIES:
        raise HarnessError("Select bounded grading retries or retry until every answer is graded.")
    solver_retry_policy = payload.get("solver_retry_policy", "bounded")
    if not isinstance(solver_retry_policy, str) or solver_retry_policy not in SOLVER_RETRY_POLICIES:
        raise HarnessError("Select bounded solver retries or retry unresolved failures except HTTP 504.")
    if solver_retry_policy == CONTINUOUS_SOLVER_RETRY_POLICY and policy != "solution_pdf":
        raise HarnessError("Continuous solver retries require official solution PDF grading.")
    return policy


def _usage(records):
    return {key: (sum(record.get("usage", {}).get(key, 0) for record in records)
                  if all(record.get("usage", {}).get(key) is not None for record in records) else None)
            for key in ("input_tokens", "output_tokens")}


def _solver_summary(run):
    from .markdown_subquestions import NUMBERED_POLICIES
    parts = run.get("markdown_results", run.get("question_results", run.get("batch_results", [])))
    inventory = (run.get("solver_questions") or run.get("structured_questions") or {}).get("questions", [])
    if not inventory and run.get("execution_mode") == "markdown_questions":
        inventory = (run.get("markdown_split") or {}).get("questions", [])
    statuses = Counter(part.get("status") for part in parts)
    missing_answers = {identifier for part in parts for identifier in
                       (part.get("formatting") or {}).get("missing_answer_ids", [])}
    blocked_count = sum(bool(part.get("blocked_by")) for part in parts)
    plan = run.get("subquestion_plan") or {}
    if plan.get("policy") in NUMBERED_POLICIES:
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
    if run.get("solver_pipeline") in PYTHON_PIPELINES:
        if run.get("model") != python_solver_model(run["solver_pipeline"]):
            raise HarnessError("The Python solver model does not match its saved pipeline.")
        summary.update({key: deepcopy(run.get(key)) for key in PYTHON_SUMMARY_FIELDS})
        _validate_python_summary(summary, _python_settings(run), pipeline=run["solver_pipeline"])
    if run.get("reasoning_effort") is not None:
        summary["reasoning_effort"] = run["reasoning_effort"]
    summary.update(verification.summary(run))
    if "solver_input_policy" in run:
        validate_solver_input_policy(run["solver_input_policy"])
        summary["solver_input_policy"] = run["solver_input_policy"]
    if "answer_selection" in run:
        from .answer_selection import run_selection_summary
        summary.update(answer_selection=_answer_selection(run),
                       answer_selection_counts=run_selection_summary(run))
        _validate_selection_summary(summary, summary["answer_selection"])
    if "question_model_overrides" in run:
        validate_question_model_overrides(run)
        summary["question_model_overrides"] = deepcopy(run["question_model_overrides"])
    return summary


def _validate_python_summary(solver, settings, *, policy=None, pipeline=None):
    from .markdown_subquestions import NUMBERED_POLICIES
    if (solver.get("solver_pipeline") not in PYTHON_PIPELINES
            or (pipeline is not None and solver["solver_pipeline"] != pipeline)
            or solver.get("python_settings") != settings
            or not isinstance(solver.get("python_policy"), str)
            or solver["python_policy"] not in PYTHON_SOLVER_POLICIES
            or (policy is not None and solver["python_policy"] != policy)
            or not isinstance(solver.get("python_counts"), dict)
            or set(solver["python_counts"]) != PYTHON_COUNTERS
            or any(type(value) is not int or value < 0 for value in solver["python_counts"].values())
            or solver.get("execution_mode") != "markdown_subquestions"
            or (solver.get("answer_formatting_policy"), solver.get("formatter_model")) not in (
                (FULL_RESPONSE_POLICY, None), (LEGACY_FORMATTER_POLICY, QWEN_SOLVER_MODEL))):
        raise HarnessError("Invalid campaign Python solver provenance or counters.")
    # A failed splitter has no numbered plan yet. Keep that genuine failed
    # preparation visible, while requiring a plan for any solver activity.
    preparation_failed = (solver.get("status") == "failed"
                          and solver.get("subquestion_policy") is None
                          and solver.get("question_count") is None
                          and all(solver.get(key) == 0 for key in
                                  ("answer_count", "completed_count", "failed_count", "blocked_count"))
                          and not any(solver["python_counts"].values()))
    if solver.get("subquestion_policy") not in NUMBERED_POLICIES and not preparation_failed:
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


def _check_solver_input_policy(record, run):
    """Keep queued legacy work and saved retries on their original inputs."""
    policy = record.get("solver_input_policy")
    validate_solver_input_policy(policy)
    validate_solver_input_policy(run.get("solver_input_policy"))
    expected = policy if run.get("execution_mode") == "markdown_subquestions" else None
    if run.get("solver_input_policy") != expected:
        raise HarnessError("The saved solver input policy does not match this campaign.")


def _check_solver_pipeline(record, run):
    _check_solver_input_policy(record, run)
    if validate_plan_verify(run) != validate_plan_verify(record):
        raise HarnessError("The saved plan-and-verify policy does not match this campaign.")
    if _answer_selection(run) != _answer_selection(record):
        raise HarnessError("The saved answer-selection policy does not match this campaign.")
    settings = _python_settings(record)
    if settings is not None:
        _validate_python_summary(_solver_summary(run), settings, policy=_python_policy(record),
                                 pipeline=record["solver_pipeline"])
    elif run.get("solver_pipeline", "baseline") != "baseline":
        raise HarnessError("The saved solver pipeline does not match this campaign.")
    if run.get("reasoning_effort") != record.get("reasoning_effort"):
        raise HarnessError("The saved solver reasoning effort does not match this campaign.")
    if "question_model_overrides" in run:
        validate_question_model_overrides(run)
        matching = [item for item in record["items"]
                    if item["exam_id"] == run["exam_id"] and item["model"] == run["model"]]
        if len(matching) != 1:
            raise HarnessError("The overridden solver run does not match one campaign entry.")
        _validate_summary_model_overrides(record, matching[0], run)


def _check_retry_model_result(item, parent, run):
    validate_override_ancestry(parent, run)
    selection = item.get("_solver_retry") or {}
    if "model_override" in selection:
        expected = override_models(parent, selection["model_override"])
        if run.get("question_model_overrides", {}).get(item["retry_question_id"]) != expected:
            raise HarnessError("The solver retry did not retain its explicitly selected endpoint provenance.")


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


def _selection_new_requests(run, parts, parent=None):
    """Exclude copied candidates and prior judge attempts from retry accounting."""
    from .answer_selection import checkpoint_requests, new_checkpoint_requests
    requests = []
    previous = (parent or {}).get("answer_selection_results", {})
    for part in parts:
        identifier = part["question_id"]
        checkpoint = run.get("answer_selection_results", {}).get(identifier)
        if checkpoint is not None:
            old = previous.get(identifier)
            changed_dependency_input = (old is not None
                                        and checkpoint.get("input_sha256") != old.get("input_sha256"))
            if changed_dependency_input:
                from .markdown_subquestion_runs import retry_affected_ids
                target = (run.get("retried_part") or {}).get("question_id")
                if (not target or identifier == target or parent is None
                        or identifier not in retry_affected_ids(parent, target)
                        or checkpoint.get("config") != old.get("config")
                        or checkpoint.get("judge_model") != old.get("judge_model")):
                    raise HarnessError("Only affected dependent questions may replace selection inputs.")
            requests.extend(checkpoint_requests(checkpoint) if old is None or changed_dependency_input
                            else new_checkpoint_requests(checkpoint, old))
        if part.get("formatting") is not None:
            requests.append(part["formatting"])
    return requests


def _verify_new_requests(run, parts, parent=None):
    """Count only newly returned stages when a failed group resumes."""
    previous = (parent or {}).get("plan_verify_results", {})
    requests = []
    for part in parts:
        identifier = part["question_id"]
        checkpoint = run["plan_verify_results"].get(identifier)
        if checkpoint is None:
            continue
        old = previous.get(identifier)
        offset = 0
        if old is not None and old["input_sha256"] == checkpoint["input_sha256"]:
            verification.validate_checkpoint_ancestry(old, checkpoint)
            offset = len(old["attempts"])
        requests.extend(verification.checkpoint_requests(checkpoint)[offset:])
    return requests


def _stage_python_counts(requests):
    counts = dict.fromkeys(PYTHON_COUNTERS, 0)
    for request in requests:
        metrics = request.get("python_metrics")
        if metrics is not None:
            values = metrics.get("counts")
            if (not isinstance(values, dict) or set(values) != PYTHON_COUNTERS
                    or any(type(value) is not int or value < 0 for value in values.values())):
                raise HarnessError("Invalid saved solver stage Python counters.")
            for key in counts:
                counts[key] += values[key]
    return counts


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


def _composite_allowances(item):
    """Whole-parent grades reuse an answer ID but have their own retry budget."""
    attempts = item["attempts"]["grading"]
    for index, attempt in enumerate(attempts):
        if attempt.get("point_resolution"):
            original = Counter(key for earlier in attempts[:index] for key in earlier["question_ids"])
            return {key: min(original[key], MAX_QUESTION_ATTEMPTS) for key in attempt["question_ids"]}
    return {}


def _weighted_original_verdicts(child, original):
    """Apply the child's allocations only to a complete set of binary grades."""
    if (original["status"] != "complete" or original["run_id"] != child["run_id"]
            or original.get("kind", "grading") != "grading"):
        return None
    inventory = original["grading_context"]["inventory"]
    grades = {grade["question_id"]: grade for grade in original["results"]}
    weights = {}
    total = points = 0
    for group in child["grouped_scoring"]["groups"]:
        if group["total_basis"] != "printed" or not finite_number(group["total"]) or group["total"] <= 0:
            return None
        subtotal = 0
        for part in group["allocations"]:
            key, weight = part["question_id"], part["max_points"]
            if not _text(key) or key in weights or not finite_number(weight) or weight < 0:
                return None
            weights[key] = weight
            subtotal += weight
        if abs(subtotal - group["total"]) > 1e-8:
            return None
        total += group["total"]
    maximum = child["exam_score"]["max_points"]
    if (not total or not finite_number(total) or not finite_number(maximum) or abs(total - maximum) > 1e-8
            or not len(weights) == len(inventory) == len(grades) == len(original["results"])):
        return None
    for part in inventory:
        weight = weights.pop(part["question_id"], None)
        grade = grades.pop(part["answer_id"], None)
        if (weight is None or grade is None or not _text(part["answer_id"]) or grade.get("points") is not None
                or grade["status"] not in {"graded", "needs_review"} or grade["verdict"] not in {"correct", "incorrect"}):
            return None
        if grade["verdict"] == "correct":
            points += weight
    return {"points": points, "total": total, "count": len(inventory)}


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
        self._original_scores = {}
        self._partial_scores = {}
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
            record.setdefault("solver_retry_policy", "bounded")
            record.setdefault("solver_retry_requests", [])
            for item in record.get("items", []):
                if isinstance(item, dict):
                    item.setdefault("grading_reference_policy", "available_materials")
                    item.setdefault("grading_history", [])
                    item.setdefault("_grading_recovery_targets", [])
                    item.setdefault("_grading_preparation_recovered", False)
                    item.setdefault("_grading_preparation_retry_count", 0)
                    item.setdefault("_solver_recovery_targets", [])
                    item.setdefault("_solver_recovery_receipts", [])
                    item.setdefault("solver_retry_allowances", {})
                    item.setdefault("_solver_retry", None)
                    item.setdefault("_continuous_solver", None)
                    item.setdefault("retry_not_before", None)
                    if isinstance(item.get("solver"), dict):
                        for key in SOLVER_PROVENANCE_FIELDS:
                            item["solver"].setdefault(key, None)

    @staticmethod
    def _validate(record, identifier):
        if (not isinstance(record, dict) or not RECORD_FIELDS <= set(record)
                or set(record) - RECORD_FIELDS - {"solver_retry_limit"} - REASONING_CONFIG_FIELDS - STRATEGY_CONFIG_FIELDS - INPUT_CONFIG_FIELDS not in
                    (set(), PYTHON_CONFIG_FIELDS, PYTHON_CONFIG_FIELDS | {"python_policy"})
                or record.get("id") != identifier
                or record.get("schema_version") != 1 or not _text(record.get("name"))
                or not isinstance(record.get("items"), list) or not record["items"]
                or not isinstance(record.get("exams"), list) or not isinstance(record.get("models"), list)
                or record.get("reference_policy") not in REFERENCE_POLICIES
                or record.get("grading_retry_policy") not in GRADING_RETRY_POLICIES
                or record.get("solver_retry_policy") not in SOLVER_RETRY_POLICIES):
            raise HarnessError("Invalid campaign record.")
        _validate_solver_retry_limit(record)
        if record["solver_retry_policy"] == CONTINUOUS_SOLVER_RETRY_POLICY and record["reference_policy"] != "solution_pdf":
            raise HarnessError("Continuous solver retries require official solution PDF grading.")
        python_settings = _validate_python_campaign(record)
        validate_solver_input_policy(record.get("solver_input_policy"))
        reasoning_effort = _reasoning_effort(record)
        plan_verify = validate_plan_verify(record)
        answer_selection_config = _answer_selection(record)
        if answer_selection_config is not None and record["answer_selection"] != answer_selection_config:
            raise HarnessError("Save the canonical answer-selection configuration.")
        if PYTHON_CONFIG_FIELDS <= set(record) and python_settings is None:
            raise HarnessError("Only Python campaigns may persist Python settings.")
        receipts = record["solver_retry_requests"]
        if not isinstance(receipts, list):
            raise HarnessError("Invalid explicit solver retry history.")
        request_ids = set()
        diagnostic_receipts = {}
        endpoint_selections = {}
        for receipt in receipts:
            if (not isinstance(receipt, dict) or set(receipt) not in
                    ({"request_id", "created_at", "item_ids"},
                     {"request_id", "created_at", "item_ids", "diagnostic_selection"})
                    or not _uuid(receipt["request_id"]) or receipt["request_id"] in request_ids
                    or not _text(receipt["created_at"]) or not isinstance(receipt["item_ids"], list)
                    or len(set(receipt["item_ids"])) != len(receipt["item_ids"])
                    or any(not _text(value) for value in receipt["item_ids"])):
                raise HarnessError("Invalid explicit solver retry receipt.")
            if "diagnostic_selection" in receipt:
                selection = receipt["diagnostic_selection"]
                if (not isinstance(selection, dict) or set(selection) not in
                        ({"item_id", "question_ids"}, {"item_id", "question_ids", "model_override"})
                        or receipt["item_ids"] != [selection["item_id"]]
                        or not isinstance(selection["question_ids"], list) or not selection["question_ids"]
                        or any(not _text(value) for value in selection["question_ids"])
                        or len(set(selection["question_ids"])) != len(selection["question_ids"])):
                    raise HarnessError("Invalid diagnostic solver retry receipt.")
                _validate_model_selection(record, selection)
                if "model_override" in selection:
                    key = (selection["item_id"], selection["question_ids"][0])
                    if selection["model_override"] == BASE_QWEN_MODEL and endpoint_selections.get(key) != QWEN_FP8_MODEL:
                        raise HarnessError("Returning to base Qwen requires the prior selected FP8 retry receipt.")
                    endpoint_selections[key] = selection["model_override"]
                diagnostic_receipts[receipt["request_id"]] = selection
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
            if (not isinstance(item, dict) or not ITEM_FIELDS <= set(item)
                    or set(item) - ITEM_FIELDS - {"_point_resolution", "solver_retry_baseline"}
                    or item["status"] not in ACTIVE | PENDING | TERMINAL
                    or item["exam_id"] not in exam_ids or item["model"] not in record["models"]
                    or (item["exam_id"], item["model"]) in pairs):
                raise HarnessError("Invalid campaign operation.")
            resolution = item.get("_point_resolution")
            if resolution is not None and (not isinstance(resolution, dict)
                    or set(resolution) - {"known_totals_only"} != {"assessment_id"}
                    or resolution.get("known_totals_only", True) is not True
                    or resolution["assessment_id"] != item["assessment_id"]
                    or item["retry_phase"] is not None or item["status"] not in {
                        "queued_grading", "starting_grader", "grading", "failed", "interrupted"}):
                raise HarnessError("Invalid pending point-resolution operation.")
            pairs.add((item["exam_id"], item["model"]))
            if item["score"] is not None and (not isinstance(item["score"], dict) or set(item["score"]) - SCORE_FIELDS):
                raise HarnessError("Campaign scores may contain aggregate metadata only.")
            if (item["retry_phase"] not in {None, "solver", "grading", "preparation"}
                    or not isinstance(item["attempts"], dict) or set(item["attempts"]) != {"solver", "grading"}
                    or not isinstance(item["_retry_affected"], list)):
                raise HarnessError("Invalid campaign retry metadata.")
            if item["retry_phase"] == "preparation" and (
                    record["solver_retry_policy"] != CONTINUOUS_SOLVER_RETRY_POLICY
                    or record["reference_policy"] != "solution_pdf"
                    or item["status"] not in {"queued", "starting_solver", "solving", "interrupted", "failed"}
                    or not isinstance(item["run_id"], str) or not RUN_ID.fullmatch(item["run_id"])
                    or item["retry_question_id"] is not None or item["_retry_affected"]
                    or item["assessment_id"] is not None or item["grading"] is not None
                    or item["score"] is not None or item["human_score"] is not None
                    or item["_solver_retry"] is not None or item["_continuous_solver"] is not None
                    or item["solver_attempt_counts"] or item["grading_attempt_counts"]
                    or item["attempts"]["grading"] or item["grading_history"]):
                raise HarnessError("Invalid campaign preparation retry metadata.")
            if (item["grading_reference_policy"] not in REFERENCE_POLICIES
                    or not isinstance(item["grading_history"], list)):
                raise HarnessError("Invalid campaign reference metadata.")
            recovery = item["_grading_recovery_targets"]
            if (type(item["_grading_preparation_recovered"]) is not bool
                    or type(item["_grading_preparation_retry_count"]) is not int
                    or item["_grading_preparation_retry_count"] < 0
                    or not isinstance(recovery, list) or any(not _text(value) for value in recovery)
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
            if "solver_retry_baseline" in item:
                baseline = item["solver_retry_baseline"]
                counts = item["solver_attempt_counts"]
                if ("solver_retry_limit" not in record or not isinstance(baseline, dict) or not isinstance(counts, dict)
                        or any(not _text(key) or type(value) is not int or value < 1
                               or type(counts.get(key, 0)) is not int or value > counts.get(key, 0) + 1
                               for key, value in baseline.items())):
                    raise HarnessError("Invalid prospective solver retry baseline.")
            if (not isinstance(allowances, dict) or any(not _text(key) or type(value) is not int or value < 1
                                                       for key, value in allowances.items())):
                raise HarnessError("Invalid explicit solver retry allowances.")
            state = item["_solver_retry"]
            if state is not None:
                if (not isinstance(state, dict) or set(state) - {"deferred_grading"} not in
                        ({"request_id", "remaining", "ceilings", "assessment_id"},
                         {"request_id", "remaining", "ceilings", "assessment_id", "diagnostic_targets"},
                         {"request_id", "remaining", "ceilings", "assessment_id", "diagnostic_targets", "model_override"})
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
                selection = diagnostic_receipts.get(state["request_id"])
                if selection is not None:
                    if (selection["item_id"] != item["id"]
                            or state.get("diagnostic_targets") != selection["question_ids"]
                            or set(state["ceilings"]) != set(selection["question_ids"])
                            or state.get("model_override") != selection.get("model_override")
                            or ("model_override" in state) != ("model_override" in selection)):
                        raise HarnessError("The diagnostic retry no longer matches its frozen selection.")
                elif "diagnostic_targets" in state:
                    raise HarnessError("Diagnostic solver retries require a matching explicit receipt.")
                if "deferred_grading" in state and (
                        state["deferred_grading"] is not True or selection is None or not state["remaining"]
                        or state["assessment_id"] != item["assessment_id"] or not item["assessment_id"]
                        or item["status"] not in {"queued_grading", "starting_grader", "grading", "interrupted", "failed"}
                        or item["retry_phase"] != "grading" or not _text(item["retry_question_id"])
                        or item["_retry_affected"] != [item["retry_question_id"]]):
                    raise HarnessError("Invalid deferred diagnostic solver retry.")
            continuous = item["_continuous_solver"]
            if continuous is not None and (
                    record["solver_retry_policy"] != CONTINUOUS_SOLVER_RETRY_POLICY
                    or state is not None or not isinstance(continuous, dict)
                    or set(continuous) != {"assessment_id", "question_id", "affected_question_ids"}
                    or (continuous["assessment_id"] is not None and not _text(continuous["assessment_id"]))
                    or not _text(continuous["question_id"])
                    or not isinstance(continuous["affected_question_ids"], list)
                    or not continuous["affected_question_ids"]
                    or any(not _text(value) for value in continuous["affected_question_ids"])
                    or len(set(continuous["affected_question_ids"])) != len(continuous["affected_question_ids"])
                    or continuous["question_id"] not in continuous["affected_question_ids"]):
                raise HarnessError("Invalid continuous solver retry checkpoint.")
            for phase in ("solver", "grading"):
                bounded = (record["solver_retry_policy"] == "bounded" if phase == "solver"
                           else record["grading_retry_policy"] == "bounded")
                if not isinstance(item["attempts"][phase], list):
                    raise HarnessError("Invalid campaign attempt history.")
                for attempt in item["attempts"][phase]:
                    fields = {"run_id" if phase == "solver" else "assessment_id", "question_id", "question_ids",
                              "status", "usage", "latency_seconds", "api_calls"}
                    if phase == "solver" and python_settings is not None:
                        fields |= {"python_counts"}
                    if phase == "grading" and isinstance(attempt, dict) and attempt.get("point_resolution") is True:
                        fields |= {"point_resolution"}
                    if not isinstance(attempt, dict) or set(attempt) != fields:
                        raise HarnessError("Campaign attempts may contain aggregate metadata only.")
                    if phase == "solver" and python_settings is not None:
                        counts = attempt["python_counts"]
                        if (not isinstance(counts, dict) or set(counts) != PYTHON_COUNTERS
                                or any(type(value) is not int or value < 0 for value in counts.values())):
                            raise HarnessError("Campaign Python attempts may contain numeric counters only.")
                counts = item[phase + "_attempt_counts"]
                extra = _composite_allowances(item) if bounded and phase == "grading" else allowances
                if (not isinstance(counts, dict) or any(not _text(key) or type(value) is not int
                        or value < 1 or (bounded and value > MAX_QUESTION_ATTEMPTS + extra.get(key, 0))
                        for key, value in counts.items())):
                    raise HarnessError("Invalid campaign attempt counts.")
            for key, fields in (("solver", {"status", "answer_count", "question_count", "completed_count", "failed_count", "blocked_count", "usage", "latency_seconds", "api_calls"} | SOLVER_PROVENANCE_FIELDS),
                                ("grading", {"status", "model", "completed_count", "failed_count", "total", "usage", "latency_seconds", "api_calls", "modes", "voting_policy", "reference_count", "rubric_count"}),
                                ("human_score", {"finalized", "points", "max_points", "percent"})):
                if key == "solver" and plan_verify is not None:
                    fields |= VERIFY_SUMMARY_FIELDS
                if key == "solver" and answer_selection_config is not None:
                    fields |= SELECTION_SUMMARY_FIELDS
                if key == "solver" and python_settings is not None:
                    fields |= PYTHON_SUMMARY_FIELDS
                if key == "solver" and isinstance(item[key], dict) and "reasoning_effort" in item[key]:
                    fields |= REASONING_CONFIG_FIELDS
                if key == "solver" and isinstance(item[key], dict) and "question_model_overrides" in item[key]:
                    fields |= QUESTION_MODEL_FIELDS
                if key == "solver" and isinstance(item[key], dict) and "solver_input_policy" in item[key]:
                    fields |= INPUT_CONFIG_FIELDS
                if item[key] is not None and (not isinstance(item[key], dict) or set(item[key]) != fields):
                    raise HarnessError("Campaign reports may contain aggregate metadata only.")
            if item["solver"] is not None and any(
                    value is not None and (not _text(value) or len(value) > 512)
                    for key in SOLVER_PROVENANCE_FIELDS for value in (item["solver"][key],)):
                raise HarnessError("Invalid campaign solver provenance.")
            if item["solver"] is not None and item["solver"].get("reasoning_effort") != reasoning_effort:
                raise HarnessError("Invalid campaign solver reasoning provenance.")
            if python_settings is not None and item["solver"] is not None:
                _validate_python_summary(item["solver"], python_settings, policy=_python_policy(record),
                                         pipeline=record["solver_pipeline"])
            if item["solver"] is not None:
                _check_solver_input_policy(record, item["solver"])
                _validate_selection_summary(item["solver"], answer_selection_config)
                if plan_verify is not None:
                    solver = item["solver"]
                    expected_fields = (verification.PYTHON_COUNT_FIELDS if python_settings is not None
                                       else verification.COUNT_FIELDS)
                    counts = solver["plan_verify_counts"]
                    if (solver["plan_verify"] != plan_verify
                            or solver["execution_mode"] != "markdown_subquestions"
                            or solver["answer_formatting_policy"] != FULL_RESPONSE_POLICY
                            or not isinstance(counts, dict) or set(counts) != expected_fields
                            or any(type(value) is not int or value < 0 for value in counts.values())
                            or counts["passed"] + counts["unverified"] > counts["groups"]):
                        raise HarnessError("Invalid campaign plan-and-verify counters or policy.")
                _validate_summary_model_overrides(record, item, item["solver"])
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

    def _original_grade_score(self, item, child=None):
        """Cache one comparison per item, also backfilling older saved batches on first view."""
        run_id = item["run_id"]
        assessment_id = child["id"] if child else item["assessment_id"]
        score = (child.get("exam_score") if child else item["score"]) or {}
        if not run_id or not assessment_id or score.get("scoring_basis") != "grader_estimated":
            return None
        key = (run_id, assessment_id)
        previous, source, result = self._original_scores.get(item["id"], (None, None, None))
        if child is None and previous == key:
            return result
        # Missing or damaged ancestors must never block grading or trigger reads on every poll.
        self._original_scores[item["id"]] = (key, None, None)
        try:
            get = self.app.assessment_store.get
            child = child or get(assessment_id)
            if (child["id"] != assessment_id or not child.get("grouped_scoring")
                    or child["exam_score"].get("scoring_basis") != "grader_estimated"
                    or child["exam_score"]["max_points"] != score.get("max_points")):
                return None
            original = child
            seen = set()
            while original.get("grouped_scoring") is not None:
                if (original["id"] in seen or original["run_id"] != run_id
                        or original.get("kind", "grading") != "grading"):
                    return None
                seen.add(original["id"])
                parent = original["parent_id"]
                # A targeted grading retry can reuse the verified path to its original.
                if previous == (run_id, parent) and source is not None:
                    parent = source
                original = get(parent)
                if original["id"] != parent:
                    return None
            result = _weighted_original_verdicts(child, original)
        except (HarnessError, OSError, KeyError, TypeError, ValueError, AttributeError, OverflowError):
            return None
        self._original_scores[item["id"]] = (key, original["id"], result)
        return result

    def _partial_report_score(self, item):
        score = item.get("score") or {}
        if (item["status"] != "partial" or score.get("status") != "incomplete"
                or not score.get("failed_count") or not item["assessment_id"] or not item["run_id"]):
            return None
        key = (item["run_id"], item["assessment_id"])
        if key in self._partial_scores:
            return self._partial_scores[key]
        try:
            saved = self.app.assessment_store.get(item["assessment_id"])
        except (HarnessError, OSError, KeyError):
            return None
        raw = saved.get("exam_score") or {}
        if ((saved.get("run_id"), saved.get("id")) != key
                or {k: v for k, v in raw.items() if k in SCORE_FIELDS} != score):
            return None
        report = unanswered_report_score(saved)
        self._partial_scores[key] = report
        return report

    def _public(self, record):
        result = deepcopy(record)
        for item in result["items"]:
            report = self._partial_report_score(item)
            if report is not None:
                item["assessment_score_status"] = item["score"]["status"]
                item["score"] = deepcopy(report)
            elif (item.get("score") or {}).get("scoring_basis") == "missing_answers_zero":
                item["assessment_score_status"] = "incomplete"
            comparison = self._original_grade_score(item)
            if comparison is not None:
                item["original_grade_score"] = dict(comparison)
            item.pop("_known_assessments")
            item.pop("_phase_started_at")
            item.pop("_retry_affected")
            item.pop("_grading_recovery_targets")
            item.pop("_grading_preparation_recovered")
            item.pop("_grading_preparation_retry_count")
            item.pop("_solver_recovery_targets")
            item.pop("_solver_recovery_receipts")
            item.pop("_solver_retry")
            item.pop("_continuous_solver")
            if item.pop("_point_resolution", None) is not None:
                item["point_resolution_pending"] = True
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
                  "solver_input_policy": DEFAULT_SOLVER_INPUT_POLICY,
                  "grading_retry_policy": payload.get("grading_retry_policy", "until_graded"),
                  "solver_retry_policy": payload.get("solver_retry_policy", "bounded"), "solver_retry_requests": [],
                  "exams": [{"exam_id": identifier, "label": catalog[identifier].get("title") or identifier}
                            for identifier in payload["exam_ids"]], "items": [], "summary": {}}
        if "solver_retry_limit" in payload:
            record["solver_retry_limit"] = payload["solver_retry_limit"]
        python_settings = _python_settings(payload)
        if python_settings is not None:
            record.update(solver_pipeline=payload["solver_pipeline"], python_settings=python_settings,
                          python_policy=PYTHON_SOLVER_POLICY)
        if payload.get("plan_verify") is not None:
            record["plan_verify"] = payload["plan_verify"]
            for identifier in payload["exam_ids"]:
                validate_plan_verify(record, catalog[identifier])
        selection = _answer_selection(payload)
        if selection is not None:
            record["answer_selection"] = selection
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
                                        "_grading_recovery_targets": [], "_grading_preparation_recovered": False,
                                        "_grading_preparation_retry_count": 0,
                                        "retry_not_before": None,
                                        "_solver_recovery_targets": [], "_solver_recovery_receipts": [],
                                        "solver_retry_allowances": {}, "_solver_retry": None, "_continuous_solver": None})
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
        from .solver_retry_policy import continuous_retry_candidates, retry_candidates
        classify = (continuous_retry_candidates if record["solver_retry_policy"] == CONTINUOUS_SOLVER_RETRY_POLICY
                    else retry_candidates)
        active = self.app.status().get("active_jobs", [])
        items = []
        for item in record["items"]:
            candidates, unavailable = [], None
            if item["run_id"]:
                try:
                    candidates = classify(self._run(item))
                except (HarnessError, KeyError, TypeError, ValueError):
                    unavailable = "invalid_checkpoint"
            else:
                unavailable = "missing_checkpoint"
            waiting = (item["status"] not in {"complete", "partial", "failed"}
                       or item["_solver_retry"] is not None or item["_continuous_solver"] is not None
                       or self._solver_conflict(item, active))
            for candidate in candidates:
                if candidate["eligible"] and not _within_solver_limit(
                        item, candidate["affected_question_ids"], record.get("solver_retry_limit")):
                    candidate.update(eligible=False, excluded_reason="solver_retry_limit")
                elif candidate["eligible"] and waiting:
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
            for receipt in current["solver_retry_requests"]:
                if receipt["request_id"] == request_id:
                    if "diagnostic_selection" in receipt:
                        raise HarnessError("This retry request already belongs to a selected diagnostic retry.")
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
                if not self._queue_solver_retry(item, self._run(item), record.get("solver_retry_limit")):
                    raise HarnessError("The selected failure no longer has a safe retry.")
                item.update(error=None, finished_at=None)
                selected.append(item["id"])
            record["solver_retry_requests"].append({"request_id": request_id, "created_at": _now(),
                                                     "item_ids": selected})
            self._save(record)
            self._records[identifier] = record
            self._wake.set()
            return self._public(record)

    def authorize_diagnostic_solving(self, payload):
        """Grant one additional attempt to an explicitly selected failed scope.

        Unknown causes remain unknown. This separate authorization never widens
        the normal non-504 policy, and its receipt freezes the exact selection.
        """
        if (not isinstance(payload, dict)
                or set(payload) not in ({"batch_id", "item_id", "question_ids", "request_id"},
                                       {"batch_id", "item_id", "question_ids", "request_id", "model_override"})
                or not _uuid(payload["request_id"]) or not _text(payload["item_id"])
                or not isinstance(payload["question_ids"], list) or not payload["question_ids"]
                or any(not _text(value) for value in payload["question_ids"])
                or len(set(payload["question_ids"])) != len(payload["question_ids"])):
            raise HarnessError("Select one campaign entry, distinct failed solver groups and a unique request ID.")
        identifier, request_id = payload["batch_id"], payload["request_id"]
        self._path(identifier)
        selection = {"item_id": payload["item_id"], "question_ids": sorted(payload["question_ids"])}
        if "model_override" in payload:
            selection["model_override"] = payload["model_override"]
        with self._lock:
            if identifier not in self._records:
                raise HarnessError("Exam campaign not found.")
            current = self._records[identifier]
            for receipt in current["solver_retry_requests"]:
                if receipt["request_id"] == request_id:
                    if receipt.get("diagnostic_selection") != selection:
                        raise HarnessError("This retry request already belongs to another selection.")
                    return self._public(current)
            record = deepcopy(current)
            _validate_model_selection(record, selection)
            item = next((entry for entry in record["items"] if entry["id"] == payload["item_id"]), None)
            if item is None:
                raise HarnessError("Select a solver entry from this campaign.")
            active = self.app.status().get("active_jobs", [])
            deferred = self._diagnostic_grading_wait(record, item, active)
            if (item["_solver_retry"] is not None or item["_continuous_solver"] is not None or (not deferred and (
                    item["status"] not in {"complete", "partial", "failed"}
                    or item["retry_phase"] is not None or self._solver_conflict(item, active)))):
                raise HarnessError("Wait for this entry's current work before retrying failed groups.")
            run = self._run(item)
            _check_solver_pipeline(record, run)
            if (run["status"] == "running" or not item["exam_sha256"]
                    or run.get("exam_sha256") != item["exam_sha256"]):
                raise HarnessError("Diagnostic retries require a finished matching solver checkpoint.")
            if "model_override" in selection:
                validate_retry_model_override(run, selection["question_ids"][0], selection["model_override"])
            from .solver_retry_policy import diagnostic_retry_candidates
            candidates = {row["question_id"]: row for row in diagnostic_retry_candidates(run)}
            selected = set(selection["question_ids"])
            if not _within_solver_limit(item, selected, record.get("solver_retry_limit")):
                raise HarnessError("A selected question has reached its solver retry limit.")
            if not selected <= set(candidates) or any(
                    item["solver_attempt_counts"].get(target, 0) < 1
                    and candidates[target]["code"] != "blocked" for target in selected):
                raise HarnessError("Select only groups with recorded failed solver attempts.")
            questions = run["subquestion_plan"]["questions"]
            roots = [question["id"] for question in questions if question["id"] in selected
                     and not selected.intersection(question["depends_on"])]
            closures = [set(candidates[root]["affected_question_ids"]) for root in roots]
            if (not roots or any(not candidates[root]["eligible"] for root in roots)
                    or set.union(*closures) != selected):
                raise HarnessError("The diagnostic selection would repeat or depend on excluded work.")
            if not item["assessment_id"] or record["reference_policy"] != "solution_pdf":
                raise HarnessError("Diagnostic retries require the original saved official assessment.")
            assessment = self.app.assessment_store.get(item["assessment_id"])
            self._check_diagnostic_assessment(record, item, assessment, require_finished=not deferred)
            if assessment["status"] == "running" and (
                    item["retry_question_id"] not in item["_grading_recovery_targets"]
                    or not any(attempt["assessment_id"] == assessment["id"] and attempt["status"] == "interrupted"
                               for attempt in item["attempts"]["grading"])):
                raise HarnessError("An unfinished assessment must have a recorded targeted grading recovery before deferral.")
            if deferred and (item["retry_question_id"] not in {case.get("question_id") for case in assessment["cases"]}
                             or item["grading_attempt_counts"].get(item["retry_question_id"], 0) < 1):
                raise HarnessError("Only a recorded targeted grading retry can defer this solver request.")
            if deferred and any(result.get("question_id") == item["retry_question_id"]
                                and result.get("status") != "failed" and result.get("verdict") != "unassessable"
                                for result in assessment.get("results", [])):
                raise HarnessError("The queued grading target already has a substantive saved grade.")
            saved_grade_ids = {result.get("question_id") for result in assessment.get("results", [])}
            if deferred and any(case.get("question_id") != item["retry_question_id"]
                                and case.get("question_id") not in saved_grade_ids for case in assessment["cases"]):
                # A targeted retry fills absent unrelated cases with failed
                # placeholders. Defer only when all non-target rows can remain
                # unchanged, as the handoff's preservation check requires.
                raise HarnessError("Finish the missing unrelated grading checkpoints before deferring solver work.")
            # A blocked descendant may never have made a request. Its failed
            # root and the complete unresolved dependency closure are explicitly
            # selected above; grant that descendant one first attempt as well.
            ceilings = {target: item["solver_attempt_counts"].get(target, 0) + 1 for target in selected}
            for target, ceiling in ceilings.items():
                allowance = max(0, ceiling - MAX_QUESTION_ATTEMPTS)
                if allowance:
                    item["solver_retry_allowances"][target] = max(allowance, item["solver_retry_allowances"].get(target, 0))
            item["_solver_retry"] = {"request_id": request_id, "remaining": roots,
                                      "ceilings": ceilings, "assessment_id": item["assessment_id"],
                                      "diagnostic_targets": selection["question_ids"]}
            if "model_override" in selection:
                item["_solver_retry"]["model_override"] = selection["model_override"]
            item["_solver_recovery_targets"] = []
            if deferred and (item["status"] == "grading" or assessment["status"] == "running"):
                # Keep the owned live grade and all its reconciliation metadata.
                # Its completed child becomes the continuation parent at handoff.
                item["_solver_retry"]["deferred_grading"] = True
            else:
                # A queued targeted retry has not made a call. Its finished
                # assessment already contains every saved grade to preserve.
                self._clear_retry(item)
                if not self._queue_solver_retry(item, run, record.get("solver_retry_limit")):
                    raise HarnessError("The selected failed groups no longer have a safe diagnostic retry.")
                item.update(error=None, finished_at=None)
            record["solver_retry_requests"].append({"request_id": request_id, "created_at": _now(),
                                                     "item_ids": [item["id"]], "diagnostic_selection": selection})
            self._save(record)
            self._records[identifier] = record
            self._wake.set()
            return self._public(record)

    def _diagnostic_grading_wait(self, record, item, active):
        """Recognize only this entry's own targeted grading retry, never an initial pass."""
        if item["status"] not in {"grading", "queued_grading"} or item["retry_phase"] != "grading":
            return False
        if (not item["assessment_id"] or not _text(item["retry_question_id"])
                or item["_retry_affected"] != [item["retry_question_id"]]):
            raise HarnessError("The current grading retry cannot safely defer solver work.")
        if item["status"] == "queued_grading":
            if item["job_id"] is not None or self._solver_conflict(item, active):
                raise HarnessError("Wait for the active work before retrying this solver.")
            return True
        job = self.app.job(item["job_id"])
        if (job.get("id") != item["job_id"] or job.get("status") != "running"
                or job.get("kind") != "assessment" or job.get("run_id") != item["run_id"]
                or job.get("exam_id") != item["exam_id"]
                or (record["grader_model"] and job.get("model") != record["grader_model"])
                or job.get("assessment_id") != item["assessment_id"]
                or job.get("retry_part") != {"question_id": item["retry_question_id"]}
                or sum(entry.get("id") == item["job_id"] for entry in active) != 1
                or self._solver_conflict(item, [entry for entry in active if entry.get("id") != item["job_id"]])):
            raise HarnessError("Wait for this entry's owned grading retry before retrying failed groups.")
        return True

    @staticmethod
    def _check_diagnostic_assessment(record, item, assessment, *, require_finished=True):
        from .grading_pipeline import MAJORITY_PROMPT_VERSION
        if (assessment["run_id"] != item["run_id"] or (require_finished and assessment["status"] == "running")
                or assessment.get("kind", "grading") != "grading"
                or assessment.get("prompt_version") != MAJORITY_PROMPT_VERSION
                or not isinstance(assessment.get("grading_context"), dict)
                or not isinstance(assessment["grading_context"].get("inventory"), list)
                or not assessment.get("cases")
                or any(not case.get("reference_images") or case.get("reference_solution") for case in assessment["cases"])
                or (record["grader_model"] and assessment["model"] != record["grader_model"])):
            raise HarnessError("Wait for a valid finished assessment before retrying this solver.")

    def _check_deferred_grading_child(self, record, item, assessment):
        """The last live grade may change only its target, not frozen references or other grades."""
        self._check_diagnostic_assessment(record, item, assessment)
        previous = self.app.assessment_store.get(item["assessment_id"])
        frozen = ("cases", "materials", "input_sha256", "grading_context", "printed_marking")
        target = item["retry_question_id"]
        if (any(assessment.get(key) != previous.get(key) for key in frozen)
                or {result["question_id"]: result for result in assessment.get("results", [])
                    if result["question_id"] != target}
                != {result["question_id"]: result for result in previous.get("results", [])
                    if result["question_id"] != target}):
            raise HarnessError("The grading retry changed frozen inputs or unrelated saved grades.")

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
                    if receipt["item_ids"] != [payload["item_id"]] or "diagnostic_selection" in receipt:
                        raise HarnessError("This retry request already belongs to another selection.")
                    return self._public(current)
            record = deepcopy(current)
            item = next((entry for entry in record["items"] if entry["id"] == payload["item_id"]), None)
            if item is None:
                raise HarnessError("Select a solver entry from this campaign.")
            if (item["status"] not in {"complete", "partial", "failed"} or item["_solver_retry"] is not None
                    or item["_continuous_solver"] is not None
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
            if not self._queue_solver_retry(item, run, record.get("solver_retry_limit")):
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
                        queued = (self._queue_continuous_recovery(record, item, self._run(item)) if item["_continuous_solver"]
                                  else self._queue_solver_retry(item, self._run(item), record.get("solver_retry_limit")))
                        if not queued or item["retry_question_id"] != target:
                            raise HarnessError("The saved recovery target is no longer available for the same continuation.")
                        item.update(error=None, finished_at=None)
                        changed = True
                    continue
                if (item["status"] != "interrupted" or not phase
                        or item["retry_phase"] == "grading" or (item["assessment_id"] and item["_solver_retry"] is None
                                                                and item["_continuous_solver"] is None)):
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
                preparation = item["retry_phase"] == "preparation"
                matches = []
                for candidate in history:
                    if candidate.get("exam_id") != item["exam_id"] or candidate.get("model") != item["model"]:
                        continue
                    if candidate.get("reasoning_effort") != record.get("reasoning_effort"):
                        continue
                    if candidate.get("plan_verify") != record.get("plan_verify"):
                        continue
                    if record.get("plan_verify") is not None and (
                            candidate.get("solver_pipeline", "baseline") != record.get("solver_pipeline", "baseline")
                            or candidate.get("python_settings") != record.get("python_settings")
                            or candidate.get("python_policy") != record.get("python_policy")):
                        continue
                    if candidate.get("answer_selection") != record.get("answer_selection"):
                        continue
                    try:
                        _check_solver_input_policy(record, candidate)
                    except HarnessError:
                        continue
                    if preparation:
                        if candidate.get("preparation_parent_id") != item["run_id"]:
                            continue
                    elif retry:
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
                if any(job.get("run_id") == run["id"] or job.get("source_run_id") == run["id"] for job in active):
                    raise HarnessError("Stop the active solver job before recovering its checkpoint.")
                if preparation:
                    parent = self._run(item)
                    if run.get("status") == "running" and run.get("subquestion_plan") is None:
                        from .preparation_recovery import validate_unfinished_preparation
                        # A pending Python child has no finished summary yet.
                        # Check its finished parent against the campaign, then
                        # bind the pristine child's exact settings and counters.
                        _check_solver_pipeline(record, parent)
                        validate_unfinished_preparation(parent, run)
                        # The pending child contains no returned model work. Keep
                        # it and every counter unchanged, receipt its interruption,
                        # and continue from the finished parent (including its
                        # successful coarse split) through the ordinary retry.
                        item.update(job_id=None, error=None, finished_at=None)
                        receipts.append({"run_id": run["id"], "phase_started_at": phase})
                        if not self._queue_preparation_retry(record, item, parent):
                            raise HarnessError("The saved preparation does not have a safe recovery transition.")
                        changed = True
                        continue
                _check_solver_pipeline(record, run)
                if preparation:
                    self._check_preparation_child(parent, run)
                    if run.get("subquestion_plan") is None:
                        if not any(attempt["run_id"] == run["id"] for attempt in item["attempts"]["solver"]):
                            self._record_solver_attempt(item, run, new_part_ids=set())
                        else:
                            self._clear_retry(item)
                        item.update(run_id=run["id"], exam_sha256=run.get("exam_sha256"),
                                    job_id=None, error=None, finished_at=None)
                        receipts.append({"run_id": run["id"], "phase_started_at": phase})
                        if self._queue_preparation_retry(record, item, run) is None:
                            raise HarnessError("The saved preparation does not have a safe recovery transition.")
                        changed = True
                        continue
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
                    _check_retry_model_result(item, parent, run)
                    previous = {part["question_id"]: part for part in parent["markdown_results"]}
                    # A newly created child briefly contains copied parent results
                    # before its first execution checkpoint. Those are not new calls.
                    checkpoints = run.get("plan_verify_results", {})
                    prior = parent.get("plan_verify_results", {})
                    new_parts = {key for key in new_parts if parts[key] != previous.get(key)
                                 or checkpoints.get(key) != prior.get(key)}
                if (retry and run["status"] == "running" and not new_parts
                        and not _within_solver_limit(item, scope, record.get("solver_retry_limit"))
                        and run.get("answers") == parent.get("answers")
                        and all(run.get(key) == parent.get(key) for key in
                                ("answer_selection_results", "plan_verify_results"))):
                    # The interrupted child only copied its parent. Keep that
                    # finished, assessable checkpoint; there is no new result to count.
                    receipts.append({"run_id": run["id"], "phase_started_at": phase})
                    self._skip_exhausted_retry(record, item, parent)
                    changed = True
                    continue
                if not any(attempt["run_id"] == run["id"] for attempt in item["attempts"]["solver"]):
                    self._record_solver_attempt(item, run, new_part_ids=new_parts,
                                                interrupted=run["status"] == "running")
                else:
                    self._clear_retry(item)
                item.update(run_id=run["id"], exam_sha256=run.get("exam_sha256"),
                            job_id=None, error=None, finished_at=None,
                            _solver_recovery_targets=unresolved)
                if (record["solver_retry_policy"] == CONTINUOUS_SOLVER_RETRY_POLICY and unresolved
                        and item["_solver_retry"] is None and item["_continuous_solver"] is None):
                    item["_continuous_solver"] = {"assessment_id": item["assessment_id"],
                                                   "question_id": unresolved[0],
                                                   "affected_question_ids": unresolved}
                receipts.append({"run_id": run["id"], "phase_started_at": phase})
                queued = (self._queue_continuous_recovery(record, item, run) if item["_continuous_solver"]
                          else self._queue_solver_retry(item, run, record.get("solver_retry_limit")))
                if not queued:
                    if run["status"] == "running":
                        if item["_continuous_solver"] is None:
                            raise HarnessError("No unfinished solver target has a safe continuation within its remaining attempts.")
                        # Preserve newly returned attempts even if a confirmed
                        # 504 or unsafe closure prevents further continuation.
                        item.update(status="interrupted", error="The recovered solver checkpoint has no safe non-504 continuation.",
                                    finished_at=_now())
                    elif run.get("answers"):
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

    def enable_continuous_solving(self, payload):
        """Opt one campaign into paced failure retries, preserving all saved work."""
        if (not isinstance(payload, dict) or set(payload) != {"batch_id", "solver_retry_policy"}
                or payload["solver_retry_policy"] != CONTINUOUS_SOLVER_RETRY_POLICY):
            raise HarnessError("Select a campaign and the retry-until-solved-except-504 policy.")
        identifier = payload["batch_id"]
        self._path(identifier)
        with self._lock:
            if identifier not in self._records:
                raise HarnessError("Exam campaign not found.")
            current = self._records[identifier]
            if current["reference_policy"] != "solution_pdf":
                raise HarnessError("Continuous solver retries require official solution PDF grading.")
            # Reconsider terminal work after a compatible selector improvement.
            # Already-owned retries remain untouched; this grants no allowance
            # and repeated requests cannot duplicate a queued operation.
            changed = current["solver_retry_policy"] != CONTINUOUS_SOLVER_RETRY_POLICY
            record = deepcopy(current)
            record["solver_retry_policy"] = CONTINUOUS_SOLVER_RETRY_POLICY
            active = self.app.status().get("active_jobs", [])
            for item in record["items"]:
                # Running, interrupted and explicitly authorized operations
                # retain their exact state. Their next finish observes policy.
                queued_grade = item["status"] == "queued_grading" and item["retry_phase"] == "grading"
                if (item["status"] not in {"partial", "failed", "complete"} and not queued_grade
                        or not item["run_id"] or item["_solver_retry"] is not None
                        or item["_continuous_solver"] is not None or self._solver_conflict(item, active)):
                    continue
                if item["retry_phase"] is not None and not queued_grade:
                    continue
                assessment = (self.app.assessment_store.get(item["assessment_id"])
                              if item["assessment_id"] else None)
                if assessment is not None and assessment["status"] == "running":
                    continue  # A recovered targeted grade must finish first.
                changed = self._queue_continuous_solver(record, item, self._run(item), assessment=assessment) or changed
            if not changed:
                return self._public(current)
            self._save(record)
            self._records[identifier] = record
            self._wake.set()
            return self._public(record)

    @staticmethod
    def install_solver_retry_baseline(record, baseline):
        """Apply a trusted stop-time snapshot to a caller-owned, unsaved campaign copy."""
        if (not isinstance(baseline, dict) or set(baseline) != {"batch_id", "activated_at", "additional_retries", "items"}
                or baseline["batch_id"] != record["id"] or type(baseline["additional_retries"]) is not int
                or baseline["additional_retries"] < 0 or not isinstance(baseline["items"], dict)
                or set(baseline["items"]) != {item["id"] for item in record["items"]}):
            raise HarnessError("Invalid prospective solver retry snapshot.")
        try:
            if datetime.fromisoformat(baseline["activated_at"]).tzinfo is None:
                raise ValueError
        except (TypeError, ValueError):
            raise HarnessError("Invalid prospective solver retry snapshot time.") from None
        anchors = {}
        for item in record["items"]:
            row = baseline["items"][item["id"]]
            if (not isinstance(row, dict) or set(row) != {"exam_id", "counts", "status", "job_id", "run_id",
                                                         "started", "retry_phase", "target", "affected"}
                    or row["exam_id"] != item["exam_id"] or not isinstance(row["status"], str)
                    or row["status"] not in ACTIVE | PENDING | TERMINAL or not isinstance(row["counts"], dict)
                    or not isinstance(row["affected"], list) or any(not _text(q) for q in row["affected"])
                    or len(set(row["affected"])) != len(row["affected"])
                    or row["retry_phase"] not in (None, "solver", "grading", "preparation")
                    or any(not _text(q) or type(n) is not int or not 0 <= n <= item["solver_attempt_counts"].get(q, 0)
                           for q, n in row["counts"].items())):
                raise HarnessError("Invalid saved solver retry counts or scope.")
            if (row["retry_phase"] == "solver" and row["status"] in {"solving", "starting_solver"}
                    and (not _text(row["target"]) or row["target"] not in row["affected"] or not _text(row["run_id"])
                         or (row["status"] == "solving" and not _text(row["job_id"])))):
                raise HarnessError("Invalid in-flight solver retry in snapshot.")
            anchor = _solver_retry_baseline(row["counts"], row["status"], row["retry_phase"], row["affected"])
            if "solver_retry_baseline" in item and item["solver_retry_baseline"] != anchor:
                raise HarnessError("A different prospective solver retry baseline is already active.")
            anchors[item["id"]] = anchor
        record["solver_retry_limit"] = baseline["additional_retries"]
        for item in record["items"]:
            item["solver_retry_baseline"] = anchors[item["id"]]

    def set_solver_retry_limit(self, payload):
        """Cap future per-question attempts without rewriting history or interrupting active work."""
        if (not isinstance(payload, dict) or set(payload) - {"from_now"} != {"batch_id", "solver_retry_limit"}
                or type(payload.get("from_now", False)) is not bool):
            raise HarnessError("Choose a saved campaign and a per-question solver retry limit.")
        _validate_solver_retry_limit(payload)
        identifier, limit = payload["batch_id"], payload["solver_retry_limit"]
        self._path(identifier)
        with self._lock:
            if identifier not in self._records:
                raise HarnessError("Exam campaign not found.")
            record = deepcopy(self._records[identifier])
            record["solver_retry_limit"] = limit
            for item in record["items"]:
                if payload.get("from_now"):
                    if "solver_retry_baseline" not in item:
                        item["solver_retry_baseline"] = _solver_retry_baseline(item["solver_attempt_counts"],
                            item["status"], item["retry_phase"], item["_retry_affected"])
                else:
                    item.pop("solver_retry_baseline", None)
                if (item["status"] == "queued" and item["retry_phase"] == "solver"
                        and not _within_solver_limit(item, item["_retry_affected"], limit)):
                    self._skip_exhausted_retry(record, item, self._run(item))
            if record != self._records[identifier]:
                self._save(record)
                self._records[identifier] = record
                self._wake.set()
            return self._public(record)

    def _skip_exhausted_retry(self, record, item, run):
        """Advance from the last saved result; dropping an unstarted retry is not an attempt."""
        self._clear_retry(item)
        item.update(job_id=None, _solver_recovery_targets=[], error=None, finished_at=None)
        limit = record["solver_retry_limit"]
        if ((item["_solver_retry"] or record["solver_retry_policy"] == "bounded")
                and self._queue_solver_retry(item, run, limit)):
            return
        assessment = self.app.assessment_store.get(item["assessment_id"]) if item["assessment_id"] else None
        if assessment is not None and assessment["run_id"] != run["id"]:
            # The newest child needs incremental grading. Never fall back to a
            # fresh whole-exam assessment when an earlier assessment is saved.
            anchor = item["_solver_retry"] or item["_continuous_solver"] or {}
            if run.get("answers") and anchor.get("assessment_id") == item["assessment_id"]:
                item["status"] = "queued_grading"
            else:
                item.update(status="failed", error="The saved solver and grading checkpoints need review before continuing.",
                            finished_at=_now())
            return
        if assessment is None and run.get("answers"):
            item["status"] = "queued_grading"
            return
        item["_solver_retry"] = item["_continuous_solver"] = None
        if assessment is not None:
            self._advance_after_grading(record, item, run, assessment)
        elif not self._queue_continuous_solver(record, item, run):
            item.update(status="failed", error="The solver returned no usable answers to grade.", finished_at=_now())

    def _queue_continuous_solver(self, record, item, run, *, assessment=None):
        """Queue one safe root; a finished grade anchors the next incremental pass."""
        if (record["solver_retry_policy"] != CONTINUOUS_SOLVER_RETRY_POLICY
                or item["_solver_retry"] is not None or item["_continuous_solver"] is not None
                or (assessment is not None and assessment.get("grouped_scoring") is not None)):
            return False
        prepared = self._queue_preparation_retry(record, item, run)
        if prepared is not None:
            return prepared
        from .solver_retry_policy import continuous_retry_candidates
        eligible = [row for row in continuous_retry_candidates(run) if row["eligible"]
                    and _within_solver_limit(item, row["affected_question_ids"], record.get("solver_retry_limit"))]
        if not eligible:
            return False
        if run["status"] == "running":
            raise HarnessError("Recover the interrupted solver checkpoint before continuous retries.")
        _check_solver_pipeline(record, run)
        if item["exam_sha256"] and run.get("exam_sha256") != item["exam_sha256"]:
            raise HarnessError("Continuous retries require the campaign's frozen exam checkpoint.")
        if item["assessment_id"]:
            assessment = assessment or self.app.assessment_store.get(item["assessment_id"])
            if record["reference_policy"] != "solution_pdf":
                raise HarnessError("Continuous solver retries require the original official assessment.")
            self._check_diagnostic_assessment(record, item, assessment)
        elif run.get("answers"):
            return False  # Prepare the first saved assessment before any cycle.
        eligible.sort(key=lambda row: (row["code"] != "saved_candidates",
                                      item["solver_attempt_counts"].get(row["question_id"], 0)))
        target = eligible[0]
        if (target["code"] != "saved_candidates"
                and item["solver_attempt_counts"].get(target["question_id"], 0) < 1):
            raise HarnessError("A failed solver group has no recorded attempt history.")
        item["_continuous_solver"] = {
            "assessment_id": item["assessment_id"], "question_id": target["question_id"],
            "affected_question_ids": target["affected_question_ids"]}
        item["_solver_recovery_targets"] = []
        self._clear_retry(item)
        self._queue_continuous_target(item, target)
        return True

    def _queue_preparation_retry(self, record, item, run):
        """Retry source preparation only before any solver or grading work exists.

        None means ordinary solver work. A true return means a durable queued
        retry or a new terminal attention state; repeated attention is unchanged.
        """
        preflight = bool(run.get("markdown_preflight_error"))
        if (run.get("execution_mode") != "markdown_subquestions"
                or (run.get("subquestion_plan") is not None and not preflight)
                or run.get("answers") or run.get("markdown_results")
                or run.get("answer_selection_results") or run.get("plan_verify_results") or run.get("parent_id")
                or run.get("grading", {}).get("items") or run.get("grade_history")):
            return None
        from .preparation_diagnostics import preparation_status
        diagnostic = preparation_status(run)
        if (diagnostic.get("has_valid_plan") and not preflight) or not diagnostic.get("stage"):
            return None
        if (run.get("status") == "running" or item["assessment_id"] is not None
                or item["grading"] is not None or item["score"] is not None
                or item["human_score"] is not None or item["grading_history"]
                or item["attempts"]["grading"] or item["solver_attempt_counts"]
                or item["grading_attempt_counts"] or record["reference_policy"] != "solution_pdf"):
            raise HarnessError("Preparation retries require an untouched finished preparation checkpoint.")
        _check_solver_pipeline(record, run)
        if item["exam_sha256"] and item["exam_sha256"] != run.get("exam_sha256"):
            raise HarnessError("Preparation retries must preserve the frozen exam source.")
        if not diagnostic.get("retryable"):
            message = ("Exam preparation stopped after confirmed HTTP 504; this policy does not retry it."
                       if diagnostic.get("http_status") == 504 else
                       "Question and solution boundaries need review. No solver requests were sent; prepare a new run after correcting the source boundaries."
                       if diagnostic.get("code") == "source_boundaries_need_review" else
                       "Diagram mappings need review. No solver requests were sent; prepare a new run after correcting missing or ambiguous references."
                       if diagnostic.get("code") == "diagram_mapping_incomplete" else
                       "Exam diagrams could not be prepared. Repair the linked image inputs before restarting; no solver requests were sent."
                       if diagnostic.get("code") in {"invalid_diagrams", "diagram_assets_unavailable"} else
                       "Exam preparation needs attention. Check the source, linked diagrams and preparation diagnostics; no solver answers were changed.")
            if item["status"] == "failed" and item["retry_phase"] is None and item["error"] == message:
                return False
            self._clear_retry(item)
            item.update(status="failed", job_id=None, error=message, finished_at=_now())
            return True
        attempts = sum(attempt["question_id"] is None and not attempt["question_ids"]
                       for attempt in item["attempts"]["solver"])
        delay = min(60, 5 * 2 ** min(4, max(0, attempts - 1)))
        item.update(status="queued", job_id=None, retry_phase="preparation", retry_question_id=None,
                    _retry_affected=[], retry_not_before=(datetime.fromisoformat(_now()) + timedelta(seconds=delay)).isoformat(),
                    error=None, finished_at=None)
        return True

    @staticmethod
    def _check_preparation_child(parent, run):
        frozen = ("exam_id", "exam_filename", "exam_sha256", "exam_markdown", "model", "budget",
                  "reasoning_effort", "execution_mode", "solver_pipeline", "python_settings", "python_policy",
                  "solver_input_policy", "answer_selection", "plan_verify", "answer_formatting_policy", "formatter_model")
        if (run.get("preparation_parent_id") != parent["id"] or run.get("parent_id")
                or parent.get("subquestion_plan") is not None or parent.get("answers")
                or parent.get("markdown_results") or parent.get("answer_selection_results") or parent.get("plan_verify_results")
                or parent.get("grading", {}).get("items") or parent.get("grade_history")
                or any(run.get(field) != parent.get(field) for field in frozen)):
            raise HarnessError("The preparation retry did not preserve its frozen source and settings.")
        if parent.get("markdown_split") is not None and run.get("markdown_split") != parent["markdown_split"]:
            raise HarnessError("A preparation retry cannot replace its saved valid whole-problem split.")

    @staticmethod
    def _queue_continuous_target(item, target):
        count = item["solver_attempt_counts"].get(target["question_id"], 0)
        delay = min(60, 5 * 2 ** min(4, max(0, count - 1)))
        item.update(status="queued", job_id=None, retry_phase="solver", retry_question_id=target["question_id"],
                    _retry_affected=target["affected_question_ids"],
                    retry_not_before=(datetime.fromisoformat(_now()) + timedelta(seconds=delay)).isoformat(),
                    error=None, finished_at=None)

    def _queue_continuous_recovery(self, record, item, run, *, missing_only=False):
        """Resume only a continuous cycle's frozen unfinished scope, still excluding 504."""
        from .solver_retry_policy import continuous_retry_candidates
        state = item["_continuous_solver"]
        scope = set(state["affected_question_ids"]) & set(item["_solver_recovery_targets"])
        if not scope:
            return False
        missing = {identifier for identifier in scope
                   if not any(part.get("question_id") == identifier
                              and part.get("status") not in {"pending", "running"}
                              for part in run.get("markdown_results", []))}
        candidates = [row for row in continuous_retry_candidates(run, recovery_targets=scope)
                      if row["eligible"] and set(row["affected_question_ids"]) <= scope
                      and _within_solver_limit(item, row["affected_question_ids"], record.get("solver_retry_limit"))
                      and (not missing_only or missing.intersection(row["affected_question_ids"]))]
        if not candidates:
            return False
        self._queue_continuous_target(item, candidates[0])
        return True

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
                initial_preparation = (
                    item["run_id"] and item["assessment_id"] is None
                    and item["retry_phase"] is None and item["retry_question_id"] is None
                    and item["_solver_retry"] is None and not item["_retry_affected"]
                    and not item["_known_assessments"] and not item["_grading_recovery_targets"]
                    and not item["attempts"]["grading"] and not item["grading_attempt_counts"]
                    and not item["grading_history"] and item["grading"] is None
                    and item["score"] is None and item["human_score"] is None)
                if (initial_preparation and item["_grading_preparation_recovered"]
                        and item["status"] in {"queued_grading", "starting_grader", "grading"}):
                    # A prior durable recovery receipt makes repeated requests
                    # harmless, including while preparation is already active.
                    continue
                if item["_grading_recovery_targets"] and item["status"] != "interrupted":
                    continue  # Already accepted, including while a child is running.
                if (item["status"] not in ({"interrupted", "failed"} if initial_preparation else {"interrupted"}) or not item["run_id"]
                        or not item["_phase_started_at"] or item["retry_phase"] == "solver"):
                    raise HarnessError("Only interrupted grading entries can recover unfinished answers.")
                if any(item["run_id"] in {job.get("run_id"), job.get("source_run_id")} for job in active):
                    raise HarnessError("Stop the active grading job before recovering its unfinished answers.")
                history = None
                if initial_preparation:
                    run = self._run(item)
                    _check_solver_pipeline(record, run)
                    if (run["status"] not in {"ok", "failed", "truncated", "invalid_output"}
                            or not run.get("answers")
                            or (item["exam_sha256"] is not None and run.get("exam_sha256") != item["exam_sha256"])
                            or item["grading_reference_policy"] != record["reference_policy"]):
                        raise HarnessError("Initial grading recovery requires the unchanged finished solver run and reference policy.")
                    saved = self.app.assessment_store.for_run(run)
                    history_warnings = getattr(self.app.assessment_store, "history_warnings", [])
                    if (not isinstance(saved, dict) or not isinstance(saved.get("assessments"), list)
                            or not isinstance(saved.get("warnings", []), list) or saved.get("warnings")
                            or not isinstance(history_warnings, list) or history_warnings):
                        raise HarnessError("Assessment history could not be verified; initial grading preparation was not restarted.")
                    history = saved["assessments"]
                    if item["status"] == "failed" and history:
                        raise HarnessError("A failed preparation with existing assessment history requires checkpoint-specific recovery.")
                    if not history:
                        # Solution/marking preparation precedes the first
                        # assessment checkpoint. With no grade history at all,
                        # requeue only that same saved run's initial preparation.
                        item.update(status="queued_grading", job_id=None, error=None,
                                    finished_at=None, retry_not_before=None,
                                    _grading_preparation_recovered=True)
                        changed = True
                        continue
                assessment = self._assessment(record, item, {}, history=history)
                if assessment["status"] != "running":
                    if item.get("_point_resolution") is not None:
                        if any(attempt["assessment_id"] == assessment["id"] for attempt in item["attempts"]["grading"]):
                            raise HarnessError("This point-resolution checkpoint has already been accounted for.")
                        self._finish(record, item, {"assessment_id": assessment["id"]})
                        changed = True
                        continue
                    if (item["_solver_retry"] or {}).get("deferred_grading"):
                        # The child may have finished just before the server
                        # stopped, without coordinator reconciliation. Adopt it
                        # once and hand off, rather than grading it again.
                        if any(attempt["assessment_id"] == assessment["id"] for attempt in item["attempts"]["grading"]):
                            raise HarnessError("This grading checkpoint has already been accounted for.")
                        item["_grading_recovery_targets"] = list(dict.fromkeys(
                            [*item["_grading_recovery_targets"], item["retry_question_id"]]))
                        self._finish(record, item, {"assessment_id": assessment["id"]})
                        changed = True
                        continue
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
                    frozen_fields = ("cases", "materials", "input_sha256", "grading_context", "printed_marking", "grouped_scoring")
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
                item.pop("_point_resolution", None)
                # Pending model calls have no result/usage checkpoint. Count
                # their interrupted pass conservatively without inventing
                # usage or API-call totals for requests that never returned.
                for question_id in missing:
                    recorded = question_id in item["attempts"]["grading"][-1]["question_ids"]
                    count = item["grading_attempt_counts"].get(question_id, 0) + (0 if recorded else 1)
                    item["grading_attempt_counts"][question_id] = count
                    if not recorded:
                        item["attempts"]["grading"][-1]["question_ids"].append(question_id)
                if record["grading_retry_policy"] == "bounded":
                    extra = _composite_allowances(item)
                    if any(item["grading_attempt_counts"][key] >= MAX_QUESTION_ATTEMPTS + extra.get(key, 0)
                           for key in missing):
                        raise HarnessError("An unfinished answer has no grading retries remaining.")
                item["assessment_id"] = assessment["id"]
                if (item["_solver_retry"] or {}).get("deferred_grading"):
                    item["_solver_retry"]["assessment_id"] = assessment["id"]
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

    def bind_point_resolution(self, assessment_id, job_id, phase_started_at):
        """Keep a manual scoring action visible in its existing terminal campaign."""
        with self._lock:
            for current in list(self._records.values()):
                matches = [item for item in current["items"]
                           if item["assessment_id"] == assessment_id and item["status"] in TERMINAL
                           and item.get("_point_resolution") is None]
                if not matches:
                    continue
                record = deepcopy(current)
                for item in record["items"]:
                    if item["id"] not in {match["id"] for match in matches}:
                        continue
                    item["_known_assessments"] = [assessment_id]
                    self._clear_retry(item)
                    item.update(status="grading", job_id=job_id, error=None, finished_at=None,
                                _phase_started_at=phase_started_at, _point_resolution={"assessment_id": assessment_id})
                self._save(record)
                self._records[record["id"]] = record
            self._wake.set()

    def resolve_points(self, payload):
        """Queue an explicit, idempotent scoring-only upgrade for selected entries."""
        if (not isinstance(payload, dict) or set(payload) != {"batch_id", "item_ids"}
                or not isinstance(payload["item_ids"], list) or not payload["item_ids"]
                or any(not _text(value) for value in payload["item_ids"])
                or len(set(payload["item_ids"])) != len(payload["item_ids"])):
            raise HarnessError("Select distinct campaign entries with unresolved point allocations.")
        self._path(payload["batch_id"])
        with self._lock:
            if payload["batch_id"] not in self._records:
                raise HarnessError("Exam campaign not found.")
            record = deepcopy(self._records[payload["batch_id"]])
            by_id = {item["id"]: item for item in record["items"]}
            if any(identifier not in by_id for identifier in payload["item_ids"]):
                raise HarnessError("Select point-resolution entries from this campaign.")
            active = self.app.status().get("active_jobs", [])
            for identifier in payload["item_ids"]:
                item = by_id[identifier]
                if (item.get("score") or {}).get("scoring_basis") == "grader_estimated":
                    continue
                if item.get("_point_resolution") is not None:
                    if item["status"] not in {"failed", "interrupted"}:
                        continue
                    # A known failed preparation with no child can be explicitly
                    # retried. A saved child must instead be recovered as grading.
                    saved = self.app.assessment_store.for_run(self._run(item))
                    if (saved.get("warnings") or getattr(self.app.assessment_store, "history_warnings", [])
                            or any(child.get("parent_id") == item["assessment_id"]
                                   and child.get("grouped_scoring") is not None for child in saved["assessments"])):
                        raise HarnessError("Recover the saved point-resolution child before requesting another allocation.")
                if (item["status"] not in TERMINAL or not item["assessment_id"] or not item["run_id"]
                        or any(job.get("run_id") == item["run_id"] or job.get("source_run_id") == item["run_id"]
                               for job in active)):
                    raise HarnessError("Wait for this entry's active work before resolving its points.")
                run = self._run(item)
                parent = self.app.assessment_store.point_resolution_source(item["assessment_id"], run)
                if record["grader_model"] and parent["model"] != record["grader_model"]:
                    raise HarnessError("Point resolution must use this campaign's saved grader.")
                self._queue_point_resolution(item, known_totals_only=bool(
                    (item.get("_point_resolution") or {}).get("known_totals_only")))
            self._save(record)
            self._records[record["id"]] = record
            self._wake.set()
            return self._public(record)

    def _queue_point_resolution(self, item, *, known_totals_only):
        self._clear_retry(item)
        resolution = {"assessment_id": item["assessment_id"]}
        if known_totals_only:
            resolution["known_totals_only"] = True
        item.update(status="queued_grading", job_id=None, error=None, finished_at=None,
                    _point_resolution=resolution)

    def _auto_resolve_points(self, item, assessment, run):
        from .estimated_points import can_auto_group
        if (item["grading_reference_policy"] != "solution_pdf" or not can_auto_group(assessment)
                or any(attempt.get("point_resolution") for attempt in item["attempts"]["grading"])):
            return False
        try:
            self.app.assessment_store.point_resolution_source(assessment["id"], run)
        except HarnessError:
            # Existing children or recoverable solver work preclude a new allocation.
            return False
        self._queue_point_resolution(item, known_totals_only=True)
        return True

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
                if record["grading_retry_policy"] == "bounded":
                    extra = _composite_allowances(item)
                    if any(counts[key] >= MAX_QUESTION_ATTEMPTS + extra.get(key, 0) for key in failed):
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

    def _assessment(self, record, item, job, *, history=None):
        if job.get("assessment_id") and job["assessment_id"] not in item["_known_assessments"]:
            assessment = self.app.assessment_store.get(job["assessment_id"])
        else:
            if history is None:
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
                    and assessment.get("parent_id") != item["_solver_retry"]["assessment_id"])
                or (item["_continuous_solver"] and item["retry_phase"] is None
                    and item["_continuous_solver"]["assessment_id"] is not None
                    and assessment.get("parent_id") != item["_continuous_solver"]["assessment_id"])):
            raise HarnessError("The saved assessment does not belong to this campaign operation.")
        resolution = item.get("_point_resolution")
        if resolution is not None:
            groups = (assessment.get("grouped_scoring") or {}).get("groups")
            if assessment.get("parent_id") != resolution["assessment_id"] or not groups:
                raise HarnessError("The saved assessment is not the requested point-resolution child.")
            if resolution.get("known_totals_only") and (
                    any(group.get("total_basis") != "printed" for group in groups)
                    or set(assessment.get("new_result_ids", [])) != {group["representative_id"] for group in groups}):
                raise HarnessError("Automatic point resolution must grade only parents with printed totals.")
        return assessment

    @staticmethod
    def _clear_retry(item):
        item.update(retry_phase=None, retry_question_id=None, _retry_affected=[], retry_not_before=None)

    def _record_solver_attempt(self, item, run, *, new_part_ids=None, interrupted=False):
        parts = run.get("markdown_results", run.get("question_results", []))
        retry = item["retry_phase"] == "solver"
        selection = "answer_selection" in run
        verify = run.get("plan_verify") is not None
        selection_requests = {}
        if selection:
            from .answer_selection import checkpoint_requests
            selection_requests = {key: checkpoint_requests(value)
                                  for key, value in run.get("answer_selection_results", {}).items()}
        requested = [part for part in parts if (part.get("api_calls", 0) > 0
                                               or part.get("question_id") in run.get("plan_verify_results", {})
                                               or (selection and selection_requests.get(part.get("question_id"))))
                     and (not retry or part["question_id"] in item["_retry_affected"])
                     and (new_part_ids is None or part["question_id"] in new_part_ids)]
        previous_parts, parent = {}, None
        if retry and (selection or verify or any(part.get("solver_reused") for part in requested)):
            parent = self.app.exam_store.run(run["parent_id"])
            previous_parts = {part["question_id"]: part for part in parent.get("markdown_results", [])}
        if selection or verify:
            returned = _selection_new_requests if selection else _verify_new_requests
            by_group = {part["question_id"]: returned(run, [part], parent) for part in requested}
            new_requests = [request for requests in by_group.values() for request in requests]
        else:
            new_requests = _new_solver_requests(requested)
        python_counts = ((_stage_python_counts(new_requests) if selection or verify
                          else _python_attempt_counts(run, requested, selected=retry or new_part_ids is not None))
                         if run.get("solver_pipeline") in PYTHON_PIPELINES else None)
        for part in requested:
            identifier = part["question_id"]
            previous = previous_parts.get(identifier, {})
            if (selection or verify) and not by_group[identifier]:
                continue
            if (part.get("solver_reused") and previous.get("solver_request")
                    and previous.get("formatting") is None):
                # The solver result was already checkpointed/accounted for;
                # finishing its interrupted adapter is not another solve.
                continue
            item["solver_attempt_counts"][identifier] = item["solver_attempt_counts"].get(identifier, 0) + 1
        previous_latency = (item["solver"]["latency_seconds"] if item["solver"]
                            and item["retry_phase"] != "preparation" else 0)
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
        if run.get("solver_pipeline") in PYTHON_PIPELINES:
            item["solver"]["python_counts"] = {
                key: sum(attempt["python_counts"][key] for attempt in item["attempts"]["solver"])
                for key in PYTHON_COUNTERS}
        self._clear_retry(item)

    @staticmethod
    def _queue_solver_retry(item, run, limit=None):
        explicit = item.get("_solver_retry")
        if explicit is not None:
            from .solver_retry_policy import diagnostic_retry_candidates, retry_candidates, unattempted_retry_candidates
            diagnostic = "diagnostic_targets" in explicit
            candidates = diagnostic_retry_candidates(run) if diagnostic else retry_candidates(run)
            eligible = {row["question_id"]: row for row in candidates if row["eligible"]}
            # Existing non-504 requests cannot select absent groups. A separate
            # missing-group authorization freezes their zero-count ceiling at 1.
            statuses = {part["question_id"]: part["status"] for part in run.get("markdown_results", [])}
            questions = {question["id"]: question for question in (run.get("subquestion_plan") or {}).get("questions", [])}
            if diagnostic and item.get("_solver_recovery_targets"):
                from .markdown_subquestion_runs import retry_affected_ids
                # A launched diagnostic root has already left `remaining`.
                # Recover only its frozen, unresolved scope, including a call
                # with no returned checkpoint; this grants no new allowance.
                recovery = set(item["_solver_recovery_targets"]) & set(explicit["diagnostic_targets"])
                parts = {part["question_id"]: part for part in run.get("markdown_results", [])}
                for identifier in questions:
                    if identifier not in recovery or statuses.get(identifier) == "ok":
                        continue
                    affected = retry_affected_ids(run, identifier)
                    if (not affected <= recovery or not _within_solver_limit(item, affected, limit)
                            or any(statuses.get(target) == "ok" for target in affected)
                            or any(dependency not in affected and statuses.get(dependency) != "ok"
                                   for target in affected for dependency in questions[target]["depends_on"])):
                        continue
                    frozen = parts.get(identifier, {}).get("solver_request") or {}
                    formatting_only = (run.get("answer_formatting_policy") == LEGACY_FORMATTER_POLICY
                                       and parts.get(identifier, {}).get("formatting") is None
                                       and frozen.get("status") == "ok" and usable_solver_finish(frozen)
                                       and bool(frozen.get("raw_response", "").strip()))
                    if any(target not in explicit["ceilings"] or item["solver_attempt_counts"].get(target, 0)
                           >= explicit["ceilings"][target]
                           for target in affected if not (formatting_only and target == identifier)):
                        continue
                    item.update(status="queued", job_id=None, retry_phase="solver", retry_question_id=identifier,
                                _retry_affected=sorted(affected), retry_not_before=None)
                    return True
            for row in ([] if diagnostic else unattempted_retry_candidates(run)):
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
                if not _within_solver_limit(item, affected, limit) or any(
                        target not in explicit["ceilings"] or item["solver_attempt_counts"].get(target, 0)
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
            stages_started = bool(run.get("plan_verify_results", {}).get(identifier, {}).get("attempts"))
            if "answer_selection" in run:
                from .answer_selection import checkpoint_requests
                checkpoint = run.get("answer_selection_results", {}).get(identifier)
                stages_started = checkpoint is not None and bool(checkpoint_requests(checkpoint))
            formatting_only = (identifier in recovery and run.get("answer_formatting_policy") == LEGACY_FORMATTER_POLICY
                               and part.get("formatting") is None and frozen.get("status") == "ok"
                               and usable_solver_finish(frozen) and bool(frozen.get("raw_response", "").strip()))
            if (not identifier or (not missing and part.get("status") not in {"failed", "truncated", "invalid_output"})
                    or part.get("blocked_by") or (not missing and part.get("api_calls", 0) == 0 and not stages_started)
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
            if not _within_solver_limit(item, affected, limit) or any(
                    item["solver_attempt_counts"].get(target, 0) >= MAX_QUESTION_ATTEMPTS
                    for target in affected if not (formatting_only and target == identifier)):
                continue
            item.update(status="queued", job_id=None, retry_phase="solver", retry_question_id=identifier,
                        _retry_affected=sorted(affected))
            return True
        return False

    def _record_grading_attempt(self, item, assessment, *, policy="bounded", new_result_ids=None, interrupted=False):
        self._original_grade_score(item, assessment)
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
        if item.get("_point_resolution") is not None:
            requests = [*requests, *assessment.get("grouped_scoring", {}).get("groups", [])]
        item["attempts"]["grading"].append({"assessment_id": assessment["id"], "question_id": item["retry_question_id"],
                                             "question_ids": attempted,
                                             "status": "interrupted" if interrupted else assessment["status"],
                                             "usage": {"input_tokens": None, "output_tokens": None} if interrupted else _usage(requests),
                                             "api_calls": sum(result.get("api_calls", 0) for result in requests),
                                             "latency_seconds": sum(result.get("latency_seconds", 0) for result in requests)})
        if item.get("_point_resolution") is not None:
            item["attempts"]["grading"][-1]["point_resolution"] = True
            if item["_grading_recovery_targets"]:
                targets = set(item["_grading_recovery_targets"]) | set(attempted)
                item["_grading_recovery_targets"] = [case["question_id"] for case in assessment["cases"]
                                                      if case["question_id"] in targets]
        item["grading"] = _grading_summary(assessment)
        item["grading"].update(usage=_usage(item["attempts"]["grading"]),
                                api_calls=sum(attempt["api_calls"] for attempt in item["attempts"]["grading"]),
                                latency_seconds=sum(attempt["latency_seconds"] for attempt in item["attempts"]["grading"]))
        self._clear_retry(item)

    @staticmethod
    def _queue_grading_retry(item, assessment, *, policy="bounded", target_id=None):
        results = {result.get("question_id"): result for result in assessment.get("results", [])}
        continuous = policy == "until_graded"
        extra = {} if continuous else _composite_allowances(item)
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
            if identifier and unresolved and (continuous or count < MAX_QUESTION_ATTEMPTS + extra.get(identifier, 0)):
                ready = None
                if continuous:
                    delay = min(60, 5 * 2 ** min(4, max(0, count - 1)))
                    ready = (datetime.fromisoformat(_now()) + timedelta(seconds=delay)).isoformat()
                item.update(status="queued_grading", job_id=None, retry_phase="grading",
                            retry_question_id=identifier, _retry_affected=[identifier],
                            retry_not_before=ready, error=None, finished_at=None)
                return True
        return False

    def _retry_grading_preparation(self, record, item, job):
        """Retry reference mapping only before a first assessment was created."""
        failure = job.get("preparation_failure")
        if (record["grading_retry_policy"] != "until_graded" or record["reference_policy"] != "solution_pdf"
                or job.get("status") != "failed" or not isinstance(failure, dict)
                or failure.get("stage") != "solution_map" or failure.get("retryable") is not True
                or item["assessment_id"] or item["grading"] or item["attempts"]["grading"]
                or item["grading_attempt_counts"] or item["_known_assessments"]
                or item["retry_phase"] is not None or not item["run_id"]):
            return False
        run = self._run(item)
        history = self.app.assessment_store.for_run(run)
        warnings = getattr(self.app.assessment_store, "history_warnings", [])
        if (not isinstance(history, dict) or not isinstance(history.get("assessments"), list)
                or history["assessments"] or not isinstance(history.get("warnings", []), list)
                or history.get("warnings") or not isinstance(warnings, list) or warnings):
            return False
        count = item["_grading_preparation_retry_count"] + 1
        delay = min(60, 5 * 2 ** min(4, count - 1))
        item.update(_grading_preparation_retry_count=count, status="queued_grading", job_id=None,
                    retry_not_before=(datetime.fromisoformat(_now()) + timedelta(seconds=delay)).isoformat(),
                    error="Official solution preparation failed; the saved answers are queued for another preparation attempt.",
                    finished_at=None)
        return True

    def _finish(self, record, item, job):
        if item["status"] == "solving":
            if not job.get("run_id"):
                item.update(status="failed", error="The solver job failed before returning a saved run.", finished_at=_now())
                return
            parent_id = item["run_id"]
            if item["retry_phase"] == "preparation":
                candidate = self.app.exam_store.run(job["run_id"])
                _check_solver_pipeline(record, candidate)
                self._check_preparation_child(self.app.exam_store.run(parent_id), candidate)
            item["run_id"] = job["run_id"]
            run = self._run(item)
            _check_solver_pipeline(record, run)
            if item["retry_phase"] == "solver" and run.get("parent_id") != parent_id:
                raise HarnessError("The solver retry did not return a child of the expected run.")
            if item["retry_phase"] == "solver":
                _check_retry_model_result(item, self.app.exam_store.run(parent_id), run)
            item["exam_sha256"] = run.get("exam_sha256")
            self._record_solver_attempt(item, run)
            if run["status"] == "running":
                item.update(status="interrupted", error="The saved solver run is unfinished; it was not repeated automatically.", finished_at=_now())
            elif ((item["_solver_retry"] is not None or record["solver_retry_policy"] == "bounded")
                  and self._queue_solver_retry(item, run, record.get("solver_retry_limit"))):
                return
            elif item["_continuous_solver"] and self._queue_continuous_recovery(record, item, run, missing_only=True):
                return
            elif run.get("answers"):
                item["_solver_recovery_targets"] = []
                item.update(status="queued_grading", job_id=None)
            else:
                item["_solver_retry"] = None
                item["_continuous_solver"] = None
                if not self._queue_continuous_solver(record, item, run):
                    item.update(status="failed", error="The solver returned no usable answers to grade.", finished_at=_now())
        else:
            if self._retry_grading_preparation(record, item, job):
                return
            assessment = self._assessment(record, item, job)
            deferred = (item["_solver_retry"] or {}).get("deferred_grading", False)
            if deferred:
                if assessment["status"] == "running":
                    item.update(status="interrupted", error="The saved assessment is unfinished; deferred solver work is waiting for grading recovery.",
                                finished_at=_now())
                    return
                self._check_deferred_grading_child(record, item, assessment)
                # Transition out of the waiting state before recording results:
                # a later storage/preparation error must leave valid, durable
                # attention metadata rather than an impossible grading phase.
                item["_solver_retry"].pop("deferred_grading")
                item["_solver_retry"]["assessment_id"] = assessment["id"]
            item["assessment_id"] = assessment["id"]
            self._record_grading_attempt(item, assessment, policy=record["grading_retry_policy"])
            item.pop("_point_resolution", None)
            finished_continuous = item["_continuous_solver"] is not None and item["retry_phase"] is None
            item["_continuous_solver"] = None
            if item["_solver_retry"] is not None and not deferred:
                item["_solver_retry"] = None
            score = assessment.get("exam_score")
            item["score"] = {key: deepcopy(value) for key, value in score.items() if key in SCORE_FIELDS} if score else None
            run = self._run(item)
            manual = run.get("grading", {})
            summary = manual.get("summary", {})
            item["human_score"] = {"finalized": bool(manual.get("finalized")),
                                    **{key: summary.get(key) for key in ("points", "max_points", "percent")}}
            if deferred:
                # Account for the completed grade first, then prioritize the
                # exact authorized solver scope over another automatic grade.
                _check_solver_pipeline(record, run)
                if self._solver_conflict(item, self.app.status().get("active_jobs", [])):
                    raise HarnessError("The deferred diagnostic solver retry needs attention before it can start.")
                state = item["_solver_retry"]
                if self._queue_solver_retry(item, run, record.get("solver_retry_limit")):
                    item.update(error=None, finished_at=None)
                    return
                if _within_solver_limit(item, state["ceilings"], record.get("solver_retry_limit")):
                    raise HarnessError("The deferred diagnostic solver retry needs attention before it can start.")
                item["_solver_retry"] = None
            self._advance_after_grading(record, item, run, assessment, finished_continuous=finished_continuous)

    def _advance_after_grading(self, record, item, run, assessment, *, finished_continuous=False):
        # A continuous solver cycle grades only changed answers. Give an
        # unresolved old grade one turn too, then the next finish yields
        # back to solver work instead of looping on that grade forever.
        if (finished_continuous
                and self._queue_grading_retry(item, assessment, policy=record["grading_retry_policy"])):
            return
        if assessment["status"] != "running" and self._queue_continuous_solver(record, item, run, assessment=assessment):
            return
        if assessment["status"] == "running" and record["grading_retry_policy"] == "bounded":
            item.update(status="interrupted", error="The saved assessment is unfinished; it was not repeated automatically.")
        elif self._queue_grading_retry(item, assessment, policy=record["grading_retry_policy"]):
            return
        elif assessment["status"] == "running":
            item.update(status="interrupted", error="The saved assessment is unfinished; it was not repeated automatically.")
        elif self._auto_resolve_points(item, assessment, run):
            return
        elif item["score"] and item["score"].get("status") == "complete" and run["status"] == "ok":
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
        if (not grading and item["retry_phase"] == "solver"
                and not _within_solver_limit(item, item["_retry_affected"], record.get("solver_retry_limit"))):
            self._skip_exhausted_retry(record, item, self._run(item))
            self._save(record)
            return
        if item.get("_point_resolution") and any(item["run_id"] in {job.get("run_id"), job.get("source_run_id")}
                                                for job in self.app.status().get("active_jobs", [])):
            return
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
        token = BATCH_ASSESSMENT.set(grading)
        try:
            saved_run = None
            if item["run_id"]:
                saved_run = self._run(item)
                _check_solver_pipeline(record, saved_run)
            if item["retry_phase"] == "preparation":
                result = self.app.retry_exam_preparation({"run_id": item["run_id"]})
            elif item["retry_phase"] == "solver":
                retry_payload = {"run_id": item["run_id"], "question_id": item["retry_question_id"]}
                if item["_solver_retry"] is not None and "model_override" in item["_solver_retry"]:
                    model = item["_solver_retry"]["model_override"]
                    expected = override_models(saved_run, model)
                    # Recovery already inherits an adopted child's endpoints.
                    # Its unreturned target may have no failed-result row yet;
                    # retain that provenance without granting it another change.
                    if saved_run.get("question_model_overrides", {}).get(item["retry_question_id"]) != expected:
                        retry_payload["model_override"] = model
                result = self.app.retry_exam_run(retry_payload)
            elif item["retry_phase"] == "grading":
                result = self.app.retry_exam_assessment({"assessment_id": item["assessment_id"], "question_id": item["retry_question_id"]})
            elif grading and item.get("_point_resolution") is not None:
                result = self.app.resolve_exam_points(dict(item["_point_resolution"]))
            elif grading and item["_solver_retry"] and item["_solver_retry"]["assessment_id"]:
                result = self.app.continue_exam_assessment({"run_id": item["run_id"],
                                                           "assessment_id": item["_solver_retry"]["assessment_id"]})
            elif grading and item["_continuous_solver"] and item["_continuous_solver"]["assessment_id"]:
                result = self.app.continue_exam_assessment({"run_id": item["run_id"],
                                                           "assessment_id": item["_continuous_solver"]["assessment_id"]})
            else:
                assessment_payload = {"run_id": item["run_id"], "model": record["grader_model"]}
                if record["reference_policy"] == "solution_pdf":
                    assessment_payload["solution_pdf"] = True
                solver_payload = {"exam_id": item["exam_id"], "model": item["model"]}
                if record.get("solver_pipeline") in PYTHON_PIPELINES:
                    solver_payload.update(solver_pipeline=record["solver_pipeline"], python_settings=deepcopy(record["python_settings"]))
                if record.get("plan_verify") is not None:
                    solver_payload["plan_verify"] = record["plan_verify"]
                if "answer_selection" in record:
                    solver_payload["answer_selection"] = deepcopy(record["answer_selection"])
                if record.get("reasoning_effort") is not None:
                    solver_payload["reasoning_effort"] = record["reasoning_effort"]
                result = (self.app.start_exam_assessment(assessment_payload)
                          if grading else self.app.start_exam_run(solver_payload,
                              solver_input_policy=record.get("solver_input_policy"),
                              **({"python_policy": _python_policy(record)}
                                 if record.get("solver_pipeline") in PYTHON_PIPELINES else {})))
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
        finally:
            BATCH_ASSESSMENT.reset(token)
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
