"""Explicit, per-question endpoint provenance for one authorized Qwen retry.

The saved base model and all unselected results remain unchanged. This module
does not load credentials, inputs or run files, and does not dispatch requests.
"""
from __future__ import annotations

from .answer_formatter import FULL_RESPONSE_POLICY, POLICY as FORMAT_POLICY
from .storage import HarnessError


BASE_QWEN_MODEL = "SwissAI-Research/Qwen/Qwen3.8-27B"
QWEN_FP8_MODEL = "CSCS-Inference/Qwen/Qwen3.8-27B-FP8"
FP8_MODEL = QWEN_FP8_MODEL


def override_models(record, model):
    return {"solver_model": model, "formatter_model": model if record.get("formatter_model") else None}


def _supported_source(record):
    from .markdown_subquestions import NUMBERED_POLICIES
    plan = record.get("subquestion_plan")
    return (record.get("model") == BASE_QWEN_MODEL and record.get("plan_verify") is None
            and (record.get("answer_formatting_policy"), record.get("formatter_model")) in
                ((FULL_RESPONSE_POLICY, None), (FORMAT_POLICY, BASE_QWEN_MODEL))
            and record.get("solver_pipeline") == "qwen_python"
            and record.get("python_policy") == "qwen-python-persistent-v3"
            and record.get("execution_mode") == "markdown_subquestions"
            and isinstance(plan, dict) and plan.get("policy") in NUMBERED_POLICIES)


def validate_question_model_overrides(record):
    """Validate optional saved provenance without changing legacy records."""
    if "question_model_overrides" not in record:
        return
    overrides = record["question_model_overrides"]
    plan = record.get("subquestion_plan")
    questions = plan.get("questions", []) if isinstance(plan, dict) else []
    if not isinstance(questions, list):
        raise HarnessError("Invalid per-question solver endpoint provenance.")
    identifiers = {question.get("id") for question in questions if isinstance(question, dict)}
    endpoints = (override_models(record, QWEN_FP8_MODEL), override_models(record, BASE_QWEN_MODEL))
    if (not _supported_source(record) or not isinstance(overrides, dict) or not overrides
            or not isinstance(record.get("parent_id"), str) or not record["parent_id"]
            or any(not isinstance(key, str) or key not in identifiers or value not in endpoints
                   for key, value in overrides.items())):
        raise HarnessError("Invalid per-question solver endpoint provenance.")


def effective_question_models(record, question_id):
    validate_question_model_overrides(record)
    return dict(record.get("question_model_overrides", {}).get(question_id, {
        "solver_model": record.get("model"), "formatter_model": record.get("formatter_model")}))


def effective_question_model(record, question_id, role="solver"):
    if role not in {"solver", "formatter"}:
        raise HarnessError("Select a solver or formatter endpoint role.")
    return effective_question_models(record, question_id)[role + "_model"]


def validate_retry_model_override(record, question_id, model_override):
    """Allow an FP8 failed-leaf retry, or its explicit return to original Qwen."""
    if record.get("plan_verify") is not None:
        raise HarnessError("A plan-and-verify retry must use the original solver endpoint.")
    validate_question_model_overrides(record)
    if model_override not in (QWEN_FP8_MODEL, BASE_QWEN_MODEL) or not _supported_source(record):
        raise HarnessError("This endpoint override is only supported for a saved Qwen Python v3 retry.")
    selected = record.get("question_model_overrides", {}).get(question_id)
    fp8_models = override_models(record, QWEN_FP8_MODEL)
    if model_override == BASE_QWEN_MODEL and selected != fp8_models:
        raise HarnessError("Returning to original Qwen requires the same saved FP8 target.")
    if model_override == QWEN_FP8_MODEL and selected not in (None, fp8_models):
        raise HarnessError("This saved target has already returned to its original Qwen endpoint.")
    from .solver_retry_policy import diagnostic_retry_candidates
    candidate = next((row for row in diagnostic_retry_candidates(record)
                      if row["question_id"] == question_id), None)
    if (candidate is None or not candidate["eligible"]
            or candidate["affected_question_ids"] != [question_id]):
        raise HarnessError("An endpoint override requires exactly one failed solver group without affected descendants.")


validate_model_override_request = validate_retry_model_override


def validate_override_ancestry(parent, child):
    """Bind endpoint additions/returns to one immutable, failed parent target."""
    if not ("question_model_overrides" in parent or "question_model_overrides" in child):
        return
    validate_question_model_overrides(parent)
    validate_question_model_overrides(child)
    old = parent.get("question_model_overrides", {})
    new = child.get("question_model_overrides", {})
    target = (child.get("retried_part") or {}).get("question_id")
    frozen = ("model", "formatter_model", "solver_pipeline", "python_policy", "python_settings",
              "solver_input_policy",
              "execution_mode", "answer_formatting_policy", "reasoning_effort", "exam_id", "exam_sha256",
              "exam_markdown", "markdown_split", "subquestion_plan", "markdown_question_images")
    if (child.get("parent_id") != parent.get("id") or not isinstance(target, str)
            or any(child.get(key) != parent.get(key) for key in frozen)
            or not set(old) <= set(new)):
        raise HarnessError("The retry changed its saved endpoint provenance or frozen inputs.")
    changed = {key for key in new if new[key] != old.get(key)}
    if changed:
        if changed != {target}:
            raise HarnessError("A retry may change only its explicitly selected question endpoint.")
        validate_retry_model_override(parent, target, new[target]["solver_model"])
    previous = {row["question_id"]: row for row in parent.get("markdown_results", [])
                if row["question_id"] != target}
    current = {row["question_id"]: row for row in child.get("markdown_results", [])
               if row["question_id"] != target}
    if previous != current:
        raise HarnessError("An endpoint retry must preserve every unselected solver result.")


validate_override_transition = validate_override_ancestry
