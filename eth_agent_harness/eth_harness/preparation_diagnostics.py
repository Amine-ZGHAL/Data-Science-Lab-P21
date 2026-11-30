"""Fixed, content-free preparation failure categories for safe recovery."""
from __future__ import annotations

from .storage import HarnessError


class PreparationFailure(HarnessError):
    """A failed reference-mapping request before any grading checkpoint exists."""
    def __init__(self, message, *, code, http_status=None, retryable=True):
        super().__init__(message)
        self.diagnostic = {"stage": "solution_map", "code": code,
                           "http_status": http_status, "retryable": retryable}


def preparation_status(record):
    """Inspect app-validated metadata without returning source or model text."""
    from .solver_retry_policy import failure_diagnostic

    plan = record.get("subquestion_plan")
    has_plan = bool(isinstance(plan, dict) and plan.get("questions"))
    result = {"stage": None, "code": "not_applicable", "http_status": None,
              "retryable": False, "has_valid_plan": has_plan}
    if record.get("execution_mode") != "markdown_subquestions":
        return result
    if record.get("markdown_preflight_error"):
        return {**result, "stage": "diagrams", "code": "invalid_diagrams"}
    if has_plan:
        return {**result, "code": "prepared"}
    if (record.get("answers") or record.get("markdown_results")
            or record.get("answer_selection_results")):
        return {**result, "code": "saved_solver_work"}
    stage = "subquestion_plan" if record.get("markdown_split") is not None else "question_split"
    request = record.get("subquestion_preparation" if stage == "subquestion_plan" else "question_preparation")
    result["stage"] = stage
    if not isinstance(request, dict) or request.get("api_calls", 0) < 1:
        return {**result, "code": "unattempted"}
    diagnostic = failure_diagnostic(request)
    code, status = diagnostic["code"], diagnostic["http_status"]
    if request.get("status") == "invalid_output":
        code = "invalid_plan"
    elif request.get("status") == "truncated":
        code = "incomplete_plan"
    retryable = (record.get("status") in {"failed", "truncated", "invalid_output"}
                 and request.get("status") in {"failed", "truncated", "invalid_output"}
                 and code != "http_504")
    return {**result, "code": code, "http_status": status, "retryable": retryable}
