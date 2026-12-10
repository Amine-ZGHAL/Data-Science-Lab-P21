"""Fixed, content-free preparation failure categories for safe recovery."""
from __future__ import annotations

from .storage import HarnessError
from .markdown_subquestions import SOURCE_POLICIES


class PreparationFailure(HarnessError):
    """A failed reference-mapping request before any grading checkpoint exists."""
    def __init__(self, message, *, code, http_status=None, retryable=True):
        super().__init__(message)
        self.diagnostic = {"stage": "solution_map", "code": code,
                           "http_status": http_status, "retryable": retryable}


def diagram_preparation_summary(record):
    """Return only fixed categories and aggregate counts for source-separated plans."""
    plan = record.get("subquestion_plan")
    review = record.get("markdown_source_review")
    if not isinstance(review, dict) and (not isinstance(plan, dict) or plan.get("policy") not in SOURCE_POLICIES):
        return {}
    from .diagram_source_separation import REASON_CODES

    plan = plan or {}
    selection = review["source_selection"] if isinstance(review, dict) else plan.get("source_selection", {})
    coverage = plan.get("diagram_coverage", {})
    reasons = {reason: count for reason, count in coverage.get("reason_counts", selection.get("reason_counts", {})).items()
               if reason in REASON_CODES and type(count) is int and count > 0}
    if isinstance(review, dict) and review.get("code") == "empty_selected_target":
        reasons["question_removed_by_source_separation"] = reasons.get("question_removed_by_source_separation", 0) + len(review.get("target_ranges", []))
    return {"diagram_preparation": {
        "source_status": "blocked" if isinstance(review, dict) or selection.get("status") == "blocked" else "complete",
        "mapping_status": "not_prepared" if not plan else "blocked" if coverage.get("status") == "blocked" else "complete",
        "excluded_region_count": len(selection.get("excluded_ranges", [])),
        "review_region_count": len(selection.get("review_ranges", [])),
        "description_count": len(plan.get("diagram_descriptions", [])),
        "unmapped_count": len(coverage.get("unmapped_refs", [])),
        "ambiguous_count": len(coverage.get("ambiguous_refs", [])),
        "reason_counts": reasons,
    }}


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
        if isinstance(record.get("markdown_source_review"), dict):
            return {**result, "stage": "source_selection", "code": "source_boundaries_need_review"}
        if isinstance(plan, dict) and plan.get("policy") in SOURCE_POLICIES:
            if plan.get("source_selection", {}).get("status") == "blocked":
                return {**result, "stage": "source_selection", "code": "source_boundaries_need_review"}
            if plan.get("diagram_coverage", {}).get("status") == "blocked":
                return {**result, "stage": "diagrams", "code": "diagram_mapping_incomplete"}
            return {**result, "stage": "diagrams", "code": "diagram_assets_unavailable"}
        return {**result, "stage": "diagrams", "code": "invalid_diagrams"}
    if has_plan:
        return {**result, "code": "prepared"}
    if (record.get("answers") or record.get("markdown_results")
            or record.get("answer_selection_results") or record.get("plan_verify_results")):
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
