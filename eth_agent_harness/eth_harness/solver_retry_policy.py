"""Content-free eligibility for one explicitly authorized failure retry.

Legacy requests saved safe, fixed diagnostic messages rather than HTTP codes.
Only known local messages are classified; arbitrary provider/exception text is
never returned or treated as proof that a failure was not HTTP 504.
"""
from __future__ import annotations

import re

from .python_solver import PYTHON_SOLVER_POLICIES


_HTTP = re.compile(r"API request failed \(HTTP ([1-5][0-9]{2})\); no retry was attempted\.")
_TIMEOUT = re.compile(r"The Swiss AI request timed out while (?:establishing HTTPS|sending the request|waiting for the response)(?: \([0-9.e+-]+-second socket limit\))?\. No retry was attempted\.")
_MESSAGES = {
    "API connection failed; no retry was attempted.": "connection_error",
    "The secure HTTPS connection could not be established. No retry was attempted.": "connection_error",
    "Cannot resolve the Swiss AI API hostname. Check internet access and DNS. No retry was attempted.": "connection_error",
    "HTTPS certificate verification failed. Check the local Python certificate setup; verification remains enabled. No retry was attempted.": "connection_error",
    "The model returned reasoning without a final answer. No retry was attempted.": "empty_answer",
    "The model completed the request with an empty final answer. No retry was attempted.": "empty_answer",
    "The model reached an output limit before returning a final answer. The service's output and context limits still apply. No retry was attempted.": "output_limit",
    "The solver returned an empty answer. No formatting request was sent.": "empty_answer",
    "Model refused the request or content was filtered.": "refused",
    "API returned invalid JSON.": "invalid_json",
    "API returned an invalid response structure.": "invalid_fields",
    "API returned an invalid completion structure.": "invalid_fields",
    "API returned an invalid completion message.": "invalid_fields",
    "API returned an unsupported completion finish reason.": "invalid_fields",
    "API returned an invalid completion content type.": "invalid_fields",
    "API returned invalid token usage.": "invalid_fields",
    "API returned invalid token counts.": "invalid_fields",
    "API returned invalid token usage details.": "invalid_fields",
    "API returned invalid response headers.": "invalid_fields",
    "The solver response did not finish normally. Its output was saved.": "output_limit",
    "The subquestion response did not finish normally. Its output was saved.": "output_limit",
    "Answer formatting did not finish normally. Its output was saved.": "output_limit",
    "The answer formatter returned invalid source ranges. Its output was saved.": "invalid_format",
    "The response does not match the single-subquestion answer format. Its output was saved.": "invalid_format",
    "The numbered-subquestion response has invalid JSON, missing or repeated child answers, or mismatched labels. Its output was saved.": "invalid_format",
    "API redirect refused; no retry was attempted.": "redirect_refused",
    "Model refused the request or content was filtered. No retry was attempted.": "refused",
    "API returned invalid streaming JSON. No retry was attempted.": "invalid_json",
    "API returned an invalid streaming response. No retry was attempted.": "invalid_fields",
    "API returned invalid streaming choices. No retry was attempted.": "invalid_fields",
    "API returned an invalid streaming choice index. No retry was attempted.": "invalid_fields",
    "API returned an invalid streaming delta. No retry was attempted.": "invalid_fields",
    "API returned an invalid streaming role. No retry was attempted.": "invalid_fields",
    "API returned invalid streaming content. No retry was attempted.": "invalid_fields",
    "API returned an unsupported streaming finish reason. No retry was attempted.": "invalid_fields",
    "API did not return an event stream. No retry was attempted.": "unsupported_stream",
    "Streaming tool calls are unsupported. No retry was attempted.": "unsupported_stream",
    "Stream ended without a complete valid grading answer. No retry was attempted.": "incomplete_stream",
}


def failure_diagnostic(part):
    """Return only a fixed code/stage/status, never saved response or error text."""
    if part.get("status") == "ok":
        missing = (part.get("formatting") or {}).get("missing_answer_ids", [])
        return {"code": "missing_answer" if missing else "successful", "stage": None, "http_status": None}
    if part.get("blocked_by"):
        return {"code": "blocked", "stage": None, "http_status": None}
    if part.get("status") not in {"failed", "invalid_output", "truncated"} or part.get("api_calls", 0) == 0:
        return {"code": "unknown", "stage": None, "http_status": None}
    stage = "solver"
    request = part.get("solver_request") or part
    if request.get("status") == "ok" and part.get("formatting") is not None:
        stage, request = "formatter", part["formatting"]
    metrics = request.get("python_metrics")
    if (stage == "solver" and isinstance(metrics, dict)
            and isinstance(metrics.get("policy"), str) and metrics["policy"] in PYTHON_SOLVER_POLICIES
            and metrics.get("error_code") == "api_error"):
        status = metrics.get("http_status")
        if type(status) is int and 100 <= status <= 599:
            return {"code": "http_504" if status == 504 else "http_error", "stage": stage, "http_status": status}
    error = request.get("error") or part.get("error")
    match = _HTTP.fullmatch(error) if isinstance(error, str) else None
    if match:
        status = int(match.group(1))
        return {"code": "http_504" if status == 504 else "http_error", "stage": stage, "http_status": status}
    code = _MESSAGES.get(error, "unknown") if isinstance(error, str) else "unknown"
    if isinstance(error, str) and _TIMEOUT.fullmatch(error):
        code = "timeout"
    return {"code": code, "stage": stage, "http_status": None}


def retry_candidates(run):
    """Describe safe failure roots and their dependency closure using IDs only."""
    if (run.get("execution_mode") != "markdown_subquestions" or run.get("markdown_preflight_error")
            or not (run.get("subquestion_plan") or {}).get("questions")):
        return []
    from .markdown_subquestion_runs import retry_affected_ids
    questions = run["subquestion_plan"]["questions"]
    parts = {part["question_id"]: part for part in run.get("markdown_results", [])}
    result = []
    for question in questions:
        identifier = question["id"]
        part = parts.get(identifier, {})
        diagnostic = failure_diagnostic(part)
        if diagnostic["code"] == "successful":
            continue
        reason = diagnostic["code"] if diagnostic["code"] in {"http_504", "unknown", "blocked", "missing_answer"} else None
        affected = sorted(retry_affected_ids(run, identifier))
        if reason is None and any(parts.get(dependency, {}).get("status") != "ok" for dependency in question["depends_on"]):
            reason = "blocked"
        if reason is None:
            for target in affected:
                other = failure_diagnostic(parts.get(target, {}))
                if other["code"] in {"successful", "missing_answer", "http_504", "unknown"}:
                    reason = "affected_" + other["code"]
                    break
        result.append({"question_id": identifier, **diagnostic, "eligible": reason is None,
                       "excluded_reason": reason, "affected_question_ids": affected})
    return result


def diagnostic_retry_candidates(run):
    """Failed solver work eligible only for an explicit selected diagnostic retry.

    Unlike the normal non-504 policy, an unknown cause may be selected. Every
    affected group must already have a failed solver attempt; successful,
    formatter-only, missing and unattempted work can never be included.
    """
    if (run.get("execution_mode") != "markdown_subquestions" or run.get("markdown_preflight_error")
            or not (run.get("subquestion_plan") or {}).get("questions")):
        return []
    from .markdown_subquestion_runs import retry_affected_ids
    questions = run["subquestion_plan"]["questions"]
    parts = {part["question_id"]: part for part in run.get("markdown_results", [])}

    def failed_solver(part):
        request = part.get("solver_request") or part
        return (part.get("status") in {"failed", "invalid_output", "truncated"}
                and not part.get("blocked_by") and part.get("api_calls", 0) > 0
                and request.get("status") in {"failed", "invalid_output", "truncated"}
                and request.get("api_calls", 0) > 0
                and not (part.get("formatting") or {}).get("missing_answer_ids"))

    result = []
    for question in questions:
        identifier = question["id"]
        if not failed_solver(parts.get(identifier, {})):
            continue
        affected = sorted(retry_affected_ids(run, identifier))
        reason = None
        if any(not failed_solver(parts.get(target, {})) for target in affected):
            reason = "affected_excluded_work"
        elif any(dependency not in affected and parts.get(dependency, {}).get("status") != "ok"
                 for target in questions if target["id"] in affected for dependency in target["depends_on"]):
            reason = "blocked"
        result.append({"question_id": identifier, "eligible": reason is None,
                       "excluded_reason": reason, "affected_question_ids": affected})
    return result


def unattempted_retry_candidates(run):
    """Describe absent groups whose whole retry closure has no saved work.

    Unlike failure retries, this is only for a separately authorized first
    attempt. A saved result of any status is excluded, as is an answer without
    a matching result. Recorded campaign counts are checked by the caller.
    """
    if (run.get("execution_mode") != "markdown_subquestions" or run.get("markdown_preflight_error")
            or not (run.get("subquestion_plan") or {}).get("questions")):
        return []
    from .markdown_subquestion_runs import retry_affected_ids
    questions = run["subquestion_plan"]["questions"]
    parts = {part["question_id"] for part in run.get("markdown_results", [])}
    answers = {answer["id"] for answer in run.get("answers", [])}
    by_id = {question["id"]: question for question in questions}
    result = []
    for question in questions:
        identifier = question["id"]
        affected = retry_affected_ids(run, identifier)
        if affected & parts:
            continue
        answer_ids = {target if "answer_labels" not in by_id[target] else target + "_part_" + str(index)
                      for target in affected
                      for index in range(1, len(by_id[target].get("answer_labels", [""])) + 1)}
        if answers & answer_ids:
            continue
        result.append({"question_id": identifier, "affected_question_ids": sorted(affected)})
    return result
