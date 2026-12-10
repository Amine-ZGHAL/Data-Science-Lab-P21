"""Content-free eligibility for one explicitly authorized failure retry.

Legacy requests saved safe, fixed diagnostic messages rather than HTTP codes.
Only known local messages are classified; arbitrary provider/exception text is
never returned or treated as proof that a failure was not HTTP 504.
"""
from __future__ import annotations

import re

from .python_solver import CLIENT_ERROR_CODES, PYTHON_SOLVER_POLICIES, usable_solver_finish
from .storage import HarnessError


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
    "Expected PASS or a numbered list of issues.": "invalid_review",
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
    if (code == "unknown" and stage == "solver" and isinstance(metrics, dict)
            and isinstance(metrics.get("policy"), str) and metrics["policy"] in PYTHON_SOLVER_POLICIES
            and metrics.get("error_code") == "invalid_review"):
        code = "invalid_review"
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


_FAILED_STATUSES = frozenset({"failed", "invalid_output", "truncated"})
_PYTHON_FAILURE_CODES = CLIENT_ERROR_CODES | frozenset({
    "api_error", "incomplete_response", "empty_response", "invalid_tool_request",
    "model_call_limit", "python_call_limit", "python_unavailable", "invalid_tool_result", "internal_error",
})


def _failed_call(request):
    return (isinstance(request, dict) and request.get("status") in _FAILED_STATUSES
            and type(request.get("api_calls")) is int and request["api_calls"] > 0)


def _current_request_failure(request, stage, candidate_id=None, *, judge_code=None):
    """Project one actual failed call into a small, fixed diagnostic vocabulary."""
    diagnostic = failure_diagnostic(request)
    metrics = request.get("python_metrics")
    if (diagnostic["code"] == "unknown" and isinstance(metrics, dict)
            and isinstance(metrics.get("policy"), str) and metrics["policy"] in PYTHON_SOLVER_POLICIES):
        details = metrics.get("failure_diagnostics")
        code = details.get("code") if isinstance(details, dict) else None
        if not isinstance(code, str) or code not in _PYTHON_FAILURE_CODES:
            code = metrics.get("error_code")
        if isinstance(code, str) and code in _PYTHON_FAILURE_CODES:
            diagnostic["code"] = code
    if diagnostic["code"] == "unknown" and judge_code == "invalid_selection":
        diagnostic["code"] = "invalid_selection"
    return {"code": diagnostic["code"], "stage": stage,
            "http_status": diagnostic["http_status"], "candidate_id": candidate_id}


def _current_group_state(run, identifier, part):
    """Inspect current checkpoints, never treating recovered history as failure."""
    failures, protected, saved_selection, saved_formatter = [], False, False, False
    code, stage, reason = "unattempted", None, "unattempted"
    formatting = part.get("formatting")
    if part.get("status") == "ok":
        code = "missing_answer" if (formatting or {}).get("missing_answer_ids") else "successful"
        return {"code": code, "stage": None, "http_status": None, "current_failures": [],
                "reason": code, "protected": True}
    if (formatting or {}).get("missing_answer_ids"):
        return {"code": "missing_answer", "stage": "formatter", "http_status": None,
                "current_failures": [], "reason": "missing_answer", "protected": True}

    def inspect_formatter():
        if _failed_call(formatting):
            return [_current_request_failure(formatting, "formatter")], None
        return [], "unattempted" if formatting is None or formatting.get("api_calls", 0) == 0 else "invalid_checkpoint"

    if run.get("answer_selection") is not None:
        checkpoint = run.get("answer_selection_results", {}).get(identifier)
        if checkpoint is None:
            # An absent checkpoint is valid only before any candidate work.
            reason = "invalid_checkpoint" if part.get("api_calls", 0) else "unattempted"
        elif (not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("candidates"), list)
              or len(checkpoint["candidates"]) != 3 or not isinstance(checkpoint.get("judge_attempts"), list)):
            reason = "invalid_checkpoint"
        else:
            unattempted, invalid = False, False
            for index, slot in enumerate(checkpoint["candidates"], 1):
                if (not isinstance(slot, dict) or type(slot.get("id")) is not int or slot["id"] != index
                        or not isinstance(slot.get("attempts"), list)):
                    invalid = True
                    continue
                if not slot["attempts"]:
                    unattempted = True
                    continue
                request = slot["attempts"][-1]
                if not isinstance(request, dict):
                    invalid = True
                elif request.get("status") == "ok":
                    if (usable_solver_finish(request)
                            and isinstance(request.get("raw_response"), str)
                            and request["raw_response"].strip()):
                        protected = True
                    else:
                        invalid = True
                elif _failed_call(request):
                    failures.append(_current_request_failure(request, "candidate", index))
                else:
                    unattempted = True
            if invalid:
                reason = "invalid_checkpoint"
            else:
                from .answer_selection import successful_candidate_ids
                try:
                    available = successful_candidate_ids(checkpoint)
                    if checkpoint["config"] != run["answer_selection"]:
                        raise HarnessError("The saved selection configuration changed.")
                except (HarnessError, KeyError, TypeError, ValueError):
                    available, failures, reason = None, [], "invalid_checkpoint"
                selected = checkpoint.get("selected_candidate")
                if available is None:
                    pass
                elif selected is not None:
                    if type(selected) is not int or selected not in available:
                        reason = "invalid_checkpoint"
                    else:
                        stage = "formatter"
                        failures, reason = inspect_formatter()
                        if formatting is None and _selected_formatter_pending(run, identifier, part, checkpoint):
                            # Selection already finished. Resume only the
                            # adapter using the exact saved winning answer.
                            reason, saved_formatter = None, True
                elif available:
                    # Selection can use these exact saved candidates without
                    # rerunning failed or unreturned siblings, including 504s.
                    # A failed judge remains its own unresolved request.
                    failures, stage = [], "selection"
                    attempts = checkpoint["judge_attempts"]
                    attempt = attempts[-1] if attempts else None
                    if (isinstance(attempt, dict) and attempt.get("decision") is None
                            and _failed_call(attempt.get("request"))):
                        failures = [_current_request_failure(attempt["request"], "judge",
                                                             judge_code=attempt.get("error_code"))]
                        reason = None
                    elif not attempts:
                        reason, saved_selection = None, True
                    else:
                        reason = "invalid_checkpoint"
                else:
                    stage = "candidate"
                    reason = "unattempted" if unattempted else None
    else:
        request = part.get("solver_request") or part
        if request.get("status") == "ok":
            protected, stage = True, "formatter"
            failures, reason = inspect_formatter()
        elif _failed_call(request) and not part.get("blocked_by"):
            failures, reason = [_current_request_failure(request, "solver")], None

    if failures:
        representative = next((value for value in failures if value["code"] == "http_504"), failures[0])
        code, stage = representative["code"], representative["stage"]
        status = representative["http_status"]
        if code == "http_504":
            reason = "http_504"
    else:
        status = None
        code = "saved_candidates" if saved_selection else "saved_formatter" if saved_formatter else reason or "unknown"
    if reason not in {"http_504", "invalid_checkpoint"}:
        if part.get("blocked_by"):
            reason = "blocked"
            if not failures:
                code = "blocked"
        elif part.get("status") == "running":
            reason = "active_work"
        elif part.get("status") not in _FAILED_STATUSES and not saved_selection:
            reason = "unattempted"
    return {"code": code, "stage": stage, "http_status": status, "current_failures": failures,
            "reason": reason, "protected": protected}


def _selected_formatter_pending(run, identifier, part, checkpoint):
    """Recognize only the exact saved selected-answer-before-formatting state."""
    from .answer_selection import outcome_request, validate_checkpoint
    from .markdown_subquestion_runs import _pending_format

    if (part.get("status") != "failed" or part.get("formatting") is not None
            or part.get("answers") != [] or part.get("blocked_by") != []
            or type(part.get("solver_reused")) is not bool):
        return False
    try:
        validate_checkpoint(run["answer_selection"], checkpoint, solver_model=run.get("model"))
        if checkpoint["selected_candidate"] is None:
            return False
        question = next(question for question in run["subquestion_plan"]["questions"]
                        if question["id"] == identifier)
        answer_ids = ({identifier} if "answer_labels" not in question else
                      {identifier + "_part_" + str(index)
                       for index in range(1, len(question["answer_labels"]) + 1)})
        if any(isinstance(answer, dict) and answer.get("id") in answer_ids for answer in run.get("answers", [])):
            return False
        expected = _pending_format(question, outcome_request(checkpoint), part["dependency_context"],
                                   reused=part["solver_reused"])
        return part == expected
    except (HarnessError, KeyError, TypeError, ValueError, StopIteration):
        return False


def continuous_failure_diagnostic(run, question_id):
    """Current fixed causes, including checkpoint failures in interrupted work.

    Unlike historical counters this examines only unresolved latest candidate,
    judge or formatter calls. No question, answer or saved error text is returned.
    """
    parts = {part["question_id"]: part for part in run.get("markdown_results", [])}
    state = _current_group_state(run, question_id, parts.get(question_id, {}))
    return {key: state[key] for key in ("code", "stage", "http_status", "current_failures")}


def continuous_retry_candidates(run, *, recovery_targets=None):
    """Safe roots for opt-in retries until completion, except confirmed HTTP504.

    Unknown *failed calls* are eligible. Missing, omitted and unattempted work
    remains excluded, apart from clean descendants blocked by the selected root
    and a verified selected-answer checkpoint waiting for its first formatter.
    A caller recovering an interrupted, already authorized cycle may supply its
    exact frozen target IDs after checking no matching job is active; only that
    scope can then include unreturned calls and interrupted running checkpoints.
    Successful candidates at the root are reused by the selector. Descendants
    cannot retain them after a changed prerequisite, so those closures are denied.
    Selection from saved complete candidates needs no solver request, so failed
    unused siblings do not block it; a failed judge or formatter keeps its cause.
    """
    if (run.get("execution_mode") != "markdown_subquestions" or run.get("markdown_preflight_error")
            or not (run.get("subquestion_plan") or {}).get("questions")):
        return []
    from .markdown_subquestion_runs import retry_affected_ids
    questions = run["subquestion_plan"]["questions"]
    by_id = {question["id"]: question for question in questions}
    parts = {part["question_id"]: part for part in run.get("markdown_results", [])}
    if recovery_targets is not None:
        if (not isinstance(recovery_targets, (list, tuple, set, frozenset))
                or any(not isinstance(value, str) or value not in by_id for value in recovery_targets)):
            raise HarnessError("Use the frozen authorized solver recovery scope.")
        recovery_targets = frozenset(recovery_targets)
    states = {identifier: _current_group_state(run, identifier, parts.get(identifier, {})) for identifier in by_id}

    def clean_blocked(identifier):
        part = parts.get(identifier, {})
        blocked = part.get("blocked_by")
        return (part.get("status") == "failed" and isinstance(blocked, list) and bool(blocked)
                and all(isinstance(value, str) and value in parts for value in blocked)
                and type(part.get("api_calls")) is int and part["api_calls"] == 0
                and part.get("answers", []) == [] and part.get("raw_response", "") == ""
                and not part.get("solver_request") and not part.get("formatting")
                and identifier not in run.get("answer_selection_results", {})
                and identifier not in run.get("plan_verify_results", {}))

    result = []
    for question in questions:
        identifier, state = question["id"], states[question["id"]]
        if state["code"] == "successful":
            continue
        affected = sorted(retry_affected_ids(run, identifier))
        reason = state["reason"]
        if recovery_targets is not None:
            if not set(affected) <= recovery_targets:
                reason = "outside_recovery_scope"
            elif reason in {"unattempted", "active_work"}:
                reason = None
        if reason is None:
            for target in affected:
                other = states[target]
                if target == identifier:
                    continue
                if other["reason"] == "http_504":
                    reason = "affected_http_504"
                elif other["protected"]:
                    reason = "affected_successful" if other["code"] == "successful" else "affected_saved_work"
                elif other["reason"] == "blocked" and clean_blocked(target):
                    continue
                elif (other["reason"] in {"unattempted", "active_work"}
                      and recovery_targets is not None and target in recovery_targets):
                    continue
                elif other["reason"] is not None:
                    reason = "affected_" + other["reason"]
                if reason is not None:
                    break
        if reason is None and any(
                dependency not in affected and parts.get(dependency, {}).get("status") != "ok"
                for target in affected
                for dependency in (*by_id[target]["depends_on"], *parts.get(target, {}).get("blocked_by", []))):
            reason = "blocked"
        result.append({"question_id": identifier,
                       **{key: state[key] for key in ("code", "stage", "http_status", "current_failures")},
                       "eligible": reason is None, "excluded_reason": reason,
                       "affected_question_ids": affected})
    return result


def diagnostic_retry_candidates(run):
    """Failed solver work eligible only for an explicit selected diagnostic retry.

    Unlike the normal non-504 policy, an unknown cause may be selected. A root
    must have a failed solver attempt. Its closure may also contain saved,
    unanswered groups blocked by those failures; they cannot start a retry
    independently. Successful, formatter-only, missing and unrelated unattempted
    work can never be included.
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

    def blocked_solver(part):
        blocked = part.get("blocked_by")
        return (part.get("status") == "failed" and isinstance(blocked, list) and bool(blocked)
                and all(isinstance(target, str) and target in parts for target in blocked)
                and type(part.get("api_calls")) is int and part["api_calls"] == 0
                and part.get("answers") == [] and part.get("raw_response", "") == ""
                and not part.get("solver_request") and not part.get("formatting"))

    result = []
    for question in questions:
        identifier = question["id"]
        part = parts.get(identifier, {})
        failed, blocked = failed_solver(part), blocked_solver(part)
        if not failed and not blocked:
            continue
        affected = sorted(retry_affected_ids(run, identifier))
        reason = None
        if blocked:
            reason = "blocked"
        elif any(not (failed_solver(parts.get(target, {})) or blocked_solver(parts.get(target, {})))
                 for target in affected):
            reason = "affected_excluded_work"
        elif any(dependency not in affected and parts.get(dependency, {}).get("status") != "ok"
                 for target in questions if target["id"] in affected for dependency in target["depends_on"]):
            reason = "blocked"
        elif any(dependency not in affected and parts.get(dependency, {}).get("status") != "ok"
                 for target in affected for dependency in parts[target].get("blocked_by", [])):
            reason = "blocked"
        result.append({"question_id": identifier, "code": "blocked" if blocked else "failed_solver",
                       "eligible": reason is None,
                       "excluded_reason": reason, "affected_question_ids": affected})
    return result


def unattempted_retry_candidates(run):
    """Describe groups whose whole retry closure has no completed request.

    Unlike failure retries, this is only for a separately authorized first
    attempt. Besides absent groups, accept only the exact empty selection
    checkpoint/wrapper saved before the first candidate request. Other saved
    results and any candidate history remain excluded. Recorded campaign counts
    and active-job conflicts are checked by the caller.
    """
    if (run.get("execution_mode") != "markdown_subquestions" or run.get("markdown_preflight_error")
            or not (run.get("subquestion_plan") or {}).get("questions")):
        return []
    from .markdown_subquestion_runs import retry_affected_ids
    questions = run["subquestion_plan"]["questions"]
    parts = {part["question_id"] for part in run.get("markdown_results", [])}
    checkpoints = run.get("answer_selection_results", {})
    structures = ({question["id"]: row for question, row in zip(questions, solver_group_structure(run))}
                  if checkpoints else {})
    answers = {answer["id"] for answer in run.get("answers", [])}
    by_id = {question["id"]: question for question in questions}
    result = []
    for question in questions:
        identifier = question["id"]
        affected = retry_affected_ids(run, identifier)
        if any(target in run.get("plan_verify_results", {})
               or (target in parts and not structures.get(target, {}).get("canonical_pending_wrapper"))
               or (target in checkpoints and not structures.get(target, {}).get("empty_selection_checkpoint"))
               for target in affected):
            continue
        answer_ids = {target if "answer_labels" not in by_id[target] else target + "_part_" + str(index)
                      for target in affected
                      for index in range(1, len(by_id[target].get("answer_labels", [""])) + 1)}
        if answers & answer_ids:
            continue
        result.append({"question_id": identifier, "affected_question_ids": sorted(affected)})
    return result


def solver_group_structure(run):
    """Project saved-work shape only, with generated operational group IDs.

    Noncanonical IDs are replaced by a plan index. No source text, raw output,
    errors, dependency labels, or caller-supplied status strings are exposed.
    """
    from .answer_selection import outcome_request, successful_candidate_ids, validate_checkpoint
    from .markdown_subquestion_runs import _pending_format

    def count(value):
        return value if type(value) is int and value >= 0 else None

    def nonzero_usage(request):
        return any(type(value) is int and value > 0 for value in (request.get("usage") or {}).values())

    rows = []
    parts = {part.get("question_id"): part for part in run.get("markdown_results", [])}
    answers = {answer.get("id") for answer in run.get("answers", []) if isinstance(answer, dict)}
    for index, question in enumerate((run.get("subquestion_plan") or {}).get("questions", []), 1):
        identifier = question["id"]
        part = parts.get(identifier, {})
        request = part.get("solver_request") or {}
        formatting = part.get("formatting")
        checkpoint = run.get("answer_selection_results", {}).get(identifier)
        candidate_counts = successes = judge_count = candidate_calls = None
        candidate_output = candidate_usage = None
        valid = empty = canonical_pending = False
        if checkpoint is not None:
            try:
                validate_checkpoint(run["answer_selection"], checkpoint, solver_model=run.get("model"))
                successes = len(successful_candidate_ids(checkpoint))
                candidate_counts = [len(slot["attempts"]) for slot in checkpoint["candidates"]]
                requests = [item for slot in checkpoint["candidates"] for item in slot["attempts"]]
                candidate_calls = sum(item["api_calls"] for item in requests)
                candidate_output = any(bool(item["raw_response"]) for item in requests)
                candidate_usage = any(nonzero_usage(item) for item in requests)
                judge_count = len(checkpoint["judge_attempts"])
                valid = True
                empty = not any(candidate_counts) and judge_count == 0 and checkpoint["selected_candidate"] is None
                if empty and identifier in parts:
                    zero_counters = all(
                        type(value.get("api_calls")) is int and value["api_calls"] == 0
                        and type(value.get("latency_seconds")) in (int, float) and value["latency_seconds"] == 0
                        and isinstance(value.get("usage"), dict)
                        and all(type(amount) is int and amount == 0 for amount in value["usage"].values())
                        for value in (part, request))
                    canonical_pending = (zero_counters and part.get("solver_reused") is False
                        and part == _pending_format(question, outcome_request(checkpoint),
                                                    part.get("dependency_context", [])))
            except (HarnessError, KeyError, TypeError, ValueError):
                pass
        answer_ids = ({identifier} if "answer_labels" not in question else
                      {identifier + "_part_" + str(number)
                       for number in range(1, len(question["answer_labels"]) + 1)})
        rows.append({"group_index": index,
                     "question_id": identifier if re.fullmatch(r"md_[1-9][0-9]*_q_[1-9][0-9]*", identifier) else None,
                     "part_present": identifier in parts,
                     "part_status": part.get("status") if part.get("status") in
                         {"ok", "failed", "invalid_output", "truncated", "pending", "running"} else None,
                     "part_api_calls": count(part.get("api_calls")),
                     "part_answer_count": len(part.get("answers", [])),
                     "saved_answer_count": len(answers.intersection(answer_ids)),
                     "blocker_count": len(part.get("blocked_by", [])),
                     "solver_request_present": bool(request),
                     "solver_api_calls": count(request.get("api_calls")),
                     "solver_output_present": bool(request.get("raw_response")),
                     "part_output_present": bool(part.get("raw_response")),
                     "part_usage_nonzero": nonzero_usage(part),
                     "solver_usage_nonzero": nonzero_usage(request),
                     "formatting_present": formatting is not None,
                     "formatter_api_calls": count(formatting.get("api_calls")) if isinstance(formatting, dict) else None,
                     "selection_checkpoint_present": checkpoint is not None,
                     "selection_checkpoint_valid": valid,
                     "empty_selection_checkpoint": empty,
                     "canonical_pending_wrapper": canonical_pending,
                     "candidate_attempt_counts": candidate_counts,
                     "candidate_api_calls": candidate_calls,
                     "candidate_success_count": successes,
                     "candidate_output_present": candidate_output,
                     "candidate_usage_nonzero": candidate_usage,
                     "judge_attempt_count": judge_count,
                     "selected_candidate_present": bool(valid and checkpoint["selected_candidate"] is not None)})
    return rows
