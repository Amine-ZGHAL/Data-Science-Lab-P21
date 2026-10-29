"""Pure, version-independent contracts for grading data; no file or API access."""

from __future__ import annotations

import json
import math
import re

from .grading_diagnostics import validate_diagnostic
from .storage import HarnessError, finite_number, valid_id


MAX_ITEMS = 500
MAX_TEXT = 100_000
MAX_CONTEXT_BYTES = 4 * 1024 * 1024
MAX_MATERIAL_BYTES = 4 * 1024 * 1024
QUESTION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.():-]{0,79}\Z")
CASE_FIELDS = {"question_id", "question", "context", "answer", "rubric", "reference_solution"}
MATERIAL_FIELDS = {"answer_id", "question", "rubric", "reference_solution"}
RESULT_FIELDS = {"question_id", "mode", "status", "points", "max_points", "scores", "verdict",
                 "reason", "review_required", "review_reason", "reference_solution", "usage",
                 "api_calls", "latency_seconds", "reference_reused"}
FAILURE_REASON = "Grading failed: request or response validation error. No retry was attempted."
FAILURE_REVIEW_REASON = "No grade was assigned; review or retry this assessment."


def valid_question_id(value: object) -> bool:
    return isinstance(value, str) and QUESTION_ID.fullmatch(value) is not None


def bounded_text(value: object, limit: int = MAX_TEXT, *, empty: bool = False) -> bool:
    if not isinstance(value, str) or len(value) > limit or (not empty and not value.strip()):
        return False
    try:
        value.encode("utf-8")
    except UnicodeError:
        return False
    return "\x00" not in value


def validate_rubric(rubric: object) -> list[dict]:
    """Return detached criteria, with limits compatible with the existing grader."""
    if not isinstance(rubric, list) or len(rubric) > 100:
        raise HarnessError("A rubric must contain at most 100 criteria.")
    criteria, seen = [], set()
    for criterion in rubric:
        if (not isinstance(criterion, dict)
                or set(criterion) != {"id", "description", "max_points"}
                or not valid_id(criterion["id"]) or criterion["id"] in seen
                or not bounded_text(criterion["description"], 10_000)
                or not finite_number(criterion["max_points"])
                or not 0 < criterion["max_points"] <= 1000):
            raise HarnessError("Invalid or duplicate rubric criterion.")
        seen.add(criterion["id"])
        criteria.append(dict(criterion))
    return criteria


def validate_materials(items: object) -> list[dict]:
    """Validate explicit user-supplied materials; absence is an empty string/list."""
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_ITEMS:
        raise HarnessError("Choose between 1 and 500 answers to grade.")
    normalized, seen = [], set()
    for item in items:
        if (not isinstance(item, dict) or set(item) != MATERIAL_FIELDS
                or not valid_question_id(item["answer_id"]) or item["answer_id"] in seen
                or not bounded_text(item["question"], empty=True)
                or not bounded_text(item["reference_solution"], empty=True)):
            raise HarnessError("Invalid or duplicate grading material.")
        seen.add(item["answer_id"])
        normalized.append({"answer_id": item["answer_id"], "question": item["question"],
                           "rubric": validate_rubric(item["rubric"]),
                           "reference_solution": item["reference_solution"]})
    if len(json.dumps(normalized, ensure_ascii=False).encode("utf-8")) > MAX_MATERIAL_BYTES:
        raise HarnessError("Grading materials exceed the local size limit.")
    return normalized


def validate_case(case: object) -> dict:
    """Canonical input, independent of solver, extraction, storage and UI formats.

    An answer is deliberately restricted to its worked text and selected option;
    solver identity, previous grades, and reviewer notes have no representation.
    """
    if (not isinstance(case, dict) or not CASE_FIELDS <= set(case)
            or set(case) - CASE_FIELDS - {"images", "reference_images"}
            or not valid_question_id(case["question_id"])
            or not bounded_text(case["question"])
            or not bounded_text(case["context"], MAX_CONTEXT_BYTES, empty=True)
            or len(case["context"].encode("utf-8")) > MAX_CONTEXT_BYTES
            or not bounded_text(case["reference_solution"], empty=True)):
        raise HarnessError("Invalid normalized grading case.")
    answer = case["answer"]
    if (not isinstance(answer, dict) or set(answer) != {"text", "selected_option"}
            or not bounded_text(answer["text"])
            or (answer["selected_option"] is not None
                and not bounded_text(answer["selected_option"], 100))):
        raise HarnessError("Invalid normalized candidate answer.")
    normalized = {"question_id": case["question_id"], "question": case["question"],
                  "context": case["context"], "answer": dict(answer),
                  "rubric": validate_rubric(case["rubric"]),
                  "reference_solution": case["reference_solution"]}
    if {"images", "reference_images"} & set(case):
        from .image_assets import MAX_REQUEST_IMAGE_BYTES, validate_image_snapshots
        total = 0
        for field in ("images", "reference_images"):
            if field in case:
                normalized[field] = validate_image_snapshots(case[field])
                for image in normalized[field]:
                    encoded = image["data_url"].split(",", 1)[1]
                    total += len(encoded) // 4 * 3 - (len(encoded) - len(encoded.rstrip("=")))
        if total > MAX_REQUEST_IMAGE_BYTES:
            raise HarnessError("Question and solution images together exceed the request image size limit.")
    return normalized


def grading_mode(case: dict) -> str:
    """A rubric takes precedence when both kinds of supporting material exist."""
    if case["rubric"]:
        return "rubric"
    return "solution" if case["reference_solution"].strip() or case.get("reference_images") else "reference_free"


def validate_result(result: object, case: object) -> dict:
    """Validate a saved/proposed result against its immutable grading case.

    Scores are checked and totalled independently of the grader. This validation
    is reusable by storage on both write and read; no persistence is owned here.
    """
    case = validate_case(case)
    if isinstance(result, dict) and "voting" in result:
        from .grading_votes import validate_voting_result
        return validate_voting_result(result, case)
    mode = grading_mode(case)
    if (not isinstance(result, dict) or not RESULT_FIELDS <= set(result)
            or set(result) - RESULT_FIELDS - {"error"}
            or result["question_id"] != case["question_id"] or result["mode"] != mode
            or not isinstance(result["status"], str)
            or result["status"] not in {"graded", "needs_review", "failed"}
            or not isinstance(result["verdict"], str)
            or result["verdict"] not in {"correct", "partially_correct", "incorrect", "unassessable"}
            or result["review_required"] is not True
            or not bounded_text(result["reason"], 10_000)
            or not bounded_text(result["review_reason"], 20_000)
            or not bounded_text(result["reference_solution"], empty=True)
            or type(result["reference_reused"]) is not bool
            or type(result["api_calls"]) is not int
            or not 0 <= result["api_calls"] <= (2 if mode == "reference_free" and not result["reference_reused"] else 1)
            or not finite_number(result["latency_seconds"]) or result["latency_seconds"] < 0
            or not isinstance(result["scores"], list)
            or not isinstance(result["usage"], dict)
            or set(result["usage"]) != {"input_tokens", "output_tokens"}
            or any(value is not None and (type(value) is not int or not 0 <= value <= 2**64 - 2)
                   for value in result["usage"].values())):
        raise HarnessError("Invalid grading result.")
    if result["reference_reused"] and (mode != "reference_free" or not result["reference_solution"].strip()):
        raise HarnessError("Only a saved generated reference can be reused for reference-free assessment.")
    if mode != "reference_free" and result["reference_solution"] != case["reference_solution"]:
        raise HarnessError("Grading reference does not match its original case.")
    if result["status"] == "failed":
        if (result["points"] is not None or result["max_points"] is not None or result["scores"]
                or result["verdict"] != "unassessable"
                or result["reason"] != FAILURE_REASON or result["review_reason"] != FAILURE_REVIEW_REASON):
            raise HarnessError("A failed assessment must remain ungraded with a safe error.")
    else:
        if ("error" in result or result["api_calls"] == 0
                or (result["verdict"] == "unassessable" and result["status"] != "needs_review")
                or (mode == "reference_free" and result["status"] != "needs_review")
                or (mode == "reference_free" and result["verdict"] != "unassessable"
                    and (result["api_calls"] != (1 if result["reference_reused"] else 2)
                         or not result["reference_solution"].strip()))
                or (result["reference_reused"] and result["api_calls"] != 1)):
            raise HarnessError("Invalid grading completion or review status.")
        if mode == "rubric":
            limits = {item["id"]: item["max_points"] for item in case["rubric"]}
            scores = {}
            for item in result["scores"]:
                if (not isinstance(item, dict) or set(item) != {"criterion_id", "points", "reason"}
                        or not isinstance(item["criterion_id"], str) or item["criterion_id"] not in limits
                        or item["criterion_id"] in scores
                        or not finite_number(item["points"]) or not 0 <= item["points"] <= limits[item["criterion_id"]]
                        or not bounded_text(item["reason"], 10_000)):
                    raise HarnessError("Invalid grading criterion result.")
                scores[item["criterion_id"]] = item
            if (set(scores) != set(limits) or not finite_number(result["points"])
                    or not finite_number(result["max_points"])
                    or not math.isclose(result["points"], sum(item["points"] for item in scores.values()), abs_tol=1e-9, rel_tol=1e-12)
                    or not math.isclose(result["max_points"], sum(limits.values()), abs_tol=1e-9, rel_tol=1e-12)):
                raise HarnessError("Grading totals do not match the rubric criteria.")
        elif result["points"] is not None or result["max_points"] is not None or result["scores"]:
            raise HarnessError("Assessments without a rubric must not invent numeric marks.")
    normalized = {**result, "usage": dict(result["usage"]),
                  "scores": [dict(item) for item in result["scores"]]}
    if "error" in result:
        normalized["error"] = validate_diagnostic(result["error"])
    return normalized
