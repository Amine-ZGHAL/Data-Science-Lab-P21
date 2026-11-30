"""Content-free accuracy aggregates from an already computed exam score.

This module does not load records, inputs or credentials. The caller supplies the
canonical result of ``build_exam_score``; only numeric aggregates and fixed
diagnostic categories leave this boundary.
"""
from __future__ import annotations

import math

from .grading_contracts import valid_question_id
from .storage import finite_number


_STATUSES = {"graded", "missing_answer", "solver_failed", "solver_pending",
             "pending", "failed", "unassessable", "points_unknown", "point_conflict"}
_SUBSTANTIVE = {"correct", "partially_correct", "incorrect"}


def aggregate_exam_accuracy(score: object) -> dict:
    """Return failure-inclusive and answered-only partial-credit accuracy.

    Both metrics retain every substantive grade, including incorrect zeroes and
    review-flagged grades. The inclusive denominator is the complete known exam
    maximum. The answered-only denominator sums the same canonical item weights
    for substantive grades, including answers from incomplete exams. Missing and
    failed solver answers receive zero in the inclusive metric and are excluded
    from the answered-only metric. Unfinished grading is never treated as a
    solver failure or converted into zero credit.

    Unknown official allocations, unsupported/conflicting scores and malformed
    projections fail closed. Equal-weight legacy fallback is not a substitute
    for known official point allocations. The function never changes ``score``.
    """
    output = {"status": "unavailable", "reason": None, "policy": None,
              "earned_points": None, "full_max_points": None,
              "assessed_max_points": None, "overall_percent": None,
              "failure_excluded_percent": None,
              "counts": {"total": 0, "assessed": 0, "solver_failed": 0,
                         "missing": 0, "solver_pending": 0, "grading_unresolved": 0}}

    def unavailable(reason):
        output["reason"] = reason
        return output

    if not isinstance(score, dict) or not isinstance(score.get("items"), list) or not score["items"]:
        return unavailable("invalid_score")
    if score.get("scoring_basis") == "grader_estimated":
        return unavailable("estimated_point_allocations")
    items = score["items"]
    if (score.get("status") not in {"complete", "incomplete", "unavailable"}
            or score.get("policy") not in {"provided_points", "equal_weight"}
            or type(score.get("total")) is not int or score["total"] != len(items)):
        return unavailable("invalid_score")
    output["policy"] = score["policy"]
    output["counts"]["total"] = len(items)
    identifiers, answers = set(), set()
    statuses, earned, weights, assessed_weights = [], [], [], []
    for item in items:
        if (not isinstance(item, dict) or not valid_question_id(item.get("question_id"))
                or item["question_id"] in identifiers or item.get("status") not in _STATUSES):
            return unavailable("invalid_score_items")
        identifiers.add(item["question_id"])
        answer = item.get("answer_id")
        if answer is not None:
            if not valid_question_id(answer) or answer in answers:
                return unavailable("invalid_score_items")
            answers.add(answer)
        status = item["status"]
        statuses.append(status)
        maximum, points = item.get("max_points"), item.get("points")
        if maximum is not None and (not finite_number(maximum) or maximum <= 0):
            return unavailable("invalid_point_weights")
        if points is not None and (not finite_number(points) or points < 0
                                   or maximum is None or points > maximum):
            return unavailable("invalid_points")
        weights.append(maximum)
        if status == "graded":
            if (answer is None or points is None or item.get("verdict") not in _SUBSTANTIVE
                    or item.get("basis") not in {"rubric", "estimated_verdict"}):
                return unavailable("invalid_substantive_grade")
            output["counts"]["assessed"] += 1
            assessed_weights.append(maximum)
            earned.append(points)
        elif status == "missing_answer":
            if (answer is not None or points != 0 or item.get("basis") != "missing_answer"
                    or item.get("verdict") != "incorrect"):
                return unavailable("invalid_missing_answer")
            output["counts"]["missing"] += 1
        else:
            if points is not None:
                return unavailable("invalid_unscored_points")
            if status == "solver_failed":
                output["counts"]["solver_failed"] += 1
            elif status == "solver_pending":
                output["counts"]["solver_pending"] += 1
            else:
                output["counts"]["grading_unresolved"] += 1

    expected_counts = {
        "graded_count": statuses.count("graded") + statuses.count("missing_answer"),
        "missing_count": statuses.count("missing_answer"),
        "failed_count": statuses.count("solver_failed") + statuses.count("failed"),
        "pending_count": sum(statuses.count(value) for value in ("solver_pending", "pending", "points_unknown")),
        "unassessable_count": statuses.count("unassessable"),
    }
    if any(type(score.get(key)) is not int or score[key] != value for key, value in expected_counts.items()):
        return unavailable("inconsistent_counts")
    if type(score.get("conflict_count")) is not int or score["conflict_count"] < 0:
        return unavailable("invalid_conflict_count")
    if score["status"] == "unavailable" or score["conflict_count"] or "point_conflict" in statuses:
        return unavailable("conflicting_or_unsupported_allocations")
    if score["policy"] != "provided_points":
        return unavailable("official_point_weights_unavailable")
    full_maximum = score.get("max_points")
    if full_maximum is None or any(weight is None for weight in weights):
        return unavailable("unknown_point_allocations")
    if not finite_number(full_maximum) or full_maximum <= 0:
        return unavailable("invalid_point_weights")
    try:
        allocated = math.fsum(weights)
        awarded = math.fsum(earned)
        assessed = math.fsum(assessed_weights)
    except (OverflowError, ValueError):
        return unavailable("nonfinite_totals")
    if not all(finite_number(value) for value in (allocated, awarded, assessed)):
        return unavailable("nonfinite_totals")
    if not math.isclose(allocated, full_maximum, rel_tol=1e-9, abs_tol=1e-9):
        return unavailable("incomplete_point_allocations")
    if output["counts"]["solver_pending"]:
        return unavailable("solver_work_pending")
    if output["counts"]["grading_unresolved"]:
        return unavailable("grading_incomplete")
    recorded_points = score.get("points")
    has_scored_items = bool(expected_counts["graded_count"])
    if ((has_scored_items and (not finite_number(recorded_points)
                              or not math.isclose(recorded_points, awarded, rel_tol=1e-9, abs_tol=1e-9)))
            or (not has_scored_items and recorded_points is not None)):
        return unavailable("inconsistent_earned_points")
    expected_status = "incomplete" if output["counts"]["solver_failed"] else "complete"
    if score["status"] != expected_status:
        return unavailable("inconsistent_score_status")
    awarded = min(awarded, full_maximum)
    output.update(status="available", earned_points=awarded,
                  full_max_points=full_maximum, assessed_max_points=assessed,
                  overall_percent=100 * (awarded / full_maximum),
                  failure_excluded_percent=100 * min(1.0, awarded / assessed) if assessed else None)
    return output
