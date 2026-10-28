"""Pure provisional exam scoring from a frozen inventory and grading results."""
from __future__ import annotations

import math

from .grading_contracts import bounded_text, valid_question_id
from .storage import HarnessError, finite_number


INVENTORY_FIELDS = {"question_id", "answer_id", "problem", "subproblem", "max_points", "rubric_max_points"}
VERDICT_FRACTIONS = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}


def validate_inventory(inventory: object) -> list[dict]:
    """Validate expected questions independently of which answers were returned."""
    if not isinstance(inventory, list) or not inventory:
        raise HarnessError("Exam scoring requires a nonempty question inventory.")
    detached, questions, answers = [], set(), set()
    for item in inventory:
        if (not isinstance(item, dict) or set(item) not in (INVENTORY_FIELDS, INVENTORY_FIELDS | {"solver_status"})
                or not valid_question_id(item["question_id"]) or item["question_id"] in questions
                or not bounded_text(item["problem"])
                or not bounded_text(item["subproblem"], empty=True)
                or (item["answer_id"] is not None and
                    (not valid_question_id(item["answer_id"]) or item["answer_id"] in answers))
                or any(value is not None and (not finite_number(value) or value <= 0)
                       for value in (item["max_points"], item["rubric_max_points"]))):
            raise HarnessError("Invalid or duplicate exam scoring inventory item.")
        if "solver_status" in item and (not isinstance(item["solver_status"], str)
                or item["solver_status"] not in {"pending", "running", "ok", "failed", "truncated", "invalid_output"}):
            raise HarnessError("Invalid solver completion status in exam inventory.")
        questions.add(item["question_id"])
        if item["answer_id"] is not None:
            answers.add(item["answer_id"])
        detached.append(dict(item))
    return detached


def _results_by_answer(results, inventory):
    if not isinstance(results, list):
        raise HarnessError("Exam grading results must be a list.")
    expected = {item["answer_id"] for item in inventory if item["answer_id"] is not None}
    indexed = {}
    for result in results:
        if (not isinstance(result, dict)
                or not {"question_id", "mode", "status", "verdict", "points", "max_points"} <= set(result)
                or not valid_question_id(result["question_id"])
                or result["question_id"] not in expected or result["question_id"] in indexed
                or not isinstance(result["mode"], str)
                or result["mode"] not in {"rubric", "solution", "reference_free"}
                or not isinstance(result["status"], str)
                or result["status"] not in {"graded", "needs_review", "failed"}
                or not isinstance(result["verdict"], str)
                or result["verdict"] not in {*VERDICT_FRACTIONS, "unassessable"}):
            raise HarnessError("Invalid, unknown or duplicate result in exam scoring.")
        points, maximum = result["points"], result["max_points"]
        if result["status"] == "failed" or result["mode"] != "rubric":
            if points is not None or maximum is not None:
                raise HarnessError("Failed or qualitative assessments must not contain numeric marks.")
        elif result["verdict"] == "unassessable" and points is None and maximum is None:
            pass
        elif (not finite_number(points) or not finite_number(maximum)
              or maximum <= 0 or not 0 <= points <= maximum):
            raise HarnessError("Invalid rubric points in exam scoring.")
        indexed[result["question_id"]] = result
    return indexed


def _sum(values) -> float:
    try:
        total = math.fsum(values)
    except (OverflowError, ValueError):
        raise HarnessError("Exam scoring totals must be finite.") from None
    if not finite_number(total):
        raise HarnessError("Exam scoring totals must be finite.")
    return total


def build_exam_score(inventory: list, results: list) -> dict:
    """Score automatically; review flags remain informational, never an approval gate.

    All questions use official points when available for every question. Otherwise
    every question receives equal weight. A missing solver answer earns zero;
    missing grading results, failures and unassessable work remain unscored.
    """
    inventory = validate_inventory(inventory)
    by_answer = _results_by_answer(results, inventory)
    maxima = [item["rubric_max_points"] if item["rubric_max_points"] is not None else item["max_points"]
              for item in inventory]
    policy = "provided_points" if all(value is not None for value in maxima) else "equal_weight"
    weights = maxima if policy == "provided_points" else [1.0] * len(inventory)
    maximum = _sum(weights)
    items = []
    counts = dict(graded_count=0, missing_count=0, failed_count=0,
                  unassessable_count=0, pending_count=0, conflict_count=0)
    estimated = False
    for expected, weight in zip(inventory, weights):
        result = by_answer.get(expected["answer_id"])
        item = {key: expected[key] for key in ("question_id", "answer_id", "problem", "subproblem")}
        item.update(points=None, max_points=weight, basis="unscored",
                    verdict=result["verdict"] if result else None, status="pending")
        solver_status = expected.get("solver_status", "ok")
        if solver_status in {"pending", "running"}:
            counts["pending_count"] += 1
            item["status"] = "solver_pending"
        elif solver_status != "ok":
            counts["failed_count"] += 1
            item["status"] = "solver_failed"
        elif expected["answer_id"] is None:
            counts["missing_count"] += 1
            item.update(points=0.0, basis="missing_answer", verdict="incorrect", status="missing_answer")
        elif result is None:
            counts["pending_count"] += 1
        elif result["status"] == "failed":
            counts["failed_count"] += 1
            item["status"] = "failed"
        elif result["verdict"] == "unassessable":
            counts["unassessable_count"] += 1
            item["status"] = "unassessable"
        elif result["mode"] == "rubric":
            item.update(points=(result["points"] / result["max_points"]) * weight,
                        basis="rubric", status="graded")
        else:
            estimated = True
            item.update(points=VERDICT_FRACTIONS[result["verdict"]] * weight,
                        basis="estimated_verdict", status="graded")
        printed, rubric = expected["max_points"], expected["rubric_max_points"]
        if printed is not None and rubric is not None and not math.isclose(printed, rubric, rel_tol=1e-9, abs_tol=1e-9):
            counts["conflict_count"] += 1
            item.update(points=None, basis="unscored", status="point_conflict")
        if item["points"] is not None:
            counts["graded_count"] += 1
        items.append(item)
    status = ("unavailable" if counts["conflict_count"] else
              "complete" if counts["graded_count"] == len(items) else "incomplete")
    points = (_sum(item["points"] for item in items if item["points"] is not None)
              if counts["graded_count"] and status != "unavailable" else None)
    warnings = []
    if policy == "equal_weight":
        warnings.append("Official points are missing for some questions; all questions receive equal weight.")
    if estimated:
        warnings.append("Qualitative verdicts receive provisional credit: correct 100%, partially correct 50%, incorrect 0%.")
    if status == "unavailable":
        warnings.append("Printed points and rubric totals conflict; an exam score cannot be calculated.")
    elif status == "incomplete":
        warnings.append("Some answers remain unscored. Any points shown are a subtotal; the exam percentage is unavailable.")
    return {"status": status, "label": "Provisional exam score", "policy": policy,
            "points": points, "max_points": maximum,
            "percent": (points / maximum) * 100 if status == "complete" else None,
            "total": len(items), **counts, "points_are_subtotal": status == "incomplete" and points is not None,
            "review_required": True, "warnings": warnings, "items": items}
