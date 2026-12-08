"""Pure provisional exam scoring from a frozen inventory and grading results."""
from __future__ import annotations

import math

from .grading_contracts import bounded_text, valid_question_id
from .storage import HarnessError, finite_number


INVENTORY_FIELDS = {"question_id", "answer_id", "problem", "subproblem", "max_points", "rubric_max_points"}
POINT_GROUP_FIELDS = {"id", "max_points", "supported"}
VERDICT_FRACTIONS = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}
_SUBTOTAL_WARNING = "Some answers remain unscored. Any points shown are a subtotal; the exam percentage is unavailable."


def unanswered_report_score(assessment):
    """Calculate a display-only percentage from a validated, finished assessment."""
    score = assessment.get("exam_score") or {}
    if (assessment.get("kind", "grading") != "grading" or assessment.get("status") not in {"complete", "partial"}
            or score.get("status") != "incomplete" or score.get("policy") != "provided_points"
            or score.get("scoring_basis") or not score.get("failed_count")
            or any(score.get(k) != 0 for k in ("pending_count", "missing_count", "conflict_count", "unassessable_count"))):
        return None
    rows = score.get("items") or []
    graded = [row for row in rows if row["status"] == "graded"]
    unanswered = [row for row in rows if row["status"] == "solver_failed"
                  and row["answer_id"] is None and row["points"] is None]
    if (len(rows) != score["total"] or not graded or len(graded) != score["graded_count"]
            or len(unanswered) != score["failed_count"] or len(graded) + len(unanswered) != len(rows)
            or any(not finite_number(row["max_points"]) or row["max_points"] <= 0 for row in rows)):
        return None
    maximum, points = score["max_points"], score["points"]
    inventory = assessment.get("grading_context", {}).get("inventory", [])
    if [item["question_id"] for item in inventory] != [row["question_id"] for row in rows]:
        return None
    _, _, _, incomplete, conflicts, _ = _weights(inventory, [row["max_points"] for row in rows])
    if (not finite_number(maximum) or maximum <= 0 or not finite_number(points) or not 0 <= points <= maximum
            or incomplete or conflicts):
        return None
    warnings = [w for w in score["warnings"] if w != _SUBTOTAL_WARNING]
    warnings.append(f"{len(graded)} of {len(rows)} parts graded. Each unanswered part counts as zero in the provisional exam score.")
    return {**{key: value for key, value in score.items() if key != "items"}, "status": "complete",
            "percent": points / maximum * 100, "scoring_basis": "missing_answers_zero",
            "points_are_subtotal": False, "warnings": warnings}


def validate_inventory(inventory: object) -> list[dict]:
    """Validate expected questions independently of which answers were returned."""
    if not isinstance(inventory, list) or not inventory:
        raise HarnessError("Exam scoring requires a nonempty question inventory.")
    detached, questions, answers, groups = [], set(), set(), {}
    for item in inventory:
        if (not isinstance(item, dict) or not INVENTORY_FIELDS <= set(item)
                or set(item) - INVENTORY_FIELDS - {"solver_status", "point_group"}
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
        group = item.get("point_group")
        if "point_group" in item:
            if (not isinstance(group, dict) or set(group) != POINT_GROUP_FIELDS
                    or not valid_question_id(group["id"]) or type(group["supported"]) is not bool
                    or (group["max_points"] is not None and
                        (not finite_number(group["max_points"]) or group["max_points"] <= 0))):
                raise HarnessError("Invalid printed problem point group.")
            previous = groups.setdefault(group["id"], group)
            if previous != group:
                raise HarnessError("Conflicting printed problem point groups.")
        questions.add(item["question_id"])
        if item["answer_id"] is not None:
            answers.add(item["answer_id"])
        detached.append({**item, **({"point_group": dict(group)} if group is not None else {})})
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


def _weights(inventory, maxima):
    """Keep whole-problem totals without inventing missing child allocations.

    Point groups are frozen by the marking reader for new assessments. Legacy
    inventories keep their original equal-weight fallback so saved records still
    validate; newly prepared mixed allocations never silently become equal weights.
    """
    grouped = any("point_group" in item for item in inventory)
    has_points = any(value is not None for value in maxima) or any(
        item.get("point_group", {}).get("max_points") is not None for item in inventory)
    policy = ("provided_points" if (grouped and has_points) or all(value is not None for value in maxima)
              else "equal_weight")
    weights = maxima if policy == "provided_points" else [1.0] * len(inventory)
    if not grouped:
        return policy, weights, _sum(weights), False, 0, []
    groups = {}
    for index, item in enumerate(inventory):
        metadata = item.get("point_group")
        key = ("group", metadata["id"]) if metadata else ("question", item["question_id"])
        group = groups.setdefault(key, {"metadata": metadata, "indices": [], "problem": item["problem"]})
        group["indices"].append(index)
    totals, incomplete, conflicts, warnings = [], False, 0, []
    for group in groups.values():
        metadata = group["metadata"]
        values = [weights[index] for index in group["indices"]]
        allocated = _sum(value for value in values if value is not None)
        complete = all(value is not None for value in values)
        parent = metadata["max_points"] if metadata and policy == "provided_points" else None
        totals.append(parent if parent is not None else allocated if complete else None)
        if metadata and not metadata["supported"]:
            conflicts += 1
            warnings.append("Printed marking rules or point allocations for problem " + group["problem"]
                            + " cannot be applied reliably; the exam score is unavailable.")
        elif parent is not None and allocated > parent and not math.isclose(allocated, parent, rel_tol=1e-9, abs_tol=1e-9):
            conflicts += 1
            warnings.append("Subpart maxima exceed the printed total for problem " + group["problem"] + ".")
        elif not complete or (parent is not None and not math.isclose(allocated, parent, rel_tol=1e-9, abs_tol=1e-9)):
            incomplete = True
            warnings.append("Point allocations do not fully cover problem " + group["problem"]
                            + "; no exam percentage is available until its allocations are complete.")
    maximum = _sum(totals) if all(value is not None for value in totals) else None
    return policy, weights, maximum, incomplete, conflicts, warnings


def build_exam_score(inventory: list, results: list, *, grouped_scoring=None) -> dict:
    """Score automatically; review flags remain informational, never an approval gate.

    New point groups retain parent totals and incomplete allocations. Equal
    weighting is available when no official points are known. Legacy inventories
    retain their saved policy. Missing grading results and failures remain unscored.
    """
    inventory = validate_inventory(inventory)
    by_answer = _results_by_answer(results, inventory)
    maxima = [item["rubric_max_points"] if item["rubric_max_points"] is not None else item["max_points"]
              for item in inventory]
    policy, weights, maximum, allocations_incomplete, allocation_conflicts, allocation_warnings = _weights(inventory, maxima)
    items = []
    counts = dict(graded_count=0, missing_count=0, failed_count=0,
                  unassessable_count=0, pending_count=0, conflict_count=allocation_conflicts)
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
        elif weight is None:
            counts["pending_count"] += 1
            item["status"] = "points_unknown"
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
              "complete" if counts["graded_count"] == len(items) and not allocations_incomplete else "incomplete")
    points = (_sum(item["points"] for item in items if item["points"] is not None)
              if counts["graded_count"] and status != "unavailable" else None)
    if (any("point_group" in item for item in inventory)
            and points is not None and maximum is not None and points > maximum
            and math.isclose(points, maximum, rel_tol=1e-9, abs_tol=1e-9)):
        points = maximum  # Decimal point allocations can differ by float roundoff.
    warnings = list(allocation_warnings)
    if policy == "equal_weight":
        warnings.append("Official points are missing for some questions; all questions receive equal weight.")
    if estimated:
        warnings.append("Qualitative verdicts receive provisional credit: correct 100%, partially correct 50%, incorrect 0%.")
    if status == "unavailable":
        warnings.append("Printed points and rubric totals conflict; an exam score cannot be calculated.")
    elif status == "incomplete":
        warnings.append(_SUBTOTAL_WARNING)
    score = {"status": status, "label": "Provisional exam score", "policy": policy,
            "points": points, "max_points": maximum,
            "percent": (points / maximum) * 100 if status == "complete" else None,
            "total": len(items), **counts, "points_are_subtotal": status == "incomplete" and points is not None,
            "review_required": True, "warnings": warnings, "items": items}
    if grouped_scoring is not None:
        from .estimated_points import validate_grouped_scoring
        grouped = validate_grouped_scoring(grouped_scoring)
        score.update(label="Provisional score · estimated point allocation",
                     scoring_basis="grader_estimated",
                     estimated_group_count=len(grouped["groups"]),
                     grouped_parent_count=len(grouped["groups"]),
                     original_question_count=len(grouped["original_inventory"]),
                     estimated_total_count=sum(group["total_basis"] == "estimated"
                                               for group in grouped["groups"]))
        score["warnings"].append("Some parent questions use grader-estimated point allocations, not an official subpart rubric.")
        if score["estimated_total_count"]:
            score["warnings"].append("Some whole-question maxima are also grader estimates; the resulting exam percentage is not an official weighted score.")
    return score
