"""Pure majority aggregation; individual assessments remain available for audit."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy

from .grading_contracts import (FAILURE_REASON, FAILURE_REVIEW_REASON, RESULT_FIELDS,
                                MAX_ITEMS, bounded_text, grading_mode, valid_question_id)
from .grading_diagnostics import error_diagnostic, validate_diagnostic
from .storage import HarnessError, finite_number


VOTING_POLICY = "majority-3-v1"
VOTING_FIELDS = {"policy", "total", "agreement_count", "winner", "ballots", "reference_generation"}
REFERENCE_FIELDS = {"status", "reason", "usage", "api_calls", "latency_seconds"}
SUBSTANTIVE = {"correct", "partially_correct", "incorrect"}


def aggregate_votes(case: dict, ballots: list[dict], reference_generation: dict,
                    reference_solution: str, reference_reused: bool, *,
                    group_question_ids: list[str] | None = None) -> dict:
    """Deterministically combine already validated inputs, without any model call.

    Two matching substantive verdicts are required. With two agreeing rubric
    ballots, use the mean of their criterion marks. With three, use the actual
    ballot with the median total (stable vote order breaks ties). This preserves
    a complete mark allocation consistent with the majority verdict.
    Failures and unassessable responses are abstentions, never incorrect votes.
    """
    mode = grading_mode(case)
    counts = Counter(ballot["verdict"] for ballot in ballots
                     if ballot["status"] != "failed" and ballot["verdict"] in SUBSTANTIVE)
    agreement = max(counts.values(), default=0)
    winner = next((verdict for verdict, count in counts.items() if count >= 2), None)
    # Ballots report the full shared request for audit. Charge its usage,
    # latency and calls once at result level, to the first voting label.
    charged = group_question_ids is None or group_question_ids[0] == case["question_id"]
    attempts = [reference_generation, *(ballots if charged else [])]
    usage = {key: (None if any(item["usage"][key] is None for item in attempts)
                   else sum(item["usage"][key] for item in attempts))
             for key in ("input_tokens", "output_tokens")}
    result = {"question_id": case["question_id"], "mode": mode, "status": "needs_review",
              "points": None, "max_points": None, "scores": [],
              "verdict": winner or "unassessable", "review_required": True,
              "reason": "No two substantive verdicts agree; no grade was assigned.",
              "review_reason": "Provisional majority assessment; human review is available.",
              "reference_solution": reference_solution, "reference_reused": reference_reused,
              "usage": usage, "api_calls": sum(item["api_calls"] for item in attempts),
              "latency_seconds": round(sum(item["latency_seconds"] for item in attempts), 4),
              "voting": {"policy": VOTING_POLICY, "total": 3,
                         "agreement_count": agreement, "winner": winner,
                         "ballots": deepcopy(ballots),
                         "reference_generation": deepcopy(reference_generation)}}
    if reference_generation["status"] == "failed" or (ballots and all(
            ballot["status"] == "failed" for ballot in ballots)):
        result.update(status="failed", reason=FAILURE_REASON, review_reason=FAILURE_REVIEW_REASON)
        if reference_generation["status"] == "failed":
            if "error" in reference_generation:
                result["error"] = validate_diagnostic(reference_generation["error"])
        elif any("error" in ballot for ballot in ballots):
            errors = [ballot.get("error") for ballot in ballots]
            result["error"] = (validate_diagnostic(errors[0]) if all(error == errors[0] for error in errors)
                               else error_diagnostic())
    elif reference_generation["status"] == "unassessable":
        result.update(reason="No reliable independent reference could be generated; no votes were requested.")
    elif winner:
        agreeing = [ballot for ballot in ballots
                    if ballot["status"] != "failed" and ballot["verdict"] == winner]
        result["reason"] = f"{agreement} of 3 independent assessments agree: {winner}."
        if mode != "reference_free" and agreement == 3 and all(
                ballot["status"] == "graded" for ballot in ballots):
            result["status"] = "graded"
        if mode == "rubric":
            by_id = [{score["criterion_id"]: score for score in ballot["scores"]}
                     for ballot in agreeing]
            if len(agreeing) == 2:
                marks = {criterion["id"]: sum(scores[criterion["id"]]["points"] for scores in by_id) / 2
                         for criterion in case["rubric"]}
                policy = "Mean criterion marks from the two ballots agreeing with the majority verdict."
            else:
                representative = sorted(agreeing, key=lambda ballot: ballot["points"])[1]
                marks = {score["criterion_id"]: score["points"] for score in representative["scores"]}
                policy = "Marks from the agreeing ballot with the median total; vote order breaks ties."
            result["scores"] = [{"criterion_id": criterion["id"],
                                 "points": marks[criterion["id"]], "reason": policy}
                                for criterion in case["rubric"]]
            result["points"] = sum(score["points"] for score in result["scores"])
            result["max_points"] = sum(criterion["max_points"] for criterion in case["rubric"])
            result["reason"] += " " + policy
        if mode == "reference_free":
            result["review_reason"] = "The shared model-generated reference is provisional; human review is available."
    if group_question_ids is not None:
        result["voting"]["group_question_ids"] = list(group_question_ids)
        flags = dict.fromkeys(ballot["review_reason"] for ballot in ballots
                              if ballot["status"] == "needs_review")
        if flags:
            result["review_reason"] += " " + " ".join(flags)
    return result


def validate_voting_result(result: dict, case: dict) -> dict:
    """Recompute saved aggregates from full, individually validated ballots."""
    from .grading_contracts import validate_result

    if (not RESULT_FIELDS | {"voting"} <= set(result)
            or set(result) - RESULT_FIELDS - {"voting", "error"}):
        raise HarnessError("Invalid majority grading result.")
    if "error" in result:
        if result["status"] != "failed":
            raise HarnessError("Only failed assessments may contain an error diagnostic.")
        validate_diagnostic(result["error"])
    voting = result["voting"]
    if (not isinstance(voting, dict) or not VOTING_FIELDS <= set(voting)
            or set(voting) - VOTING_FIELDS - {"concurrency", "group_question_ids"}
            or voting["policy"] != VOTING_POLICY or type(voting["total"]) is not int
            or voting["total"] != 3 or type(voting["agreement_count"]) is not int
            or not 0 <= voting["agreement_count"] <= 3
            or (voting["winner"] is not None and
                (not isinstance(voting["winner"], str) or voting["winner"] not in SUBSTANTIVE))
            or not isinstance(voting["ballots"], list)
            or len(voting["ballots"]) not in {0, 3}
            or not bounded_text(result["reference_solution"], None, empty=True)
            or type(result["reference_reused"]) is not bool):
        raise HarnessError("Invalid majority voting metadata.")
    if "concurrency" in voting and (type(voting["concurrency"]) is not int
            or not 1 <= voting["concurrency"] <= 3 or len(voting["ballots"]) != 3):
        raise HarnessError("Invalid saved vote concurrency.")
    group = voting.get("group_question_ids")
    if "group_question_ids" in voting and (
            not isinstance(group, list) or not 1 <= len(group) <= MAX_ITEMS
            or not all(valid_question_id(key) for key in group) or len(set(group)) != len(group)
            or case["question_id"] not in group or len(voting["ballots"]) != 3):
        raise HarnessError("Invalid shared grading request identities.")
    reference = voting["reference_generation"]
    if (not isinstance(reference, dict) or not REFERENCE_FIELDS <= set(reference)
            or set(reference) - REFERENCE_FIELDS - {"error"}
            or not isinstance(reference["status"], str)
            or reference["status"] not in {"not_needed", "generated", "reused", "unassessable", "failed"}
            or not bounded_text(reference["reason"], None)
            or type(reference["api_calls"]) is not int or reference["api_calls"] not in {0, 1}
            or not finite_number(reference["latency_seconds"]) or reference["latency_seconds"] < 0
            or not isinstance(reference["usage"], dict)
            or set(reference["usage"]) != {"input_tokens", "output_tokens"}
            or any(value is not None and (type(value) is not int or not 0 <= value <= 2**63 - 1)
                   for value in reference["usage"].values())):
        raise HarnessError("Invalid reference generation metadata.")
    reference = {**reference, "usage": dict(reference["usage"])}
    if "error" in reference:
        if reference["status"] != "failed":
            raise HarnessError("Only failed reference generation may contain an error diagnostic.")
        reference["error"] = validate_diagnostic(reference["error"])
    mode = grading_mode(case)
    if mode != "reference_free":
        if (reference["status"] != "not_needed" or result["reference_reused"]
                or result["reference_solution"] != case["reference_solution"]):
            raise HarnessError("Unexpected generated reference for a supplied-material assessment.")
    elif (reference["status"] == "not_needed"
          or result["reference_reused"] != (reference["status"] == "reused")
          or (reference["status"] in {"generated", "reused"} and not result["reference_solution"].strip())
          or (reference["status"] == "failed" and result["reference_solution"])):
        raise HarnessError("Invalid shared reference for majority assessment.")
    if reference["status"] in {"not_needed", "reused"}:
        if (reference["api_calls"] != 0 or reference["latency_seconds"] != 0
                or reference["usage"] != {"input_tokens": 0, "output_tokens": 0}):
            raise HarnessError("Reused or unnecessary references must not claim a model request.")
    elif reference["api_calls"] != 1:
        raise HarnessError("Reference generation must record exactly one request.")
    if reference["status"] == "failed" and reference["reason"] != FAILURE_REASON:
        raise HarnessError("A failed reference must retain a safe error.")
    expected_count = 0 if reference["status"] in {"failed", "unassessable"} else 3
    if len(voting["ballots"]) != expected_count:
        raise HarnessError("Majority assessment requires three independent ballots.")
    ballots = []
    for ballot in voting["ballots"]:
        if not isinstance(ballot, dict) or "voting" in ballot:
            raise HarnessError("Nested voting results are not individual ballots.")
        ballot = validate_result(ballot, case)
        if (ballot["api_calls"] != 1 or ballot["reference_solution"] != result["reference_solution"]
                or ballot["reference_reused"] != (mode == "reference_free")):
            raise HarnessError("Each ballot must assess the same frozen material exactly once.")
        if mode == "rubric" and ballot["status"] != "failed" and ballot["verdict"] in SUBSTANTIVE:
            verdict = ("correct" if ballot["points"] == ballot["max_points"] else
                       "incorrect" if ballot["points"] == 0 else "partially_correct")
            if ballot["verdict"] != verdict:
                raise HarnessError("Rubric ballot verdict does not match its marks.")
        ballots.append(ballot)
    expected = aggregate_votes(case, ballots, reference, result["reference_solution"], result["reference_reused"],
                               group_question_ids=group)
    if "concurrency" in voting:
        expected["voting"]["concurrency"] = voting["concurrency"]
    if (type(result["api_calls"]) is not int or result["review_required"] is not True
            or not finite_number(result["latency_seconds"])
            or any(value is not None and not finite_number(value)
                   for value in (result["points"], result["max_points"]))
            or not isinstance(result["scores"], list)
            or any(not isinstance(item, dict) or not finite_number(item.get("points"))
                   for item in result["scores"])
            or not isinstance(result["usage"], dict)
            or any(value is not None and type(value) is not int for value in result["usage"].values())
            or result != expected):
        raise HarnessError("Majority result does not match its recorded ballots.")
    return expected
