"""Three shared requests with independent majority decisions for each selected label."""

from __future__ import annotations

import time

from .evaluation import GRADING_SCOPE, _rubric_response
from .grading_contracts import (FAILURE_REASON, FAILURE_REVIEW_REASON, MAX_ITEMS, bounded_text,
                                grading_mode, validate_case, validate_result)
from .grading_diagnostics import GradingDiagnosticError, error_diagnostic
from .grading_pipeline import _BallotClient, _TrackedClient
from .grading_strategies import (COMMON_POLICY, _assessment, _assessment_result, _complete_json,
                                 _rubric_result)
from .grading_votes import aggregate_votes
from .storage import HarnessError


GROUP_SYSTEM = COMMON_POLICY + GRADING_SCOPE + """
The question_id entries in questions are the complete list of grading targets.
Read the candidate_answer in full. It may cover only part of the problem.
Grade each listed question_id independently, using only its own rubric and
reference material. Images apply to the labels listing their paths.
Locate relevant work anywhere in the response, even without explicit headings.
Allow shared reasoning when it actually supports the specific criterion or
conclusion. Never transfer credit from another part or invent missing answers.
Use only demonstrated work. Flag omitted listed parts with review_required=true and
explain what is missing in review_reason. Give zero for unsupported criteria
and 'incorrect' for a wholly omitted answer without a rubric. Flag ambiguous
attribution for review. Cite specific evidence from the response for each mark
or verdict. A model-generated reference is provisional.

Return only {"results":[...]} with exactly one object for each listed
question_id. Copy IDs exactly. Never combine parts or return overall totals.
For a part with a rubric, return exactly:
{"question_id":"id","scores":[{"criterion_id":"id","points":0,"reason":"evidence"}],
 "review_required":false,"review_reason":""}
Include every criterion of that part once. Each mark must be between zero and
that criterion's max_points. Flag unclear criteria or unreadable material.
For a part without a rubric, return exactly:
{"question_id":"id","verdict":"correct|partially_correct|incorrect|unassessable",
 "reason":"evidence","review_required":false,"review_reason":""}
Never assign numeric marks without a rubric. For unassessable, require review.
Whenever review_required is true, supply a specific nonempty review_reason.
"""


def _attachments(cases):
    """Deduplicate shared pages and enforce the ordinary combined request limits."""
    images = {}
    for field in ("images", "reference_images"):
        by_path = {}
        for case in cases:
            for image in case.get(field, []):
                if by_path.setdefault(image["path"], image) != image:
                    raise HarnessError("Conflicting image paths in grouped grading material.")
        images[field] = list(by_path.values())
    validate_case({**cases[0], **images})
    return images


def _payload(cases, references):
    data = {"candidate_answer": cases[0]["answer"], "questions": []}
    if all(case["context"] == cases[0]["context"] for case in cases):
        data["context"] = cases[0]["context"]
    for case in cases:
        key = case["question_id"]
        question = {"question_id": key, "question": case["question"], "rubric": case["rubric"],
                    "reference_solution": references[key][0],
                    "reference_origin": "model_generated" if grading_mode(case) == "reference_free"
                                        else "user_supplied"}
        if "context" not in data:
            question["context"] = case["context"]
        for field in ("images", "reference_images"):
            if case.get(field):
                question[field] = [image["path"] for image in case[field]]
        data["questions"].append(question)
    return data


def _results(response, by_id):
    """Validate the complete vote before accepting any scores or closing a stream."""
    if (not isinstance(response, dict) or set(response) != {"results"}
            or not isinstance(response["results"], list) or len(response["results"]) != len(by_id)):
        raise GradingDiagnosticError("invalid_fields")
    results = {}
    for row in response["results"]:
        if not isinstance(row, dict):
            raise GradingDiagnosticError("invalid_fields")
        item = dict(row)
        key = item.pop("question_id", None)
        if not isinstance(key, str) or key not in by_id or key in results:
            raise GradingDiagnosticError("invalid_fields")
        rubric = by_id[key]["rubric"]
        if rubric:
            scores = _rubric_response(item, rubric)
            item["scores"] = [scores[criterion["id"]] for criterion in rubric]
            item["points"] = sum(score["points"] for score in item["scores"])
            item["max_points"] = sum(criterion["max_points"] for criterion in rubric)
        else:
            _assessment(item)
        results[key] = item
    return results


def _vote(pipeline, index, by_id, references, data, attachments):
    tracked = _TrackedClient(_BallotClient(pipeline.client, index))
    started = time.monotonic()
    error = None
    try:
        response = _complete_json(tracked, GROUP_SYSTEM, data, pipeline.budget,
                                  validate=lambda obj: _results(obj, by_id), **attachments)
        scores = _results(response, by_id)
    except Exception as exc:
        error = error_diagnostic(exc)
    elapsed = round(time.monotonic() - started, 4)
    ballots = {}
    for key, case in by_id.items():
        mode = grading_mode(case)
        ballot = {"question_id": key, "mode": mode, "points": None, "max_points": None, "scores": [],
                  "review_required": True, "reference_solution": references[key][0],
                  "reference_reused": mode == "reference_free", "api_calls": tracked.api_calls,
                  "usage": tracked.usage, "latency_seconds": elapsed}
        if error is not None:
            ballot.update(status="failed", verdict="unassessable", reason=FAILURE_REASON,
                          review_reason=FAILURE_REVIEW_REASON, error=error)
        elif mode == "rubric":
            _rubric_result(scores[key], ballot)
        else:
            _assessment_result(scores[key], ballot)
        ballots[key] = ballot
    return ballots


def grade_group(pipeline, cases, generated_references=None):
    if not isinstance(cases, list) or not 1 <= len(cases) <= MAX_ITEMS:
        raise HarnessError("A grading group must contain between 1 and 500 labels.")
    cases = [validate_case(case) for case in cases]
    by_id = {case["question_id"]: case for case in cases}
    if len(by_id) != len(cases) or any(case["answer"] != cases[0]["answer"] for case in cases):
        raise HarnessError("Grouped grading requires unique labels and one shared candidate answer.")
    saved = {} if generated_references is None else generated_references
    if not isinstance(saved, dict) or any(
            key not in by_id or grading_mode(by_id[key]) != "reference_free" or not bounded_text(value)
            for key, value in saved.items()):
        raise HarnessError("Invalid resumed references for grouped grading.")
    attachments = _attachments(cases)
    references = {key: pipeline._prepare_reference(case, saved.get(key)) for key, case in by_id.items()}
    # An unavailable blind reference must never turn into a zero or prevent
    # independent grading of other labels with usable material.
    active = {key: case for key, case in by_id.items()
              if references[key][1]["status"] not in {"failed", "unassessable"}}
    votes = []
    if active:
        targets = list(active.values())
        if len(active) != len(cases):
            attachments = _attachments(targets)
        data = _payload(targets, references)
        votes = pipeline._votes(lambda index: _vote(pipeline, index, active, references, data, attachments))
    results = []
    for key, case in by_id.items():
        reference, metadata = references[key]
        ballots = [vote[key] for vote in votes] if key in active else []
        result = aggregate_votes(case, ballots, metadata, reference, key in saved,
                                 group_question_ids=list(active) if ballots else None)
        if ballots:
            result["voting"]["concurrency"] = pipeline.vote_concurrency
        results.append(validate_result(result, case))
    return results
