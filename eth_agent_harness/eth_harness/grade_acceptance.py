"""Accept a saved grader's combined exam score without changing its assessment.

The assessment owns automatic scoring; the exam store owns revisioned final
marks. This boundary translates the canonical score into ordinary grading items.
It neither invokes a model nor reads original exam or solution documents.
"""
from __future__ import annotations

import hashlib

from .exam_scoring import build_exam_score
from .storage import HarnessError, finite_number


def _missing_id(question_id: str, used: set[str]) -> str:
    """Retain canonical IDs where possible without taking another answer's ID."""
    if question_id not in used:
        return question_id
    stem = "missing_" + hashlib.sha256(question_id.encode("utf-8")).hexdigest()[:32]
    candidate, suffix = stem, 1
    while candidate in used:
        candidate = stem + "_" + str(suffix)
        suffix += 1
    return candidate


def accept_grader_score(exam_store, assessment_store, *, run_id: str,
                       assessment_id: str, revision: int) -> dict:
    """Finalize all weighted marks from one complete, non-test assessment.

    Review warnings and equal weighting remain visible through provenance, but
    do not prevent the user's explicit acceptance of a complete automatic score.
    The store checks the expected revision atomically when saving these marks.
    """
    if type(revision) is not int or revision < 0:
        raise HarnessError("Provide the current grading revision before accepting a score.")
    run = exam_store.run(run_id)
    assessment = assessment_store.get(assessment_id)
    if (assessment["run_id"] != run_id or assessment["exam_id"] != run["exam_id"]
            or assessment["exam_sha256"] != run["exam_sha256"]):
        raise HarnessError("Select an assessment for this exact saved exam run.")
    if assessment.get("kind", "grading") != "grading":
        raise HarnessError("Custom-answer grading tests cannot become the finalized exam score.")
    if run["status"] == "running" or assessment["status"] != "complete":
        raise HarnessError("Wait for a complete assessment before accepting its exam score.")
    if "grading_context" not in assessment or "exam_score" not in assessment:
        raise HarnessError("This assessment has no combined exam score. Start a new assessment.")
    score = build_exam_score(assessment["grading_context"]["inventory"], assessment["results"])
    if (score["status"] != "complete" or not finite_number(score["points"])
            or not finite_number(score["max_points"]) or score["max_points"] <= 0
            or not finite_number(score["percent"])):
        raise HarnessError("Only a complete, numeric exam score can be accepted.")
    answers = {answer["id"]: answer for answer in run["answers"]}
    scored_answers = {item["answer_id"] for item in score["items"] if item["answer_id"] is not None}
    if scored_answers != set(answers):
        raise HarnessError("The assessment must cover every saved solver answer before finalizing.")
    previous = {item["id"]: item for item in run["grading"]["items"]}
    used = set(answers)
    items = []
    for item in score["items"]:
        identifier = item["answer_id"]
        if identifier is None:
            identifier = _missing_id(item["question_id"], used)
            labels = item
            used.add(identifier)
        else:
            labels = answers[identifier]
        items.append({"id": identifier, "problem": labels["problem"],
                      "subproblem": labels["subproblem"], "points": item["points"],
                      "max_points": item["max_points"],
                      "notes": previous.get(identifier, {}).get("notes", "")})
    source = {"kind": "model_assessment", "assessment_id": assessment_id,
              "model": assessment["model"], "policy": score["policy"],
              "provisional": True}
    return exam_store.save_grades(run_id, {"revision": revision, "finalized": True,
                                          "items": items}, source=source)
