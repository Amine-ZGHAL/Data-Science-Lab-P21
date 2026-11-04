"""Pure structured-exam import and grading adapters; no files or API access."""

from __future__ import annotations

import re

from .grading_adapters import StructuredAnswerAdapter, build_cases
from .grading_contracts import (MAX_ITEMS, bounded_text,
                                valid_question_id, validate_materials, validate_rubric)
from .storage import HarnessError, finite_number
from .image_assets import image_paths, validate_image_snapshots


EXAM_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\Z")
BASE_FIELDS = {"schema_version", "exam_id", "review_required", "warnings"}
QUESTION_FIELDS = {"question_id", "problem", "subproblem", "question", "context",
                   "choices", "source_pages", "max_points"}


def _header(document, fields, exam_id=None):
    if (not isinstance(document, dict) or set(document) != BASE_FIELDS | fields
            or type(document["schema_version"]) is not int or document["schema_version"] != 1
            or not isinstance(document["exam_id"], str) or not EXAM_ID.fullmatch(document["exam_id"])
            or (exam_id is not None and document["exam_id"] != exam_id)
            or type(document["review_required"]) is not bool
            or not isinstance(document["warnings"], list) or len(document["warnings"]) > 200
            or any(not bounded_text(warning) for warning in document["warnings"])):
        raise HarnessError("Invalid structured document or mismatched exam ID.")
    return {"schema_version": 1, "exam_id": document["exam_id"],
            "review_required": document["review_required"], "warnings": list(document["warnings"])}


def _label(value, *, empty=False):
    return (bounded_text(value, 80, empty=empty)
            and not any(ord(char) < 32 or ord(char) == 127 for char in value))


def _pages(pages):
    if (not isinstance(pages, list) or len(pages) > 1000
            or any(type(page) is not int or not 1 <= page <= 999999 for page in pages)
            or len(set(pages)) != len(pages)):
        raise HarnessError("Invalid structured source page numbers.")
    return sorted(pages)


def _question_text(question):
    text = question["question"]
    if question["choices"]:
        text += "\n\nChoices:\n" + "\n".join(
            choice["label"] + ". " + choice["text"] for choice in question["choices"])
    return text


def validate_questions(document: object) -> dict:
    """Validate the extractor's question-only schema and return detached data."""
    base = _header(document, {"context", "questions"})
    items = document["questions"]
    if (not bounded_text(document["context"], empty=True)
            or not isinstance(items, list) or not 1 <= len(items) <= MAX_ITEMS):
        raise HarnessError("A structured exam needs shared context and 1 to 500 questions.")
    questions, seen = [], set()
    for item in items:
        if (not isinstance(item, dict) or not QUESTION_FIELDS <= set(item) or set(item) - QUESTION_FIELDS - {"images"}
                or not valid_question_id(item["question_id"]) or item["question_id"] in seen
                or not _label(item["problem"]) or not _label(item["subproblem"], empty=True)
                or not bounded_text(item["question"]) or not bounded_text(item["context"], empty=True)
                or (item["max_points"] is not None
                    and (not finite_number(item["max_points"]) or item["max_points"] <= 0))
                or not isinstance(item["choices"], list) or len(item["choices"]) > 100):
            raise HarnessError("Invalid or duplicate structured question.")
        labels, choices = set(), []
        for choice in item["choices"]:
            if (not isinstance(choice, dict) or set(choice) != {"label", "text"}
                    or not _label(choice["label"]) or "," in choice["label"]
                    or choice["label"].strip() in labels or not bounded_text(choice["text"])):
                raise HarnessError("Invalid or duplicate structured answer choice.")
            labels.add(choice["label"].strip())
            choices.append({"label": choice["label"].strip(), "text": choice["text"]})
        normalized = {**item, "choices": choices, "source_pages": _pages(item["source_pages"])}
        if "images" in item:
            normalized["images"] = image_paths(item["images"])
        _question_text(normalized)
        seen.add(item["question_id"])
        questions.append(normalized)
    return {**base, "context": document["context"], "questions": questions}


def _reference_text(solution):
    text = solution["solution"]
    if solution["selected_option"] is not None:
        text += "\n\nSelected option: " + solution["selected_option"]
    return text


def validate_documents(questions: object, solutions: object = None, rubric: object = None) -> dict:
    """Match optional official references to canonical question IDs.

    review_required is informational; it never prevents grading. No criteria or
    reference answers are inferred when a supporting document is absent.
    """
    questions = validate_questions(questions)
    inventory = {item["question_id"]: item for item in questions["questions"]}
    normalized_solutions = normalized_rubric = None
    if solutions is not None:
        base = _header(solutions, {"solutions"}, questions["exam_id"])
        items = solutions["solutions"]
        if not isinstance(items, list) or len(items) > len(inventory):
            raise HarnessError("Invalid structured solutions list.")
        entries, seen = [], set()
        for item in items:
            if (not isinstance(item, dict)
                    or set(item) != {"question_id", "solution", "selected_option", "source_pages"}
                    or not isinstance(item["question_id"], str) or item["question_id"] not in inventory
                    or item["question_id"] in seen or not bounded_text(item["solution"], None)
                    or (item["selected_option"] is not None
                        and not bounded_text(item["selected_option"], 100))):
                raise HarnessError("Invalid, unknown or duplicate structured solution.")
            selected = item["selected_option"]
            if selected is not None:
                labels = {choice["label"] for choice in inventory[item["question_id"]]["choices"]}
                selected_labels = [part.strip() for part in selected.split(",")]
                if not set(selected_labels) <= labels or len(set(selected_labels)) != len(selected_labels):
                    raise HarnessError("A structured solution selects an unknown or duplicate choice.")
            normalized = {**item, "source_pages": _pages(item["source_pages"])}
            _reference_text(normalized)
            seen.add(item["question_id"])
            entries.append(normalized)
        normalized_solutions = {**base, "solutions": entries}
    if rubric is not None:
        base = _header(rubric, {"rubrics"}, questions["exam_id"])
        items = rubric["rubrics"]
        if not isinstance(items, list) or len(items) > len(inventory):
            raise HarnessError("Invalid structured rubrics list.")
        entries, seen = [], set()
        for item in items:
            if (not isinstance(item, dict) or set(item) != {"question_id", "criteria", "source", "source_pages"}
                    or not isinstance(item["question_id"], str) or item["question_id"] not in inventory
                    or item["question_id"] in seen or item["source"] not in ("solutions", "rubric")):
                raise HarnessError("Invalid, unknown or duplicate structured rubric.")
            criteria = validate_rubric(item["criteria"])
            if not criteria:
                raise HarnessError("A structured rubric entry needs at least one criterion.")
            entries.append({**item, "criteria": criteria, "source_pages": _pages(item["source_pages"])})
            seen.add(item["question_id"])
        normalized_rubric = {**base, "rubrics": entries}
    return {"questions": questions, "solutions": normalized_solutions, "rubric": normalized_rubric}


def render_questions(document: object) -> str:
    """Render solver input using only questions, choices, IDs and shared context."""
    document = validate_questions(document)
    parts = ["# Exam " + document["exam_id"]]
    if document["context"].strip():
        parts.append(document["context"])
    for question in document["questions"]:
        label = "Problem " + question["problem"]
        if question["subproblem"].strip():
            label += ", subproblem " + question["subproblem"]
        parts.extend(["## " + label, "Question ID: " + question["question_id"]])
        if question["context"].strip():
            parts.append(question["context"])
        parts.append(_question_text(question))
        if question.get("images"):
            parts.append("Question diagrams:\n" + "\n".join(question["images"]))
    return "\n\n".join(parts) + "\n"


def _labels(item):
    return item["problem"].strip(), item["subproblem"].strip()


def _match_answers(run, questions):
    StructuredAnswerAdapter().adapt(run)  # Existing solver shape/status validation.
    by_id = {question["question_id"]: question for question in questions["questions"]}
    by_label = {}
    for question in questions["questions"]:
        by_label.setdefault(_labels(question), []).append(question)
    matched, used = {}, set()
    for answer in run["answers"]:
        exact = by_id.get(answer["id"])
        labels = _labels(answer)
        if exact is not None:
            if _labels(exact) != labels:
                raise HarnessError("A solver answer ID conflicts with its structured problem labels.")
            question = exact
        else:
            candidates = by_label.get(labels, [])
            if len(candidates) != 1:
                raise HarnessError("A solver answer has unknown or ambiguous structured problem labels.")
            question = candidates[0]
        if question["question_id"] in used:
            raise HarnessError("Multiple solver answers map to the same structured question.")
        used.add(question["question_id"])
        matched[answer["id"]] = question
    return matched


class StructuredQuestionAdapter:
    """Use canonical question context while accepting explicit user overrides."""

    def __init__(self, questions: dict, mapping: dict):
        self.questions, self.mapping = questions, mapping

    def adapt(self, source, answer, material):
        question = self.mapping[answer["question_id"]]
        text = material["question"] if material["question"].strip() else _question_text(question)
        context = "\n\n".join(part for part in (self.questions["context"], question["context"]) if part.strip())
        result = {"question": text, "context": context}
        images = source.get("question_images", {}).get(answer["question_id"], [])
        if question.get("images") and not images:
            raise HarnessError("This run has no saved pixels for a linked question diagram. Start a new baseline run before grading it with this bundle.")
        if images:
            result["images"] = validate_image_snapshots(images)
        batch_id = source.get("pdf_answer_batches", {}).get(answer["question_id"])
        reference_images = source.get("pdf_solution_images", {}).get(batch_id, [])
        if reference_images:
            result["reference_images"] = validate_image_snapshots(reference_images)
        return result


def build_structured_cases(run: dict, materials: list[dict], questions: dict) -> list[dict]:
    """Build grading cases without unrelated exam questions or any run metadata."""
    questions = validate_questions(questions)
    mapping = _match_answers(run, questions)
    return build_cases(run, materials, question_adapter=StructuredQuestionAdapter(questions, mapping))


def prepare_grading(run: dict, bundle: dict) -> dict:
    """Align saved answers with canonical references and retain missing questions."""
    if not isinstance(bundle, dict) or "questions" not in bundle or set(bundle) - {"questions", "solutions", "rubric"}:
        raise HarnessError("Provide structured questions and optional solution/rubric documents.")
    bundle = validate_documents(bundle["questions"], bundle.get("solutions"), bundle.get("rubric"))
    questions = bundle["questions"]
    mapping = _match_answers(run, questions)
    answer_ids = {question["question_id"]: answer_id for answer_id, question in mapping.items()}
    solutions = {item["question_id"]: item for item in (bundle["solutions"] or {}).get("solutions", [])}
    rubrics = {item["question_id"]: item for item in (bundle["rubric"] or {}).get("rubrics", [])}
    materials, inventory, warnings = [], [], []
    solver_results = ({item["question_id"]: item for item in run.get("question_results", [])}
                      if run.get("execution_mode") == "per_question" else None)
    for document in bundle.values():
        if document is not None:
            warnings.extend(document["warnings"])
    for question in questions["questions"]:
        identifier = question["question_id"]
        answer_id = answer_ids.get(identifier)
        criteria = rubrics[identifier]["criteria"] if identifier in rubrics else []
        inventory.append({"question_id": identifier, "answer_id": answer_id,
                          "problem": question["problem"], "subproblem": question["subproblem"],
                          "max_points": question["max_points"],
                          "rubric_max_points": sum(item["max_points"] for item in criteria) if criteria else None})
        if run.get("source_mode") == "pdf_pages":
            inventory[-1]["solver_status"] = run["pdf_question_statuses"].get(identifier, "pending")
        elif run.get("execution_mode") in {"markdown_questions", "markdown_subquestions"}:
            status_id = answer_id or identifier
            statuses = run["markdown_question_statuses"]
            if status_id not in statuses:
                candidates = [item for item in (run.get("solver_questions") or {}).get("questions", [])
                              if _labels(item) == _labels(question)]
                if len(candidates) == 1:
                    status_id = candidates[0]["question_id"]
            inventory[-1]["solver_status"] = statuses.get(status_id, "pending")
        elif solver_results is not None:
            solved = solver_results.get(answer_id or identifier)
            if solved is not None and _labels(solved) != _labels(question):
                solved = None
            if solved is None:
                candidates = [item for item in solver_results.values() if _labels(item) == _labels(question)]
                solved = candidates[0] if len(candidates) == 1 else None
            inventory[-1]["solver_status"] = solved["status"] if solved else "pending"
        if answer_id is not None:
            batch_id = run.get("pdf_answer_batches", {}).get(answer_id)
            has_solution_pages = bool(run.get("pdf_solution_images", {}).get(batch_id))
            materials.append({"answer_id": answer_id, "question": _question_text(question),
                              "rubric": criteria,
                              "reference_solution": (_reference_text(solutions[identifier]) if identifier in solutions else
                                                     "Use the attached official solution PDF pages for this problem; compare only the indicated subpart." if has_solution_pages else "")})
    materials = validate_materials(materials)
    missing = sum(item["answer_id"] is None for item in inventory)
    if missing:
        warnings.append(f"{missing} structured question(s) have no solver answer.")
    return {"materials": materials, "cases": build_structured_cases(run, materials, questions),
            "inventory": inventory, "warnings": list(dict.fromkeys(warnings))}
