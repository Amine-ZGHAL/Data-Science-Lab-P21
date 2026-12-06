"""Boundary adapters from saved exam runs to the grading domain.

Only this module knows the current exam/solver representation. A future parser
can implement either protocol without changing grading strategies or prompts.
"""

from __future__ import annotations

from typing import Protocol

from .grading_contracts import (MAX_ITEMS, bounded_text,
                                validate_case, validate_materials, valid_question_id)
from .storage import HarnessError


class AnswerAdapter(Protocol):
    def adapt(self, source: object) -> list[dict]:
        """Return {question_id, label, answer:{text, selected_option}} entries."""
        ...


class QuestionAdapter(Protocol):
    def adapt(self, source: object, answer: dict, material: dict) -> dict:
        """Return {question, context, images?, reference_images?} for one answer."""
        ...


class StructuredAnswerAdapter:
    """Adapt the current solver's structured answers without copying metadata."""

    def adapt(self, source: object) -> list[dict]:
        if (not isinstance(source, dict) or not isinstance(source.get("status"), str)
                or source["status"] not in {"ok", "truncated"}):
            raise HarnessError("This solver run has no usable structured answers to grade.")
        answers = source.get("answers")
        if not isinstance(answers, list) or not 1 <= len(answers) <= MAX_ITEMS:
            raise HarnessError("This solver run has no usable structured answers to grade.")
        adapted, seen = [], set()
        for item in answers:
            if (not isinstance(item, dict)
                    or set(item) != {"id", "problem", "subproblem", "answer", "selected_option"}
                    or not valid_question_id(item["id"]) or item["id"] in seen
                    or not bounded_text(item["problem"], 80)
                    or not bounded_text(item["subproblem"], 80, empty=True)
                    or not bounded_text(item["answer"], None)
                    or (item["selected_option"] is not None
                        and not bounded_text(item["selected_option"], 100))):
                raise HarnessError("Invalid or duplicate structured answer.")
            seen.add(item["id"])
            label = "Problem " + item["problem"]
            if item["subproblem"].strip():
                label += ", subproblem " + item["subproblem"]
            adapted.append({"question_id": item["id"], "label": label,
                            "answer": {"text": item["answer"],
                                       "selected_option": item["selected_option"]}})
        return adapted


class ExamQuestionAdapter:
    """Use explicit question text, or locate its label in saved exam context.

    This deliberately does not pretend a model-derived label is a verified
    question inventory. An ambiguous/missing question must be flagged by the
    grading strategy; absent solver answers are never silently added as zeros.
    """

    def adapt(self, source: object, answer: dict, material: dict) -> dict:
        context = source.get("exam_markdown") if isinstance(source, dict) else None
        if not bounded_text(context):
            raise HarnessError("The saved exam context is missing or invalid.")
        question = material["question"]
        if not question.strip():
            question = ("Assess only the question labelled " + answer["label"]
                        + " (answer ID " + answer["question_id"] + ") in the exam context. "
                        "If that question cannot be identified unambiguously, report it as unassessable.")
        return {"question": question, "context": context}


def build_cases(run: object, materials: object, *, answer_adapter: AnswerAdapter | None = None,
                question_adapter: QuestionAdapter | None = None) -> list[dict]:
    """Assemble selected cases via adapters, then validate the shared contract."""
    selected = validate_materials(materials)
    answers = (answer_adapter or StructuredAnswerAdapter()).adapt(run)
    if not isinstance(answers, list) or not 1 <= len(answers) <= MAX_ITEMS:
        raise HarnessError("Answer adapter returned an invalid inventory.")
    inventory = {}
    for item in answers:
        if (not isinstance(item, dict) or set(item) != {"question_id", "label", "answer"}
                or not valid_question_id(item["question_id"])
                or item["question_id"] in inventory or not bounded_text(item["label"], 200)):
            raise HarnessError("Answer adapter returned invalid or duplicate identities.")
        inventory[item["question_id"]] = item
    adapter = question_adapter or ExamQuestionAdapter()
    cases = []
    for material in selected:
        answer = inventory.get(material["answer_id"])
        if answer is None:
            raise HarnessError("Grading material refers to an unknown answer.")
        question = adapter.adapt(run, answer, material)
        if (not isinstance(question, dict) or not {"question", "context"} <= set(question)
                or set(question) - {"question", "context", "images", "reference_images"}):
            raise HarnessError("Question adapter returned an invalid question.")
        cases.append(validate_case({"question_id": answer["question_id"], **question,
                                    "answer": answer["answer"], "rubric": material["rubric"],
                                    "reference_solution": material["reference_solution"]}))
    return cases


def apply_test_answers(cases: list[dict], answers: object) -> list[dict]:
    """Replace candidate answers in detached cases for an explicit grader test.

    Every selected case needs a complete replacement, including its MCQ choice.
    This prevents a stale correct choice from accompanying deliberately wrong
    worked text. The saved solver run and supporting materials are untouched.
    """
    normalized = [validate_case(case) for case in cases]
    if not isinstance(answers, list) or len(answers) != len(normalized):
        raise HarnessError("Provide one custom test answer for each selected question.")
    replacements = {}
    expected = {case["question_id"] for case in normalized}
    for answer in answers:
        if (not isinstance(answer, dict) or set(answer) != {"answer_id", "text", "selected_option"}
                or not valid_question_id(answer["answer_id"])
                or answer["answer_id"] not in expected or answer["answer_id"] in replacements):
            raise HarnessError("Custom test answers must match the selected questions exactly.")
        replacements[answer["answer_id"]] = {"text": answer["text"], "selected_option": answer["selected_option"]}
    return [validate_case({**case, "answer": replacements[case["question_id"]]}) for case in normalized]


def response_sources(run, cases):
    """Bind selected labels to the solver request that produced their answer."""
    from .answer_formatter import FULL_RESPONSE_POLICY
    if run.get("answer_formatting_policy") != FULL_RESPONSE_POLICY:
        return None
    selected = {case["question_id"]: case["answer"] for case in cases}
    sources = {}
    for result in run["markdown_results"]:
        for answer in result["answers"]:
            identifier = answer["id"]
            if identifier in selected:
                if identifier in sources or selected[identifier] != {
                        "text": answer["answer"], "selected_option": answer["selected_option"]}:
                    raise HarnessError("Grading inputs differ from the saved solver response.")
                sources[identifier] = result["question_id"]
    validate_response_sources(sources, cases)
    return sources


def validate_response_sources(sources, cases):
    """Reject ambiguous membership or divergent copies of a shared answer."""
    if not isinstance(sources, dict) or set(sources) != {case["question_id"] for case in cases}:
        raise HarnessError("Invalid saved solver response sources.")
    answers = {}
    for case in cases:
        source = sources[case["question_id"]]
        if not valid_question_id(source) or answers.setdefault(source, case["answer"]) != case["answer"]:
            raise HarnessError("Invalid shared solver response.")
