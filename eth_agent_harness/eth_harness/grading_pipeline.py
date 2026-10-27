"""Coordinate one grading case without owning storage, credentials or the UI."""

from __future__ import annotations

import time

from .grading_contracts import (FAILURE_REASON, FAILURE_REVIEW_REASON, bounded_text, grading_mode,
                                validate_case, validate_result)
from .grading_strategies import ReferenceFreeStrategy, RubricStrategy, SolutionStrategy
from .storage import HarnessError


PROMPT_VERSION = "grading-v1"


class _TrackedClient:
    """Count attempts, preserving unknown billed usage after a request failure."""

    def __init__(self, client):
        self.client = client
        self.api_calls = 0
        self.usage = {"input_tokens": 0, "output_tokens": 0}

    def complete(self, messages, max_tokens):
        self.api_calls += 1
        try:
            completion = self.client.complete(messages, max_tokens=max_tokens)
            counts = {key: getattr(completion, key, None) for key in self.usage}
            if any(value is not None and (type(value) is not int or not 0 <= value <= 2**63 - 1)
                   for value in counts.values()):
                raise ValueError
        except Exception:
            self.usage = {"input_tokens": None, "output_tokens": None}
            raise HarnessError("Grader request failed; provider details suppressed.") from None
        for key, value in counts.items():
            self.usage[key] = (None if value is None or self.usage[key] is None
                               else self.usage[key] + value)
        return completion


class GradingPipeline:
    """One explicit call per assessment, or two for an independent reference.

    The caller provides an already configured, destination-restricted Swiss AI
    client. No retries, tools, environment access or file reads occur here.
    'graded' means assessment completed, never human-approved. Every outcome
    remains provisional (review_required=True); reference-free always needs review.
    """

    def __init__(self, client, budget: int | None = None):
        if budget is not None and (type(budget) is not int or budget < 512):
            raise HarnessError("An optional grading output-token budget must be an integer of at least 512.")
        self.client, self.budget = client, budget
        self.strategies = {"rubric": RubricStrategy(), "solution": SolutionStrategy(),
                           "reference_free": ReferenceFreeStrategy()}

    def grade(self, case: dict, *, generated_reference: str | None = None) -> dict:
        case = validate_case(case)
        started = time.monotonic()
        mode = grading_mode(case)
        if generated_reference is not None and (mode != "reference_free" or not bounded_text(generated_reference)):
            raise HarnessError("A resumed reference must be nonempty generated text for a reference-free case.")
        result = {"question_id": case["question_id"], "mode": mode, "status": "failed",
                  "points": None, "max_points": None, "scores": [], "verdict": "unassessable",
                  "reason": "", "review_required": True, "review_reason": "",
                  "reference_solution": generated_reference if generated_reference is not None else case["reference_solution"],
                  "reference_reused": generated_reference is not None,
                  "usage": {"input_tokens": 0, "output_tokens": 0}, "api_calls": 0,
                  "latency_seconds": 0.0}
        tracked = _TrackedClient(self.client)
        try:
            self.strategies[mode].grade(case, tracked, self.budget, result)
        except Exception:
            # Raw model/provider text is never interpolated into errors. Any
            # successfully generated reference remains available for audit.
            result.update({"status": "failed", "points": None, "max_points": None,
                           "scores": [], "verdict": "unassessable",
                           "reason": FAILURE_REASON, "review_reason": FAILURE_REVIEW_REASON})
        result.update({"usage": tracked.usage, "api_calls": tracked.api_calls,
                       "latency_seconds": round(time.monotonic() - started, 4)})
        return validate_result(result, case)
