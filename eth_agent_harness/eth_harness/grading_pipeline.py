"""Coordinate one grading case without owning storage, credentials or the UI."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import time

from .grading_contracts import (FAILURE_REASON, FAILURE_REVIEW_REASON, bounded_text, grading_mode,
                                validate_case, validate_result)
from .grading_diagnostics import GradingDiagnosticError, error_diagnostic
from .grading_strategies import (REFERENCE_SYSTEM, ReferenceFreeStrategy, RubricStrategy,
                                 SolutionStrategy, _complete_json, _reference)
from .grading_votes import aggregate_votes
from .storage import HarnessError


PROMPT_VERSION = "grading-v1"
MAJORITY_PROMPT_VERSION = "grading-majority-v1"


class _TrackedClient:
    """Count attempts, preserving unknown billed usage after a request failure."""

    def __init__(self, client):
        self.client = client
        self.api_calls = 0
        self.usage = {"input_tokens": 0, "output_tokens": 0}
        if callable(getattr(client, "complete_json", None)):
            self.complete_json = self._complete_json

    def complete(self, messages, max_tokens):
        return self._request(self.client.complete, messages, max_tokens)

    def _complete_json(self, messages, max_tokens=None, *, validate):
        return self._request(self.client.complete_json, messages, max_tokens, validate=validate)

    def _request(self, complete, messages, max_tokens, **kwargs):
        self.api_calls += 1
        try:
            completion = complete(messages, max_tokens=max_tokens, **kwargs)
            counts = {key: getattr(completion, key, None) for key in self.usage}
            if any(value is not None and (type(value) is not int or not 0 <= value <= 2**63 - 1)
                   for value in counts.values()):
                raise GradingDiagnosticError("invalid_fields")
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

    prompt_version = PROMPT_VERSION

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
        if generated_reference is not None and (mode != "reference_free" or not bounded_text(generated_reference, None)):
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
        except Exception as exc:
            # Raw model/provider text is never interpolated into errors. Any
            # successfully generated reference remains available for audit.
            result.update({"status": "failed", "points": None, "max_points": None,
                           "scores": [], "verdict": "unassessable",
                           "reason": FAILURE_REASON, "review_reason": FAILURE_REVIEW_REASON,
                           "error": error_diagnostic(exc)})
        result.update({"usage": tracked.usage, "api_calls": tracked.api_calls,
                       "latency_seconds": round(time.monotonic() - started, 4)})
        return validate_result(result, case)


class _BallotClient:
    """A fresh, stateless prompt for each voter; never supplies another vote."""

    DIRECTIONS = (
        "Independently check the candidate from the question's givens and requirements.",
        "Independently verify the candidate's intermediate reasoning and final conclusion.",
        "Independently check the candidate against the task, including units and valid alternative methods.",
    )

    def __init__(self, client, index: int):
        self.client, self.index = client, index
        if callable(getattr(client, "complete_json", None)):
            self.complete_json = self._complete_json

    def _messages(self, messages):
        messages = [dict(message) for message in messages]
        messages[0]["content"] += "\n" + self.DIRECTIONS[self.index]
        return messages

    def complete(self, messages, max_tokens):
        return self.client.complete(self._messages(messages), max_tokens=max_tokens)

    def _complete_json(self, messages, max_tokens=None, *, validate):
        return self.client.complete_json(self._messages(messages), max_tokens=max_tokens, validate=validate)


class MajorityGradingPipeline:
    """Three concurrent independent votes, sharing one blind reference when needed.

    Reference generation is the only request before voting. No ballot sees any
    other judgement. An explicit retry reuses a generated reference when supplied
    but collects three fresh votes. Model calls are never automatically retried.
    """

    prompt_version = MAJORITY_PROMPT_VERSION

    def __init__(self, client, budget: int | None = None, *, vote_concurrency: int = 3):
        # Preserve the same optional-budget contract as the legacy pipeline.
        GradingPipeline(client, budget)
        if type(vote_concurrency) is not int or not 1 <= vote_concurrency <= 3:
            raise HarnessError("Grading vote concurrency must be an integer from 1 to 3.")
        self.client, self.budget = client, budget
        self.vote_concurrency = vote_concurrency

    def _prepare_reference(self, case, generated_reference):
        mode = grading_mode(case)
        if generated_reference is not None and (mode != "reference_free" or not bounded_text(generated_reference, None)):
            raise HarnessError("A resumed reference must be nonempty generated text for a reference-free case.")
        reference = generated_reference if generated_reference is not None else case["reference_solution"]
        metadata = {"status": "not_needed", "reason": "The case supplies grading material.",
                    "usage": {"input_tokens": 0, "output_tokens": 0}, "api_calls": 0,
                    "latency_seconds": 0.0}
        if generated_reference is not None:
            metadata.update(status="reused", reason="A saved generated reference was reused.")
        elif mode == "reference_free":
            tracked = _TrackedClient(self.client)
            started = time.monotonic()
            try:
                response = _complete_json(tracked, REFERENCE_SYSTEM, {
                    "question": case["question"], "context": case["context"],
                }, self.budget, validate=_reference, images=case.get("images"))
                reference = response["reference_solution"]
                metadata.update(status="generated" if response["assessable"] else "unassessable",
                                reason=response["reason"])
            except Exception as exc:
                metadata.update(status="failed", reason=FAILURE_REASON, error=error_diagnostic(exc))
            metadata.update(usage=tracked.usage, api_calls=tracked.api_calls,
                            latency_seconds=round(time.monotonic() - started, 4))
        return reference, metadata

    def _votes(self, grade_vote):
        # One context per worker carries cancellation. Vote order breaks median
        # ties, so consume in submission order regardless of arrival time.
        with ThreadPoolExecutor(max_workers=self.vote_concurrency,
                                thread_name_prefix="grading-vote") as executor:
            futures = [executor.submit(copy_context().run, grade_vote, index) for index in range(3)]
            return [future.result() for future in futures]

    def grade_group(self, cases: list[dict], *, generated_references: dict | None = None) -> list[dict]:
        """Assess every selected label against one intact candidate answer."""
        from .grouped_grading import grade_group
        return grade_group(self, cases, generated_references)

    def grade(self, case: dict, *, generated_reference: str | None = None) -> dict:
        case = validate_case(case)
        mode = grading_mode(case)
        reference, metadata = self._prepare_reference(case, generated_reference)
        ballots = []
        if metadata["status"] not in {"failed", "unassessable"}:
            def grade_vote(index):
                # Each worker owns its pipeline, request tracker and detached
                # case. Only the stateless, rate-limited transport is shared.
                pipeline = GradingPipeline(_BallotClient(self.client, index), self.budget)
                return pipeline.grade(case, generated_reference=reference if mode == "reference_free" else None)

            ballots = self._votes(grade_vote)
        result = aggregate_votes(case, ballots, metadata, reference, generated_reference is not None)
        if ballots:
            result["voting"]["concurrency"] = self.vote_concurrency
        return validate_result(result, case)
