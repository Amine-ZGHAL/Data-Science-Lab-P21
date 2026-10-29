"""Bounded grading failure categories without model text or provider bodies."""

from __future__ import annotations

from .client import ClientError
from .storage import HarnessError


MESSAGES = {
    "rate_limit": "The API rejected the grading request because of a rate limit.",
    "http_error": "The API returned an HTTP error during grading.",
    "timeout": "The grading request timed out.",
    "connection_error": "The grading request could not connect to the API.",
    "invalid_json": "The model returned invalid grading JSON; the required scoring schema could not be checked.",
    "invalid_fields": "The grading response did not match the required scoring schema: invalid fields or marks.",
    "output_limit": "The grading response was truncated at an output limit before completion.",
    "incomplete_stream": "The stream ended before a complete grading response arrived.",
    "unsupported_stream": "The API did not return the required streaming response.",
    "refused": "The model declined to return a grading response.",
    "request_error": "The grading request could not be prepared or sent.",
    "empty_answer": "The model returned no final grading answer.",
    "provider_error": "The API reported a generation error.",
    "response_too_large": "The grading response exceeded the local response size limit.",
    "unknown": "Grading failed; a specific cause could not be identified.",
}
FIELDS = {"code", "http_status", "finish_reason", "message"}
FINISH_REASONS = {"stop", "length", "content_filter"}


def _diagnostic(code, http_status=None, finish_reason=None):
    code = code if isinstance(code, str) and code in MESSAGES else "unknown"
    return {"code": code,
            "http_status": http_status if type(http_status) is int and 100 <= http_status <= 599 else None,
            "finish_reason": finish_reason if isinstance(finish_reason, str) and finish_reason in FINISH_REASONS else None,
            "message": MESSAGES[code]}


class GradingDiagnosticError(HarnessError):
    """A known validation boundary, with only allowlisted metadata attached."""

    def __init__(self, code, *, finish_reason=None):
        value = _diagnostic(code, finish_reason=finish_reason)
        self.code = value["code"]
        self.http_status = None
        self.finish_reason = value["finish_reason"]
        super().__init__(value["message"])


def error_diagnostic(exception: BaseException | None = None) -> dict:
    """Recover typed causes across privacy wrappers; never inspect error text."""
    pending, seen = [exception], set()
    fallback = _diagnostic("unknown")
    while pending and len(seen) < 16:
        error = pending.pop()
        if error is None or id(error) in seen:
            continue
        seen.add(id(error))
        if isinstance(error, (ClientError, GradingDiagnosticError)):
            value = _diagnostic(error.code, error.http_status, error.finish_reason)
            if value["code"] != "unknown":
                return value
            fallback = value
        # `raise ... from None` deliberately hides messages from users but still
        # preserves __context__. Only the typed metadata is recovered here.
        pending.extend((error.__context__, error.__cause__))
    return fallback


def validate_diagnostic(value: object) -> dict:
    """Accept a detached, exact-schema diagnostic with a fixed safe message."""
    if (not isinstance(value, dict) or set(value) != FIELDS
            or not isinstance(value["code"], str) or value["code"] not in MESSAGES
            or value["message"] != MESSAGES[value["code"]]
            or (value["http_status"] is not None
                and (type(value["http_status"]) is not int or not 100 <= value["http_status"] <= 599))
            or (value["finish_reason"] is not None
                and (not isinstance(value["finish_reason"], str) or value["finish_reason"] not in FINISH_REASONS))):
        raise HarnessError("Invalid grading failure diagnostic.")
    return dict(value)
