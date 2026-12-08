"""Recognize the solver's text-based Python requests, including interrupted tags."""
from itertools import islice
import re


TOOL_REQUEST = re.compile(r"<python>([\s\S]*)</python>\Z")
TOOL_MARKER = re.compile(r"<\s*/?\s*python\b", re.IGNORECASE)
_PARTIAL = re.compile(r"<\s*/?\s*(?:p|py|pyt|pyth|pytho)?\Z", re.IGNORECASE)

TOOL_FORMAT_HINTS = {
    "surrounding_text": "The Python block was accompanied by other text or a Markdown fence.",
    "empty_block": "The Python block contained no code.",
    "repeated_marker": "The reply contained extra Python tags inside or alongside the requested block.",
    "missing_close_tag": "The opening Python tag had no matching closing tag.",
    "missing_open_tag": "The closing Python tag had no matching opening tag.",
    "incomplete_tag": "The stream ended during a possible Python tag.",
    "invalid_tags": "The Python tags did not have the required spelling, order or syntax.",
}


def tool_format_feedback(issue, *, allow_python):
    reason = TOOL_FORMAT_HINTS[issue] + " " if issue is not None else ""
    correction = reason + "No code from that reply was executed. "
    if allow_python:
        return correction + ("To use Python, resend exactly one nonempty <python>...</python> block "
                             "containing only Python source, with no surrounding text or Markdown fences. "
                             "Otherwise finish the current task in its requested format without tool tags.")
    return correction + "Finish the current task in its requested format without tool tags."


def contains_tool_marker(text, *, interrupted):
    return bool(TOOL_MARKER.search(text) or (interrupted and _PARTIAL.search(text.rstrip())))


def parse_tool_reply(text, *, interrupted):
    """Return standalone code or a fixed format issue; two Nones denote an answer."""
    text = text.strip()
    match = TOOL_REQUEST.fullmatch(text)
    if match:
        code = match.group(1).strip()
        if not code:
            return None, "empty_block"
        if TOOL_MARKER.search(code):
            return None, "repeated_marker"
        return code, None
    if not contains_tool_marker(text, interrupted=interrupted):
        return None, None
    if interrupted and _PARTIAL.search(text):
        return None, "incomplete_tag"
    markers = list(islice(TOOL_MARKER.finditer(text), 3))
    if len(markers) > 2:
        return None, "repeated_marker"
    if len(markers) == 1:
        if text.startswith("<python>", markers[0].start()):
            return None, "missing_close_tag"
        if text.startswith("</python>", markers[0].start()):
            return None, "missing_open_tag"
    if len(markers) == 2 and (text.startswith("<python>", markers[0].start())
                              and text.startswith("</python>", markers[1].start())):
        return None, "surrounding_text"
    return None, "invalid_tags"
