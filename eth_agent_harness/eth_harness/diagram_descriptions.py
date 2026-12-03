"""Verbatim figure-description inventory over already approved source ranges.

This parser performs no I/O and never rewrites or interprets a diagram. Only
blocks entirely inside frozen question/shared-context ranges may be mapped.
"""
from __future__ import annotations

from copy import deepcopy
import re

from .markdown_splitter import _lines, _source_pages
from .storage import HarnessError

_QUOTE = re.compile(r"^\s*(?:>\s*)+")
_START = re.compile(r"^\s*(?:>\s*)*(?:\*\*|__)?Figure\s+description(?:\*\*|__)?\s*:(?:\*\*|__)?", re.I)
_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_FORBIDDEN = re.compile(r"^(?:worked\s+|official\s+|model\s+)?(?:solutions?|answers?|answer\s+keys?|marking\s+schemes?|rubrics?|grading\s+feedback|lösungen?|musterlösungen?|corrigés?)(?:\s*[:.—-].*|\s+\d.*|\s+(?:to|for)\b.*)?$", re.I)
_INLINE_FORBIDDEN = re.compile(r"\b(?:worked\s+solution|official\s+solution|solution|answer|answer\s+key|rubric|grading\s+feedback|musterlösung|lösung)\s*(?:\*\*|__)?\s*:", re.I)


def _label(text):
    return re.sub(r"[*_`]", "", text).strip().rstrip(":").strip()


def _overlaps(start, end, ranges):
    return any(start <= item["end_line"] and item["start_line"] <= end for item in ranges)


def parse_description_blocks(markdown):
    """Return source-positioned blocks, identifying explicit solution material."""
    lines = _lines(markdown)
    headings, solution_lines, fenced = [], [], None
    for line in lines:
        # Extractors can retain solution section labels inside Markdown quotes.
        # Classify the visible heading, while every saved block keeps raw bytes.
        visible = _QUOTE.sub("", line)
        fence = re.match(r"^\s*(`{3,}|~{3,})", visible)
        if fence:
            if fenced is None:
                fenced = fence.group(1)[0]
            elif fence.group(1)[0] == fenced:
                fenced = None
            solution_lines.append((bool(any(flag for _, flag in headings)), True))
            continue
        if fenced is not None:
            solution_lines.append((bool(any(flag for _, flag in headings)), True))
            continue
        heading = _HEADING.match(visible)
        if heading:
            level, label = len(heading.group(1)), _label(heading.group(2))
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, bool(_FORBIDDEN.fullmatch(label))))
        elif _FORBIDDEN.fullmatch(_label(visible)):
            while headings and headings[-1][0] >= 6:
                headings.pop()
            headings.append((6, True))
        solution_lines.append((bool(any(flag for _, flag in headings)), False))
    result, index = [], 0
    while index < len(lines):
        match = _START.match(lines[index])
        if not match or solution_lines[index][1]:
            index += 1
            continue
        end = index + 1
        if _QUOTE.match(lines[index]):
            while end < len(lines) and _QUOTE.match(lines[end]) and not _START.match(lines[end]):
                end += 1
        text = "".join(lines[index:end])
        content = lines[index][match.end():] + "".join(_QUOTE.sub("", line) for line in lines[index + 1:end])
        mixed = bool(_INLINE_FORBIDDEN.search(content))
        for line in content.splitlines():
            heading = _HEADING.match(line)
            if _FORBIDDEN.fullmatch(_label(heading.group(2) if heading else line)):
                mixed = True
        result.append({"id": f"diagram_{index + 1}_{end}", "start_line": index + 1,
                       "end_line": end, "text": text,
                       "source_pages": _source_pages(lines, index + 1, end),
                       "solution": mixed or any(value[0] for value in solution_lines[index:end])})
        index = end
    return result


def description_ownership(start, end, parents, shared):
    """Only an explicitly scoped shared range prescribes target assignments."""
    for item in shared:
        if item["start_line"] <= start <= end <= item["end_line"]:
            labels = item.get("applies_to")
            if labels:
                return {"parent_ids": [parent["id"] for parent in parents if parent["problem"] in labels],
                        "applies_to": list(labels)}
            return {"parent_ids": [parent["id"] for parent in parents]}
    return {"parent_ids": [item["id"] for item in parents
                           if item["start_line"] <= start <= end <= item["end_line"]]}


def description_inventory(markdown, split):
    """Keep only whole nonsolution blocks in the approved coarse split."""
    parents, shared = split["questions"], split["context_ranges"]
    ranges = parents + shared
    descriptions, ambiguous, excluded = [], [], 0
    for block in parse_description_blocks(markdown):
        start, end = block["start_line"], block["end_line"]
        overlap = _overlaps(start, end, ranges)
        if block["solution"]:
            excluded += 1
            if overlap:
                ambiguous.append(block["id"])
            continue
        ownership = description_ownership(start, end, parents, shared)
        if not ownership["parent_ids"]:
            # Unselected text might be missing context or a private solution.
            # Report its location without importing it into the model prompt.
            ambiguous.append(block["id"])
            continue
        descriptions.append({key: deepcopy(value) for key, value in block.items() if key != "solution"})
        descriptions[-1].update(ownership)
    return {"descriptions": descriptions, "ambiguous_refs": ambiguous, "excluded_count": excluded}


def diagram_coverage(inventory, questions, ambiguous_diagram_refs=()):
    referenced = {identifier for question in questions for identifier in question["diagram_refs"]}
    unmapped = [item["id"] for item in inventory["descriptions"] if item["id"] not in referenced]
    cut_refs = []
    for description in inventory["descriptions"]:
        start, end = description["start_line"], description["end_line"]
        if any(_overlaps(start, end, [bounds])
               and not bounds["start_line"] <= start <= end <= bounds["end_line"]
               for question in questions for bounds in [question, *question["context_ranges"]]):
            cut_refs.append(description["id"])
    ambiguous = list(dict.fromkeys([*inventory["ambiguous_refs"], *ambiguous_diagram_refs, *cut_refs]))
    return {"status": "blocked" if unmapped or ambiguous else "complete",
            "unmapped_refs": unmapped, "ambiguous_refs": ambiguous,
            "excluded_count": inventory["excluded_count"]}


def attached_diagrams(plan, question):
    """Return referenced descriptions once per identical verbatim block."""
    indexed = {item["id"]: item for item in plan.get("diagram_descriptions", [])}
    result, seen = [], set()
    for identifier in question.get("diagram_refs", []):
        if identifier not in indexed:
            raise HarnessError("A saved diagram reference is unavailable; prepare a new run.")
        item = indexed[identifier]
        if item["text"] not in seen:
            result.append(deepcopy(item))
            seen.add(item["text"])
    return result


def strip_diagram_descriptions(text, plan):
    """Remove exact inventoried blocks only; leave all other source bytes alone."""
    known = {item["text"] for item in plan.get("diagram_descriptions", [])}
    if not known or not text.strip():
        return text
    # Match actual Markdown description blocks rather than arbitrary substrings
    # (for example, an identical label demonstrated inside a fenced code block).
    lines = text.splitlines(keepends=True)
    removed = {index for block in parse_description_blocks(text) if block["text"] in known
               for index in range(block["start_line"] - 1, block["end_line"])}
    return "".join(line for index, line in enumerate(lines) if index not in removed)
