"""Deterministic, source-positioned question/solution separation for v3 plans.

This module performs no I/O.  It never rewrites a description or widens the
coarse source envelope.  Exclusions are reproducible from the frozen Markdown;
uncertain boundaries are masked and require review instead of becoming inputs.
The legacy v2 description parser deliberately remains unchanged.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import re

from .diagram_descriptions import description_ownership
from .markdown_splitter import _lines, _source_pages
from .storage import HarnessError

SOURCE_POLICY = "diagram-source-separation-v1"
BOLD_QUESTION_SOURCE_POLICY = "diagram-source-separation-v2"
REASON_CODES = frozenset({
    "solution_section", "solution_label", "ambiguous_solution_label",
    "uncertain_solution_boundary", "mixed_description_content",
    "partial_description_exclusion", "outside_approved_source",
    "coarse_range_cuts_description", "question_removed_by_source_separation",
    "unmapped_description", "planner_ambiguous_description",
})

_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_BOLD_QUESTION = re.compile(
    r"^ {0,3}(?P<bold>\*\*|__)Question[ \t]+(?P<number>[0-9]+)[.:]?(?P=bold)"
    r"[.:]?(?:[ \t]+(?:\*[^*\r\n]+\*|_[^_\r\n]+_))?[ \t]*$", re.I)
_PROBLEM_NUMBER = re.compile(r"(?:(?:Question|Problem)\s+)?([0-9]+)[.:]?", re.I)
_SINGLE_SOLUTION = re.compile(
    r"(?:(?:worked|official|model)\s+)?(?:solution|lösung|musterlösung|corrigé)"
    r"(?:\s+(?:(?:to|for)\s+(?:the\s+)?)?(?:(?:question|problem)\s+)?[0-9]+(?:\.[0-9]+)*)?", re.I)
_START = re.compile(r"^\s*(?:\*\*|__)?Figure\s+description(?:\*\*|__)?\s*:(?:\*\*|__)?", re.I)
_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")
_STRONG = re.compile(
    r"^(?:(?:worked|official|model)\s+)?(?:solutions?|answer\s+keys?|"
    r"marking\s+schemes?|rubrics?|grading\s+feedback|lösungen?|musterlösungen?|corrigés?)"
    r"(?:\s*[:.—–-].*|\s+(?:\d[\w.() -]*|\(?[a-z]\)|(?:to|for)\s+(?:the\s+)?"
    r"(?:problems?|questions?|subproblems?|subquestions?|parts?|tasks?|exercises?|exam)\b.*))?$", re.I)
_AMBIGUOUS = re.compile(r"^answers?(?:\s*[:.—–-].*|\s+(?:\d[\w.() -]*|\(?[a-z]\)|(?:to|for)\s+(?:the\s+)?(?:problems?|questions?|subproblems?|subquestions?|parts?|tasks?|exercises?)\b.*))?$", re.I)
_UNSUPPORTED_REFERENCE = re.compile(r"^(?:(?:worked|official|model)\s+)?(?:solutions?|answers?|answer\s+keys?|marking\s+schemes?|rubrics?)\s+(?:to|for)\b", re.I)
_INLINE_STRONG = re.compile(r"\b(?:worked\s+solution|official\s+solution|model\s+solution|answer\s+key|marking\s+scheme|grading\s+feedback|rubric)\s*(?:\*\*|__)?\s*:", re.I)
_INLINE_LABEL = re.compile(r"(?:^|[.;]\s+)(?:\*\*|__)?(?:solution|answer)\s*(?:\*\*|__)?\s*:", re.I)


def _visible(line):
    """Return explicit quote depth and visible text, retaining original bytes elsewhere."""
    depth, text = 0, line
    while match := re.match(r"^[ \t]{0,3}>[ \t]?", text):
        depth += 1
        text = text[match.end():]
    return depth, text


def _label(text):
    return re.sub(r"[*_`]", "", text).strip().rstrip(":").strip()


def _kind(text, *, structural=False):
    label = _label(text)
    # A leading structural label can have content on the same line.  Ordinary
    # prose containing these words is not a section marker.
    prefix = label.split(":", 1)[0].strip()
    if _STRONG.fullmatch(prefix):
        return "solution"
    if _AMBIGUOUS.fullmatch(prefix):
        return "ambiguous"
    if structural and _UNSUPPORTED_REFERENCE.match(prefix):
        return "ambiguous"
    return None


def _metadata(lines):
    """Headings/fences are scoped to their explicit quote nesting level."""
    result, fences = [], {}
    for line in lines:
        depth, visible = _visible(line)
        for old in [value for value in fences if value > depth]:
            del fences[old]
        enclosing = [value for value in fences if value <= depth]
        marker = _FENCE.match(visible.rstrip("\r\n"))
        fenced = bool(enclosing)
        if enclosing:
            owner = min(enclosing)
            char, length = fences[owner]
            if (depth == owner and marker and marker.group(1)[0] == char
                    and len(marker.group(1)) >= length and not marker.group(2).strip()):
                del fences[owner]
        elif marker:
            fences[depth] = (marker.group(1)[0], len(marker.group(1)))
            fenced = True
        heading = None if fenced else _HEADING.match(visible.rstrip("\r\n"))
        result.append({"depth": depth, "visible": visible, "fenced": fenced,
                       "heading": heading})
    return result


def _blocks(lines, metadata):
    """Recognize whole verbatim blocks independently of solution classification."""
    result, index = [], 0
    while index < len(lines):
        info = metadata[index]
        if info["fenced"] or not _START.match(info["visible"]):
            index += 1
            continue
        end = index + 1
        if info["depth"]:
            while (end < len(lines) and metadata[end]["depth"] >= info["depth"]
                   and not _START.match(metadata[end]["visible"])):
                end += 1
        result.append({"id": f"diagram_{index + 1}_{end}", "start_line": index + 1,
                       "end_line": end, "text": "".join(lines[index:end]),
                       "source_pages": _source_pages(lines, index + 1, end)})
        index = end
    return result


def _intersects(start, end, ranges):
    return any(start <= item["end_line"] and item["start_line"] <= end for item in ranges)


def _covered(start, end, ranges):
    return all(any(item["start_line"] <= line <= item["end_line"] for item in ranges)
               for line in range(start, end + 1))


def _range(start, end, reason):
    return {"start_line": start, "end_line": end, "reason": reason}


def _canonical(ranges):
    return [dict(zip(("start_line", "end_line", "reason"), values))
            for values in sorted({(item["start_line"], item["end_line"], item["reason"])
                                  for item in ranges})]


def _counts(ranges):
    return dict(sorted(Counter(item["reason"] for item in ranges).items()))


def _checked_ranges(ranges, count):
    if not isinstance(ranges, (list, tuple)):
        raise HarnessError("Source selection ranges are invalid; prepare a new run.")
    for item in ranges:
        if not isinstance(item, dict):
            raise HarnessError("Source selection ranges are invalid; prepare a new run.")
        start, end = item.get("start_line"), item.get("end_line")
        if (type(start) is not int or type(end) is not int
                or not 1 <= start <= end <= count):
            raise HarnessError("Source selection ranges are invalid; prepare a new run.")
    return ranges


def _blank(line):
    if line.endswith("\r\n"):
        return "\r\n"
    if line.endswith(("\n", "\r", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029")):
        return line[-1]
    # Keep the position of a final line with no newline without retaining text.
    return " "


def _mask(lines, ranges):
    removed = {index for item in ranges for index in range(item["start_line"] - 1, item["end_line"])}
    return [_blank(line) if index in removed else line for index, line in enumerate(lines)]


def has_source_body(text):
    """Whether source contains anything beyond headings/comments/blank lines."""
    for line in text.splitlines():
        visible = _visible(line)[1].strip()
        if visible and not _HEADING.match(visible) and not re.fullmatch(r"<!--.*?-->", visible):
            return True
    return False


def _bold_question_boundaries(info, parents, block_lines):
    """Use a distinct, numbered coarse problem to corroborate its printed heading."""
    boundaries = {}
    for parent in parents:
        label = _PROBLEM_NUMBER.fullmatch(str(parent.get("problem", "")).strip())
        if not label:
            continue
        matches = []
        for number in range(parent["start_line"], parent["end_line"] + 1):
            line = info[number - 1]
            if line["depth"] or line["fenced"] or number in block_lines:
                continue
            heading = _BOLD_QUESTION.fullmatch(line["visible"].rstrip("\r\n"))
            if heading and heading["number"] == label[1]:
                matches.append(number)
        if len(matches) == 1:
            boundaries[matches[0]] = parent["start_line"]
    return boundaries


def source_projection(markdown, split, *, selected_only=False, bold_question_headings=False):
    """Describe all explicit solution regions and all source review blockers.

    A Markdown heading has a known hierarchical scope, including end-of-file.
    A bare label needs an explicit heading/label or quote boundary to end its
    scope.  Coarse model-selected bounds do not establish a label's endpoint.
    """
    lines = _lines(markdown)
    parents, shared = split["questions"], split["context_ranges"]
    _checked_ranges(parents, len(lines))
    _checked_ranges(shared, len(lines))
    info = _metadata(lines)
    blocks = _blocks(lines, info)
    block_lines = {line for block in blocks for line in range(block["start_line"], block["end_line"] + 1)}
    bold_boundaries = _bold_question_boundaries(info, parents, block_lines) if bold_question_headings else {}
    markers = {}
    for number, item in enumerate(info, 1):
        if item["fenced"] or number in block_lines:
            continue
        heading = item["heading"]
        kind = _kind(heading.group(2) if heading else item["visible"], structural=bool(heading))
        if kind:
            markers[number] = (kind, len(heading.group(1)) if heading else None)
    excluded, review = [], []
    inside_key = set()
    for number, (kind, level) in markers.items():
        depth = info[number - 1]["depth"]
        single_solution = (bold_boundaries and level is None and number not in inside_key
                           and _SINGLE_SOLUTION.fullmatch(_label(info[number - 1]["visible"])))
        end, boundary = len(lines), level is not None
        for index in range(number, len(lines)):
            following = info[index]
            if following["depth"] < depth:
                end, boundary = index, True
                # A nonblank, unprefixed paragraph can still be a lazy
                # blockquote continuation.  Never release that tail as safe
                # question input merely because a quote marker disappeared.
                tail = index
                while tail < len(lines):
                    trailing = info[tail]
                    if (not trailing["visible"].strip()
                            or trailing["heading"] or _FENCE.match(trailing["visible"])):
                        break
                    tail += 1
                if tail > index:
                    review.append(_range(index + 1, tail, "uncertain_solution_boundary"))
                break
            if following["fenced"] or following["depth"] != depth or index + 1 in block_lines:
                continue
            heading = following["heading"]
            if heading and (level is None or len(heading.group(1)) <= level):
                end, boundary = index, True
                break
            if level is None and index + 1 in markers:
                if bold_boundaries and not single_solution:
                    # A bare "Solution:" inside a multi-question answer key
                    # still belongs to that key until a structural boundary.
                    inside_key.add(index + 1)
                end, boundary = index, True
                break
            # A repeated question number inside this solution's own parent
            # cannot close it, even if it looks like a printed heading.
            next_parent_start = bold_boundaries.get(index + 1)
            if single_solution and next_parent_start is not None and number < next_parent_start:
                end, boundary = index, True
                break
        if kind == "ambiguous":
            review.append(_range(number, end, "ambiguous_solution_label"))
        elif boundary:
            excluded.append(_range(number, end, "solution_section" if level else "solution_label"))
        else:
            review.append(_range(number, end, "uncertain_solution_boundary"))

    # Ambiguity wholly inside an already explicit solution section cannot
    # expose source content and does not require a question-source decision.
    review = [item for item in review
              if not _covered(item["start_line"], item["end_line"], excluded)]
    # A label inside a figure must never modify scope outside that whole figure.
    # A solution section that contains the complete figure already excludes it.
    for block in blocks:
        start, end = block["start_line"], block["end_line"]
        if _covered(start, end, excluded):
            continue
        if _intersects(start, end, excluded + review):
            review.append(_range(start, end, "partial_description_exclusion"))
            continue
        mixed = False
        for index in range(start - 1, end):
            visible = info[index]["visible"]
            if index == start - 1:
                visible = visible[_START.match(visible).end():]
            heading = _HEADING.match(visible)
            if (_kind(heading.group(2) if heading else visible, structural=bool(heading))
                    or _INLINE_STRONG.search(visible) or _INLINE_LABEL.search(visible)):
                mixed = True
        if mixed:
            review.append(_range(start, end, "mixed_description_content"))

    # Do not quietly accept a coarse question whose entire usable body vanished.
    masked = _mask(lines, excluded + review)
    for parent in parents:
        start, end = parent["start_line"], parent["end_line"]
        if not _intersects(start, end, excluded + review):
            continue
        if not has_source_body("".join(masked[start - 1:end])):
            review.append(_range(start, end, "question_removed_by_source_separation"))
    if selected_only:
        # Keep masking uncertainty outside the selected source. Its resolution
        # cannot affect this plan, so it needs no blocking review decision.
        relevant = []
        for region in review:
            if _intersects(region["start_line"], region["end_line"], parents + shared):
                relevant.append(region)
            else:
                excluded.append(region)
        review = relevant
    excluded, review = _canonical(excluded), _canonical(review)
    policy = BOLD_QUESTION_SOURCE_POLICY if bold_question_headings else SOURCE_POLICY
    return {"policy": policy, "status": "blocked" if review else "complete",
            "excluded_ranges": excluded, "review_ranges": review,
            "reason_counts": _counts(excluded + review)}


def masked_source(markdown, projection):
    """Blank all excluded/uncertain original lines; preserve every other byte."""
    lines = _lines(markdown)
    if not isinstance(projection, dict) or projection.get("policy") not in (SOURCE_POLICY, BOLD_QUESTION_SOURCE_POLICY):
        raise HarnessError("Source selection policy is invalid; prepare a new run.")
    ranges = [*_checked_ranges(projection.get("excluded_ranges"), len(lines)),
              *_checked_ranges(projection.get("review_ranges"), len(lines))]
    return "".join(_mask(lines, ranges))


def v3_description_inventory(markdown, split, projection=None, *, selected_only=False, bold_question_headings=False):
    """Approve whole original descriptions only inside unchanged coarse bounds."""
    expected = source_projection(markdown, split, selected_only=selected_only,
                                 bold_question_headings=bold_question_headings)
    if projection is not None and projection != expected:
        raise HarnessError("Source selection no longer matches frozen Markdown; prepare a new run.")
    projection = expected
    lines = _lines(markdown)
    blocks = _blocks(lines, _metadata(lines))
    parents, shared = split["questions"], split["context_ranges"]
    descriptions, ambiguous, outside, excluded = [], [], [], 0
    solutions = [item for item in projection["excluded_ranges"]
                 if item["reason"] in {"solution_section", "solution_label"}]
    reasons = Counter(projection["reason_counts"])
    for block in blocks:
        start, end = block["start_line"], block["end_line"]
        if (selected_only and not _intersects(start, end, parents + shared)
                and not _covered(start, end, solutions)):
            outside.append(block["id"])
            reasons["outside_approved_source"] += 1
            continue
        if _covered(start, end, projection["excluded_ranges"]):
            excluded += 1
            continue
        if _intersects(start, end, projection["review_ranges"]):
            ambiguous.append(block["id"])
            continue
        ownership = description_ownership(start, end, parents, shared)
        if not ownership["parent_ids"]:
            reason = ("coarse_range_cuts_description" if _intersects(start, end, parents + shared)
                      else "outside_approved_source")
            reasons[reason] += 1
            ambiguous.append(block["id"])
            continue
        descriptions.append({**deepcopy(block), **ownership})
    return {"descriptions": descriptions, "ambiguous_refs": ambiguous,
            **({"outside_refs": outside} if selected_only else {}),
            "excluded_count": excluded, "source_selection": projection,
            "description_ranges": [{"start_line": block["start_line"], "end_line": block["end_line"]}
                                   for block in blocks],
            "reason_counts": dict(sorted(reasons.items()))}


def source_slice(markdown, ranges, projection, inventory=None):
    """Select original coordinates after masking regions and every figure block.

    Descriptions are attached separately by reference.  Removing whole blocks
    before slicing prevents partial target/context cuts from duplicating or
    leaking cropped descriptions.  Unknown and excluded descriptions are never
    imported to make a coarse envelope appear complete.
    """
    original = _lines(markdown)
    _checked_ranges(ranges, len(original))
    # Recompute block positions instead of trusting caller-supplied boundaries.
    blocks = _blocks(original, _metadata(original))
    description_ranges = [{"start_line": block["start_line"], "end_line": block["end_line"]}
                          for block in blocks]
    if inventory is not None and inventory.get("description_ranges") != description_ranges:
        raise HarnessError("Description positions no longer match frozen Markdown; prepare a new run.")
    lines = _mask(masked_source(markdown, projection).splitlines(keepends=True), description_ranges)
    return "".join("".join(lines[item["start_line"] - 1:item["end_line"]]) for item in ranges)


def v3_diagram_coverage(inventory, questions, ambiguous_diagram_refs=()):
    referenced = {identifier for question in questions for identifier in question.get("diagram_refs", [])}
    unmapped = [item["id"] for item in inventory["descriptions"] if item["id"] not in referenced]
    planner_ambiguous = list(dict.fromkeys(ambiguous_diagram_refs))
    ambiguous = list(dict.fromkeys([*inventory["ambiguous_refs"], *planner_ambiguous]))
    reasons = Counter(inventory.get("reason_counts", {}))
    if unmapped:
        reasons["unmapped_description"] += len(unmapped)
    if planner_ambiguous:
        reasons["planner_ambiguous_description"] += len(planner_ambiguous)
    blocked = bool(unmapped or ambiguous or inventory["source_selection"]["status"] != "complete")
    return {"status": "blocked" if blocked else "complete", "unmapped_refs": unmapped,
            "ambiguous_refs": ambiguous, "excluded_count": inventory["excluded_count"],
            "reason_counts": dict(sorted(reasons.items()))}
