"""V4 figure assignment from approved source ownership and explicit restrictions."""

from collections import defaultdict
import re

from .diagram_descriptions import description_ownership
from .diagram_source_separation import _metadata, _START
from .markdown_splitter import _lines


_FIELDS = {"figure_line", "parent_id", "subproblems", "evidence_line"}
_WARNING = "An unsupported or conflicting figure exception was ignored. Default inheritance was retained."
_LABEL = r"[1-9][0-9]*\.[1-9][0-9]*"
_LABELS = rf"{_LABEL}(?:(?:\s*,\s*(?:and\s+)?|\s+and\s+){_LABEL})*"
_NAME = r"(?:figure|fig\.|diagram)"
_NUMBER = r"[1-9][0-9]*(?:\.[1-9][0-9]*)?"
_FIGURE_NAME = re.compile(rf"^{_NAME}\s+({_NUMBER})(?=[:\s]|\.(?![0-9])|$)", re.I)
# Match a complete affirmative restriction. A mention of a target, proximity
# to its heading, a negation, or a partially parsed list cannot narrow scope.
_RESTRICTION = re.compile(
    rf"(?:(?:use )?(?:(?P<which>this|the|the following|the above) )?"
    rf"(?P<figure>{_NAME})(?: (?P<number>{_NUMBER}))?:? "
    r"(?:(?:is(?: used)?|applies) )?)?"
    r"(?:(?P<before>only) )?(?:for|to|in) "
    r"(?:(?:subquestions?|questions?|subproblems?|problems?|parts?) )?"
    rf"(?P<labels>{_LABELS})(?: (?P<after>only))?[.:]?", re.I,
)


def _restrictions(markdown, split, inventory, selection):
    """Index unambiguous restrictions by (figure start, owner) and evidence line."""
    lines = _lines(markdown)
    blocked = {i for region in [*selection["excluded_ranges"], *selection["review_ranges"]]
               for i in range(region["start_line"], region["end_line"] + 1)}
    blocks = {item["start_line"]: item for item in inventory["descriptions"]}
    inside = {i: item["start_line"] for item in inventory["description_ranges"]
              for i in range(item["start_line"], item["end_line"] + 1)}
    names, statements = defaultdict(list), {}
    comment = False
    for i, info in enumerate(_metadata(lines), 1):
        text = info["visible"]
        if info["fenced"]:
            continue
        if comment or "<!--" in text:
            comment = text.rfind("<!--") > text.rfind("-->") or (comment and "-->" not in text)
            continue
        if (i in blocked or (i in inside and inside[i] not in blocks)
                or text.startswith(("    ", "\t"))):
            continue
        text = " ".join(_START.sub("", text).replace("**", "").replace("__", "").split())
        if i in blocks and (name := _FIGURE_NAME.match(text)):
            for owner in blocks[i]["parent_ids"]:
                names[owner, name[1]].append(i)
        match = _RESTRICTION.fullmatch(text)
        if match and (match["before"] or match["after"]):
            statements[i] = match

    evidence = defaultdict(dict)
    for i, match in statements.items():
        labels = frozenset(re.findall(_LABEL, match["labels"]))
        owners = description_ownership(i, i, split["questions"], split["context_ranges"])["parent_ids"]
        which = (match["which"] or "").lower()
        for owner in owners:
            if match["number"]:
                candidates = names[owner, match["number"]]
                if i in inside and candidates != [inside[i]]:
                    continue
            elif i in inside:
                if which in ("the following", "the above"):
                    continue
                candidates = [inside[i]]
            elif match["figure"]:
                # An unnamed figure must be directly adjacent and unique.
                candidates = []
                if which != "the above" and i + 1 in inside:
                    candidates.append(inside[i + 1])
                if which != "the following" and i - 1 in inside:
                    candidates.append(inside[i - 1])
            else:
                continue
            if len(candidates) == 1 and owner in blocks.get(candidates[0], {}).get("parent_ids", ()):
                evidence[candidates[0], owner][i] = labels
    return evidence


def _accepted(proposals, targets, evidence):
    if len(proposals) != 1:
        return None
    item = proposals[0]
    if set(item) != _FIELDS or type(item["evidence_line"]) is not int:
        return None
    labels = item["subproblems"]
    if (not isinstance(labels, list) or not labels
            or any(not isinstance(label, str) or not re.fullmatch(_LABEL, label) for label in labels)):
        return None
    selected = set(labels)
    ordered = [target["subproblem"] for target in targets]
    if (len(selected) != len(labels) or not selected < set(ordered)
            or evidence.get(item["evidence_line"]) != selected
            or any(scope != selected for scope in evidence.values())):
        return None
    return {**item, "subproblems": [label for label in ordered if label in selected]}


def resolve_inheritance(markdown, split, inventory, questions, exceptions, selection):
    """Attach approved figures locally. An exception can narrow only one owner."""
    by_parent = defaultdict(list)
    for question in questions:
        by_parent[question["parent_id"]].append(question)
        question["diagram_refs"] = []

    proposals = defaultdict(list)
    ignored = not isinstance(exceptions, list)
    if ignored:
        exceptions = []
    for item in exceptions:
        if (not isinstance(item, dict) or type(item.get("figure_line")) is not int
                or not isinstance(item.get("parent_id"), str)):
            ignored = True
            continue
        proposals[item["figure_line"], item["parent_id"]].append(item)
    evidence = _restrictions(markdown, split, inventory, selection) if proposals else {}
    accepted = []
    for figure in inventory["descriptions"]:
        for owner in figure["parent_ids"]:
            key = figure["start_line"], owner
            targets = by_parent[owner]
            if key in proposals:
                entry = _accepted(proposals.pop(key), targets, evidence.get(key, {}))
                if entry is None:
                    ignored = True
                else:
                    accepted.append(entry)
                    targets = [q for q in targets if q["subproblem"] in entry["subproblems"]]
            for target in targets:
                target["diagram_refs"].append(figure["id"])
                target["source_pages"] = sorted(set(target["source_pages"]).union(figure["source_pages"]))
    return accepted, [_WARNING] if ignored or proposals else []
