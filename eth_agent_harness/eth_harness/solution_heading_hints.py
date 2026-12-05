"""Fixed crop boundaries for uniquely matched, ordered printed headings."""
from contextlib import closing
import hashlib
import re

from .pdf_pages import _pdfium, _PDFIUM_LOCK
from .storage import HarnessError


_LABEL = re.compile(r"(?:(?:problem|question|q)\s*)?([1-9]\d*)", re.I)
_PREFIX = re.compile(r"(problem|question)\s+([1-9]\d*)\b", re.I)
_MCQ = re.compile(r"\s*(?:choose the correct answer|mark all correct statements)\b", re.I)
_SOL = re.compile(r"solution\s*:?", re.I)


def _cut(page, word):
    """Find a horizontal band of whitespace just above a unique heading."""
    if page.get_rotation() or page.get_bbox()[:2] != (0, 0):
        return None
    with closing(page.get_textpage()) as text, closing(text.search(word)) as search:
        match = search.get_next()
        if not match or search.get_next():
            return None
        x, _, _, top = text.get_charbox(match[0])
    w, h = page.get_size()
    if not (w > 0 and h > 0 and 0 <= x < .35 * w and 0 < top < h):
        return None
    with closing(page.render(scale=1200 / max(w, h))) as bitmap:
        ink = bitmap.to_pil().convert("L").point(lambda v: 255 if v < 240 else 0)
    y = round((1 - top / h) * ink.height)
    lower = max(0, y - round(.035 * ink.height))
    end = y
    for row in range(y - 1, lower - 1, -1):
        if ink.crop((0, row, ink.width, row + 1)).getbbox():
            if end - row > 5:
                return round((row + 1 + end) / (2 * ink.height), 6)
            end = row
            if y - end > 5:
                return None
    return round((end + lower) / (2 * ink.height), 6) if end - lower >= 5 else None


def _region(page, top=0, bottom=1):
    return {"page": page, "bbox": [0, top, 1, bottom]}


def _propose(pdf, groups, labels):
    headings, solutions = [], []
    for index in range(len(pdf)):
        with closing(pdf[index]) as page, closing(page.get_textpage()) as text:
            for line in text.get_text_range().splitlines():
                line = line.strip()
                prefix = _PREFIX.match(line)
                if prefix:
                    kind = prefix[1].lower()
                    if kind == "question" and not _MCQ.match(line[prefix.end():]):
                        return {}
                    headings.append((kind, prefix[2], index + 1, line))
                elif _SOL.fullmatch(line):
                    solutions.append((index + 1, line))
    if [item[1] for item in headings] != labels:
        return {}
    kinds = {item[0] for item in headings}
    result = {}
    if kinds == {"problem"} and len(solutions) == len(groups):
        for i, (group, (_, _, start, _), (first, word)) in enumerate(zip(groups, headings, solutions)):
            last = headings[i + 1][2] - 1 if i + 1 < len(headings) else len(pdf)
            if not start <= first <= last or last - first >= 8:
                return {}
            with closing(pdf[first - 1]) as page:
                top = _cut(page, word)
            if top is None:
                return {}
            result[group["problem_id"]] = [_region(first, top)] + [
                _region(n) for n in range(first + 1, last + 1)]
    elif kinds == {"question"} and not solutions:
        # A marked MCQ booklet has the answers on the question pages.
        # Keep leading figures on each page. Split only between questions.
        previous = None
        for group, (_, _, n, word) in zip(groups, headings):
            top = 0
            if previous and n > previous["page"] + 1:
                return {}
            if previous and previous["page"] == n:
                with closing(pdf[n - 1]) as page:
                    top = _cut(page, word)
                if top is None or top <= previous["bbox"][1]:
                    return {}
                previous["bbox"][3] = top
            previous = _region(n, top)
            result[group["problem_id"]] = [previous]
    return result


def heading_hints(library, document, groups):
    """Suggest regions only for consistent native-text layouts in printed order."""
    if not groups or not callable(getattr(library, "_read", None)):
        return {}
    labels = [_LABEL.fullmatch(group["problem"].strip()) for group in groups]
    if not all(labels):
        return {}
    labels = [match[1] for match in labels]
    if len(set(labels)) != len(labels):
        return {}
    _, raw = library._read(document["id"])
    if hashlib.sha256(raw).hexdigest() != document["sha256"]:
        raise HarnessError("Official solution PDF changed during preparation.")
    try:
        with _PDFIUM_LOCK, _pdfium().PdfDocument(raw) as pdf:
            if len(pdf) == document["page_count"]:
                return _propose(pdf, groups, labels)
    except Exception:
        # Missing text, unsupported fonts or rendering failures give no hints.
        # The caller still supplies the checked page images to the model.
        pass
    return {}
