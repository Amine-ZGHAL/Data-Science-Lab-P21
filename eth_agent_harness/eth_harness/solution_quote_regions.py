"""Locate printed grading instructions using the official PDF's native glyphs."""

from contextlib import closing
import hashlib
import unicodedata

from .pdf_pages import _pdfium, _PDFIUM_LOCK
from .storage import HarnessError


def _normalize(text):
    """Keep a native glyph index even for ligatures and line-wrapped words."""
    chars, indexes = [], []
    for i, glyph in enumerate(text):
        for c in unicodedata.normalize("NFKD", glyph).casefold():
            # Preserve scoring signs and numeric separators. A line-break
            # hyphen inside a word should not interfere with the match.
            if c == "−":
                c = "-"
            if (c.isalnum() or c in "%+<>=≤≥" or
                    c == "-" and text[i + 1:i + 5].lstrip()[:1].isdigit() or
                    c in ".,/⁄" and i and text[i - 1].isdigit() and text[i + 1:i + 2].isdigit()):
                chars.append(c)
                indexes.append(i)
    return "".join(chars), indexes


def _break(source, indexes, position):
    return any(ch in ".!?;:\r\n" for ch in source[indexes[position - 1] + 1:indexes[position]])


def _spans(source, normalized, indexes, quote):
    """Require complete exact matches; short intervening headings may be omitted."""
    # At least 24 exact characters on BOTH sides of a skipped passage.
    # Never substitute a changed word, score, or negation by edit distance.
    anchor = quote[:24]
    start = normalized.find(anchor)
    while start != -1:
        cursor, offset = start, 0
        while True:
            before = offset
            while (offset < len(quote) and cursor < len(normalized)
                   and normalized[cursor] == quote[offset]):
                cursor += 1
                offset += 1
            if offset == len(quote):
                left, right = indexes[start], indexes[cursor - 1] + 1
                if ((not left or not source[left - 1].isalnum())
                        and not (start and quote[0].isdigit() and normalized[start - 1] in "-+.,/⁄")
                        and not (cursor < len(normalized) and quote[-1].isdigit()
                                 and normalized[cursor] in "%.,/⁄")
                        and (right == len(source) or not source[right].isalnum())):
                    yield left, right
                break
            if offset - before < 24 or len(quote) - offset < 24 or cursor >= len(normalized):
                break
            # A heading may start with the same few letters as the
            # following sentence. Back up to the nearest text break.
            while offset - before >= 24 and not _break(source, indexes, cursor):
                offset -= 1
                cursor -= 1
            if offset - before < 24:
                break
            follow = quote[offset:offset + 24]
            end = cursor + 96 + len(follow)
            resume = normalized.find(follow, cursor + 1, end)
            if (resume < 0 or normalized.find(follow, resume + 1, end) >= 0
                    or resume - start - offset > min(256, len(quote) // 3)):
                break
            # Skip only between sentences or lines. Include intervening
            # printed text in the resulting crop, never delete or rewrite it.
            if not _break(source, indexes, resume):
                break
            cursor = resume
        start = normalized.find(anchor, start + 1)


def _box(page, text, source, left, right):
    if page.get_rotation() or page.get_bbox()[:2] != (0, 0):
        return None
    w, h = page.get_size()
    if w <= 0 or h <= 0:
        return None
    # Include punctuation immediately next to the matched text.
    while left and unicodedata.category(source[left - 1]).startswith("P"):
        left -= 1
    while right < len(source) and unicodedata.category(source[right]).startswith("P"):
        right += 1
    x0, y0, x1, y1 = w, h, 0, 0
    for i in range(left, right):
        if source[i].isspace() or not source[i].isprintable():
            continue
        a, b, c, d = text.get_charbox(i)
        if not (0 <= a < c <= w and 0 <= b < d <= h):
            return None
        x0, y0, x1, y1 = min(x0, a), min(y0, b), max(x1, c), max(y1, d)
    if x0 >= x1 or y0 >= y1:
        return None
    # PDF points, allowing for the inward pixel rounding in _crop.
    return [max(0, (x0 - 3) / w), max(0, (h - y1 - 2) / h),
            min(1, (x1 + 3) / w), min(1, (h - y0 + 2) / h)]


def locate_quotes(library, document, quotes):
    """Find unique grading passages across all physical pages, ignoring model boxes.

    No match, repeated text, scans and unsupported layouts return None per
    instruction. The caller must distinguish these from verified crops.
    """
    keys = [_normalize(q)[0] if isinstance(q, str) else "" for q in quotes]
    pending = {key for key in keys if len(key) >= 6}
    missing = [None] * len(keys)
    if not pending or not callable(getattr(library, "_read", None)):
        return missing
    _, raw = library._read(document["id"])
    if hashlib.sha256(raw).hexdigest() != document["sha256"]:
        raise HarnessError("Official solution PDF changed during preparation.")
    found = {}
    try:
        api = _pdfium()
        with _PDFIUM_LOCK, api.PdfDocument(raw) as pdf:
            if len(pdf) != document["page_count"]:
                return missing
            for n in range(len(pdf)):
                with closing(pdf[n]) as page, closing(page.get_textpage()) as text:
                    # get_text_range() can omit or insert code points. Read by
                    # index so get_charbox() always addresses the same glyph.
                    source = "".join(chr(api.raw.FPDFText_GetUnicode(text, i))
                                     for i in range(text.count_chars()))
                    normalized, indexes = _normalize(source)
                    for key in list(pending):
                        for left, right in _spans(source, normalized, indexes, key):
                            if key in found:
                                found[key] = None
                                pending.remove(key)
                                break
                            box = _box(page, text, source, left, right)
                            found[key] = [[n + 1, *box]] if box else None
    except Exception:
        # An unreadable page prevents us from proving uniqueness.
        return missing
    return [found.get(key) for key in keys]
