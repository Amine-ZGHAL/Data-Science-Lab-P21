"""Explicit local PNG crop inventories; never discover files or render whole pages."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import warnings


MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_ASSET_BYTES = 32 * 1024 * 1024
MAX_ASSETS = 2000
FIGURE_ID = re.compile(r"page_([0-9]{4,6})_figure_([0-9]{4,6})\Z")


class DiagramError(ValueError):
    """Safe diagnostic without crop or transcription contents."""


@dataclass(frozen=True)
class Figure:
    id: str
    source_page: int
    png: bytes = field(repr=False)

    @property
    def bundle_path(self):
        return "assets/" + self.id + ".png"


def no_symlinks(path: Path) -> None:
    if any(item.is_symlink() for item in (path, *path.parents)):
        raise DiagramError("Diagram paths must not contain symlinks.")


def png_crop(image) -> bytes:
    from PIL import Image
    if not isinstance(image, Image.Image):
        raise DiagramError("Paddle did not supply a usable image crop.")
    stream = io.BytesIO()
    try:
        mode = "RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB"
        pixels = image.convert(mode)
        pixels.info.clear()
        pixels.save(stream, format="PNG")
    except (OSError, ValueError, TypeError):
        raise DiagramError("A Paddle image crop could not be encoded as PNG.") from None
    raw = stream.getvalue()
    if not 0 < len(raw) <= MAX_IMAGE_BYTES:
        raise DiagramError("A diagram crop exceeds the local image size limit.")
    return raw


def validate_png(raw: bytes) -> None:
    from PIL import Image
    if not isinstance(raw, bytes) or not raw.startswith(b"\x89PNG\r\n\x1a\n") or not 0 < len(raw) <= MAX_IMAGE_BYTES:
        raise DiagramError("A diagram asset is not a valid PNG crop.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as image:
                if image.format != "PNG":
                    raise ValueError
                image.verify()
    except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise DiagramError("A diagram asset is not a valid PNG crop.") from None


def _read(path: Path, limit: int) -> bytes:
    no_symlinks(path)
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise DiagramError("Diagram assets must be regular files.")
            raw = stream.read(limit + 1)
        if not 0 < len(raw) <= limit:
            raise DiagramError("A diagram asset exceeds the local size limit.")
        return raw
    except OSError:
        raise DiagramError("A listed diagram asset cannot be read.") from None


def inventory_path(markdown: Path) -> Path:
    return markdown.with_suffix(".images.json")


def raw_asset_prefix(markdown: Path) -> str:
    prefix = markdown.stem + ".assets"
    if (prefix.startswith(".") or any(char in prefix for char in (":", "\\", "/"))
            or any(ord(char) < 32 or ord(char) == 127 for char in prefix)
            or len(prefix + "/page_999999_figure_999999.png") > 240):
        raise DiagramError("Choose a simple output name with --output simple_name.md; diagram paths must be local and at most 240 characters.")
    return prefix


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError
        result[key] = value
    return result


def load_inventory(markdown_path: Path, markdown: str) -> tuple[Figure, ...]:
    """Load only the named sidecar and its exact listed PNG files, if present."""
    sidecar = inventory_path(markdown_path)
    no_symlinks(sidecar)
    if not sidecar.exists():
        return ()
    try:
        value = json.loads(_read(sidecar, 1024 * 1024), object_pairs_hook=_unique_pairs)
    except (ValueError, UnicodeError, RecursionError):
        raise DiagramError("The diagram inventory is invalid JSON.") from None
    if (not isinstance(value, dict) or set(value) != {"schema_version", "markdown_sha256", "images"}
            or type(value["schema_version"]) is not int or value["schema_version"] != 1
            or value["markdown_sha256"] != hashlib.sha256(markdown.encode()).hexdigest()
            or not isinstance(value["images"], list) or len(value["images"]) > MAX_ASSETS):
        raise DiagramError("The diagram inventory does not match this Markdown export.")
    figures, seen, total = [], set(), 0
    prefix = raw_asset_prefix(markdown_path)
    for item in value["images"]:
        if not isinstance(item, dict) or set(item) != {"id", "path", "source_page"}:
            raise DiagramError("Invalid diagram inventory entry.")
        identifier = item["id"]
        match = FIGURE_ID.fullmatch(identifier) if isinstance(identifier, str) else None
        if (match is None or identifier in seen or type(item["source_page"]) is not int
                or item["source_page"] != int(match.group(1)) or item["source_page"] < 1
                or item["path"] != f"{prefix}/{identifier}.png"
                or f"]({item['path']})" not in markdown):
            raise DiagramError("Invalid, unreferenced, or duplicate diagram inventory entry.")
        raw = _read(markdown_path.parent / item["path"], MAX_IMAGE_BYTES)
        validate_png(raw)
        total += len(raw)
        if total > MAX_ASSET_BYTES:
            raise DiagramError("Diagram assets exceed the local storage limit.")
        figures.append(Figure(identifier, item["source_page"], raw))
        seen.add(identifier)
    return tuple(figures)


def bundle_markdown(markdown: str, figures: tuple[Figure, ...], markdown_path: Path) -> str:
    for figure in figures:
        markdown = markdown.replace(f"]({raw_asset_prefix(markdown_path)}/{figure.id}.png)",
                                    f"]({figure.bundle_path})")
    return markdown


def validate_figures(figures) -> dict[str, Figure]:
    if not isinstance(figures, (tuple, list)) or len(figures) > MAX_ASSETS:
        raise DiagramError("Diagram crops must be an explicit inventory.")
    result, total = {}, 0
    for figure in figures:
        match = FIGURE_ID.fullmatch(figure.id) if isinstance(figure, Figure) else None
        if (match is None or type(figure.source_page) is not int or figure.source_page < 1
                or figure.source_page != int(match.group(1)) or figure.bundle_path in result
                or not isinstance(figure.png, bytes) or not figure.png.startswith(b"\x89PNG\r\n\x1a\n")
                or not 0 < len(figure.png) <= MAX_IMAGE_BYTES):
            raise DiagramError("An explicit diagram crop is invalid or duplicated.")
        total += len(figure.png)
        validate_png(figure.png)
        if total > MAX_ASSET_BYTES:
            raise DiagramError("Diagram assets exceed the local storage limit.")
        result[figure.bundle_path] = figure
    return result
