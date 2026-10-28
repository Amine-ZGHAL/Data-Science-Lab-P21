"""Local diagram loading and immutable multimodal inputs; no credentials or APIs."""

from __future__ import annotations

import base64
import binascii
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import stat

from .storage import HarnessError, strict_json


MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_QUESTION_IMAGES = 8
MAX_REQUEST_IMAGE_BYTES = 20 * 1024 * 1024
MAX_ASSETS = 2000
MAX_EXAM_IMAGE_BYTES = 32 * 1024 * 1024
SNAPSHOT_FIELDS = {"path", "sha256", "mime_type", "data_url"}


def image_paths(paths: object) -> list[str]:
    if not isinstance(paths, list) or len(paths) > MAX_QUESTION_IMAGES:
        raise HarnessError("A question supports at most eight linked PNG or JPEG diagrams.")
    normalized = []
    for value in paths:
        if (not isinstance(value, str) or not 1 <= len(value) <= 240
                or "\\" in value or ":" in value or any(ord(c) < 32 for c in value)
                or any(part in ("", ".", "..") or part.startswith(".") for part in value.split("/"))
                or PurePosixPath(value).is_absolute()
                or PurePosixPath(value).suffix.lower() not in (".png", ".jpg", ".jpeg")
                or value in normalized):
            raise HarnessError("Diagram links must be unique local PNG or JPEG paths without traversal.")
        normalized.append(value)
    return normalized


def _mime(raw: bytes) -> str:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff") and raw.endswith(b"\xff\xd9"):
        return "image/jpeg"
    raise HarnessError("A linked diagram is not a PNG or JPEG image. Re-extract this exam.")


def validate_image_snapshots(images: object) -> list[dict]:
    if not isinstance(images, list) or len(images) > MAX_QUESTION_IMAGES:
        raise HarnessError("A question supports at most eight linked diagrams.")
    image_paths([item.get("path") if isinstance(item, dict) else None for item in images])
    normalized, total = [], 0
    for item in images:
        if (set(item) != SNAPSHOT_FIELDS or item["mime_type"] not in ("image/png", "image/jpeg")
                or not isinstance(item["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"])
                or not isinstance(item["data_url"], str)
                or len(item["data_url"]) > 4 * ((MAX_IMAGE_BYTES + 2) // 3) + 40):
            raise HarnessError("Invalid saved diagram snapshot.")
        prefix = "data:" + item["mime_type"] + ";base64,"
        if not item["data_url"].startswith(prefix):
            raise HarnessError("Invalid saved diagram content type.")
        try:
            raw = base64.b64decode(item["data_url"][len(prefix):], validate=True)
        except (ValueError, binascii.Error):
            raise HarnessError("Invalid saved diagram encoding.") from None
        total += len(raw)
        if (not raw or len(raw) > MAX_IMAGE_BYTES or total > MAX_REQUEST_IMAGE_BYTES
                or hashlib.sha256(raw).hexdigest() != item["sha256"] or _mime(raw) != item["mime_type"]):
            raise HarnessError("A saved diagram is damaged or exceeds the image size limit.")
        expected = "image/png" if PurePosixPath(item["path"]).suffix.lower() == ".png" else "image/jpeg"
        if expected != item["mime_type"]:
            raise HarnessError("A diagram's filename does not match its image type.")
        normalized.append(dict(item))
    return normalized


def multimodal_content(text: str, images: object) -> str | list[dict]:
    """Keep text-only requests byte compatible; append pixels as image_url parts."""
    images = validate_image_snapshots(images)
    if not images:
        return text
    content = [{"type": "text", "text": text}]
    for image in images:
        content.extend([{"type": "text", "text": "Question diagram: " + image["path"]},
                        {"type": "image_url", "image_url": {"url": image["data_url"]}}])
    return content


def _read_local(path: Path, limit: int) -> bytes:
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise HarnessError("Diagram and inventory paths must not contain symlinks.")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
                raise HarnessError("A diagram or inventory exceeds the local size limit.")
            raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise HarnessError("A diagram or inventory exceeds the local size limit.")
        return raw
    except OSError:
        raise HarnessError("A linked diagram is missing or unreadable. Re-extract this exam.") from None


def load_images(directory: Path, paths: list[str]) -> list[dict]:
    """Read only explicit linked paths; never discover files in an asset directory."""
    snapshots = []
    for relative in image_paths(paths):
        raw = _read_local(Path(directory) / relative, MAX_IMAGE_BYTES)
        mime = _mime(raw)
        snapshots.append({"path": relative, "sha256": hashlib.sha256(raw).hexdigest(),
                          "mime_type": mime,
                          "data_url": "data:" + mime + ";base64," + base64.b64encode(raw).decode("ascii")})
    return validate_image_snapshots(snapshots)


def load_question_images(directory: Path, questions: dict) -> dict[str, list[dict]]:
    cache, mapping, total = {}, {}, 0
    for question in questions["questions"]:
        paths = image_paths(question.get("images", []))
        for relative in paths:
            if relative not in cache:
                cache[relative] = load_images(directory, [relative])[0]
                total += len(cache[relative]["data_url"])
                if total > 4 * ((MAX_EXAM_IMAGE_BYTES + 2) // 3) + MAX_ASSETS * 40:
                    raise HarnessError("Exam diagrams exceed the local storage size limit.")
        if paths:
            mapping[question["question_id"]] = validate_image_snapshots([cache[path] for path in paths])
    return mapping


def load_markdown_images(source: Path, markdown: str) -> list[dict]:
    """Use the extractor's hash-bound inventory, never arbitrary Markdown URLs."""
    sidecar = source.with_suffix(".images.json")
    if not sidecar.exists() and not sidecar.is_symlink():
        return []
    try:
        metadata = strict_json(_read_local(sidecar, 1024 * 1024).decode("utf-8"))
    except (UnicodeError, ValueError):
        raise HarnessError("Invalid diagram inventory. Re-extract this exam.") from None
    if (not isinstance(metadata, dict) or set(metadata) != {"schema_version", "markdown_sha256", "images"}
            or type(metadata["schema_version"]) is not int or metadata["schema_version"] != 1
            or metadata["markdown_sha256"] != hashlib.sha256(markdown.encode("utf-8")).hexdigest()
            or not isinstance(metadata["images"], list) or len(metadata["images"]) > MAX_ASSETS):
        raise HarnessError("The diagram inventory does not match this Markdown. Re-extract this exam.")
    snapshots, identifiers, paths, total = [], set(), set(), 0
    for item in metadata["images"]:
        if (not isinstance(item, dict) or set(item) != {"id", "path", "source_page"}
                or not isinstance(item["id"], str) or not re.fullmatch(r"page_[0-9]{4,6}_figure_[0-9]{4,6}", item["id"])
                or not isinstance(item["path"], str) or item["id"] in identifiers or item["path"] in paths
                or type(item["source_page"]) is not int or not 1 <= item["source_page"] <= 999999):
            raise HarnessError("Invalid diagram inventory entry.")
        if (item["source_page"] != int(item["id"].split("_")[1])
                or item["path"] != f"{source.stem}.assets/{item['id']}.png"
                or f"]({item['path']})" not in markdown):
            raise HarnessError("A diagram inventory entry is not linked to this Markdown export.")
        image = load_images(source.parent, [item["path"]])[0]
        total += len(image["data_url"])
        if total > 4 * ((MAX_EXAM_IMAGE_BYTES + 2) // 3) + MAX_ASSETS * 40:
            raise HarnessError("Exam diagrams exceed the local storage size limit.")
        snapshots.append({**image, "id": item["id"], "source_page": item["source_page"]})
        identifiers.add(item["id"])
        paths.add(item["path"])
    return snapshots


def link_question_images(questions: dict, inventory: list[dict]) -> dict[str, list[dict]]:
    available = {item["path"]: {key: item[key] for key in SNAPSHOT_FIELDS} for item in inventory}
    mapping = {}
    for question in questions["questions"]:
        paths = image_paths(question.get("images", []))
        if any(path not in available for path in paths):
            raise HarnessError("Question preparation selected an unknown diagram. No solving requests were sent.")
        if paths:
            mapping[question["question_id"]] = validate_image_snapshots([available[path] for path in paths])
    return mapping
