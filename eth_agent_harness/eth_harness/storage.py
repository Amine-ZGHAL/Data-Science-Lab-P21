"""Local data boundaries. This module never makes network requests."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
from pathlib import Path
import re


class HarnessError(ValueError):
    pass


def strict_json(text: str):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise HarnessError("Duplicate JSON key.")
            result[key] = value
        return result

    def bad_constant(_):
        raise HarnessError("JSON must contain finite numbers.")

    try:
        return json.loads(text, object_pairs_hook=pairs, parse_constant=bad_constant)
    except (ValueError, RecursionError) as exc:
        raise HarnessError("Invalid JSON; inspect the file locally.") from None


def digest(value) -> str:
    data = value if isinstance(value, bytes) else json.dumps(
        value, sort_keys=True, allow_nan=False, ensure_ascii=True).encode()
    return hashlib.sha256(data).hexdigest()


def confined(path: Path, directory: Path) -> Path:
    path, directory = path.resolve(), directory.resolve()
    if path == directory or not path.is_relative_to(directory):
        raise HarnessError("Path must remain inside its designated private directory.")
    return path


def local_area(root: Path, name: str) -> Path:
    # A symlinked private/results folder must not escape the project.
    path = root / name
    if path.is_symlink():
        raise HarnessError("Private and results directories must not be symlinks.")
    return confined(path, root)


def read_jsonl(path: Path) -> list[dict]:
    if path.stat().st_size > 32_000_000:
        raise HarnessError("Dataset exceeds the 32 MB text limit.")
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = strict_json(line)
            if not isinstance(record, dict):
                raise HarnessError("Each JSONL row must be an object.")
            records.append(record)
    if not records or len(records) > 10000:
        raise HarnessError("Expected between 1 and 10000 records.")
    return records


def valid_id(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value) is not None


def finite_number(value) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def load_questions(path: Path, area: Path) -> list[dict]:
    path = confined(path, area)
    records = read_jsonl(path)
    seen = set()
    for row in records:
        # Reject mixed question/answer files instead of accidentally forwarding answers.
        if set(row) - {"id", "question", "images", "split"} or not {"id", "question"} <= set(row):
            raise HarnessError("Question rows allow only id, question, images and split; keep answers separate.")
        if not valid_id(row["id"]) or row["id"] in seen:
            raise HarnessError("Question identifiers must be valid and unique.")
        seen.add(row["id"])
        if not isinstance(row["question"], str) or not 1 <= len(row["question"].strip()) <= 100000:
            raise HarnessError("Question text is missing or too long.")
        if row.get("split", "dev") not in {"dev", "test"}:
            raise HarnessError("Question split must be dev or test.")
        images = row.get("images", [])
        if not isinstance(images, list) or len(images) > 8:
            raise HarnessError("At most eight local question images are allowed.")
        parts = [{"type": "text", "text": row["question"]}]
        hashes = []
        for filename in images:
            if (not isinstance(filename, str) or ":" in filename or "\\" in filename
                    or Path(filename).is_absolute() or ".." in Path(filename).parts):
                raise HarnessError("Images must use relative paths without parent traversal.")
            image_path = confined(path.parent / filename, area)
            if image_path.stat().st_size > 8_000_000:
                raise HarnessError("A question image exceeds the 8 MB limit.")
            data = image_path.read_bytes()
            if data.startswith(b"\x89PNG\r\n\x1a\n"):
                mime = "image/png"
            elif data.startswith(b"\xff\xd8\xff"):
                mime = "image/jpeg"
            else:
                raise HarnessError("Only local PNG and JPEG question images are supported.")
            parts.append({"type": "image_url", "image_url": {
                "url": "data:" + mime + ";base64," + base64.b64encode(data).decode("ascii")}})
            hashes.append(digest(data))
        row["_content"] = parts
        row["_sha256"] = digest({"id": row["id"], "question": row["question"],
                                  "images": hashes, "split": row.get("split", "dev")})
    return records


def load_answers(path: Path, area: Path) -> dict[str, dict]:
    rows = read_jsonl(confined(path, area))
    result = {}
    for row in rows:
        if not {"id"} <= set(row) or set(row) - {"id", "numeric", "reference_answer", "rubric"}:
            raise HarnessError("Answer rows allow id, numeric, reference_answer and rubric.")
        if not valid_id(row["id"]) or row["id"] in result:
            raise HarnessError("Answer identifiers must be valid and unique.")
        if "numeric" in row:
            n = row["numeric"]
            if not isinstance(n, dict) or set(n) != {"value", "unit", "atol", "rtol"}:
                raise HarnessError("Numeric targets require value, unit, atol and rtol.")
            if any(not finite_number(n[k]) for k in ("value", "atol", "rtol")) or n["atol"] < 0 or n["rtol"] < 0:
                raise HarnessError("Invalid numeric reference or tolerance.")
            if not isinstance(n["unit"], str):
                raise HarnessError("Numeric reference unit must be text.")
        if "reference_answer" in row and not isinstance(row["reference_answer"], str):
            raise HarnessError("Reference answer must be text.")
        if "rubric" in row:
            criteria, seen = row["rubric"], set()
            if not isinstance(criteria, list) or not 1 <= len(criteria) <= 100:
                raise HarnessError("Rubric must contain between 1 and 100 criteria.")
            for criterion in criteria:
                if not isinstance(criterion, dict) or set(criterion) != {"id", "description", "max_points"}:
                    raise HarnessError("Each rubric criterion requires id, description and max_points.")
                if not valid_id(criterion["id"]) or criterion["id"] in seen:
                    raise HarnessError("Rubric criterion identifiers must be valid and unique.")
                seen.add(criterion["id"])
                if not isinstance(criterion["description"], str) or not criterion["description"].strip():
                    raise HarnessError("Rubric criteria need descriptions.")
                if not finite_number(criterion["max_points"]) or not 0 < criterion["max_points"] <= 1000:
                    raise HarnessError("Rubric maximum points must be positive and bounded.")
        if "numeric" not in row and "rubric" not in row:
            raise HarnessError("Every answer requires a numeric target or rubric.")
        result[row["id"]] = row
    return result


def write_new(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    data = json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(data)


def read_record(path: Path):
    if path.stat().st_size > 64_000_000:
        raise HarnessError("Result file is too large.")
    return strict_json(path.read_text(encoding="utf-8"))


def load_env(root: Path) -> dict[str, str]:
    # No shell expansion, execution, external dotenv dependency or credential logging.
    allowed = {"SWISSAI_API_KEY", "SWISSAI_BASE_URL", "SWISSAI_SOLVER_MODEL",
               "SWISSAI_GRADER_MODEL", "SWISSAI_EXTRACTOR_MODEL", "SWISSAI_TIMEOUT_SECONDS"}
    values = {}
    path = root / ".env"
    if path.is_symlink():
        raise HarnessError("The credential file must not be a symlink.")
    if path.exists():
        if path.stat().st_size > 16384:
            raise HarnessError("Credential file is too large.")
        for raw in path.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            key, sep, value = line.partition("=")
            key, value = key.strip(), value.strip()
            if not sep or key not in allowed:
                raise HarnessError("Unsupported .env setting; use the supplied template.")
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            values[key] = value
    for key in allowed:
        if key in os.environ:
            values[key] = os.environ[key]
    return values
