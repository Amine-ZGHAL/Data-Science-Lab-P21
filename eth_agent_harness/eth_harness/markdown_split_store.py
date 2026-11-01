"""Private, content-addressed whole-problem splits, independent of solver runs."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import threading
import uuid

from .grading_contracts import bounded_text
from .markdown_splitter import validate_split
from .question_solver import PREPARATION_FIELDS, _object, validate_request_record
from .storage import HarnessError, strict_json


SCHEMA_VERSION = 1
POLICY = "markdown-lines-v1"
_CREATED_FIELDS = {"split", "preparation", "structuring_model", "origin_run_id"}
_ENTRY_FIELDS = _CREATED_FIELDS | {"schema_version", "policy", "source_sha256", "created_at"}
_THREAD_LOCKS: dict[tuple[str, str], threading.Lock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()
_RUN_ID = re.compile(r"run_[0-9a-f]{32}\Z")


def _source_hash(markdown):
    if not bounded_text(markdown, None):
        raise HarnessError("Markdown split reuse requires valid nonempty source text.")
    return hashlib.sha256(markdown.encode("utf-8")).hexdigest()


def _validate_created(markdown, value):
    if not isinstance(value, dict) or set(value) != _CREATED_FIELDS:
        raise HarnessError("Invalid Markdown split cache preparation.")
    model, origin = value["structuring_model"], value["origin_run_id"]
    if (not bounded_text(model, 512)
            or any(ord(char) < 32 or ord(char) == 127 for char in model)
            or not isinstance(origin, str) or _RUN_ID.fullmatch(origin) is None):
        raise HarnessError("Invalid Markdown split cache provenance.")
    preparation = value["preparation"]
    validate_request_record(preparation, fields=PREPARATION_FIELDS)
    if preparation["source"] != "model" or preparation["api_calls"] != 1:
        raise HarnessError("A shared Markdown split requires its original model request.")
    if value["split"] is None:
        if preparation["status"] == "ok":
            raise HarnessError("A successful Markdown split must include its boundaries.")
        return deepcopy(value)
    if preparation["status"] != "ok" or preparation["finish_reason"] != "stop":
        raise HarnessError("Only successful Markdown boundaries can be reused.")
    split = validate_split(markdown, value["split"])
    metadata = {"questions": [{key: question[key] for key in ("problem", "start_line", "end_line")}
                              for question in split["questions"]],
                "context_ranges": split["context_ranges"], "warnings": split["warnings"]}
    if _object(preparation["raw_response"]) != metadata:
        raise HarnessError("The Markdown boundary request does not match its saved split.")
    return {**deepcopy(value), "split": split}


def _validate_entry(markdown, value, source_hash):
    if (not isinstance(value, dict) or set(value) != _ENTRY_FIELDS
            or type(value["schema_version"]) is not int or value["schema_version"] != SCHEMA_VERSION
            or value["policy"] != POLICY or value["source_sha256"] != source_hash
            or not isinstance(value["created_at"], str)):
        raise HarnessError("The shared Markdown split is stale or damaged.")
    created = datetime.fromisoformat(value["created_at"])
    if created.tzinfo is None or created.utcoffset() is None:
        raise HarnessError("Invalid Markdown split creation time.")
    normalized = _validate_created(markdown, {key: value[key] for key in _CREATED_FIELDS})
    if normalized["split"] is None:
        raise HarnessError("Failed Markdown splits cannot be reused.")
    return {**deepcopy(value), **normalized}


@contextmanager
def _private_directory(path):
    """Walk with directory descriptors so no path component follows a symlink."""
    descriptor = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for component in path.parts[1:]:
            try:
                os.mkdir(component, mode=0o700, dir_fd=descriptor)
            except FileExistsError:
                pass
            child = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                            dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        os.fchmod(descriptor, 0o700)
        yield descriptor
    finally:
        os.close(descriptor)


def _regular_private(descriptor):
    info = os.fstat(descriptor)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise HarnessError("Markdown split files must be regular private local files.")
    os.fchmod(descriptor, 0o600)


class MarkdownSplitStore:
    """Reuse an exact Markdown split across models, restarts and run deletion.

    The factory executes while holding a lock for this source hash. Unrelated
    exams use different locks. Failed model preparations are never persisted.
    """

    def __init__(self, root):
        self.root = Path(os.path.abspath(root))
        self.area = self.root / "results" / "markdown_splits"

    @contextmanager
    def _locked(self, source_hash):
        key = (str(self.area), source_hash)
        with _THREAD_LOCKS_GUARD:
            thread_lock = _THREAD_LOCKS.setdefault(key, threading.Lock())
        with thread_lock:
            with _private_directory(self.area) as directory:
                name = "." + source_hash + ".lock"
                try:
                    descriptor = os.open(name, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                         0o600, dir_fd=directory)
                except FileExistsError:
                    descriptor = os.open(name, os.O_RDWR | os.O_NOFOLLOW, dir_fd=directory)
                try:
                    _regular_private(descriptor)
                    fcntl.flock(descriptor, fcntl.LOCK_EX)
                    try:
                        yield directory
                    finally:
                        fcntl.flock(descriptor, fcntl.LOCK_UN)
                finally:
                    os.close(descriptor)

    @staticmethod
    def _read(directory, name, markdown, source_hash):
        try:
            descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                                 dir_fd=directory)
        except FileNotFoundError:
            return None
        try:
            _regular_private(descriptor)
            with os.fdopen(descriptor, "r", encoding="utf-8") as stream:
                descriptor = None
                raw = stream.read()
            try:
                return _validate_entry(markdown, strict_json(raw), source_hash)
            except (HarnessError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
                return None
        except UnicodeError:
            return None
        finally:
            if descriptor is not None:
                os.close(descriptor)

    @staticmethod
    def _write(directory, name, entry):
        temporary = "." + uuid.uuid4().hex + ".tmp"
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=directory)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(json.dumps(entry, ensure_ascii=True, allow_nan=False, indent=2) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
            os.fsync(directory)
        finally:
            try:
                os.unlink(temporary, dir_fd=directory)
            except FileNotFoundError:
                pass

    def resolve(self, markdown, create):
        """Return ``(entry, cache_hit)``; invoke ``create()`` only on a miss."""
        source_hash = _source_hash(markdown)
        name = source_hash + ".json"
        try:
            with self._locked(source_hash) as directory:
                saved = self._read(directory, name, markdown, source_hash)
                if saved is not None:
                    return deepcopy(saved), True
                created = _validate_created(markdown, create())
                entry = {**created, "schema_version": SCHEMA_VERSION, "policy": POLICY,
                         "source_sha256": source_hash,
                         "created_at": datetime.now(timezone.utc).isoformat(timespec="microseconds")}
                if entry["split"] is not None:
                    self._write(directory, name, entry)
                return deepcopy(entry), False
        except OSError:
            raise HarnessError("Cannot safely read or save shared Markdown boundaries locally.") from None
