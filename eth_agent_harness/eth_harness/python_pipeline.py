"""Independent Qwen/Python experiments and a content-free local call monitor.

No exam campaign is changed. Completed answers use the ordinary private run
format so a separate rubric evaluation can read them after solving finishes.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time

from .experiment import code_digest
from .python_solver import (LEGACY_PYTHON_SOLVER_POLICY, PYTHON_SOLVER_POLICIES,
                            PYTHON_SOLVER_POLICY, QWEN_SOLVER_MODEL, solve_python)
from .storage import HarnessError, digest, read_record, valid_id, write_new


PIPELINE = "qwen-python-v1"
MONITOR_FILE = "python-monitor.json"
COUNTERS = ("model_calls", "http_attempts", "python_calls", "python_failures")


def _now():
    return datetime.now(timezone.utc).isoformat()


def validate_limits(max_model_calls, max_python_calls, budget):
    if type(max_model_calls) is not int or not 1 <= max_model_calls <= 100:
        raise HarnessError("Model-call limit must be an integer from 1 to 100 per question.")
    if type(max_python_calls) is not int or not 0 <= max_python_calls <= 100:
        raise HarnessError("Python-call limit must be an integer from 0 to 100 per question.")
    if budget is not None and (type(budget) is not int or budget < 512):
        raise HarnessError("An optional per-call output-token budget must be at least 512.")


def _atomic_json(path, value):
    if path.is_symlink():
        raise HarnessError("A pipeline monitor must not be a symlink.")
    encoded = json.dumps(value, ensure_ascii=True, allow_nan=False, indent=2) + "\n"
    descriptor, temporary = tempfile.mkstemp(prefix=".python-monitor-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class RequestCountingClient:
    """Placed INSIDE request admission, so every 429 resend is counted too.

Unlike an optional UI notification, a failed durable counter write aborts the
request before transport begins. No request or response payload is recorded.
"""

    def __init__(self, client, on_request):
        self._client, self._on_request = client, on_request

    def complete(self, messages, max_tokens=None):
        self._on_request()
        return self._client.complete(messages, max_tokens=max_tokens)

    def complete_stream(self, messages, max_tokens=None):
        method = self._client.complete_stream
        self._on_request()
        return method(messages, max_tokens=max_tokens)

    def __getattr__(self, name):
        return getattr(self._client, name)


class CallMonitor:
    def __init__(self, output: Path, question_ids, *, max_model_calls=8, max_python_calls=6):
        self.output = output
        self._lock = threading.RLock()
        self._started = time.monotonic()
        self._active = None
        self._state = {
            "schema_version": 1, "pipeline": PIPELINE, "model": QWEN_SOLVER_MODEL,
            "python_policy": PYTHON_SOLVER_POLICY,
            "status": "preparing", "pid": os.getpid(), "started_at": _now(),
            "updated_at": _now(), "elapsed_seconds": 0.0,
            "limits_per_question": {"model_calls": max_model_calls, "python_calls": max_python_calls},
            "counts": {key: 0 for key in COUNTERS},
            "usage": {"input_tokens": 0, "output_tokens": 0},
            "questions": [{"id": identifier, "status": "pending", "stage": "pending",
                           **{key: 0 for key in COUNTERS},
                           "usage": {"input_tokens": 0, "output_tokens": 0}}
                          for identifier in question_ids],
        }
        self._save()

    def _save(self):
        self._state["updated_at"] = _now()
        self._state["elapsed_seconds"] = round(time.monotonic() - self._started, 4)
        self._state["counts"] = {key: sum(q[key] for q in self._state["questions"]) for key in COUNTERS}
        for key in ("input_tokens", "output_tokens"):
            values = [q["usage"][key] for q in self._state["questions"]]
            self._state["usage"][key] = None if None in values else sum(values)
        _atomic_json(self.output / MONITOR_FILE, self._state)

    def begin(self, identifier):
        with self._lock:
            self._active = next(q for q in self._state["questions"] if q["id"] == identifier)
            self._active.update(status="running", stage="starting")
            self._state["status"] = "running"
            self._save()

    def request_started(self):
        with self._lock:
            if self._active is None:
                raise HarnessError("No active Python-pipeline question for this request.")
            self._active["http_attempts"] += 1
            self._active["stage"] = "waiting_for_model"
            self._save()

    def progress(self, event):
        # Consume only typed counters, never arbitrary diagnostic text or input.
        with self._lock:
            if self._active is None:
                raise HarnessError("No active Python-pipeline question.")
            for key in ("model_calls", "python_calls", "python_failures"):
                value = event.get(key)
                if type(value) is int and value >= self._active[key]:
                    self._active[key] = value
            stage = {"model_start": "queued_for_model", "model_end": "model_returned",
                     "python_start": "running_python", "python_end": "python_returned",
                     "finished": "finished"}.get(event.get("kind"))
            if stage:
                self._active["stage"] = stage
            usage = event.get("usage", {})
            for key in ("input_tokens", "output_tokens"):
                if key in usage and (usage[key] is None or type(usage[key]) is int and usage[key] >= 0):
                    self._active["usage"][key] = usage[key]
            self._save()

    def finish_question(self, record):
        with self._lock:
            self.progress(record)
            self._active.update(status=record["status"], stage="finished")
            self._active = None
            self._save()

    def finish(self, status):
        with self._lock:
            if self._active is not None:
                self._active.update(status="interrupted", stage="interrupted")
                # The provider may have consumed tokens without returning them.
                self._active["usage"] = {"input_tokens": None, "output_tokens": None}
                self._active = None
            self._state["status"] = status
            self._save()

    def snapshot(self):
        with self._lock:
            return deepcopy(self._state)


def run_python_pipeline(client_factory, questions, output: Path, *, python_tool,
                        max_model_calls=8, max_python_calls=6, budget=None,
                        kind="live_swissai"):
    """Run each caller-supplied question group independently, with local counters.

    client_factory receives monitor.request_started. It must attach this inside
    its rate limiter. A fresh output directory is mandatory; completed answers
    and an interrupted run's counters are never overwritten or auto-resubmitted.
    """
    validate_limits(max_model_calls, max_python_calls, budget)
    if (not questions or any(not valid_id(q.get("id")) for q in questions)
            or len({q["id"] for q in questions}) != len(questions)
            or kind not in {"live_swissai", "synthetic_offline"}):
        raise HarnessError("Select distinct valid questions for this separate pipeline.")
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    monitor = CallMonitor(output, [q["id"] for q in questions],
                          max_model_calls=max_model_calls, max_python_calls=max_python_calls)
    manifest = {
        "schema_version": 1, "kind": kind, "pipeline": PIPELINE, "created_at": _now(),
        "python_policy": PYTHON_SOLVER_POLICY,
        "solver_model": QWEN_SOLVER_MODEL, "temperature": 0.0, "modes": ["qwen_python"],
        "output_token_budget_per_call": budget,
        "max_model_calls_per_question": max_model_calls,
        "max_python_calls_per_question": max_python_calls,
        "answer_formatting_policy": "verbatim-freeform-answer-v1",
        "formatter_model": None, "code_sha256": code_digest(), "records": [],
        "questions": [{"id": q["id"], "sha256": q["_sha256"], "split": q.get("split", "dev")}
                      for q in questions],
    }
    manifest["dataset_sha256"] = digest(manifest["questions"])
    write_new(output / "python-pipeline.json", manifest)
    try:
        client = client_factory(monitor.request_started)
        if client.model != QWEN_SOLVER_MODEL:
            raise HarnessError("This pipeline requires the configured Qwen solver.")
        manifest["temperature"] = client.temperature
        for question in questions:
            monitor.begin(question["id"])
            record = solve_python(client, question, python_tool=python_tool,
                                  max_model_calls=max_model_calls, max_python_calls=max_python_calls,
                                  budget=budget, progress=monitor.progress, strict_progress=True)
            record["pipeline"] = PIPELINE
            record["http_attempts"] = next(q["http_attempts"] for q in monitor.snapshot()["questions"]
                                           if q["id"] == question["id"])
            filename = f"predictions/qwen_python--{question['id']}.json"
            write_new(output / filename, record)
            manifest["records"].append({"file": filename, "sha256": digest(record)})
            monitor.finish_question(record)
        manifest["call_counts"] = monitor.snapshot()["counts"]
        write_new(output / "run.json", manifest)
        monitor.finish("complete" if all(q["status"] == "ok" for q in monitor.snapshot()["questions"])
                       else "complete_with_failures")
    except BaseException:
        monitor.finish("interrupted")
        raise
    return monitor.snapshot()


def pipeline_status(output: Path):
    """Read only the content-free monitor; never load answers or tool traces."""
    path = output / MONITOR_FILE
    if path.is_symlink():
        raise HarnessError("A pipeline monitor must not be a symlink.")
    value = read_record(path)
    def invalid():
        raise HarnessError("Invalid Qwen Python monitor metadata; no content was displayed.")

    def count(item, *, nullable=False):
        if item is None and nullable:
            return item
        if type(item) is not int or not 0 <= item <= 2**63 - 1:
            invalid()
        return item

    def numbers(item, keys, *, nullable=False):
        if not isinstance(item, dict) or set(item) != set(keys):
            invalid()
        return {key: count(item[key], nullable=nullable) for key in keys}

    if (not isinstance(value, dict) or value.get("pipeline") != PIPELINE
            or value.get("schema_version") != 1 or value.get("model") != QWEN_SOLVER_MODEL):
        invalid()
    policy = value.get("python_policy", LEGACY_PYTHON_SOLVER_POLICY)
    if not isinstance(policy, str) or policy not in PYTHON_SOLVER_POLICIES:
        invalid()
    if value.get("status") not in {"preparing", "running", "complete", "complete_with_failures", "interrupted"}:
        invalid()
    for key in ("started_at", "updated_at"):
        stamp = value.get(key)
        if not isinstance(stamp, str) or len(stamp) > 40:
            invalid()
        try:
            date = datetime.fromisoformat(stamp)
            if date.tzinfo is None:
                invalid()
        except ValueError:
            invalid()
    elapsed = value.get("elapsed_seconds")
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        invalid()
    count(value.get("pid"))
    limits = numbers(value.get("limits_per_question"), ("model_calls", "python_calls"))
    validate_limits(limits["model_calls"], limits["python_calls"], None)
    counts = numbers(value.get("counts"), COUNTERS)
    usage = numbers(value.get("usage"), ("input_tokens", "output_tokens"), nullable=True)
    questions = value.get("questions")
    if not isinstance(questions, list) or not 1 <= len(questions) <= 10000:
        invalid()
    public_questions, seen = [], set()
    for question in questions:
        if (not isinstance(question, dict) or not valid_id(question.get("id")) or question["id"] in seen
                or question.get("status") not in {"pending", "running", "ok", "failed", "interrupted"}
                or question.get("stage") not in {"pending", "starting", "queued_for_model", "waiting_for_model",
                                                 "model_returned", "running_python", "python_returned",
                                                 "finished", "interrupted"}):
            invalid()
        seen.add(question["id"])
        metrics = {key: count(question.get(key)) for key in COUNTERS}
        tokens = numbers(question.get("usage"), ("input_tokens", "output_tokens"), nullable=True)
        public_questions.append({key: question[key] for key in ("id", "status", "stage")} | metrics | {"usage": tokens})
    if any(counts[key] != sum(q[key] for q in public_questions) for key in COUNTERS):
        invalid()
    # Return a strict projection so later additions cannot leak local content.
    result = {key: value[key] for key in (
        "pipeline", "model", "status", "pid", "started_at", "updated_at", "elapsed_seconds",
        "limits_per_question", "counts", "usage")}
    result.update(counts=counts, usage=usage, limits_per_question=limits, questions=public_questions,
                  python_policy=policy, state_source="saved_checkpoint")
    return result
