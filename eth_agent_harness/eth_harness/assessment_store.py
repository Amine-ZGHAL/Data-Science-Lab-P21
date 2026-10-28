"""Local assessment history. Input adapters and grading policy live elsewhere.

Each assessment owns a frozen input snapshot and checkpoints its results. Retrying
creates a new record; solver responses and manual grades are never changed here.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import uuid

from .exams import EXAM_ID, RUN_ID, MAX_RUN_BYTES, _no_symlinks, _read_text
from .grading_adapters import build_cases
from .grading_contracts import (FAILURE_REASON, FAILURE_REVIEW_REASON, grading_mode,
                                validate_case, validate_materials, validate_result)
from .grading_pipeline import MAJORITY_PROMPT_VERSION, PROMPT_VERSION
from .exam_scoring import build_exam_score, validate_inventory
from .storage import HarnessError, strict_json

ASSESSMENT_ID = re.compile(r"assessment_[0-9a-f]{32}\Z")
MAX_RECORD_BYTES = MAX_RUN_BYTES


def validate_settings(model, budget, *, allow_default=False):
    if (not isinstance(model, str) or len(model) > 512
            or (not allow_default and not model.strip())
            or any(ord(char) < 32 for char in model)):
        raise HarnessError("Select a valid grader model ID.")
    if budget is not None and (type(budget) is not int or budget < 512):
        raise HarnessError("An optional grader output budget must be an integer of at least 512.")


def _summary(cases, results):
    completed = [item for item in results if item["status"] != "failed"]
    scored = [item for item in completed if item["points"] is not None]
    return {"completed": len(completed), "failed": len(results) - len(completed),
            "total": len(cases), "scored_count": len(scored),
            "points": sum(item["points"] for item in scored) if scored else None,
            "max_points": sum(item["max_points"] for item in scored) if scored else None}


def _failed(case, generated_reference=None):
    return {"question_id": case["question_id"],
            "mode": grading_mode(case),
            "status": "failed", "points": None, "max_points": None, "scores": [],
            "verdict": "unassessable", "reason": FAILURE_REASON,
            "review_required": True, "review_reason": FAILURE_REVIEW_REASON,
            "reference_solution": generated_reference or case["reference_solution"],
            "reference_reused": generated_reference is not None,
            "usage": {"input_tokens": None, "output_tokens": None},
            "api_calls": 0, "latency_seconds": 0}


class AssessmentStore:
    def __init__(self, root: Path):
        # Construction discovers neither exams nor history and never loads keys.
        self.area = Path(root) / "results" / "assessments"
        self.history_warnings: list[str] = []

    def _path(self, identifier):
        if not isinstance(identifier, str) or ASSESSMENT_ID.fullmatch(identifier) is None:
            raise HarnessError("Invalid assessment identifier.")
        path = self.area / (identifier + ".json")
        _no_symlinks(path)
        return path

    def _validate(self, record, identifier):
        keys = {"id", "run_id", "exam_id", "exam_sha256", "created_at", "model", "budget",
                "status", "materials", "cases", "results", "parent_id", "summary",
                "schema_version", "prompt_version", "input_sha256", "answer_labels"}
        optional = {"grading_context", "exam_score", "kind"}
        if (not isinstance(record, dict) or not keys <= set(record) or set(record) - keys - optional
                or record["id"] != identifier
                or type(record["schema_version"]) is not int or record["schema_version"] != 1
                or not isinstance(record["prompt_version"], str)
                or not record["prompt_version"] or len(record["prompt_version"]) > 100
                or not isinstance(record["run_id"], str) or not RUN_ID.fullmatch(record["run_id"])
                or not isinstance(record["exam_id"], str) or not EXAM_ID.fullmatch(record["exam_id"])
                or not isinstance(record["exam_sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", record["exam_sha256"])
                or not isinstance(record["created_at"], str) or len(record["created_at"]) > 80
                or record["status"] not in ("running", "complete", "partial", "failed")
                or (record["parent_id"] is not None and
                    (not isinstance(record["parent_id"], str) or not ASSESSMENT_ID.fullmatch(record["parent_id"])))):
            raise HarnessError("Invalid assessment record.")
        if record.get("kind", "grading") not in {"grading", "test"}:
            raise HarnessError("Invalid assessment kind.")
        datetime.fromisoformat(record["created_at"])
        validate_settings(record["model"], record["budget"])
        materials = validate_materials(record["materials"])
        cases = record["cases"]
        if not isinstance(cases, list) or len(cases) != len(materials):
            raise HarnessError("Invalid assessment cases.")
        for case, material in zip(cases, materials):
            validate_case(case)
            if (case["question_id"] != material["answer_id"]
                    or case["rubric"] != material["rubric"]
                    or case["reference_solution"] != material["reference_solution"]):
                raise HarnessError("Assessment materials do not match the input snapshot.")
        if record["input_sha256"] != self._input_hash(cases):
            raise HarnessError("The assessment input snapshot is damaged.")
        results = record["results"]
        by_id = {case["question_id"]: case for case in cases}
        labels = record["answer_labels"]
        if not isinstance(labels, dict) or set(labels) != set(by_id):
            raise HarnessError("Invalid assessment answer labels.")
        for label in labels.values():
            if (not isinstance(label, dict) or set(label) != {"problem", "subproblem"}
                    or any(not isinstance(value, str) or len(value) > 80 for value in label.values())
                    or not label["problem"].strip()):
                raise HarnessError("Invalid assessment answer labels.")
        seen = set()
        if not isinstance(results, list) or len(results) > len(cases):
            raise HarnessError("Invalid assessment results.")
        for result in results:
            identifier = result.get("question_id") if isinstance(result, dict) else None
            if not isinstance(identifier, str) or identifier not in by_id or identifier in seen:
                raise HarnessError("Invalid or duplicate assessment result.")
            validate_result(result, by_id[identifier])
            seen.add(identifier)
        expected_summary = _summary(cases, results)
        if record["summary"] != expected_summary:
            raise HarnessError("Invalid assessment totals.")
        if "grading_context" in record or "exam_score" in record:
            context = record.get("grading_context")
            if not isinstance(context, dict) or set(context) != {"inventory"}:
                raise HarnessError("Invalid saved exam grading inventory.")
            inventory = validate_inventory(context["inventory"])
            answer_ids = {item["answer_id"] for item in inventory if item["answer_id"] is not None}
            if not set(by_id) <= answer_ids or record.get("exam_score") != build_exam_score(inventory, results):
                raise HarnessError("The saved exam score does not match its question inventory and results.")
        if record["status"] != "running":
            expected_status = ("complete" if expected_summary["failed"] == 0 else
                               "failed" if expected_summary["completed"] == 0 else "partial")
            if len(results) != len(cases) or record["status"] != expected_status:
                raise HarnessError("Invalid assessment completion status.")

    @staticmethod
    def _input_hash(cases):
        raw = json.dumps(cases, ensure_ascii=True, sort_keys=True, allow_nan=False).encode()
        return hashlib.sha256(raw).hexdigest()

    def _write(self, record):
        if "grading_context" in record:
            record["exam_score"] = build_exam_score(record["grading_context"]["inventory"], record["results"])
        self._validate(record, record["id"])
        path = self._path(record["id"])
        raw = (json.dumps(record, ensure_ascii=True, allow_nan=False, indent=2) + "\n").encode()
        if len(raw) > MAX_RECORD_BYTES:
            raise HarnessError("This assessment exceeds the local storage limit. Select fewer answers.")
        temporary = self.area / ("." + uuid.uuid4().hex + ".tmp")
        try:
            self.area.mkdir(parents=True, exist_ok=True, mode=0o700)
            _no_symlinks(self.area)
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            _no_symlinks(path)
            os.replace(temporary, path)
        except OSError:
            raise HarnessError("Cannot save the assessment locally.") from None
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def get(self, identifier):
        path = self._path(identifier)
        try:
            record = strict_json(_read_text(path, MAX_RECORD_BYTES))
            self._validate(record, identifier)
        except (HarnessError, TypeError, ValueError, KeyError, OverflowError):
            raise HarnessError("This saved assessment is missing, incomplete or damaged.") from None
        return record

    def _history(self):
        _no_symlinks(self.area)
        self.history_warnings = []
        if not self.area.exists():
            return []
        records = []
        count = 0
        try:
            with os.scandir(self.area) as entries:
                for entry in entries:
                    if (not entry.name.endswith(".json")
                            or not ASSESSMENT_ID.fullmatch(entry.name[:-5])
                            or not entry.is_file(follow_symlinks=False)):
                        continue
                    count += 1
                    if count > 10000:
                        raise HarnessError("Assessment history exceeds the 10000-file limit.")
                    try:
                        records.append(self.get(entry.name[:-5]))
                    except HarnessError:
                        self.history_warnings = ["Some saved assessments could not be loaded. Their files were preserved locally."]
        except OSError:
            raise HarnessError("Cannot list the local assessment history.") from None
        return sorted(records, key=lambda record: record["created_at"], reverse=True)

    def for_run(self, run):
        history = self._history()
        answer_labels = {answer["id"]: {key: answer[key] for key in ("problem", "subproblem")}
                         for answer in run["answers"]}
        materials = {}
        for record in history:
            if record.get("kind", "grading") == "test":
                continue
            if record["exam_id"] == run["exam_id"] and record["exam_sha256"] == run["exam_sha256"]:
                for item in record["materials"]:
                    if (item["answer_id"] in answer_labels and
                            record["answer_labels"][item["answer_id"]] == answer_labels[item["answer_id"]]):
                        materials.setdefault(item["answer_id"], item)
        return {"assessments": [record for record in history if record["run_id"] == run["id"]],
                "materials": list(materials.values()), "warnings": list(self.history_warnings)}

    def assess(self, run, materials, pipeline, progress=None, *, cases=None, inventory=None, kind="grading"):
        if kind not in {"grading", "test"}:
            raise HarnessError("Invalid assessment kind.")
        materials = validate_materials(materials)
        cases = build_cases(run, materials) if cases is None else [validate_case(case) for case in cases]
        selected = {case["question_id"] for case in cases}
        labels = {answer["id"]: {key: answer[key] for key in ("problem", "subproblem")}
                  for answer in run["answers"] if answer["id"] in selected}
        model, budget = pipeline.client.model, pipeline.budget
        validate_settings(model, budget)
        record = {"id": "assessment_" + uuid.uuid4().hex,
                  "run_id": run["id"], "exam_id": run["exam_id"], "exam_sha256": run["exam_sha256"],
                  "created_at": datetime.now(timezone.utc).isoformat(), "model": model, "budget": budget,
                  "status": "running", "materials": copy.deepcopy(materials), "cases": copy.deepcopy(cases),
                  "results": [], "parent_id": None, "summary": _summary(cases, []),
                  "answer_labels": labels,
                  "schema_version": 1, "prompt_version": getattr(pipeline, "prompt_version", PROMPT_VERSION),
                  "kind": kind,
                  "input_sha256": self._input_hash(cases)}
        if inventory is not None:
            record["grading_context"] = {"inventory": validate_inventory(inventory)}
            record["exam_score"] = build_exam_score(inventory, [])
        return self._execute(record, pipeline, progress)

    def retryable(self, identifier):
        record = self.get(identifier)
        if record["status"] == "complete":
            raise HarnessError("This assessment has no failed or unfinished answers to retry.")
        if record["prompt_version"] not in {PROMPT_VERSION, MAJORITY_PROMPT_VERSION}:
            raise HarnessError("The grading method has changed. Start a new assessment instead.")
        return record

    def retry(self, identifier, pipeline, progress=None):
        parent = self.retryable(identifier)
        if parent["prompt_version"] != getattr(pipeline, "prompt_version", PROMPT_VERSION):
            raise HarnessError("Retries must use the original grading method.")
        if (parent["model"] != pipeline.client.model or
                (pipeline.budget is not None and parent["budget"] != pipeline.budget)):
            raise HarnessError("Retries must use the original grader model; a previous token cap can only be removed.")
        record = copy.deepcopy(parent)
        record.update(id="assessment_" + uuid.uuid4().hex, parent_id=parent["id"],
                      created_at=datetime.now(timezone.utc).isoformat(), status="running",
                      budget=pipeline.budget)
        # Keep failed checkpoints until replaced, including an independent
        # reference already generated before a failed comparison request.
        record["summary"] = _summary(record["cases"], record["results"])
        return self._execute(record, pipeline, progress)

    def _execute(self, record, pipeline, progress):
        self._write(record)  # Freeze inputs before the first network call.
        completed = {item["question_id"] for item in record["results"] if item["status"] != "failed"}
        for index, case in enumerate(record["cases"], 1):
            if case["question_id"] in completed:
                continue
            if progress:
                progress(f"Assessing answer {index} of {len(record['cases'])}")
            previous = next((item for item in record["results"] if item["question_id"] == case["question_id"]), None)
            reference = (previous["reference_solution"] if previous and previous["mode"] == "reference_free"
                         and previous["reference_solution"].strip() else None)
            try:
                options = {"generated_reference": reference} if reference is not None else {}
                result = pipeline.grade(copy.deepcopy(case), **options)
                validate_result(result, case)
            except Exception:
                # Never persist provider exceptions, credentials or response bodies.
                result = _failed(case, reference)
            if previous is not None:
                record["results"][record["results"].index(previous)] = result
            else:
                record["results"].append(result)
            record["summary"] = _summary(record["cases"], record["results"])
            self._write(record)
        record["status"] = ("complete" if record["summary"]["failed"] == 0 else
                            "failed" if record["summary"]["completed"] == 0 else "partial")
        self._write(record)
        return record
