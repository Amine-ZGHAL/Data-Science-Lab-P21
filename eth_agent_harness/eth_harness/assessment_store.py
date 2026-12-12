"""Local assessment history. Input adapters and grading policy live elsewhere.

Each assessment owns a frozen input snapshot and checkpoints its results. Retrying
creates a new record; solver responses and manual grades are never changed here.
"""
from __future__ import annotations

import copy
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextvars import copy_context
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import uuid

from .exams import EXAM_ID, RUN_ID, MAX_RUN_BYTES, _no_symlinks, _read_text
from .grading_adapters import build_cases, response_sources, validate_response_sources
from .grading_contracts import (FAILURE_REASON, FAILURE_REVIEW_REASON, grading_mode,
                                valid_question_id, validate_case, validate_materials, validate_result)
from .grading_pipeline import MAJORITY_PROMPT_VERSION, PROMPT_VERSION
from .grading_diagnostics import error_diagnostic
from .exam_scoring import build_exam_score, validate_inventory
from .grading_preparation import validate_marking
from .question_controls import question_scope
from .storage import HarnessError, strict_json

ASSESSMENT_ID = re.compile(r"assessment_[0-9a-f]{32}\Z")
MAX_RECORD_BYTES = MAX_RUN_BYTES
MAX_ANSWER_CONCURRENCY = 4
IMAGE_FIELDS = ("images", "reference_images")
IMAGE_DESCRIPTOR_FIELDS = {"path", "sha256", "mime_type"}
HISTORY_WARNING = "Some saved assessments could not be loaded. Their files were preserved locally."
# The writer puts these fields before the potentially large grading snapshots.
HISTORY_HEADER = re.compile(
    rb'\s*\{\s*"id"\s*:\s*"assessment_[0-9a-f]{32}"\s*,'
    rb'\s*"run_id"\s*:\s*"run_[0-9a-f]{32}"\s*,'
    rb'\s*"exam_id"\s*:\s*"exam_[0-9a-f]{32}"\s*,'
    rb'\s*"exam_sha256"\s*:\s*"[0-9a-f]{64}"\s*,'
    rb'\s*"created_at"\s*:\s*"[^"\\]{1,80}"\s*(?=,)'
)


def _pack_images(record):
    """Deduplicate validated snapshots on disk without changing public cases."""
    stored = copy.deepcopy(record)
    assets = {}
    for case in stored["cases"]:
        for field in IMAGE_FIELDS:
            if field not in case:
                continue
            descriptors = []
            for image in case.get(field, []):
                data_url = image["data_url"]
                digest = image["sha256"]
                if digest in assets and assets[digest] != data_url:
                    raise HarnessError("Saved image content conflicts with its digest.")
                assets[digest] = data_url
                descriptors.append({key: image[key] for key in IMAGE_DESCRIPTOR_FIELDS})
            case[field] = descriptors
    if assets:
        stored["image_assets"] = assets
    return stored


def _inflate_images(record):
    """Restore detached canonical snapshots; old inline records need no migration."""
    if not isinstance(record, dict) or "image_assets" not in record:
        return copy.deepcopy(record)
    hydrated = copy.deepcopy(record)
    assets = hydrated.pop("image_assets")
    if (not isinstance(assets, dict)
            or any(not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                   or not isinstance(data_url, str) for digest, data_url in assets.items())
            or not isinstance(hydrated.get("cases"), list)):
        raise HarnessError("Invalid saved assessment image assets.")
    used = set()
    for case in hydrated["cases"]:
        if not isinstance(case, dict):
            raise HarnessError("Invalid saved assessment image case.")
        for field in IMAGE_FIELDS:
            if field not in case:
                continue
            if not isinstance(case[field], list):
                raise HarnessError("Invalid saved assessment image references.")
            for image in case[field]:
                if (not isinstance(image, dict) or set(image) != IMAGE_DESCRIPTOR_FIELDS
                        or not isinstance(image["sha256"], str) or image["sha256"] not in assets):
                    raise HarnessError("A saved assessment image reference is missing or invalid.")
                image["data_url"] = assets[image["sha256"]]
                used.add(image["sha256"])
    if used != set(assets):
        raise HarnessError("The saved assessment contains unreferenced image assets.")
    return hydrated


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


def needs_grading_retry(result):
    """A saved response can be valid yet still contain no substantive grade."""
    return result["status"] == "failed" or result["verdict"] == "unassessable"


def _failed(case, generated_reference=None, exception=None):
    return {"question_id": case["question_id"],
            "mode": grading_mode(case),
            "status": "failed", "points": None, "max_points": None, "scores": [],
            "verdict": "unassessable", "reason": FAILURE_REASON,
            "review_required": True, "review_reason": FAILURE_REVIEW_REASON,
            "reference_solution": generated_reference or case["reference_solution"],
            "reference_reused": generated_reference is not None,
            "usage": {"input_tokens": None, "output_tokens": None},
            "api_calls": 0, "latency_seconds": 0, "error": error_diagnostic(exception)}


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
        optional = {"grading_context", "exam_score", "kind", "printed_marking", "answer_concurrency",
                    "new_result_ids", "grouped_scoring", "response_sources"}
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
        concurrency = record.get("answer_concurrency", 1)
        if type(concurrency) is not int or not 1 <= concurrency <= min(MAX_ANSWER_CONCURRENCY, len(cases)):
            raise HarnessError("Invalid saved answer grading concurrency.")
        for case, material in zip(cases, materials):
            validate_case(case)
            if (case["question_id"] != material["answer_id"]
                    or case["rubric"] != material["rubric"]
                    or case["reference_solution"] != material["reference_solution"]):
                raise HarnessError("Assessment materials do not match the input snapshot.")
        grouped = record.get("grouped_scoring", {})
        if "grouped_scoring" in record:
            from .estimated_points import validate_grouped_inputs
            validate_grouped_inputs(grouped, materials, cases, record["grading_context"]["inventory"])
            if (not grouped["groups"] or grouped["original_marking"] != record.get("printed_marking")
                    or any(group["model"] != record["model"] for group in grouped["groups"])):
                raise HarnessError("Grouped scoring must retain its saved grader and original marking evidence.")
        sources = record.get("response_sources")
        if "response_sources" in record:
            composites = {group["representative_id"] for group in grouped.get("groups", [])}
            validate_response_sources(sources, [case for case in cases if case["question_id"] not in composites])
        original_sources = grouped.get("response_sources", sources)
        if record["input_sha256"] != self._input_hash(cases, sources):
            raise HarnessError("The assessment input snapshot is damaged.")
        results = record["results"]
        by_id = {case["question_id"]: case for case in cases}
        if "new_result_ids" in record:
            attempted = record["new_result_ids"]
            if (not isinstance(attempted, list) or any(not isinstance(item, str) or item not in by_id for item in attempted)
                    or len(set(attempted)) != len(attempted)):
                raise HarnessError("Invalid assessment continuation targets.")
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
            shared = result.get("voting", {}).get("group_question_ids")
            if shared and (identifier not in (sources or {}) or
                           any(original_sources.get(key) != sources[identifier] for key in shared)):
                raise HarnessError("Saved votes refer to a different solver response.")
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
            if not set(by_id) <= answer_ids or record.get("exam_score") != build_exam_score(
                    inventory, results, grouped_scoring=record.get("grouped_scoring")):
                raise HarnessError("The saved exam score does not match its question inventory and results.")
        if "printed_marking" in record:
            marking = validate_marking(record["printed_marking"])
            marking_inventory = (record["grouped_scoring"]["original_inventory"] if "grouped_scoring" in record
                                 else record.get("grading_context", {}).get("inventory", []))
            known = {item["question_id"] for item in marking_inventory}
            if not known or any(question["question_id"] not in known
                                for batch in marking["batches"] for question in batch["questions"]):
                raise HarnessError("Printed points must belong to the saved question inventory.")
        if record["status"] != "running":
            expected_status = ("complete" if expected_summary["failed"] == 0 else
                               "failed" if expected_summary["completed"] == 0 else "partial")
            if len(results) != len(cases) or record["status"] != expected_status:
                raise HarnessError("Invalid assessment completion status.")

    @staticmethod
    def _input_hash(cases, sources=None):
        digest = hashlib.sha256()
        encoder = json.JSONEncoder(ensure_ascii=True, sort_keys=True, allow_nan=False)
        inputs = cases if sources is None else {"cases": cases, "response_sources": sources}
        for part in encoder.iterencode(inputs):
            digest.update(part.encode())
        return digest.hexdigest()

    def _write(self, record):
        if "grading_context" in record:
            record["exam_score"] = build_exam_score(record["grading_context"]["inventory"], record["results"],
                                                    grouped_scoring=record.get("grouped_scoring"))
        self._validate(record, record["id"])
        path = self._path(record["id"])
        raw = (json.dumps(_pack_images(record), ensure_ascii=True, allow_nan=False, indent=2) + "\n").encode()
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
            record = _inflate_images(record)
            self._validate(record, identifier)
        except (HarnessError, TypeError, ValueError, KeyError, OverflowError):
            raise HarnessError("This saved assessment is missing, incomplete or damaged.") from None
        return record

    def _history_ids(self):
        _no_symlinks(self.area)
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
                    yield entry.name[:-5]
        except FileNotFoundError:
            return
        except OSError:
            raise HarnessError("Cannot list the local assessment history.") from None

    def _history(self):
        self.history_warnings = []
        records = []
        for identifier in self._history_ids():
            try:
                records.append(self.get(identifier))
            except HarnessError:
                self.history_warnings = [HISTORY_WARNING]
        return sorted(records, key=lambda record: record["created_at"], reverse=True)

    def _history_header(self, identifier):
        path = self._path(identifier)
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise HarnessError(HISTORY_WARNING)
                match = HISTORY_HEADER.match(stream.read(1024))
            if match:
                header = strict_json(match[0].decode("ascii") + "}")
                if header["id"] == identifier:
                    datetime.fromisoformat(header["created_at"])
                    return header
        except (OSError, ValueError):
            raise HarnessError(HISTORY_WARNING) from None
        return None

    def _latest_history(self, run, answer_labels):
        candidates, warnings = [], []
        for identifier in self._history_ids():
            try:
                header = self._history_header(identifier)
                # Older or reordered JSON can still be read by the normal loader.
                record = self.get(identifier) if header is None else None
                metadata = record if header is None else header
                if metadata["run_id"] == run["id"] or self._same_exam(metadata, run):
                    candidates.append((metadata["created_at"], identifier, metadata["run_id"], record))
            except HarnessError:
                warnings = [HISTORY_WARNING]
        latest = None
        materials = {}
        for _, identifier, run_id, record in sorted(candidates, key=lambda item: item[0], reverse=True):
            if run_id != run["id"] and len(materials) == len(answer_labels):
                continue
            try:
                record = record if record is not None else self.get(identifier)
            except HarnessError:
                warnings = [HISTORY_WARNING]
                continue
            if record.get("kind", "grading") == "test":
                continue
            if latest is None and record["run_id"] == run["id"]:
                latest = record
            self._reuse_materials(record, run, answer_labels, materials)
            if latest is not None and len(materials) == len(answer_labels):
                break
        return {"assessments": [latest] if latest is not None else [],
                "materials": list(materials.values()), "warnings": warnings}

    @staticmethod
    def _same_exam(record, run):
        return record["exam_id"] == run["exam_id"] and record["exam_sha256"] == run["exam_sha256"]

    def _reuse_materials(self, record, run, answer_labels, materials):
        if record.get("kind", "grading") == "test" or not self._same_exam(record, run):
            return
        grouped_ids = {group["representative_id"] for group in record.get("grouped_scoring", {}).get("groups", [])}
        for item in record["materials"]:
            identifier = item["answer_id"]
            if (identifier not in grouped_ids and identifier in answer_labels
                    and record["answer_labels"][identifier] == answer_labels[identifier]):
                materials.setdefault(identifier, item)

    def for_run(self, run, *, latest_only=False):
        answer_labels = {answer["id"]: {key: answer[key] for key in ("problem", "subproblem")}
                         for answer in run["answers"]}
        if latest_only:
            return self._latest_history(run, answer_labels)
        history = self._history()
        materials = {}
        for record in history:
            self._reuse_materials(record, run, answer_labels, materials)
        return {"assessments": [record for record in history if record["run_id"] == run["id"]],
                "materials": list(materials.values()), "warnings": list(self.history_warnings)}

    def grading_setups(self, run, assessment_id=None):
        """Copy editable materials from a single compatible, completed assessment."""
        answer_labels = {answer["id"]: {key: answer[key] for key in ("problem", "subproblem")}
                         for answer in run["answers"]}

        def compatible_materials(record):
            if record["status"] != "complete" or "grouped_scoring" in record:
                return []
            materials = {}
            self._reuse_materials(record, run, answer_labels, materials)
            if not any(item["rubric"] or item["reference_solution"].strip() for item in materials.values()):
                return []
            return list(materials.values())

        if assessment_id is not None:
            materials = compatible_materials(self.get(assessment_id))
            if not materials:
                raise HarnessError("This assessment has no reusable grading setup for the selected run.")
            return {"materials": materials}

        setups = []
        for identifier in self._history_ids():
            try:
                header = self._history_header(identifier)
                if header is not None and not self._same_exam(header, run):
                    continue
                record = self.get(identifier)
            except HarnessError:
                continue
            materials = compatible_materials(record)
            if materials:
                setups.append({**{key: record[key] for key in ("id", "run_id", "model", "created_at")},
                               "answer_count": len(materials)})
        return {"setups": sorted(setups, key=lambda setup: setup["created_at"], reverse=True)}

    def assess(self, run, materials, pipeline, progress=None, *, cases=None, inventory=None, kind="grading",
               printed_marking=None, concurrency=MAX_ANSWER_CONCURRENCY):
        self._validate_concurrency(concurrency)
        if kind not in {"grading", "test"}:
            raise HarnessError("Invalid assessment kind.")
        materials = validate_materials(materials)
        cases = build_cases(run, materials) if cases is None else [validate_case(case) for case in cases]
        selected = {case["question_id"] for case in cases}
        labels = {answer["id"]: {key: answer[key] for key in ("problem", "subproblem")}
                  for answer in run["answers"] if answer["id"] in selected}
        model, budget = pipeline.client.model, pipeline.budget
        validate_settings(model, budget)
        sources = response_sources(run, cases) if kind == "grading" else None
        record = {"id": "assessment_" + uuid.uuid4().hex,
                  "run_id": run["id"], "exam_id": run["exam_id"], "exam_sha256": run["exam_sha256"],
                  "created_at": datetime.now(timezone.utc).isoformat(), "model": model, "budget": budget,
                  "status": "running", "materials": copy.deepcopy(materials), "cases": copy.deepcopy(cases),
                  "results": [], "parent_id": None, "summary": _summary(cases, []),
                  "answer_labels": labels,
                  "schema_version": 1, "prompt_version": getattr(pipeline, "prompt_version", PROMPT_VERSION),
                  "kind": kind,
                  "input_sha256": self._input_hash(cases, sources)}
        if sources is not None:
            record["response_sources"] = sources
        if inventory is not None:
            record["grading_context"] = {"inventory": validate_inventory(inventory)}
            record["exam_score"] = build_exam_score(inventory, [])
        if printed_marking is not None:
            record["printed_marking"] = validate_marking(printed_marking)
        return self._execute(record, pipeline, progress, concurrency=concurrency)

    def point_resolution_source(self, identifier, run):
        """Check an explicit scoring-only upgrade without changing any records."""
        from .estimated_points import can_group
        parent = self.get(identifier)
        if (parent["status"] == "running" or parent.get("kind", "grading") != "grading"
                or parent.get("grouped_scoring") is not None or run.get("status") == "running"
                or parent["run_id"] != run["id"] or parent["exam_id"] != run["exam_id"]
                or parent["exam_sha256"] != run["exam_sha256"]
                or not can_group(parent)):
            raise HarnessError("Select a finished assessment with unresolved point allocations and saved answers.")
        history = self.for_run(run)
        if history.get("warnings"):
            raise HarnessError("Check unreadable assessment history before estimating point allocations.")
        if any(child.get("parent_id") == identifier and child.get("grouped_scoring") is not None
               for child in history["assessments"]):
            raise HarnessError("This assessment already has a saved point-resolution child; use that assessment.")
        if run.get("execution_mode") == "markdown_subquestions":
            from .solver_retry_policy import continuous_retry_candidates
            if any(item["eligible"] for item in continuous_retry_candidates(run)):
                raise HarnessError("Finish recoverable solver work before freezing parent-level point allocations.")
        return parent

    def resolve_points(self, identifier, run, pipeline, progress=None, *, concurrency=MAX_ANSWER_CONCURRENCY,
                       known_totals_only=False):
        """Freeze estimated allocations, then grade only the affected parent groups.

        This transition never modifies solver answers or old grades.
        Unaffected cases, grades, images and marking evidence remain unchanged.
        """
        from .estimated_points import can_auto_group, prepare_grouped_scoring
        self._validate_concurrency(concurrency)
        parent = self.point_resolution_source(identifier, run)
        if known_totals_only and not can_auto_group(parent):
            raise HarnessError("Automatic allocation requires completed grades and known problem totals.")
        if (pipeline.client.model != parent["model"]
                or getattr(pipeline, "prompt_version", PROMPT_VERSION) != parent["prompt_version"]
                or pipeline.budget != parent["budget"]):
            raise HarnessError("Point resolution must retain the saved grader and grading method.")
        prepared = prepare_grouped_scoring(run, parent["materials"], parent["cases"],
                                          parent["grading_context"]["inventory"], parent.get("printed_marking"),
                                          pipeline.client, progress=progress, known_totals_only=known_totals_only)
        grouped = prepared["grouped_scoring"]
        if not grouped or not grouped["groups"]:
            raise HarnessError("No complete parent question has safely resolvable point allocations.")
        changed = [group["representative_id"] for group in grouped["groups"]]
        removed = {identifier for group in grouped["groups"] for identifier in group["member_answer_ids"]}
        cases = prepared["cases"]
        record = copy.deepcopy(parent)
        if "response_sources" in record:
            record["response_sources"] = {key: source for key, source in record["response_sources"].items()
                                          if key not in removed}
        record.update(id="assessment_" + uuid.uuid4().hex, parent_id=parent["id"],
                      created_at=datetime.now(timezone.utc).isoformat(), status="running",
                      materials=prepared["materials"], cases=cases, grouped_scoring=grouped,
                      grading_context={"inventory": prepared["inventory"]},
                      results=[copy.deepcopy(result) for result in parent["results"]
                               if result["question_id"] not in removed],
                      new_result_ids=changed, input_sha256=self._input_hash(cases, record.get("response_sources")))
        record["answer_labels"] = {key: copy.deepcopy(parent["answer_labels"][key])
                                   for key in {case["question_id"] for case in cases}}
        for group in grouped["groups"]:
            record["answer_labels"][group["representative_id"]] = {"problem": group["problem"], "subproblem": ""}
        record["summary"] = _summary(cases, record["results"])
        return self._execute(record, pipeline, progress, concurrency=concurrency, question_ids=set(changed))

    def retryable(self, identifier, *, question_id=None):
        record = self.get(identifier)
        resolved = {result["question_id"] for result in record["results"] if not needs_grading_retry(result)}
        if question_id is None and all(case["question_id"] in resolved for case in record["cases"]):
            raise HarnessError("This assessment has no failed or unfinished answers to retry.")
        if record["prompt_version"] not in {PROMPT_VERSION, MAJORITY_PROMPT_VERSION}:
            raise HarnessError("The grading method has changed. Start a new assessment instead.")
        if question_id is not None:
            if (not valid_question_id(question_id)
                    or question_id not in {case["question_id"] for case in record["cases"]}):
                raise HarnessError("Select an answer from this assessment.")
        return record

    def continue_run(self, identifier, run, materials, cases, inventory, pipeline, progress=None,
                     *, concurrency=MAX_ANSWER_CONCURRENCY):
        """Grade only changed/new answers; keep original frozen evidence and grades.

        The caller validates solver ancestry and supplies new cases prepared from
        the original bound official solution map, never a replacement PDF.
        """
        self._validate_concurrency(concurrency)
        parent = self.get(identifier)
        if parent.get("grouped_scoring") is not None:
            raise HarnessError("Grouped parent grading cannot be continued with changed solver answers; create a new assessment.")
        if (parent["status"] == "running" or parent.get("kind", "grading") != "grading"
                or parent["run_id"] == run["id"] or parent["exam_id"] != run["exam_id"]
                or parent["exam_sha256"] != run["exam_sha256"]
                or parent["model"] != pipeline.client.model
                or parent["prompt_version"] != getattr(pipeline, "prompt_version", PROMPT_VERSION)
                or (pipeline.budget is not None and pipeline.budget != parent["budget"])):
            raise HarnessError("Continue only a finished assessment with its original exam and grader.")
        materials = validate_materials(materials)
        cases = [validate_case(case) for case in cases]
        previous_cases = {case["question_id"]: case for case in parent["cases"]}
        previous_materials = {item["answer_id"]: item for item in parent["materials"]}
        by_id = {case["question_id"]: case for case in cases}
        if not set(previous_cases) <= set(by_id):
            raise HarnessError("A solver retry removed previously assessed answers; keep their saved assessment.")
        changed = []
        for index, case in enumerate(cases):
            previous = previous_cases.get(case["question_id"])
            if previous is None:
                changed.append(case["question_id"])
            else:
                # Even changed answers retain the exact original question,
                # rubric, reference pixels and marking allocation.
                if case["answer"] != previous["answer"]:
                    changed.append(case["question_id"])
                cases[index] = {**copy.deepcopy(previous), "answer": copy.deepcopy(case["answer"])}
        materials = [copy.deepcopy(previous_materials.get(item["answer_id"], item)) for item in materials]
        selected = set(by_id)
        results = [copy.deepcopy(item) for item in parent["results"] if item["question_id"] not in changed]
        record = copy.deepcopy(parent)
        sources = response_sources(run, cases)
        if (("response_sources" in parent) != (sources is not None)
                or any(sources[key] != source for key, source in parent.get("response_sources", {}).items())):
            raise HarnessError("The continued assessment must retain its original solver question identities.")
        if sources is not None:
            record["response_sources"] = sources
        record.update(id="assessment_" + uuid.uuid4().hex, parent_id=parent["id"], run_id=run["id"],
                      created_at=datetime.now(timezone.utc).isoformat(), status="running", budget=pipeline.budget,
                      cases=cases, materials=materials, results=results, new_result_ids=changed,
                      input_sha256=self._input_hash(cases, sources), summary=_summary(cases, results),
                      grading_context={"inventory": validate_inventory(inventory)},
                      answer_labels={answer["id"]: {key: answer[key] for key in ("problem", "subproblem")}
                                     for answer in run["answers"] if answer["id"] in selected})
        return self._execute(record, pipeline, progress, concurrency=concurrency, question_ids=set(changed))

    def retry(self, identifier, pipeline, progress=None, *, concurrency=MAX_ANSWER_CONCURRENCY,
              question_id=None):
        self._validate_concurrency(concurrency)
        parent = self.retryable(identifier, question_id=question_id)
        if parent["prompt_version"] != getattr(pipeline, "prompt_version", PROMPT_VERSION):
            raise HarnessError("Retries must use the original grading method.")
        if (parent["model"] != pipeline.client.model or
                (pipeline.budget is not None and parent["budget"] != pipeline.budget)):
            raise HarnessError("Retries must use the original grader model; a previous token cap can only be removed.")
        record = copy.deepcopy(parent)
        record.update(id="assessment_" + uuid.uuid4().hex, parent_id=parent["id"],
                      created_at=datetime.now(timezone.utc).isoformat(), status="running",
                      budget=pipeline.budget)
        # Keep checkpoints until replaced, including a saved independent
        # reference. An explicit selection requests a fresh grade at any status.
        record["summary"] = _summary(record["cases"], record["results"])
        return self._execute(record, pipeline, progress, concurrency=concurrency,
                             question_id=question_id)

    @staticmethod
    def _validate_concurrency(concurrency):
        if type(concurrency) is not int or not 1 <= concurrency <= MAX_ANSWER_CONCURRENCY:
            raise HarnessError("Choose one to four simultaneous answer assessments.")

    def _execute(self, record, pipeline, progress, *, concurrency=MAX_ANSWER_CONCURRENCY,
                 question_id=None, question_ids=None):
        completed = {item["question_id"] for item in record["results"] if not needs_grading_retry(item)}
        todo = [case for case in record["cases"]
                if (case["question_id"] in question_ids if question_ids is not None else
                    case["question_id"] == question_id if question_id is not None
                    else case["question_id"] not in completed)]
        if "new_result_ids" in record:
            record["new_result_ids"] = [case["question_id"] for case in todo]
        sources = record.get("response_sources", {})
        groups = {}
        for case in todo:
            identifier = case["question_id"]
            key = (identifier in sources, sources.get(identifier, identifier))
            groups.setdefault(key, []).append(case)
        jobs = list(groups.items())
        workers = min(concurrency, len(jobs)) if jobs else 1
        record["answer_concurrency"] = workers
        self._write(record)  # Freeze grading inputs and any point readings before voting.
        by_id = {item["question_id"]: item for item in record["results"]}
        previous_results = dict(by_id)

        def saved_reference(case):
            previous = previous_results.get(case["question_id"])
            reference = (previous["reference_solution"] if previous and previous["mode"] == "reference_free"
                         and previous["reference_solution"].strip() else None)
            if reference is not None:
                generation = previous.get("voting", {}).get("reference_generation")
                if generation is not None and generation["status"] not in {"generated", "reused"}:
                    # A nonempty guess can accompany assessable=false. Never
                    # promote that rejected reference into an accepted one.
                    reference = None
                elif (generation is None and not previous["reference_reused"]
                      and previous["api_calls"] < 2):
                    # Legacy reference-free responses have no generation
                    # metadata; an unreused reference is usable only once the
                    # separate assessment request was actually attempted.
                    reference = None
            return reference

        def grade(job):
            (shared, source), cases = job
            references = {case["question_id"]: ref for case in cases if (ref := saved_reference(case)) is not None}
            # The three votes share one pause control, even for a multi-label response.
            with question_scope(source, "grading"):
                try:
                    if shared:
                        options = {"generated_references": references} if references else {}
                        results = pipeline.grade_group(copy.deepcopy(cases), **options)
                    else:
                        options = {"generated_reference": references[source]} if references else {}
                        results = [pipeline.grade(copy.deepcopy(cases[0]), **options)]
                    if not isinstance(results, list) or len(results) != len(cases):
                        raise HarnessError("Incomplete grading response.")
                    return [validate_result(result, case) for result, case in zip(results, cases)]
                except Exception as exc:
                    # Never persist provider exceptions, credentials or response bodies.
                    return [_failed(case, references.get(case["question_id"]), exc) for case in cases]

        pending, next_job, finished = {}, 0, len(record["cases"]) - len(todo)

        def announce():
            if progress:
                progress(f"Grading answers: {finished} of {len(record['cases'])} finished; "
                         f"{len(pending)} in progress (up to {workers} simultaneous responses)")

        if todo:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="answer-grader") as executor:
                def fill_slots():
                    nonlocal next_job
                    while len(pending) < workers and next_job < len(jobs):
                        pending[executor.submit(copy_context().run, grade, jobs[next_job])] = next_job
                        next_job += 1

                fill_slots()
                announce()
                while pending:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in sorted(done, key=pending.__getitem__):
                        pending.pop(future)
                        results = future.result()
                        by_id.update((item["question_id"], item) for item in results)
                        finished += len(results)
                        # Only this coordinator updates and saves the shared record.
                        record["results"] = [by_id[item["question_id"]] for item in record["cases"]
                                             if item["question_id"] in by_id]
                        record["summary"] = _summary(record["cases"], record["results"])
                        self._write(record)
                        fill_slots()
                        announce()
        # An interrupted parent may have other answers with no checkpoint yet.
        # Preserve their lack of a grade without silently sending more requests;
        # a terminal child needs an ungraded result for every frozen case.
        for case in record["cases"]:
            if case["question_id"] not in by_id:
                by_id[case["question_id"]] = _failed(case)
        record["results"] = [by_id[case["question_id"]] for case in record["cases"]]
        record["summary"] = _summary(record["cases"], record["results"])
        record["status"] = ("complete" if record["summary"]["failed"] == 0 else
                            "failed" if record["summary"]["completed"] == 0 else "partial")
        self._write(record)
        return record
