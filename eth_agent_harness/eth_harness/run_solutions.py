"""Frozen solution PDF pages attached after solving; never used by solvers."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import uuid

from .exams import RUN_ID, _no_symlinks, _read_text
from .grading_adapters import StructuredAnswerAdapter
from .grading_contracts import validate_case, valid_question_id
from .image_assets import validate_image_snapshots
from .pdf_runs import _validate_pages, validate_document
from .storage import HarnessError, strict_json


_FIELDS = {"schema_version", "run_id", "exam_sha256", "document", "assignments", "page_images"}


def _identity(run):
    if (not isinstance(run, dict) or not isinstance(run.get("id"), str)
            or RUN_ID.fullmatch(run["id"]) is None
            or not isinstance(run.get("exam_sha256"), str)
            or re.fullmatch(r"[0-9a-f]{64}", run["exam_sha256"]) is None):
        raise HarnessError("Choose a valid saved solver run for solution pages.")
    return run["id"], run["exam_sha256"]


def _answers(run):
    # Reuse the solver boundary contract instead of depending on its storage schema.
    StructuredAnswerAdapter().adapt(run)
    return run["answers"]


def _assignments(items, answers, document):
    if not isinstance(items, list) or not items or len(items) > len(answers):
        raise HarnessError("Assign solution pages to at least one saved answer.")
    known = {answer["id"] for answer in answers}
    selected = {}
    for item in items:
        if (not isinstance(item, dict) or set(item) != {"answer_id", "pages"}
                or not valid_question_id(item["answer_id"])
                or item["answer_id"] not in known or item["answer_id"] in selected):
            raise HarnessError("Solution page assignments need unique saved answer IDs.")
        pages = item["pages"]
        if (not isinstance(pages, list) or not 1 <= len(pages) <= 8
                or any(type(page) is not int or not 1 <= page <= document["page_count"] for page in pages)
                or len(set(pages)) != len(pages)):
            raise HarnessError("Assign one to eight different solution pages within the selected PDF.")
        selected[item["answer_id"]] = list(pages)
    return [{"answer_id": answer["id"], "pages": selected[answer["id"]]}
            for answer in answers if answer["id"] in selected]


def _groups(run, answers):
    if run.get("source_mode") == "pdf_pages":
        mapping = run.get("pdf_answer_batches", {})
        return [{"id": batch["id"], "label": batch["label"],
                 "answer_ids": [answer["id"] for answer in answers
                                if mapping.get(answer["id"]) == batch["id"]]}
                for batch in run.get("pdf_batches", [])
                if any(mapping.get(answer["id"]) == batch["id"] for answer in answers)]
    grouped = {}
    for answer in answers:
        problem = answer["problem"]
        if problem not in grouped:
            grouped[problem] = {"id": "problem_" + hashlib.sha256(problem.encode("utf-8")).hexdigest()[:24],
                                "label": "Problem " + problem, "answer_ids": []}
        grouped[problem]["answer_ids"].append(answer["id"])
    return list(grouped.values())


def _question_images(run, identifier):
    if identifier in run.get("question_images", {}):
        return run["question_images"][identifier]
    batch = run.get("pdf_answer_batches", {}).get(identifier)
    return run.get("pdf_batch_images", {}).get(batch, [])


def _preflight(run, assignments, page_images):
    """Validate the combined question/solution pixels before saving anything."""
    answers = {answer["id"]: answer for answer in run["answers"]}
    for item in assignments:
        answer = answers[item["answer_id"]]
        validate_case({"question_id": answer["id"], "question": "Selected saved problem.", "context": "",
                       "answer": {"text": answer["answer"], "selected_option": answer["selected_option"]},
                       "reference_solution": "", "rubric": [], "images": _question_images(run, answer["id"]),
                       "reference_images": [page_images[str(page)] for page in item["pages"]]})


class RunSolutionStore:
    """Keep reference pages separate from immutable solver runs and assessments."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.area = self.root / "results" / "solution_pages"

    def _path(self, run):
        identifier, _ = _identity(run)
        path = self.area / (identifier + ".json")
        _no_symlinks(path)
        return path

    def has_saved_pages(self, run):
        return self._path(run).is_file()

    def _read(self, run):
        path = self._path(run)
        if not path.exists():
            return None
        try:
            record = strict_json(_read_text(path, None))
            if (not isinstance(record, dict) or set(record) != _FIELDS
                    or type(record["schema_version"]) is not int or record["schema_version"] != 1
                    or (record["run_id"], record["exam_sha256"]) != _identity(run)):
                raise HarnessError("Invalid solution page association.")
            document = validate_document(record["document"])
            assignments = _assignments(record["assignments"], _answers(run), document)
            pages = list(dict.fromkeys(page for item in assignments for page in item["pages"]))
            images = record["page_images"]
            if not isinstance(images, dict) or set(images) != {str(page) for page in pages}:
                raise HarnessError("Missing or unassigned saved solution page images.")
            for page in pages:
                _validate_pages([images[str(page)]], [page], document)
            _preflight(run, assignments, images)
            return {**record, "document": document, "assignments": assignments}
        except (HarnessError, KeyError, TypeError, ValueError, UnicodeError, OverflowError):
            raise HarnessError("Saved solution pages are damaged or do not belong to this solver run. Select them again.") from None

    def selection(self, run):
        identifier, _ = _identity(run)
        answers = _answers(run)
        record = self._read(run)
        document, assignments = None, []
        if record is not None:
            document, assignments = record["document"], record["assignments"]
        elif run.get("solution_pdf_document") is not None:
            document = validate_document(run["solution_pdf_document"])
            batches = {item["id"]: item for item in run.get("pdf_batches", [])}
            for answer in answers:
                batch = batches.get(run.get("pdf_answer_batches", {}).get(answer["id"]))
                if batch is not None and batch["solution_pages"]:
                    assignments.append({"answer_id": answer["id"], "pages": list(batch["solution_pages"])})
            if assignments:
                assignments = _assignments(assignments, answers, document)
        return {"run_id": identifier, "document": deepcopy(document), "assignments": deepcopy(assignments),
                "groups": _groups(run, answers), "saved": record is not None}

    def reusable_selection(self, run, source):
        """Project whole-group page selections onto the target run's answer IDs."""
        if (run["id"] == source["id"] or run["exam_id"] != source["exam_id"]
                or run["exam_sha256"] != source["exam_sha256"]
                or run.get("source_mode", "extracted") != source.get("source_mode", "extracted")):
            return None
        def keyed_groups(record, groups):
            # PDF run snapshots identify the ordered page groups, even when
            # individual plans assign different internal batch IDs.
            batches = {batch["id"]: (index, tuple(batch["pages"]))
                       for index, batch in enumerate(record.get("pdf_batches", []))}
            for group in groups:
                yield (batches.get(group["id"], group["id"]), group["label"]), group

        original = self.selection(source)
        by_answer = {item["answer_id"]: tuple(item["pages"]) for item in original["assignments"]}
        by_group = {}
        for key, group in keyed_groups(source, original["groups"]):
            pages = {by_answer.get(identifier) for identifier in group["answer_ids"]}
            # The editor applies one range to the whole group. A partial or
            # divergent source assignment cannot be copied as a group range.
            if len(pages) == 1 and None not in pages:
                by_group[key] = list(pages.pop())
        assignments, group_count = [], 0
        for key, group in keyed_groups(run, _groups(run, _answers(run))):
            pages = by_group.get(key)
            if pages:
                assignments.extend({"answer_id": identifier, "pages": pages} for identifier in group["answer_ids"])
                group_count += 1
        if not assignments:
            return None
        document = original["document"]
        return {"document": document, "assignments": _assignments(assignments, run["answers"], document),
                "group_count": group_count}

    def save(self, run, library, payload):
        identifier, exam_sha256 = _identity(run)
        answers = _answers(run)
        required = {"document_id", "assignments"}
        if (not isinstance(payload, dict) or not required <= payload.keys()
                or payload.keys() - required - {"document_sha256"}):
            raise HarnessError("Select a solution PDF and assign its pages to saved answers.")
        document = validate_document(library.document(payload["document_id"]))
        if (document["id"] != payload["document_id"]
                or payload.get("document_sha256", document["sha256"]) != document["sha256"]):
            raise HarnessError("The selected solution PDF changed. Select it again.")
        assignments = _assignments(payload["assignments"], answers, document)
        pages = list(dict.fromkeys(page for item in assignments for page in item["pages"]))
        page_images = {}
        # A large run may select many pages overall; every model input still has
        # at most eight solution images. Deduplicate across answers and batches.
        for index in range(0, len(pages), 8):
            batch = pages[index:index + 8]
            images = library.render(document["id"], batch, dpi=144)
            _validate_pages(images, batch, document)
            for page, image in zip(batch, images):
                page_images[str(page)] = validate_image_snapshots([image])[0]
        _preflight(run, assignments, page_images)
        record = {"schema_version": 1, "run_id": identifier, "exam_sha256": exam_sha256,
                  "document": document, "assignments": assignments, "page_images": page_images}
        path = self._path(run)
        temporary = self.area / ("." + uuid.uuid4().hex + ".tmp")
        try:
            _no_symlinks(self.area)
            self.area.mkdir(parents=True, exist_ok=True, mode=0o700)
            _no_symlinks(self.area)
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(record, stream, ensure_ascii=True, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            _no_symlinks(path)
            os.replace(temporary, path)
        except (OSError, UnicodeError, ValueError, TypeError):
            raise HarnessError("Cannot save solution pages locally.") from None
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        return self.selection(run)

    def apply(self, run, cases):
        """Apply reference pixels to detached grading cases, without source reads."""
        normalized = [validate_case(deepcopy(case)) for case in cases]
        record = self._read(run)
        if record is None:
            return normalized
        assignments = {item["answer_id"]: item["pages"] for item in record["assignments"]}
        result = []
        for case in normalized:
            pages = assignments.get(case["question_id"])
            if pages is not None:
                case["reference_images"] = [deepcopy(record["page_images"][str(page)]) for page in pages]
            result.append(validate_case(case))
        return result
