"""Remove chosen local run records and their assessments, without touching inputs.

The UI owns the active-job guard. This module confines every operation to the
result stores, validates the complete selection, and stages renames before commit.
"""
from __future__ import annotations

import os
from pathlib import Path
import stat
import tempfile

from .assessment_store import ASSESSMENT_ID
from .exams import RUN_ID, _no_symlinks, _read_text
from .storage import HarnessError, strict_json


DAMAGED_ASSESSMENT_WARNING = (
    "Some saved assessments could not be associated with a run and were preserved locally."
)
CLEANUP_WARNING = (
    "The selected records were removed from history, but some staged files could not be cleaned up."
)


def validate_run_ids(run_ids) -> list[str]:
    """Require explicit, unique record identifiers rather than paths or globs."""
    if (not isinstance(run_ids, list) or not run_ids
            or any(not isinstance(identifier, str) or RUN_ID.fullmatch(identifier) is None
                   for identifier in run_ids)
            or len(set(run_ids)) != len(run_ids)):
        raise HarnessError("Select one or more unique saved exam runs to delete.")
    return list(run_ids)


def _regular_file(path: Path):
    _no_symlinks(path)
    try:
        info = path.lstat()
    except OSError:
        raise HarnessError("A selected saved record is missing or cannot be accessed.") from None
    if not stat.S_ISREG(info.st_mode):
        raise HarnessError("Only regular saved record files can be deleted.")
    return info


def _same_file(path: Path, original) -> None:
    current = _regular_file(path)
    if (current.st_dev, current.st_ino) != (original.st_dev, original.st_ino):
        raise HarnessError("A selected saved record changed. Refresh the history and try again.")


def _areas(exam_store, assessment_store) -> tuple[Path, Path]:
    root = Path(exam_store.root)
    runs = root / "results" / "exams"
    assessments = root / "results" / "assessments"
    if Path(exam_store.area) != runs or Path(assessment_store.area) != assessments:
        raise HarnessError("Saved records must use the application's own result directories.")
    for directory in (runs, assessments):
        _no_symlinks(directory)
        if directory.exists() and not directory.is_dir():
            raise HarnessError("The saved record location is not a directory.")
    return runs, assessments


def _assessment_targets(area: Path, selected: set[str]):
    targets = []
    damaged = False
    if not area.exists():
        return targets, damaged
    try:
        with os.scandir(area) as entries:
            names = sorted(entry.name for entry in entries
                           if entry.name.endswith(".json")
                           and ASSESSMENT_ID.fullmatch(entry.name[:-5]) is not None)
    except OSError:
        raise HarnessError("Cannot list the local assessment history.") from None
    for name in names:
        path = area / name
        try:
            info = _regular_file(path)
            record = strict_json(_read_text(path, None))
            run_id = record.get("run_id") if isinstance(record, dict) else None
            if not isinstance(run_id, str) or RUN_ID.fullmatch(run_id) is None:
                raise HarnessError("The saved assessment has no valid run association.")
            if run_id in selected:
                targets.append((path, info))
        except (HarnessError, TypeError, ValueError, KeyError, OverflowError):
            # Association is deliberately independent of the full grading schema:
            # a damaged result remains removable when its run_id is identifiable.
            # Unknown records are preserved, never guessed to belong to a run.
            damaged = True
    return targets, damaged


def _remove_empty_directories(directories) -> bool:
    complete = True
    for directory in reversed(directories):
        try:
            directory.rmdir()
        except OSError:
            complete = False
    return complete


def _stage_and_remove(targets) -> bool:
    directories = []
    staged = []
    by_area = {}
    try:
        for source, original in targets:
            area = source.parent
            if area not in by_area:
                _no_symlinks(area)
                directory = Path(tempfile.mkdtemp(prefix=".deleting-", dir=area))
                directories.append(directory)
                by_area[area] = directory
            _same_file(source, original)
            destination = by_area[area] / source.name
            os.rename(source, destination)
            staged.append((source, destination))
    except (OSError, HarnessError):
        restored = True
        for source, destination in reversed(staged):
            try:
                _no_symlinks(source)
                # Never overwrite a record created since staging began.
                if source.exists():
                    restored = False
                    continue
                os.rename(destination, source)
            except (OSError, HarnessError):
                restored = False
        _remove_empty_directories(directories)
        if not restored:
            raise HarnessError("Deletion could not finish or fully restore the staged records. Their staged files were preserved locally.") from None
        raise HarnessError("The selected records could not be deleted; their files were restored.") from None

    # Once every rename succeeded, the history change is committed. A cleanup
    # failure must not report that the deletion was rolled back or hide records
    # that are still present under their original IDs.
    cleaned = True
    for _, destination in staged:
        try:
            destination.unlink()
        except OSError:
            cleaned = False
    return _remove_empty_directories(directories) and cleaned


def delete_runs(exam_store, assessment_store, run_ids) -> dict:
    """Delete exactly the selected saved runs plus directly attached assessments.

    Saved solution-page attachments are removed with their run. Source documents,
    PDF plans, retry descendants, and other runs are untouched.
    Solver records need not pass their content schema to be removed. Callers
    must hold their active-job lock until this operation has completed.
    """
    selected = validate_run_ids(run_ids)
    runs_area, assessments_area = _areas(exam_store, assessment_store)
    targets = []
    for identifier in selected:
        path = runs_area / (identifier + ".json")
        targets.append((path, _regular_file(path)))
        solution_path = runs_area.parent / "solution_pages" / (identifier + ".json")
        _no_symlinks(solution_path)
        if solution_path.exists():
            targets.append((solution_path, _regular_file(solution_path)))
    assessments, damaged = _assessment_targets(assessments_area, set(selected))
    targets.extend(assessments)
    cleaned = _stage_and_remove(targets)
    warnings = [DAMAGED_ASSESSMENT_WARNING] if damaged else []
    if not cleaned:
        warnings.append(CLEANUP_WARNING)
    return {"deleted_ids": selected, "assessment_count": len(assessments), "warnings": warnings}
