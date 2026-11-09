"""Read-only, content-free accuracy export for an explicit public batch snapshot.

The existing local store validates frozen assessments internally. No question,
answer, reference, rubric, item identifier, or free-text diagnostic is exported.
This module never starts the UI/coordinator, loads credentials, or makes requests.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

from .assessment_store import ASSESSMENT_ID, AssessmentStore
from .exam_accuracy import aggregate_exam_accuracy
from .storage import HarnessError

ROOT = Path(__file__).resolve().parent.parent
FIELDS = {"id", "exam_id", "exam_label", "model", "run_id", "assessment_id", "score"}


def export_snapshot(manifest, store):
    """Return aggregates for only the explicitly selected frozen assessments."""
    if (not isinstance(manifest, dict) or set(manifest) != {"batch_id", "items"}
            or not re.fullmatch(r"batch_[0-9a-f]{32}", manifest.get("batch_id", ""))
            or not isinstance(manifest["items"], list) or not manifest["items"]):
        raise HarnessError("Invalid aggregate export manifest.")
    seen = set()
    for item in manifest["items"]:
        if (not isinstance(item, dict) or set(item) != FIELDS
                or not isinstance(item["assessment_id"], str)
                or ASSESSMENT_ID.fullmatch(item["assessment_id"]) is None
                or item["assessment_id"] in seen
                or not isinstance(item["score"], dict)):
            raise HarnessError("Invalid aggregate export selection.")
        seen.add(item["assessment_id"])
    rows = []
    for item in manifest["items"]:
        record = store.get(item["assessment_id"])
        if (record["run_id"] != item["run_id"] or record["exam_id"] != item["exam_id"]
                or "exam_score" not in record
                or any(record["exam_score"].get(k) != v for k, v in item["score"].items())):
            raise HarnessError("Saved assessment does not match the public score snapshot.")
        rows.append({k: item[k] for k in FIELDS - {"score"}} | {
            "accuracy": aggregate_exam_accuracy(record["exam_score"])})
    return {"batch_id": manifest["batch_id"],
            "exported_at_utc": datetime.now(timezone.utc).isoformat(), "items": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    try:
        manifest = json.loads(args.manifest.read_text())
        result = export_snapshot(manifest, AssessmentStore(ROOT))
        print(json.dumps(result, allow_nan=False))
    except Exception:
        # Keep source paths, record values and validation details out of output.
        print("Aggregate export unavailable: validation or local processing failed.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
