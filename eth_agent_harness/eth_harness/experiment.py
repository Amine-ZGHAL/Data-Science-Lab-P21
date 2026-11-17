"""Persist baseline experiments locally without overwriting earlier results.

PLACEHOLDER: paired harness execution is preserved for offline prototype tests;
public entry points permit only baseline runs. Historical paired runs can still
be loaded and graded.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import os
import platform

from .solver import solve
from .storage import HarnessError, confined, digest, read_record, valid_id, write_new


def code_digest() -> str:
    return digest({p.name: digest(p.read_bytes()) for p in sorted(Path(__file__).parent.glob("*.py"))})


def run_experiment(client, questions: list[dict], output: Path, modes: list[str],
                   budget: int | None = None, kind: str = "live_swissai") -> dict:
    if not questions or not modes or len(set(modes)) != len(modes) or set(modes) - {"baseline", "harness"}:
        raise HarnessError("Select questions and valid, distinct experiment modes.")
    if len({q["id"] for q in questions}) != len(questions):
        raise HarnessError("Duplicate question identifiers.")
    if any(not valid_id(q["id"]) for q in questions):
        raise HarnessError("Invalid question identifier.")
    if budget is not None and (type(budget) is not int or budget < 512):
        raise HarnessError("An optional output-token budget must be an integer of at least 512.")
    if "harness" in modes and (budget is None or budget > 32768):
        raise HarnessError("The placeholder harness requires an explicit output-token budget of 512..32768.")
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    manifest = {"schema_version": 1, "kind": kind, "created_at": datetime.now(timezone.utc).isoformat(),
                "solver_model": client.model, "temperature": client.temperature, "modes": modes,
                "total_output_token_budget": budget,
                "harness_plan_budget": budget * 3 // 8 if budget is not None else None,
                "harness_final_budget": budget - budget * 3 // 8 if budget is not None else None,
                "python": platform.python_version(),
                "code_sha256": code_digest(), "records": [],
                "questions": [{"id": q["id"], "sha256": q["_sha256"], "split": q.get("split", "dev")} for q in questions]}
    manifest["dataset_sha256"] = digest(manifest["questions"])
    # Alternate order to reduce systematic time/order bias. No answer feedback across modes.
    for index, question in enumerate(questions):
        for mode in (modes if index % 2 == 0 else list(reversed(modes))):
            record = solve(client, question, mode, budget)
            filename = f"predictions/{mode}--{question['id']}.json"
            write_new(output / filename, record)
            manifest["records"].append({"file": filename, "sha256": digest(record)})
    # Only a completed run has run.json. Interrupted runs remain available for inspection.
    write_new(output / "run.json", manifest)
    return manifest


def load_run(directory: Path) -> tuple[dict, list[dict]]:
    manifest = read_record(confined(directory / "run.json", directory))
    required = {"schema_version", "kind", "solver_model", "questions", "records", "modes", "dataset_sha256"}
    if not isinstance(manifest, dict) or not required <= set(manifest) or manifest["schema_version"] != 1:
        raise HarnessError("Unsupported run manifest.")
    if manifest["kind"] not in {"live_swissai", "synthetic_offline"}:
        raise HarnessError("Unrecognized experiment kind.")
    if not isinstance(manifest["modes"], list) or not manifest["modes"] or set(manifest["modes"]) - {"baseline", "harness", "qwen_python"}:
        raise HarnessError("Invalid run modes.")
    if "qwen_python" in manifest["modes"]:
        from .python_solver import LEGACY_PYTHON_SOLVER_POLICY, PYTHON_SOLVER_POLICIES, QWEN_SOLVER_MODEL
        python_policy = manifest.get("python_policy", LEGACY_PYTHON_SOLVER_POLICY)
        if (manifest.get("pipeline") != "qwen-python-v1" or manifest["modes"] != ["qwen_python"]
                or manifest["solver_model"] != QWEN_SOLVER_MODEL
                or not isinstance(python_policy, str) or python_policy not in PYTHON_SOLVER_POLICIES):
            raise HarnessError("Invalid separate Qwen Python pipeline provenance.")
    if len(manifest["modes"]) != len(set(manifest["modes"])):
        raise HarnessError("Duplicate run modes.")
    if digest(manifest["questions"]) != manifest["dataset_sha256"]:
        raise HarnessError("Run question manifest has changed.")
    questions = {q["id"]: q for q in manifest["questions"]}
    if len(questions) != len(manifest["questions"]) or not questions:
        raise HarnessError("Invalid run question identifiers.")
    expected = {(key, mode) for key in questions for mode in manifest["modes"]}
    records, actual = [], set()
    for entry in manifest["records"]:
        record = read_record(confined(directory / entry["file"], directory))
        if digest(record) != entry["sha256"]:
            raise HarnessError("Saved predictions have changed since the experiment.")
        key = (record["id"], record["mode"])
        if key not in expected or key in actual or record["question_sha256"] != questions[record["id"]]["sha256"]:
            raise HarnessError("Saved predictions do not match the run manifest.")
        if record["split"] != questions[record["id"]]["split"] or record["status"] not in {"ok", "failed"}:
            raise HarnessError("Invalid saved prediction status or split.")
        if record["mode"] == "qwen_python" and (record.get("policy") != python_policy
                or record.get("pipeline") != manifest["pipeline"]):
            raise HarnessError("Saved Python predictions do not match the run's execution policy.")
        actual.add(key)
        records.append(record)
    if actual != expected:
        raise HarnessError("Incomplete run: every question/mode must have a record.")
    return manifest, records


def evaluate_run(directory: Path, answers: dict, method: str, *, questions=None, client=None,
                 grader_budget: int | None = None, evaluation_name="evaluation") -> Path:
    from .evaluation import grade_numeric, grade_rubric, summarize

    if grader_budget is not None and (type(grader_budget) is not int or grader_budget < 512):
        raise HarnessError("An optional grader output-token budget must be an integer of at least 512.")
    manifest, records = load_run(directory)
    if "qwen_python" in manifest["modes"] and method == "numeric":
        raise HarnessError("Qwen Python answers are free-form. Use separate rubric grading; numeric fields are not inferred.")
    if not valid_id(evaluation_name):
        raise HarnessError("Use a short alphanumeric evaluation name.")
    question_ids = {q["id"] for q in manifest["questions"]}
    if not question_ids <= set(answers):
        raise HarnessError("Reference answers are missing for some run questions.")
    if method not in {"numeric", "rubric"}:
        raise HarnessError("Unknown grading method.")
    for key in question_ids:
        if method not in answers[key]:
            raise HarnessError("A selected question lacks the requested grading specification.")
    by_id = {q["id"]: q for q in questions or []}
    if method == "rubric":
        if client is None:
            raise HarnessError("Rubric grading requires an explicitly selected Swiss AI grader.")
        for q in manifest["questions"]:
            if q["id"] not in by_id or by_id[q["id"]]["_sha256"] != q["sha256"]:
                raise HarnessError("Grading questions differ from the solver inputs.")
    output = directory / evaluation_name
    output.mkdir(exist_ok=False, mode=0o700)
    grades = []
    # Blind to mode and counterbalance grader request ordering separately from solving.
    grouped = {(r["id"], r["mode"]): r for r in records}
    ordered = []
    for index, q in enumerate(manifest["questions"]):
        modes = list(reversed(manifest["modes"])) if index % 2 == 0 else manifest["modes"]
        ordered.extend(grouped[(q["id"], mode)] for mode in modes)
    for record in ordered:
        prediction = record["prediction"] if record["status"] == "ok" else None
        if method == "numeric":
            grade = grade_numeric(prediction, answers[record["id"]])
        else:
            grade = grade_rubric(client, by_id[record["id"]], prediction,
                                 answers[record["id"]], max_tokens=grader_budget)
        grade.update(id=record["id"], mode=record["mode"], question_sha256=record["question_sha256"])
        write_new(output / f"{record['mode']}--{record['id']}.json", grade)
        grades.append(grade)
    report = {"kind": manifest["kind"], "method": method, "solver_model": manifest["solver_model"],
              "solver_output_token_budget": manifest.get("total_output_token_budget"),
              "pipeline": manifest.get("pipeline"),
              "python_policy": manifest.get("python_policy", "qwen-python-v1") if "qwen_python" in manifest["modes"] else None,
              "solver_output_token_budget_per_call": manifest.get("output_token_budget_per_call"),
              "solver_call_counts": manifest.get("call_counts"),
              "grader_model": client.model if method == "rubric" else None,
              "grader_output_token_budget": grader_budget if method == "rubric" else None,
              "created_at": datetime.now(timezone.utc).isoformat(), "code_sha256": code_digest(),
              "run_sha256": digest(manifest), "references_sha256": digest({key: answers[key] for key in sorted(question_ids)}),
              "summary": summarize(records, grades), "splits": {}}
    for split in ("dev", "test"):
        subset = [r for r in records if r["split"] == split]
        keys = {(r["id"], r["mode"]) for r in subset}
        if subset:
            report["splits"][split] = summarize(subset, [g for g in grades if (g["id"], g["mode"]) in keys])
    write_new(output / "report.json", report)
    write_report_markdown(output / "report.md", report)
    return output


def write_report_markdown(path: Path, report: dict) -> None:
    lines = ["# Local experiment comparison", ""]
    if report["kind"] == "synthetic_offline":
        lines += ["**SCRIPTED OFFLINE FIXTURE — these numbers are not model performance.**", ""]
    if report.get("pipeline") == "qwen-python-v1":
        cap = report.get("solver_output_token_budget_per_call")
        budget_note = (f"Qwen Python output-token ceiling per model turn: {cap}." if cap is not None else
                       "Qwen Python has no application output-token cap per turn; model and Python call counts are bounded separately.")
    elif "solver_output_token_budget" not in report:
        budget_note = "Output-token ceilings are recorded in the original run manifest."
    elif report["solver_output_token_budget"] is None:
        budget_note = "No application output-token cap was requested for the solver. Provider and model limits still apply."
    elif {"baseline", "harness"} <= set(report["summary"]["modes"]):
        budget_note = "Both modes have the same total output-token ceiling. Input tokens, calls and runtime differ."
    else:
        budget_note = f"Solver output-token ceiling: {report['solver_output_token_budget']}."
    lines += [f"Grading: {report['method']}. Solver: `{report['solver_model']}`.", "",
              budget_note, "",
              "| Mode | Questions | Score (%) | Failures | Review flags | Input tokens | Output tokens | Seconds |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for mode, result in report["summary"]["modes"].items():
        usage = result["usage"]
        lines.append(f"| {mode} | {result['count']} | {result['mean_question_percent']:.2f} | {result['failures']} | "
                     f"{result['review_count']} | {usage['input_tokens']} | {usage['output_tokens']} | {result['latency_seconds']:.2f} |")
    paired = report["summary"]["paired"]
    if paired:
        lines += ["", f"Paired mean improvement: **{paired['mean_percentage_point_lift']:+.2f} percentage points**.",
                  f"Wins / ties / losses: {paired['wins']} / {paired['ties']} / {paired['losses']}."]
    lines += ["", "Failures remain in the denominator with zero credit. Unknown token usage is shown as None.",
              "Numeric scores measure one final value and exact requested unit; rubric scores are provisional.",
              "Inspect local grade files and manually audit each mode. Review flags are not calibrated confidence.",
              "See report.json for separate development/test results, point-weighted scores and grader usage.",
              "Use held-out questions and repeated runs before drawing conclusions. Never tune on test answers.",
              "Keep this report and all results private.", ""]
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
