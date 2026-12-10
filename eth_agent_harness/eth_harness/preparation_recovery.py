"""Retry failed preparation from frozen source, never from saved answers."""
from copy import deepcopy
import hashlib
import uuid

from .storage import HarnessError
from .preparation_diagnostics import preparation_status

FROZEN_FIELDS = ("exam_id", "exam_title", "exam_filename", "exam_sha256", "exam_markdown",
                 "model", "budget", "reasoning_effort", "solver_pipeline", "python_settings",
                 "python_policy", "solver_input_policy", "answer_selection", "plan_verify",
                 "answer_formatting_policy", "formatter_model", "requested_subquestion_policy", "course_retrieval")


def validate_preparation_ancestry(parent, child):
    if (not preparation_status(parent)["retryable"]
            or child.get("preparation_parent_id") != parent["id"]
            or child.get("id") == parent["id"] or "parent_id" in child
            or any(parent.get(key) != child.get(key) for key in FROZEN_FIELDS)):
        raise HarnessError("Preparation recovery must retain the original empty solver checkpoint and configuration.")
    if ("preparation_image_inventory" in parent
            and child.get("preparation_image_inventory") != parent["preparation_image_inventory"]):
        raise HarnessError("Preparation recovery changed the saved diagram snapshots.")
    pending = child.get("status") == "running" and child.get("question_preparation") is None
    if parent.get("markdown_split") is not None and not pending:
        if child.get("markdown_split") != parent["markdown_split"]:
            raise HarnessError("Preparation recovery changed an already valid whole-problem split.")
        old, new = parent["question_preparation"], child.get("question_preparation") or {}
        if (new.get("raw_response") != old.get("raw_response") or new.get("source") != "cached"
                or new.get("api_calls") != 0
                or child.get("structuring_model") != parent.get("structuring_model")
                or child.get("split_reused_from") != (parent.get("split_reused_from") or parent["id"])):
            raise HarnessError("Preparation recovery must reuse the saved whole-problem preparation.")


def validate_unfinished_preparation(parent, child):
    """Recognize only the pristine checkpoint written before preparation calls.

    A manual interrupted-launch receipt may continue from its finished parent.
    The child remains unchanged: no returned outcome or request count is invented,
    and a successful whole-problem preparation is reused from the parent.
    """
    if (child.get("status") != "running"
            or child.get("execution_mode") != "markdown_subquestions"
            or any(child.get(field) is not None for field in
                   ("markdown_split", "question_preparation", "structuring_model",
                    "subquestion_plan", "subquestion_preparation", "subquestion_structuring_model"))
            or any(child.get(field) for field in
                   ("answers", "markdown_results", "answer_selection_results", "plan_verify_results", "grade_history",
                    "markdown_question_images", "question_images", "markdown_preflight_error"))
            or any(field in child for field in
                   ("solver_questions", "markdown_answer_questions", "markdown_question_statuses"))
            or child.get("grading", {}).get("items") or child.get("grading", {}).get("finalized")
            or child.get("raw_response") != "" or child.get("error") is not None
            or child.get("api_calls") != 0
            or child.get("usage") != {"input_tokens": 0, "output_tokens": 0}
            or child.get("latency_seconds") != 0
            or any(child.get("python_counts", {}).values())
            or "preparation_image_inventory" not in child):
        raise HarnessError("The interrupted preparation is not an empty saved checkpoint; inspect its returned outcome before another attempt.")
    validate_preparation_ancestry(parent, child)


def retryable_preparation(store, run_id):
    parent = store.run(run_id)
    if not preparation_status(parent)["retryable"] or parent.get("grading", {}).get("items"):
        raise HarnessError("Only failed non-504 preparation without solver answers can be retried.")
    return parent


def retry_preparation(store, run_id, client, *, preparation_factory=None,
                      formatter_factory=None, judge_factory=None, progress=None):
    from .exams import _now, _read_text, MAX_EXAM_BYTES
    from .image_assets import load_markdown_images
    from .markdown_runs import _validated_images
    from .markdown_subquestion_runs import run_subquestions
    parent = retryable_preparation(store, run_id)
    if (getattr(client, "model", None) != parent["model"]
            or getattr(client, "reasoning_effort", None) != parent.get("reasoning_effort")):
        raise HarnessError("Preparation recovery requires the original solver model and reasoning setting.")
    course_rows = None
    if parent.get("course_retrieval"):
        from .course_retrieval import load_course_chunks
        config, course_rows = load_course_chunks(store.root, parent["course_retrieval"]["filename"])
        if config != parent["course_retrieval"]:
            raise HarnessError("Restore the original course chunks file before retrying preparation.")
    images = parent.get("preparation_image_inventory")
    if images is None:
        source = store._sources().get(parent["exam_id"])
        if (source is None or source.name == "questions.json"
                or hashlib.sha256(_read_text(source, MAX_EXAM_BYTES).encode("utf-8")).hexdigest() != parent["exam_sha256"]):
            raise HarnessError("Restore the unchanged original Markdown source before recovering its preparation.")
        # Legacy preparation failures predate image snapshots. No solver has
        # seen these diagrams yet; freeze them before the first solving pass.
        images = load_markdown_images(source, parent["exam_markdown"])
    images = list(_validated_images(images).values())
    coarse = None
    if parent.get("markdown_split") is not None:
        coarse = {"split": deepcopy(parent["markdown_split"]),
                  "preparation": deepcopy(parent["question_preparation"]),
                  "structuring_model": parent["structuring_model"],
                  "origin_run_id": parent.get("split_reused_from") or parent["id"]}
    child = deepcopy(parent)
    child.update(id="run_" + uuid.uuid4().hex, preparation_parent_id=parent["id"],
                 preparation_image_inventory=images, created_at=_now(), status="running", error=None,
                 markdown_split=None, question_preparation=None, structuring_model=None,
                 subquestion_plan=None, subquestion_preparation=None, subquestion_structuring_model=None,
                 api_calls=0, usage={"input_tokens": 0, "output_tokens": 0}, latency_seconds=0)
    for key in ("split_reused_from", "subquestions_reused_from"):
        child.pop(key, None)
    validate_preparation_ancestry(parent, child)
    store._write(child)
    return run_subquestions(store, child, client, preparation_factory=preparation_factory,
                           formatter_factory=formatter_factory if parent.get("formatter_model") else None,
                           judge_factory=judge_factory,
                           image_inventory=images, progress=progress, numbered_groups=True,
                           frozen_coarse=coarse, course_rows=course_rows)
