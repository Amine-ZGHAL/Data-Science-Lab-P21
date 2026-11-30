"""Endpoint provenance safeguards, using invented failed question groups only."""
from copy import deepcopy
import unittest

from eth_harness.retry_models import (BASE_QWEN_MODEL, QWEN_FP8_MODEL,
                                     effective_question_models, validate_override_ancestry,
                                     validate_question_model_overrides, validate_retry_model_override)
from eth_harness.storage import HarnessError
from eth_harness.markdown_subquestions import DIAGRAM_POLICY


def source():
    return {"id": "run_parent", "model": BASE_QWEN_MODEL, "formatter_model": BASE_QWEN_MODEL,
            "solver_pipeline": "qwen_python", "python_policy": "qwen-python-persistent-v3",
            "execution_mode": "markdown_subquestions", "answer_formatting_policy": "verbatim-answer-format-v1",
            "subquestion_plan": {"policy": "markdown-numbered-groups-v1", "questions": [
                {"id": "A", "depends_on": []}, {"id": "B", "depends_on": []}]},
            "markdown_results": [{"question_id": "A", "status": "ok", "api_calls": 1, "answers": []},
                                 {"question_id": "B", "status": "failed", "api_calls": 1, "answers": [],
                                  "solver_request": {"status": "failed", "api_calls": 1}}]}


def child(parent):
    value = deepcopy(parent)
    value.update(id="run_child", parent_id=parent["id"], retried_part={"question_id": "B"},
                 question_model_overrides={"B": {"solver_model": QWEN_FP8_MODEL,
                                                  "formatter_model": QWEN_FP8_MODEL}})
    value["markdown_results"] = value["markdown_results"][:1]
    return value


class RetryModelProvenanceTests(unittest.TestCase):
    def test_diagram_plan_allows_only_the_authorized_failed_leaf_endpoint_retry(self):
        parent = source()
        parent["subquestion_plan"]["policy"] = DIAGRAM_POLICY
        validate_retry_model_override(parent, "B", QWEN_FP8_MODEL)
        value = child(parent)
        validate_override_ancestry(parent, value)
        self.assertEqual(effective_question_models(value, "B")["solver_model"], QWEN_FP8_MODEL)
        with self.assertRaises(HarnessError):
            validate_retry_model_override(parent, "A", QWEN_FP8_MODEL)
        parent["subquestion_plan"]["policy"] = "unknown-diagram-policy"
        with self.assertRaises(HarnessError):
            validate_retry_model_override(parent, "B", QWEN_FP8_MODEL)

    def test_legacy_defaults_and_selected_effective_pair(self):
        parent = source()
        validate_retry_model_override(parent, "B", QWEN_FP8_MODEL)
        value = child(parent)
        validate_override_ancestry(parent, value)
        self.assertEqual(effective_question_models(value, "A")["solver_model"], BASE_QWEN_MODEL)
        self.assertEqual(effective_question_models(value, "B"), value["question_model_overrides"]["B"])
        self.assertNotIn("question_model_overrides", parent)

    def test_successful_or_unattempted_work_cannot_be_selected(self):
        parent = source()
        with self.assertRaises(HarnessError):
            validate_retry_model_override(parent, "A", QWEN_FP8_MODEL)
        parent["markdown_results"][1]["solver_request"]["api_calls"] = 0
        with self.assertRaises(HarnessError):
            validate_retry_model_override(parent, "B", QWEN_FP8_MODEL)

    def test_descendant_scope_and_foreign_endpoint_rejected(self):
        parent = source()
        parent["subquestion_plan"]["questions"].append({"id": "C", "depends_on": ["B"]})
        with self.assertRaises(HarnessError):
            validate_retry_model_override(parent, "B", QWEN_FP8_MODEL)
        with self.assertRaises(HarnessError):
            validate_retry_model_override(source(), "B", "unapproved/model")

    def test_copied_results_and_original_input_cannot_change(self):
        parent = source()
        for key in ("result", "model", "subquestion_plan"):
            with self.subTest(key=key):
                value = child(parent)
                if key == "result":
                    value["markdown_results"][0]["api_calls"] = 2
                elif key == "model":
                    value["model"] = QWEN_FP8_MODEL
                else:
                    value["subquestion_plan"]["questions"][0]["depends_on"] = ["B"]
                with self.assertRaises(HarnessError):
                    validate_override_ancestry(parent, value)

    def test_provenance_cannot_disappear_or_spread_to_other_questions(self):
        parent = child(source())
        value = deepcopy(parent)
        value.update(id="run_next", parent_id=parent["id"])
        del value["question_model_overrides"]
        with self.assertRaises(HarnessError):
            validate_override_ancestry(parent, value)
        value = child(source())
        value["question_model_overrides"]["A"] = deepcopy(value["question_model_overrides"]["B"])
        with self.assertRaises(HarnessError):
            validate_override_ancestry(source(), value)

    def test_override_requires_child_provenance_and_supported_policy(self):
        for field, replacement in (("parent_id", None), ("python_policy", "qwen-python-v1")):
            with self.subTest(field=field):
                value = child(source())
                value[field] = replacement
                with self.assertRaises(HarnessError):
                    validate_question_model_overrides(value)


if __name__ == "__main__":
    unittest.main()
