import json
import unittest
from eth_harness.preparation_diagnostics import preparation_status


class PreparationDiagnosticsTests(unittest.TestCase):
    def record(self, *, status="invalid_output", error="invented private response"):
        return {"execution_mode": "markdown_subquestions", "status": "failed",
                "markdown_split": None, "subquestion_plan": None,
                "question_preparation": {"status": status, "error": error, "api_calls": 1},
                "answers": [], "markdown_results": [], "answer_selection_results": {}}

    def test_invalid_model_plan_is_retryable_without_disclosing_text(self):
        result = preparation_status(self.record())
        self.assertEqual(("question_split", "invalid_plan", True),
                         (result["stage"], result["code"], result["retryable"]))
        self.assertNotIn("private", json.dumps(result))

    def test_confirmed_504_is_excluded(self):
        result = preparation_status(self.record(status="failed", error="API request failed (HTTP 504); no retry was attempted."))
        self.assertEqual(("http_504", 504, False), (result["code"], result["http_status"], result["retryable"]))

    def test_running_preparation_cannot_retry(self):
        record = self.record(); record["status"] = "running"
        self.assertFalse(preparation_status(record)["retryable"])

    def test_successful_solver_work_is_never_reprepared(self):
        record = self.record(); record["answers"] = [{"id": "invented"}]
        self.assertEqual("saved_solver_work", preparation_status(record)["code"])
        self.assertFalse(preparation_status(record)["retryable"])

    def test_diagram_and_valid_plan_require_no_new_preparation(self):
        record = self.record(); record["subquestion_plan"] = {"questions": [{"id": "q"}]}
        self.assertEqual("prepared", preparation_status(record)["code"])
        record["markdown_preflight_error"] = "invented diagram error"
        self.assertEqual("invalid_diagrams", preparation_status(record)["code"])
        self.assertFalse(preparation_status(record)["retryable"])

    def test_subquestion_failure_keeps_coarse_split(self):
        record = self.record(); record["markdown_split"] = {"questions": [{"id": "p"}]}
        record["subquestion_preparation"] = record.pop("question_preparation")
        self.assertEqual("subquestion_plan", preparation_status(record)["stage"])
