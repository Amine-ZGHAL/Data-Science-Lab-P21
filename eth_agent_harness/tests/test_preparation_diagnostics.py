import json
import unittest
from eth_harness.preparation_diagnostics import diagram_preparation_summary, preparation_status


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

    def test_v3_preflight_distinguishes_source_mapping_and_assets(self):
        record = self.record()
        record["markdown_preflight_error"] = "invented private source detail"
        record["subquestion_plan"] = {
            "policy": "markdown-numbered-groups-diagrams-v3", "questions": [{"id": "q"}],
            "source_selection": {"status": "blocked"}, "diagram_coverage": {"status": "blocked"}}
        result = preparation_status(record)
        self.assertEqual(("source_selection", "source_boundaries_need_review", False),
                         (result["stage"], result["code"], result["retryable"]))
        record["subquestion_plan"]["source_selection"]["status"] = "complete"
        self.assertEqual("diagram_mapping_incomplete", preparation_status(record)["code"])
        record["subquestion_plan"]["diagram_coverage"]["status"] = "complete"
        self.assertEqual("diagram_assets_unavailable", preparation_status(record)["code"])
        self.assertNotIn("private", json.dumps(result))

    def test_v3_summary_exposes_only_fixed_counts_not_source_or_locations(self):
        secret = "INVENTED_PRIVATE_CONTENT"
        record = {"subquestion_plan": {
            "policy": "markdown-numbered-groups-diagrams-v3",
            "source_selection": {"status": "blocked", "excluded_ranges": [
                {"start_line": 42, "end_line": 99, "reason": "solution_section", "text": secret}],
                "review_ranges": [{"reason": "uncertain_solution_boundary"}]},
            "diagram_descriptions": [{"id": secret, "text": secret}],
            "diagram_coverage": {"status": "blocked", "unmapped_refs": [secret],
                "ambiguous_refs": [], "reason_counts": {"solution_section": 1,
                    "uncertain_solution_boundary": 1, secret: 7, "unmapped_description": secret}}}}
        result = diagram_preparation_summary(record)["diagram_preparation"]
        self.assertEqual(result["excluded_region_count"], 1)
        self.assertEqual(result["review_region_count"], 1)
        self.assertEqual(result["description_count"], 1)
        self.assertEqual(result["unmapped_count"], 1)
        self.assertEqual(result["reason_counts"], {"solution_section": 1, "uncertain_solution_boundary": 1})
        self.assertNotIn(secret, json.dumps(result))
        self.assertNotIn("start_line", json.dumps(result))
        record["subquestion_plan"]["policy"] = "markdown-numbered-groups-diagrams-v2"
        self.assertEqual({}, diagram_preparation_summary(record))

    def test_v3_source_review_before_plan_is_nonretryable_and_content_free(self):
        record = self.record()
        record.update(markdown_preflight_error="invented private detail", markdown_source_review={
            "code": "empty_selected_target", "source_selection": {"status": "complete",
                "excluded_ranges": [], "review_ranges": [], "reason_counts": {}},
            "target_ranges": [{"start_line": 5, "end_line": 9}]})
        diagnostic = preparation_status(record)
        self.assertEqual(("source_boundaries_need_review", False, False),
                         (diagnostic["code"], diagnostic["retryable"], diagnostic["has_valid_plan"]))
        summary = diagram_preparation_summary(record)["diagram_preparation"]
        self.assertEqual(summary["source_status"], "blocked")
        self.assertEqual(summary["mapping_status"], "not_prepared")
        self.assertEqual(summary["reason_counts"], {"question_removed_by_source_separation": 1})
        self.assertNotIn("private", json.dumps(summary))
