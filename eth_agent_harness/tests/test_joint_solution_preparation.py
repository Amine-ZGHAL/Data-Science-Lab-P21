"""One preparation request for synthetic PDF pages and printed points."""

import base64
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from eth_harness import joint_solution_preparation as joint
from eth_harness.client import ClientError, Completion
from eth_harness.grading_preparation import JOINT_POLICY
from eth_harness.pdf_pages import PdfLibrary
from eth_harness.preparation_diagnostics import PreparationFailure
from eth_harness.storage import HarnessError
from test_pdf_pages import invented_pdf
from test_question_solver import FakeClient, completed


def numbered_pages(raw, pages, dpi):
    images = []
    for page in pages:
        with Image.new("RGB", (180, 120), (20 * page, 80, 100)) as image:
            stream = io.BytesIO()
            image.save(stream, format="PNG")
            images.append(stream.getvalue())
    return images


class JointSolutionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        invented_pdf(root / "Invented_sol.pdf", count=9)
        self.library = PdfLibrary(root, renderer=numbered_pages)
        self.document = self.library.document(self.library.catalog()[0]["id"])
        self.inventory = [{"question_id": key} for key in ("nested_a", "nested_b", "whole")]
        self.groups = [
            {"problem_id": "problem_1", "problem": "1",
             "question_ids": ["nested_a", "nested_b"], "subproblems": ["a", "b"]},
            {"problem_id": "problem_2", "problem": "2",
             "question_ids": ["whole"], "subproblems": [""]},
        ]
        self.run_data = {"exam_markdown": "1 (5 points): a (2 pt), b (3 pt). 2 (4 pt).",
                         "answers": [{"answer": "PRIVATE_CANDIDATE"}],
                         "feedback": "PRIVATE_FEEDBACK"}
        self.hints = {"problem_1": [{"page": 7, "bbox": [0, 0, 1, 0.5]}]}
        headings = patch.object(joint, "heading_hints", return_value=self.hints)
        headings.start()
        self.addCleanup(headings.stop)
        # Reverse problem and target order so a positional join would swap scores.
        self.response = {
            "grading_context": [],
            "rules": {"r": "Credit correct steps."}, "warnings": ["Check choice order."],
            "problems": {
                "problem_2": {"regions": [[7, 0, 0.5, 1, 1], 9], "total": [4, "2 (4 pt)"],
                              "points": {"q3": [4, "2 (4 pt)", ""]}, "unsupported": ""},
                "problem_1": {"regions": "proposal", "total": [5, "1 (5 points)"],
                              "points": {"q2": [3, "b (3 pt)", "r"], "q1": [2, "a (2 pt)", "r"]},
                              "unsupported": ""},
            },
        }

    def prepare(self, client):
        return joint.extract_joint(self.run_data, self.library, self.document,
                                   self.inventory, self.groups, client)

    def test_heading_crop_wins_even_if_model_renumbers_or_redraws_it(self):
        for box in ([[1, 0, 0, .99, .31]], [9], [[7, .3, 1]], []):
            self.response["problems"]["problem_1"]["regions"] = box
            rows, marking = self.prepare(FakeClient(completed(self.response)))
            self.assertEqual(rows[0]["regions"], self.hints["problem_1"])
            self.assertEqual([r["page"] for r in rows[1]["regions"]], [7, 9])
            self.assertTrue(any("printed-heading" in w for w in marking["warnings"]))

    def test_unique_quote_repairs_bad_page_and_box_before_validation(self):
        self.response["grading_context"] = [
            {"regions": [[2, .29, 1, .68]], "targets": "all", "instruction": "Credit correct steps."}]
        client = FakeClient(completed(self.response))
        box = [1, .08, .42, .89, .72]
        with patch.object(joint, "locate_quotes", return_value=[[box]]):
            rows, _ = self.prepare(client)
        self.assertEqual(len(client.calls), 1)
        for row, group in zip(rows, self.groups):
            self.assertEqual(row["grading_regions"],
                             [{"page": 1, "bbox": box[1:], "question_ids": group["question_ids"]}])

    def test_unmatched_quote_warns_and_never_guesses_a_missing_coordinate(self):
        self.response["grading_context"] = [
            {"regions": [1], "targets": "all", "instruction": "Credit correct steps."}]
        with patch.object(joint, "locate_quotes", return_value=[None]):
            _, marking = self.prepare(FakeClient(completed(self.response)))
            self.assertTrue(any("uniquely locate" in w for w in marking["warnings"]))
            self.response["grading_context"][0]["regions"] = [[1, .29, 1, .68]]
            self.assert_invalid(completed(self.response))

    def test_expand_and_merge_adjacent_exam_wide_scoring_lines(self):
        self.response["grading_context"] = [
            {"regions": [[1, .08, .42, .66, .7]], "targets": "all", "instruction": "Mark one."},
            {"regions": [[1, .08, .71, .65, .76]], "targets": "all", "instruction": "Wrong gives zero."}]
        rows, marking = self.prepare(FakeClient(completed(self.response)))
        for row, group in zip(rows, self.groups):
            crop, = row["grading_regions"]
            self.assertEqual(crop["question_ids"], group["question_ids"])
            self.assertEqual(crop["bbox"][::2], [0, 1])
            self.assertLess(crop["bbox"][1], .39)
            self.assertGreater(crop["bbox"][3], .78)
        self.assertTrue(any("Expanded" in w for w in marking["warnings"]))

    def test_scoring_appendix_is_separate_from_last_solution_proposal(self):
        self.hints["problem_2"] = [{"page": 8, "bbox": [0, 0, 1, 1]},
                                   {"page": 9, "bbox": [0, 0, 1, 1]}]
        self.response["problems"]["problem_2"]["regions"] = "proposal"
        self.response["grading_context"] = [
            {"regions": [9], "instruction": "Credit correct steps.", "targets": "all"}]
        rows, marking = self.prepare(FakeClient(completed(self.response)))
        self.assertEqual([r["page"] for r in rows[1]["regions"]], [8])
        for row, batch in zip(rows, marking["batches"]):
            self.assertEqual([r["page"] for r in row["grading_regions"]], [9])
            for q in batch["questions"]:
                self.assertEqual(q["marking_instructions"], "Credit correct steps.")

    def test_preserves_shared_rule_when_only_parent_points_are_printed(self):
        evidence = "Each question gives a total of 5 points."
        self.response["rules"]["r"] = evidence + " Wrong answers give zero."
        problem = self.response["problems"]["problem_1"]
        problem["total"] = [5, evidence]
        problem["points"] = {key: [None, "", ""] for key in problem["points"]}
        _, marking = self.prepare(FakeClient(completed(self.response)))
        parent = marking["batches"][0]
        self.assertEqual(parent["marking_instructions"], self.response["rules"]["r"])
        self.assertEqual([q["max_points"] for q in parent["questions"]], [None, None])

    def test_one_candidate_blind_request_and_one_usage_record(self):
        client = FakeClient(completed(self.response))
        regions, marking = self.prepare(client)
        self.assertEqual(len(client.calls), 1)
        messages, _ = client.calls[0]
        self.assertEqual([msg["role"] for msg in messages], ["system", "user"])
        self.assertNotIn("PRIVATE_", json.dumps(messages))
        source = json.loads(messages[1]["content"][0]["text"])
        self.assertEqual(source["exam_text"], self.run_data["exam_markdown"])
        self.assertEqual(source["problems"]["problem_1"]["targets"], {"q1": "a", "q2": "b"})
        self.assertEqual(source["problems"]["problem_2"]["targets"], {"q3": "2"})
        self.assertEqual(regions[0]["regions"], self.hints["problem_1"])
        self.assertEqual(regions[1]["regions"], [
            {"page": 7, "bbox": [0, 0.5, 1, 1]}, {"page": 9, "bbox": [0, 0, 1, 1]}])
        self.assertEqual(marking["policy"], JOINT_POLICY)
        self.assertEqual(marking["warnings"], self.response["warnings"])
        batches = marking["batches"]
        self.assertEqual([b["api_calls"] for b in batches], [1, 0])
        self.assertEqual([b["usage"] for b in batches],
                         [{"input_tokens": 20, "output_tokens": 10},
                          {"input_tokens": 0, "output_tokens": 0}])
        self.assertEqual([b["problem_max_points"] for b in batches], [5, 4])
        self.assertEqual([(q["question_id"], q["max_points"], q["marking_instructions"])
                          for b in batches for q in b["questions"]],
                         [("nested_a", 2, "Credit correct steps."),
                          ("nested_b", 3, "Credit correct steps."), ("whole", 4, "")])

    def test_overview_sheets_keep_global_page_numbers_and_reading_order(self):
        content = list(joint._overview(self.library, self.document))
        self.assertEqual(len(content), 10)
        for first, label, tile in zip(range(1, 10, 2), content[::2], content[1::2]):
            pages = [first] if first == 9 else [first, first + 1]
            self.assertTrue(label["text"].endswith(str(pages)))
            raw = base64.b64decode(tile["image_url"]["url"].split(",", 1)[1])
            with Image.open(io.BytesIO(raw)) as sheet:
                for i, page in enumerate(pages):
                    x = int((i + 0.5) * sheet.width / len(pages))
                    red = sheet.getpixel((x, sheet.height // 2))[0]
                    self.assertAlmostEqual(red, page * 20, delta=3)

    def test_limits_fail_before_any_call(self):
        for key in ("MAX_QUESTION_IMAGES", "MAX_IMAGE_BYTES", "MAX_REQUEST_IMAGE_BYTES"):
            client = FakeClient()
            with self.subTest(key=key), patch.object(joint, key, 1), self.assertRaises(HarnessError):
                self.prepare(client)
            self.assertFalse(client.calls)

    def test_missing_or_conflicting_points_need_review(self):
        points = self.response["problems"]["problem_1"]["points"]
        points["q2"] = [None, "", ""]
        _, marking = self.prepare(FakeClient(completed(self.response)))
        batch = marking["batches"][0]
        self.assertEqual(batch["status"], "needs_review")
        self.assertEqual(batch["problem_max_points"], 5)
        self.assertIsNone(batch["questions"][1]["max_points"])
        points["q2"] = [5, "5 points", ""]
        _, marking = self.prepare(FakeClient(completed(self.response)))
        self.assertFalse(marking["batches"][0]["supported"])

    def test_rejects_bad_ids_evidence_and_boundaries_without_retry(self):
        cases = [
            {"points": {}}, {"points": {"q2": [4, "4 pt", ""]}},
            {"points": {"q3": [4, "", ""]}}, {"points": {"q3": [4, "4 pt", "other"]}},
            {"regions": []}, {"regions": "proposal"}, {"regions": [10]},
            {"regions": [[7, 0, 0.45, 1, 1]]}, {"regions": [[9, 0, 0, 1, 1.1]]},
        ]
        for change in cases:
            response = deepcopy(self.response)
            response["problems"]["problem_2"].update(change)
            with self.subTest(change=change):
                self.assert_invalid(completed(response))
        self.response["problems"]["unknown"] = self.response["problems"].pop("problem_2")
        self.assert_invalid(completed(self.response))
        self.assert_invalid(Completion("PRIVATE_INVALID_JSON", 20, 10, "stop"))

    def test_rejects_invalid_separate_scoring_pages_and_scopes_without_retry(self):
        instruction = {"regions": [1], "targets": "all", "instruction": "Credit correct steps."}
        for change in ({"targets": []}, {"targets": ["q4"]}, {"targets": "q1"},
                       {"regions": [0]}, {"regions": [10]}, {"regions": [[1, 0, 0, 1, 2]]},
                       # The bottom half of page 7 contains problem 2's solution.
                       {"targets": ["q1"], "regions": [[7, 0, 0.5, 1, 1]]}):
            with self.subTest(change=change):
                response = dict(self.response, grading_context=[{**instruction, **change}])
                self.assert_invalid(completed(response))

    def assert_invalid(self, response):
        client = FakeClient(response)
        with self.assertRaises(PreparationFailure) as failed:
            self.prepare(client)
        self.assertEqual(failed.exception.diagnostic["code"], "invalid_format")
        self.assertNotIn("PRIVATE_", str(failed.exception))
        self.assertEqual(len(client.calls), 1)

    def test_provider_failure_and_truncation_are_not_valid_results(self):
        for response in (ClientError("API request failed (HTTP 504); no retry was attempted."),
                         completed(self.response, finish="length")):
            client = FakeClient(response)
            with self.assertRaises(PreparationFailure) as failed:
                self.prepare(client)
            self.assertNotEqual(failed.exception.diagnostic["code"], "successful")
            if isinstance(response, ClientError):
                self.assertEqual(failed.exception.diagnostic["http_status"], 504)
            self.assertEqual(len(client.calls), 1)
