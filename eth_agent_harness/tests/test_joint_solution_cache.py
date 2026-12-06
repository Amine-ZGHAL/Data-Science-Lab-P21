"""Joint crop/marking snapshot tests with an invented document and fake extraction."""

import base64
from copy import deepcopy
import io
import json
import unittest
from unittest.mock import patch

from PIL import Image

from eth_harness.grading_preparation import JOINT_POLICY, apply_joint_marking
from eth_harness.solution_pdf_preparation import (
    COMBINED_POLICY, POLICY, apply_run_solution_pdf, continue_run_solution_pdf,
    prepare_run_solution_pdf, read_joint_marking,
)
from eth_harness.storage import HarnessError
from test_joint_solution_preparation import numbered_pages
from test_majority_grading import scripted_majority
from test_multimodal_grading import StreamingClient, image_urls
import test_solution_pdf_preparation as fixture


def extract(run, library, document, inventory, groups, client, progress):
    batches = []
    for group in groups:
        billed = 0 if batches else 1
        batches.append({
            "batch_id": group["problem_id"], "status": "read", "supported": True, "reason": "",
            "problem_max_points": None, "problem_evidence": "", "marking_instructions": "",
            "source_kinds": ["question_text", "solution_images"], "api_calls": billed,
            "usage": {"input_tokens": billed * 15, "output_tokens": billed * 10},
            "latency_seconds": billed,
            "questions": [{"question_id": identifier, "max_points": 2,
                           "evidence": "2 marks", "marking_instructions": ""}
                          for identifier in group["question_ids"]],
        })
    return fixture.split()["assignments"], {"policy": JOINT_POLICY, "batches": batches, "warnings": []}


class JointSolutionCacheTests(unittest.TestCase):
    setUp = fixture.SolutionPdfPreparationTests.setUp
    cases = fixture.SolutionPdfPreparationTests.cases
    cache = fixture.SolutionPdfPreparationTests.cache

    def prepare(self, run=None, *, combined=True, extractor=extract):
        with patch("eth_harness.joint_solution_preparation.extract_joint", side_effect=extractor) as model:
            result = prepare_run_solution_pdf(self.root, run or self.run, self.library,
                                              lambda: self.client, combined=combined)
            self.assertEqual(model.call_count, result["api_calls"] if combined else 0)
        return result

    def test_single_snapshot_reused_across_subset_and_descendant_without_source(self):
        partial = {**self.run, "answers": self.run["answers"][:1]}
        first = self.prepare(partial)
        self.assertEqual((first["policy"], first["api_calls"]), (COMBINED_POLICY, 1))
        second = {**self.run, "id": "run_" + "2" * 32}
        self.assertEqual(self.prepare(second)["api_calls"], 0)
        marking = read_joint_marking(self.root, partial)
        self.assertEqual([batch["api_calls"] for batch in marking["batches"]], [1, 0])
        self.pdf.unlink()
        child = {**second, "id": "run_" + "3" * 32}
        cases = continue_run_solution_pdf(self.root, partial, child, self.cases(child))
        self.assertEqual(marking, read_joint_marking(self.root, child))
        self.assertEqual(cases[0]["reference_images"], cases[1]["reference_images"])
        self.assertNotEqual(cases[0]["reference_images"], cases[2]["reference_images"])

    def test_legacy_binding_remains_frozen_and_new_run_gets_separate_cache(self):
        old = self.prepare(combined=False)
        self.assertIsNone(read_joint_marking(self.root, self.run))
        self.assertEqual(self.prepare()["policy"], POLICY)
        child = {**self.run, "id": "run_" + "2" * 32}
        joint = self.prepare(child)
        self.assertNotEqual(joint["split_directory"], old["split_directory"])
        self.assertIsNone(read_joint_marking(self.root, self.run))
        self.assertEqual(self.prepare(child, combined=False)["policy"], COMBINED_POLICY)

    def check_prior_combined_snapshot(self, policy, extractor):
        with patch("eth_harness.solution_pdf_preparation.COMBINED_POLICY", policy):
            previous = self.prepare(extractor=extractor)
        frozen = self.prepare()
        self.assertEqual((frozen["policy"], frozen["api_calls"]), (policy, 0))
        fresh = self.prepare({**self.run, "id": "run_" + "2" * 32})
        self.assertEqual((fresh["api_calls"], fresh["policy"]), (1, COMBINED_POLICY))
        self.assertNotEqual(fresh["split_directory"], previous["split_directory"])
        self.pdf.unlink()
        child = {**self.run, "id": "run_" + "3" * 32}
        cases = continue_run_solution_pdf(self.root, self.run, child, self.cases(child))
        self.assertEqual(cases, apply_run_solution_pdf(self.root, self.run, self.cases()))
        marking = read_joint_marking(self.root, child)
        self.assertIsNotNone(marking)
        self.assertEqual(marking, read_joint_marking(self.root, self.run))
        return cases

    def test_joint_v2_cache_is_preserved_and_descendants_keep_its_original_crops(self):
        cases = self.check_prior_combined_snapshot("official-solution-problems-points-v2", extract)
        self.assertEqual([len(c["reference_images"]) for c in cases], [1, 1, 1])

    def test_joint_v3_cache_preserves_separate_scoring_crops_and_target_scope(self):
        def with_grading_regions(*args):
            selected, marking = extract(*args)
            for row, target in zip(selected, ["1b", "2a"]):
                row["grading_regions"] = [{**fixture.region(2), "question_ids": [target]}]
            return selected, marking

        cases = self.check_prior_combined_snapshot("official-solution-problems-points-v3", with_grading_regions)
        self.assertEqual([len(c["reference_images"]) for c in cases], [1, 2, 2])
        self.assertEqual(cases[1]["reference_images"][1]["sha256"], cases[2]["reference_images"][1]["sha256"])

    def test_changed_question_text_cannot_be_rebound_or_continued(self):
        self.prepare()
        changed = deepcopy(self.run)
        changed["solver_questions"]["questions"][0]["question"] += " Revised question."
        with self.assertRaisesRegex(HarnessError, "already bound"):
            self.prepare(changed)
        changed["id"] = "run_" + "2" * 32
        with self.assertRaisesRegex(HarnessError, "frozen question"):
            continue_run_solution_pdf(self.root, self.run, changed, self.cases(changed))
        self.assertEqual(self.prepare(changed)["api_calls"], 1)

    def test_rejects_point_targets_assigned_to_wrong_problem(self):
        self.prepare()
        path, entry = self.cache()
        a, b = entry["printed_marking"]["batches"]
        a["questions"][0], b["questions"][0] = b["questions"][0], a["questions"][0]
        path.write_text(json.dumps(entry))
        with self.assertRaisesRegex(HarnessError, "printed points"):
            apply_run_solution_pdf(self.root, self.run, self.cases())

    def test_missing_bound_snapshot_never_generates_replacement_crops(self):
        self.prepare()
        path, _ = self.cache()
        path.unlink()
        with self.assertRaisesRegex(HarnessError, "unavailable"):
            self.prepare()

    def test_separate_scoring_pages_are_frozen_and_scoped_in_all_three_votes(self):
        library = fixture.PdfLibrary(self.pdfs, renderer=numbered_pages)
        self.run["exam_markdown"] = "Problem 1: a, b (2 marks). Problem 2: a (2 marks)."
        for q in self.run["solver_questions"]["questions"]:
            q["max_points"] = None
        self.run["answers"][1]["id"] = "answer_b"
        global_rule = "Credit correct steps."
        local_rule = "One mark requires the units."
        response = {
            "rules": {}, "warnings": [],
            "grading_context": [
                {"regions": [1], "targets": "all", "instruction": global_rule},
                {"regions": [[3, 0, 0, 1, 0.5]], "targets": ["q2"], "instruction": local_rule},
            ],
            "problems": {
                "problem_1": {"regions": [[2, 0, 0, 1, 0.5]], "total": [None, ""], "unsupported": "",
                              "points": {"q1": [None, "", ""], "q2": [2, "b (2 marks)", ""]}},
                "problem_2": {"regions": [[2, 0, 0.5, 1, 1]], "total": [2, "2 marks"], "unsupported": "",
                              "points": {"q3": [2, "a (2 marks)", ""]}},
            },
        }
        client = fixture.FakeClient(fixture.completed(response))
        for expected_calls in (1, 0):
            info = prepare_run_solution_pdf(self.root, self.run, library, lambda: client, combined=True)
            self.assertEqual(info["api_calls"], expected_calls)
        self.assertEqual(len(client.calls), 1)
        self.pdf.unlink()
        cases = apply_run_solution_pdf(self.root, self.run, self.cases())
        marking = read_joint_marking(self.root, self.run)
        materials = [{"answer_id": c["question_id"], "question": c["question"],
                      "reference_solution": "", "rubric": []} for c in cases]
        inventory = [{"answer_id": a["id"], "question_id": q["question_id"], "problem": a["problem"],
                      "subproblem": a["subproblem"], "max_points": None, "rubric_max_points": None}
                     for a, q in zip(self.run["answers"], self.run["solver_questions"]["questions"])]
        cases = apply_joint_marking(materials, cases, inventory, marking, reused=True)["cases"]
        first, second, third = [c["reference_images"] for c in cases]
        self.assertEqual([len(first), len(second), len(third)], [2, 3, 2])
        self.assertEqual(first, second[:2])
        self.assertEqual(first[1]["sha256"], third[1]["sha256"])
        for snapshot, page, height in zip(second, (2, 1, 3), (60, 120, 60)):
            raw = base64.b64decode(snapshot["data_url"].split(",", 1)[1])
            with Image.open(io.BytesIO(raw)) as crop:
                self.assertEqual(crop.size, (180, height))
                self.assertEqual(crop.getpixel((0, 0)), (20 * page, 80, 100))
        self.assertIn(global_rule, str(cases[2]["rubric"]))
        self.assertNotIn(local_rule, str(cases[2]["rubric"]))

        # One sibling lacks printed points but still receives the shared scoring image.
        vote = {"results": [
            {"question_id": "1a", "verdict": "correct", "reason": "Correct method.",
             "review_required": False, "review_reason": ""},
            {"question_id": "answer_b", "scores": [{"criterion_id": "printed_points", "points": 1,
                                                     "reason": "Missing units."}],
             "review_required": False, "review_reason": ""},
        ]}
        grader = StreamingClient(vote, vote, vote)
        results = scripted_majority(grader).grade_group(cases[:2])
        self.assertEqual([r["points"] for r in results], [None, 1])
        self.assertEqual(len(grader.calls), 3)
        for messages, _ in grader.calls:
            self.assertEqual(image_urls(messages), [i["data_url"] for i in second])
            a, b = json.loads(messages[1]["content"][0]["text"])["questions"]
            self.assertEqual(a["reference_images"], [i["path"] for i in first])
            self.assertEqual(b["reference_images"], [i["path"] for i in second])
            self.assertNotIn(local_rule, str(a))
            self.assertIn(local_rule, str(b))
            self.assertIn(global_rule, str(b))
