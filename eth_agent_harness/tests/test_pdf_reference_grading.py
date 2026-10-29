"""Official solution-page routing with invented image bytes and scripted clients."""

import base64
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from eth_harness.grading_adapters import apply_test_answers, build_cases
from eth_harness.grading_contracts import grading_mode, validate_case, validate_result
from eth_harness.grading_pipeline import GradingPipeline, MajorityGradingPipeline
from eth_harness.storage import HarnessError

from test_multimodal_grading import (CompleteOnlyClient, StreamingClient, case, image_snapshot,
                                    image_urls, reference, rubric_score, text_content, verdict)


def pdf_case(*, rubric=False, reference_text=""):
    question = case("rubric" if rubric else "solution")
    question["reference_solution"] = reference_text
    question["reference_images"] = [image_snapshot("official/page-1.png", (240, 100, 30))]
    return question


class PdfReferenceGradingTests(unittest.TestCase):
    def test_image_only_reference_selects_solution_and_preserves_old_cases(self):
        legacy = case("reference_free", images=False)
        self.assertEqual(validate_case(legacy), legacy)
        self.assertEqual(grading_mode(legacy), "reference_free")
        self.assertNotIn("reference_images", validate_case(legacy))
        self.assertEqual(grading_mode({**legacy, "reference_images": []}), "reference_free")
        self.assertEqual(grading_mode(validate_case(pdf_case())), "solution")
        self.assertEqual(grading_mode(validate_case(pdf_case(rubric=True))), "rubric")

    def test_reference_snapshots_are_detached_and_do_not_read_source_paths(self):
        original = pdf_case()
        with patch.object(Path, "read_bytes", side_effect=AssertionError("No source reads")):
            normalized = validate_case(original)
        normalized["reference_images"][0]["path"] = "changed.png"
        self.assertEqual(original["reference_images"][0]["path"], "official/page-1.png")
        self.assertEqual(normalized["images"], original["images"])

    def test_invalid_reference_pixels_fail_before_model_calls(self):
        for change in ({"sha256": "0" * 64}, {"data_url": "https://example.invalid/page.png"},
                       {"path": "../page.png"}, {"mime_type": "application/pdf"}):
            question = pdf_case()
            question["reference_images"][0].update(change)
            client = StreamingClient()
            with self.subTest(change=list(change)), self.assertRaises(HarnessError):
                MajorityGradingPipeline(client).grade(question)
            self.assertEqual(client.calls, [])

    def test_combined_image_limit_is_checked_before_calls(self):
        question = pdf_case()
        image_bytes = len(base64.b64decode(question["images"][0]["data_url"].split(",", 1)[1]))
        reference_bytes = len(base64.b64decode(question["reference_images"][0]["data_url"].split(",", 1)[1]))
        client = StreamingClient()
        # Each set fits independently; their combined request must also fit.
        with patch("eth_harness.image_assets.MAX_REQUEST_IMAGE_BYTES", image_bytes + reference_bytes - 1):
            with self.assertRaisesRegex(HarnessError, "together exceed"):
                MajorityGradingPipeline(client).grade(question)
        self.assertEqual(client.calls, [])
        with patch("eth_harness.image_assets.MAX_REQUEST_IMAGE_BYTES", image_bytes + reference_bytes):
            self.assertEqual(validate_case(question), question)

    def test_eight_question_and_eight_reference_images_are_allowed(self):
        question = pdf_case()
        question["images"] = [image_snapshot(f"questions/page-{index}.png") for index in range(8)]
        question["reference_images"] = [image_snapshot(f"official/page-{index}.png") for index in range(8)]
        self.assertEqual(validate_case(question), question)

    def test_all_three_solution_votes_receive_distinctly_labelled_official_pages(self):
        question = pdf_case()
        client = StreamingClient(verdict(), verdict(), verdict())
        result = MajorityGradingPipeline(client).grade(question)
        self.assertEqual((result["mode"], result["api_calls"], result["verdict"]), ("solution", 3, "incorrect"))
        self.assertEqual(result["voting"]["reference_generation"]["status"], "not_needed")
        self.assertEqual(result["reference_solution"], "")
        self.assertEqual(validate_result(result, question), result)
        self.assertEqual(len({messages[0]["content"] for messages, _ in client.calls}), 3)
        for messages, budget in client.calls:
            self.assertIsNone(budget)
            self.assertEqual(image_urls(messages), [question["images"][0]["data_url"],
                                                    question["reference_images"][0]["data_url"]])
            parts = messages[1]["content"]
            self.assertEqual(parts[1]["text"], "Question diagram: assets/question-1.png")
            self.assertEqual(parts[3]["text"], "Official solution page (reference material): official/page-1.png")
            payload = json.loads(parts[0]["text"])
            self.assertEqual(payload["reference_origin"], "user_supplied")
            self.assertEqual(payload["reference_solution"], "")
            self.assertNotIn("base64,", text_content(messages))
            self.assertNotIn("reference_images", payload)

    def test_rubric_votes_keep_text_reference_and_labelled_official_images(self):
        question = pdf_case(rubric=True, reference_text="OFFICIAL_TEXT_SENTINEL: read the original page.")
        client = StreamingClient(rubric_score(), rubric_score(), rubric_score())
        result = MajorityGradingPipeline(client).grade(question)
        self.assertEqual((result["mode"], result["api_calls"], result["points"]), ("rubric", 3, 0))
        self.assertEqual(result["reference_solution"], question["reference_solution"])
        self.assertEqual(validate_result(result, question), result)
        for messages, budget in client.calls:
            self.assertIsNone(budget)
            self.assertIn("OFFICIAL_TEXT_SENTINEL", messages[0]["content"])
            self.assertIn("additional reference material", messages[0]["content"])
            self.assertIn("Official solution page (reference material):", text_content(messages))
            self.assertEqual(image_urls(messages), [question["images"][0]["data_url"],
                                                    question["reference_images"][0]["data_url"]])
            self.assertNotIn("base64,", text_content(messages))

    def test_reference_free_generation_and_cached_retry_remain_question_only(self):
        question = case("reference_free")
        question["reference_images"] = []
        client = StreamingClient(reference(), verdict(), verdict(), verdict())
        result = MajorityGradingPipeline(client).grade(question)
        self.assertEqual((result["mode"], result["api_calls"]), ("reference_free", 4))
        blind = client.calls[0][0]
        self.assertNotIn("CANDIDATE_SENTINEL", json.dumps(blind))
        for messages, budget in client.calls:
            self.assertIsNone(budget)
            self.assertEqual(image_urls(messages), [question["images"][0]["data_url"]])
            self.assertNotIn("Official solution page (reference material):", text_content(messages))
        retried = StreamingClient(verdict(), verdict(), verdict())
        with patch.object(Path, "read_bytes", side_effect=AssertionError("Retry must use frozen pixels")):
            retry = MajorityGradingPipeline(retried).grade(question, generated_reference=result["reference_solution"])
        self.assertEqual(retry["api_calls"], 3)
        self.assertTrue(retry["reference_reused"])
        for messages, _ in retried.calls:
            self.assertEqual(image_urls(messages), [question["images"][0]["data_url"]])
            self.assertNotIn("Official solution page (reference material):", text_content(messages))

    def test_cached_generated_reference_cannot_override_an_official_image_reference(self):
        for pipeline in (GradingPipeline, MajorityGradingPipeline):
            client = StreamingClient()
            with self.subTest(pipeline=pipeline.__name__), self.assertRaises(HarnessError):
                pipeline(client).grade(pdf_case(), generated_reference="Obsolete generated reference.")
            self.assertEqual(client.calls, [])

    def test_adapter_question_override_and_test_answers_preserve_official_pages(self):
        question = pdf_case()
        run = {"status": "ok", "answers": [{"id": "1a", "problem": "1", "subproblem": "a",
                                              "answer": "Original answer.", "selected_option": "B"}]}
        materials = [{"answer_id": "1a", "question": "Explicit question override.", "rubric": [],
                      "reference_solution": "Explicit reference override."}]

        class PdfQuestionAdapter:
            def adapt(self, source, answer, material):
                return {"question": material["question"], "context": "Relevant context.",
                        "images": question["images"], "reference_images": question["reference_images"]}

        cases = build_cases(run, materials, question_adapter=PdfQuestionAdapter())
        original = deepcopy(cases)
        replaced = apply_test_answers(cases, [{"answer_id": "1a", "text": "Deliberately incorrect.",
                                              "selected_option": None}])
        self.assertEqual(replaced[0]["reference_images"], question["reference_images"])
        self.assertEqual(replaced[0]["images"], question["images"])
        self.assertEqual(replaced[0]["reference_solution"], materials[0]["reference_solution"])
        self.assertEqual(replaced[0]["question"], materials[0]["question"])
        self.assertEqual(replaced[0]["answer"]["text"], "Deliberately incorrect.")
        replaced[0]["reference_images"][0]["path"] = "changed.png"
        self.assertEqual(cases, original)

    def test_legacy_client_can_grade_reference_pages_without_question_images(self):
        question = pdf_case()
        del question["images"]
        client = CompleteOnlyClient(verdict())
        result = GradingPipeline(client).grade(question)
        self.assertEqual((result["mode"], result["api_calls"]), ("solution", 1))
        self.assertEqual(image_urls(client.calls[0][0]), [question["reference_images"][0]["data_url"]])
        self.assertNotIn("Question diagram:", text_content(client.calls[0][0]))


if __name__ == "__main__":
    unittest.main()
