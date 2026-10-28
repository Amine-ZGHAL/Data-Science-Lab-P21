"""Invented one-pixel images and scripted graders; no files, keys or network."""

import base64
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import unittest
from unittest.mock import patch
import zlib

from eth_harness.client import ClientError, Completion
from eth_harness.grading_adapters import apply_test_answers, build_cases
from eth_harness.grading_contracts import validate_case, validate_result
from eth_harness.grading_pipeline import GradingPipeline, MajorityGradingPipeline
from eth_harness.storage import HarnessError


def image_snapshot(path="assets/question-1.png", color=(20, 80, 160)):
    def chunk(kind, payload):
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))
    raw = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(b"\0" + bytes(color))) + chunk(b"IEND", b""))
    return {"path": path, "sha256": hashlib.sha256(raw).hexdigest(), "mime_type": "image/png",
            "data_url": "data:image/png;base64," + base64.b64encode(raw).decode("ascii")}


def case(mode="solution", *, images=True):
    result = {"question_id": "1a", "question": "Describe the attached invented figure.",
              "context": "Synthetic question context.",
              "answer": {"text": "CANDIDATE_SENTINEL: it is red.", "selected_option": "A"},
              "rubric": [{"id": "figure", "description": "Describe the figure accurately.", "max_points": 2}]
                        if mode == "rubric" else [],
              "reference_solution": "OFFICIAL_REFERENCE_SENTINEL: it is blue." if mode != "reference_free" else ""}
    if images:
        result["images"] = [image_snapshot()]
    return result


def verdict():
    return {"verdict": "incorrect", "reason": "The candidate description differs from the supplied figure.",
            "review_required": False, "review_reason": ""}


def rubric_score():
    return {"scores": [{"criterion_id": "figure", "points": 0, "reason": "Incorrect description."}],
            "review_required": False, "review_reason": ""}


def reference():
    return {"reference_solution": "GENERATED_REFERENCE_SENTINEL: a blue pixel.", "assessable": True,
            "reason": "The attached image is visible."}


class StreamingClient:
    def __init__(self, *responses):
        self.responses, self.calls, self.complete_calls = list(responses), [], 0

    def complete(self, *args, **kwargs):
        self.complete_calls += 1
        raise AssertionError("A multimodal stream must not fall back to another request.")

    def complete_json(self, messages, max_tokens=None, *, validate):
        self.calls.append((deepcopy(messages), max_tokens))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        validate(response)
        return Completion(json.dumps(response), None, None, "stop")


class CompleteOnlyClient:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def complete(self, messages, max_tokens=None):
        self.calls.append((deepcopy(messages), max_tokens))
        return Completion(json.dumps(self.responses.pop(0)), 20, 10, "stop")


def image_urls(messages):
    content = messages[1]["content"]
    return [part["image_url"]["url"] for part in content if part["type"] == "image_url"]


def text_content(messages):
    content = messages[1]["content"]
    return content if isinstance(content, str) else "\n".join(part["text"] for part in content if part["type"] == "text")


class MultimodalGradingTests(unittest.TestCase):
    def test_optional_images_are_validated_and_detached_without_changing_text_only_shape(self):
        legacy = case(images=False)
        self.assertEqual(validate_case(legacy), legacy)
        self.assertNotIn("images", validate_case(legacy))
        empty = {**legacy, "images": []}
        self.assertEqual(validate_case(empty)["images"], [])
        original = case()
        with patch.object(Path, "read_bytes", side_effect=AssertionError("frozen image validation must not reread paths")):
            normalized = validate_case(original)
        self.assertEqual(normalized["images"], original["images"])
        normalized["images"][0]["path"] = "changed.png"
        self.assertNotEqual(original["images"][0]["path"], "changed.png")

    def test_corrupt_or_external_image_data_fails_before_any_grader_request(self):
        for change in ({"sha256": "0" * 64}, {"data_url": "https://example.invalid/image.png"},
                       {"data_url": "data:image/png;base64,invalid!"}, {"mime_type": "text/plain"}):
            question = case()
            question["images"][0].update(change)
            client = StreamingClient()
            with self.subTest(change=list(change)), self.assertRaises(HarnessError):
                MajorityGradingPipeline(client).grade(question)
            self.assertEqual(client.calls, [])

    def test_all_modes_send_actual_pixels_to_every_independent_grader(self):
        for mode in ("solution", "rubric", "reference_free"):
            responses = [rubric_score() if mode == "rubric" else verdict() for _ in range(3)]
            if mode == "reference_free":
                responses.insert(0, reference())
            client = StreamingClient(*responses)
            question = case(mode)
            with self.subTest(mode=mode):
                result = MajorityGradingPipeline(client).grade(question)
                self.assertEqual(result["verdict"], "incorrect")
                self.assertEqual(result["api_calls"], 4 if mode == "reference_free" else 3)
                self.assertEqual(client.complete_calls, 0)
                for messages, budget in client.calls:
                    self.assertIsNone(budget)
                    self.assertEqual(image_urls(messages), [question["images"][0]["data_url"]])
                    self.assertNotIn(question["images"][0]["data_url"], text_content(messages))
                    self.assertNotIn("base64,", text_content(messages))
                self.assertEqual(validate_result(result, question), result)
                ballot_calls = client.calls[-3:]
                self.assertEqual(len({messages[0]["content"] for messages, _ in ballot_calls}), 3)

    def test_blind_reference_gets_pixels_but_no_candidate_or_official_reference(self):
        client = StreamingClient(reference(), verdict(), verdict(), verdict())
        result = MajorityGradingPipeline(client).grade(case("reference_free"))
        blind = client.calls[0][0]
        self.assertEqual(len(image_urls(blind)), 1)
        self.assertNotIn("CANDIDATE_SENTINEL", json.dumps(blind))
        self.assertNotIn("OFFICIAL_REFERENCE_SENTINEL", json.dumps(blind))
        self.assertNotIn("candidate_answer", text_content(blind))
        for messages, _ in client.calls[1:]:
            self.assertIn("CANDIDATE_SENTINEL", text_content(messages))
            self.assertIn(result["reference_solution"], text_content(messages))

    def test_legacy_reference_free_pipeline_also_supplies_images_to_both_requests(self):
        client = CompleteOnlyClient(reference(), verdict())
        result = GradingPipeline(client).grade(case("reference_free"))
        self.assertEqual(result["api_calls"], 2)
        self.assertEqual(result["verdict"], "incorrect")
        self.assertEqual([image_urls(messages) for messages, _ in client.calls],
                         [[image_snapshot()["data_url"]]] * 2)

    def test_retry_preserves_frozen_pixels_with_three_new_comparisons(self):
        question = case("reference_free")
        client = StreamingClient(verdict(), verdict(), verdict())
        with patch.object(Path, "read_bytes", side_effect=AssertionError("retry must use frozen image bytes")):
            result = MajorityGradingPipeline(client).grade(question, generated_reference="FROZEN_REFERENCE: blue.")
        self.assertTrue(result["reference_reused"])
        self.assertEqual(result["api_calls"], 3)
        for messages, _ in client.calls:
            self.assertEqual(image_urls(messages), [question["images"][0]["data_url"]])
            self.assertIn("FROZEN_REFERENCE", text_content(messages))

    def test_question_adapter_preserves_images_for_question_overrides_and_test_answers(self):
        image = image_snapshot()
        run = {"status": "ok", "answers": [{"id": "1a", "problem": "1", "subproblem": "a",
                                              "answer": "Original answer.", "selected_option": "B"}]}
        materials = [{"answer_id": "1a", "question": "Explicit question override.", "rubric": [],
                      "reference_solution": "Supplied reference."}]

        class ImageQuestionAdapter:
            def adapt(self, source, answer, material):
                return {"question": material["question"], "context": "Shared context.", "images": [image]}

        cases = build_cases(run, materials, question_adapter=ImageQuestionAdapter())
        self.assertEqual(cases[0]["images"], [image])
        self.assertEqual(cases[0]["question"], materials[0]["question"])
        replaced = apply_test_answers(cases, [{"answer_id": "1a", "text": "Deliberately wrong answer.", "selected_option": "A"}])
        self.assertEqual(replaced[0]["images"], [image])
        self.assertEqual(replaced[0]["answer"]["text"], "Deliberately wrong answer.")
        replaced[0]["images"][0]["path"] = "changed.png"
        self.assertEqual(cases[0]["images"][0]["path"], image["path"])

    def test_image_rejection_is_explicit_without_dropping_pixels_or_retrying(self):
        client = StreamingClient(*(ClientError("This model does not accept images.") for _ in range(3)))
        result = MajorityGradingPipeline(client).grade(case())
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["api_calls"], 3)
        self.assertIsNone(result["points"])
        self.assertEqual(client.complete_calls, 0)
        for messages, _ in client.calls:
            self.assertEqual(len(image_urls(messages)), 1)

    def test_text_only_requests_keep_their_original_content_forms(self):
        for mode in ("solution", "rubric", "reference_free"):
            responses = [rubric_score() if mode == "rubric" else verdict()]
            if mode == "reference_free":
                responses.insert(0, reference())
            client = CompleteOnlyClient(*responses)
            result = GradingPipeline(client).grade(case(mode, images=False))
            self.assertEqual(result["verdict"], "incorrect")
            for messages, _ in client.calls:
                content = messages[1]["content"]
                if mode == "rubric":
                    self.assertIsInstance(content, list)
                    self.assertTrue(all(part["type"] == "text" for part in content))
                else:
                    self.assertIsInstance(content, str)


if __name__ == "__main__":
    unittest.main()
