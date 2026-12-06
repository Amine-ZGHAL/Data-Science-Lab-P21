"""Scripted assessments of a single invented long answer spanning multiple labels."""

from copy import deepcopy
import json
import unittest

from eth_harness.grading_contracts import validate_result
from eth_harness.storage import HarnessError
from test_majority_grading import FakeClient, case, completion, reference, scripted_majority
from test_multimodal_grading import StreamingClient, image_snapshot, image_urls


A, B = "2(a)", "2(b)"


def parts():
    first = {**case("rubric"), "question_id": A, "question": "Find the sum.",
             "answer": {"text": "RESPONSE_START\n" + "Check the givens. " * 8000 + "\n5\nEND",
                        "selected_option": None},
             "rubric": [{"id": "work", "description": "Give the sum.", "max_points": 2}]}
    second = {**deepcopy(first), "question_id": B, "question": "Find the difference.",
              "reference_solution": "The difference is one.",
              "rubric": [{"id": "work", "description": "Give the difference.", "max_points": 1}]}
    return [first, second]


def marks(key, points):
    return {"question_id": key, "scores": [{"criterion_id": "work", "points": points,
                                            "reason": "Evidence for " + key}],
            "review_required": key == B, "review_reason": "Difference omitted." if key == B else ""}


def vote(a=2, b=0):
    # Deliberately return the opposite order.
    return {"results": [marks(B, b), marks(A, a)]}


class GroupedGradingTests(unittest.TestCase):
    def test_full_response_once_per_request_with_separate_majorities_and_shared_costs(self):
        cases = parts()
        client = FakeClient(completion(vote()), completion(vote(0)), completion(vote()))
        results = scripted_majority(client).grade_group(cases)
        self.assertEqual(len(client.calls), 3)
        self.assertEqual(len({messages[0]["content"] for messages, _ in client.calls}), 3)
        for messages, _ in client.calls:
            payload = json.loads(messages[1]["content"])
            self.assertEqual(payload["candidate_answer"], cases[0]["answer"])
            self.assertEqual(json.dumps(messages).count("RESPONSE_START"), 1)
            self.assertEqual([q["question_id"] for q in payload["questions"]], [A, B])
            self.assertEqual([q["rubric"] for q in payload["questions"]], [c["rubric"] for c in cases])
            self.assertNotIn("Evidence for", json.dumps(messages))
            self.assertIn("shared reasoning", messages[0]["content"])
            self.assertIn("Never transfer credit", messages[0]["content"])
            self.assertIn("Flag omitted listed parts with review_required=true", messages[0]["content"])
        self.assertEqual([r["question_id"] for r in results], [A, B])
        self.assertEqual([r["points"] for r in results], [2, 0])
        self.assertEqual([r["voting"]["agreement_count"] for r in results], [2, 3])
        self.assertIn("Difference omitted.", results[1]["review_reason"])
        self.assertEqual(sum(r["api_calls"] for r in results), 3)
        self.assertEqual(sum(r["usage"]["input_tokens"] for r in results), 60)
        for c, r in zip(cases, results):
            self.assertEqual(validate_result(r, c), r)
            self.assertEqual(len(r["voting"]["ballots"]), 3)
        tampered = deepcopy(results[1])
        tampered["voting"]["group_question_ids"].reverse()
        with self.assertRaises(HarnessError):
            validate_result(tampered, cases[1])

    def test_malformed_vote_abstains_for_every_label_without_retry_or_leaking_raw_data(self):
        variants = [[], [marks(A, 2)], [marks(A, 1), marks(A, 0)], [marks(A, 2), marks("SECRET", 0)],
                    [marks(A, 2), marks(B, 2)], [marks(A, 1), {**marks(B, 0), "other": "SECRET"}]]
        for rows in variants:
            with self.subTest(rows=rows):
                client = FakeClient(completion(vote()), completion({"results": rows}), completion(vote()))
                results = scripted_majority(client).grade_group(parts())
                self.assertEqual(len(client.calls), 3)
                self.assertNotIn("SECRET", json.dumps(results))
                for result in results:
                    self.assertEqual(result["voting"]["ballots"][1]["status"], "failed")
                    self.assertEqual(result["voting"]["agreement_count"], 2)

    def test_mixed_modes_generate_blind_reference_once_then_reuse_on_singleton_retry(self):
        cases = parts()
        cases[1].update(rubric=[], reference_solution="")
        row = {"question_id": B, "verdict": "incorrect", "reason": "Omitted.",
               "review_required": True, "review_reason": "No difference given."}
        client = FakeClient(reference(), *[completion({"results": [row, marks(A, 2)]})] * 3)
        results = scripted_majority(client).grade_group(cases)
        self.assertNotIn("RESPONSE_START", json.dumps(client.calls[0]))
        self.assertEqual(sum(r["api_calls"] for r in results), 4)
        self.assertEqual([r["points"] for r in results], [2, None])
        saved = results[1]["reference_solution"]
        client = FakeClient(*[completion({"results": [row]})] * 3)
        result, = scripted_majority(client).grade_group(cases[1:], generated_references={B: saved})
        self.assertTrue(result["reference_reused"])
        self.assertEqual(result["api_calls"], 3)
        self.assertEqual(result["verdict"], "incorrect")

    def test_unavailable_reference_leaves_other_parts_assessable(self):
        cases = parts()
        cases[0].update(rubric=[], reference_solution="")
        client = FakeClient(reference(assessable=False, text=""),
                            *[completion({"results": [marks(B, 0)]})] * 3)
        first, second = scripted_majority(client).grade_group(cases)
        self.assertEqual(first["verdict"], "unassessable")
        self.assertIsNone(first["points"])
        self.assertEqual(first["voting"]["ballots"], [])
        self.assertEqual(second["points"], 0)
        self.assertEqual(second["voting"]["group_question_ids"], [B])
        self.assertEqual(first["api_calls"] + second["api_calls"], 4)

    def test_streamed_solution_images_are_shared_and_label_scoped(self):
        cases = parts()
        image = image_snapshot()
        for c in cases:
            c["images"] = [image]
        solution = image_snapshot("assets/ref.png", color=(255, 0, 0))
        cases[1].update(rubric=[], reference_solution="", reference_images=[solution])
        row = {"question_id": B, "verdict": "incorrect", "reason": "Omitted.",
               "review_required": True, "review_reason": "No difference given."}
        client = StreamingClient(*[{"results": [row, marks(A, 2)]}] * 3)
        results = scripted_majority(client).grade_group(cases)
        self.assertEqual(results[1]["mode"], "solution")
        self.assertIsNone(results[0]["usage"]["input_tokens"])
        for messages, _ in client.calls:
            self.assertEqual(image_urls(messages), [image["data_url"], solution["data_url"]])
            questions = json.loads(messages[1]["content"][0]["text"])["questions"]
            self.assertNotIn("reference_images", questions[0])
            self.assertEqual(questions[1]["reference_images"], [solution["path"]])

    def test_invalid_input_rejected_before_any_request(self):
        a, b = parts()
        client = FakeClient()
        for group in ([], [a, a], [a, {**b, "answer": {**b["answer"], "selected_option": "X"}}]):
            with self.assertRaises(HarnessError):
                scripted_majority(client).grade_group(group)
        self.assertFalse(client.calls)
