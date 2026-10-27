"""Custom grader tests use invented answers and temporary local history only."""

import copy
import unittest

from eth_harness.grading_adapters import apply_test_answers, build_cases
from eth_harness.storage import HarnessError
import test_assessment_store as store_fixtures
from test_assessment_store import FakePipeline, invented_run, materials


class CustomAnswerAdapterTests(unittest.TestCase):
    def setUp(self):
        self.cases = build_cases(invented_run(), materials())
        self.answers = [{"answer_id": "1", "text": "Five.", "selected_option": None},
                        {"answer_id": "2", "text": "A. Seven.", "selected_option": "A"}]

    def test_overrides_are_detached_and_replace_both_text_and_choice(self):
        original = copy.deepcopy(self.cases)
        changed = apply_test_answers(self.cases, self.answers)
        self.assertEqual(changed[1]["answer"], {"text": "A. Seven.", "selected_option": "A"})
        self.assertEqual(self.cases, original)
        for old, new in zip(original, changed):
            self.assertEqual({k: v for k, v in old.items() if k != "answer"},
                             {k: v for k, v in new.items() if k != "answer"})
        changed[0]["rubric"][0]["description"] = "Detached."
        self.assertEqual(self.cases, original)

    def test_replacements_match_ids_independently_of_order(self):
        changed = apply_test_answers(self.cases, list(reversed(self.answers)))
        self.assertEqual(changed[0]["answer"]["text"], "Five.")

    def test_malformed_or_incomplete_replacements_are_rejected(self):
        invalid = [None, [], self.answers[:1], self.answers[:1] * 2,
                   [{**self.answers[0], "answer_id": "unknown"}, self.answers[1]],
                   [{k: v for k, v in self.answers[0].items() if k != "selected_option"}, self.answers[1]],
                   [{**self.answers[0], "selected_option": False}, self.answers[1]],
                   [{**self.answers[0], "text": ""}, self.answers[1]],
                   [{**self.answers[0], "expected_verdict": "incorrect"}, self.answers[1]]]
        for answers in invalid:
            with self.subTest(answers=answers), self.assertRaises(HarnessError):
                apply_test_answers(self.cases, answers)


class CustomAnswerHistoryTests(unittest.TestCase):
    setUp = store_fixtures.AssessmentStoreTests.setUp

    def test_test_history_never_becomes_default_materials(self):
        normal = self.store.assess(self.run, materials(), FakePipeline())
        changed_materials = copy.deepcopy(materials())
        changed_materials[0]["question"] = "TEST-ONLY QUESTION OVERRIDE"
        answers = [{"answer_id": "1", "text": "Wrong: five.", "selected_option": None},
                   {"answer_id": "2", "text": "Wrong: seven.", "selected_option": "A"}]
        cases = apply_test_answers(build_cases(self.run, changed_materials), answers)
        original = copy.deepcopy(self.run)
        test = self.store.assess(self.run, changed_materials, FakePipeline(), cases=cases, kind="test")
        history = self.store.for_run(self.run)
        self.assertEqual([item["id"] for item in history["assessments"]], [test["id"], normal["id"]])
        self.assertEqual(history["materials"], materials())
        self.assertEqual(self.run, original)
        self.assertEqual(test["cases"][0]["answer"]["text"], "Wrong: five.")
        self.assertEqual(test["kind"], "test")
        self.assertEqual(self.store.get(test["id"]), test)

    def test_retry_preserves_test_kind_and_custom_answers(self):
        answers = [{"answer_id": "1", "text": "Wrong: five.", "selected_option": None},
                   {"answer_id": "2", "text": "Wrong: seven.", "selected_option": None}]
        cases = apply_test_answers(build_cases(self.run, materials()), answers)
        test = self.store.assess(self.run, materials(), FakePipeline(failed={"1"}), cases=cases, kind="test")
        retry = self.store.retry(test["id"], FakePipeline())
        self.assertEqual(retry["kind"], "test")
        self.assertEqual(retry["cases"], test["cases"])
        self.assertEqual(self.store.for_run(self.run)["materials"], [])
        self.assertEqual(self.run, invented_run())

    def test_historical_kindless_record_still_loads(self):
        record = self.store.assess(self.run, materials(), FakePipeline())
        del record["kind"]
        self.store._write(record)
        self.assertEqual(self.store.get(record["id"]), record)
        self.assertEqual(self.store.for_run(self.run)["materials"], materials())

    def test_retry_cannot_change_grading_method(self):
        parent = self.store.assess(self.run, materials(), FakePipeline(failed={"1"}))
        pipeline = FakePipeline()
        pipeline.prompt_version = "grading-majority-v1"
        with self.assertRaises(HarnessError):
            self.store.retry(parent["id"], pipeline)
        self.assertEqual(pipeline.calls, [])


if __name__ == "__main__":
    unittest.main()
