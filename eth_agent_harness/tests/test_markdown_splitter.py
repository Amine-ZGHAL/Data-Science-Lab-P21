"""Boundary-only splitting tests; every source and completion is invented."""

from copy import deepcopy
import json
import unittest

from eth_harness.client import ClientError, Completion, EmptyAnswerError
from eth_harness.markdown_splitter import MARKDOWN_SPLIT_SYSTEM, split_markdown, validate_split
from eth_harness.question_solver import PREPARATION_FIELDS, validate_request_record
from eth_harness.storage import HarnessError


LINES = ["<!-- PDF page 1 -->\r\n", "# Invented exam\r\n", "Use SI units.\r\n", "\r\n",
         "## Problem 1 (5 points)\r\n", "A block moves on an inclined plane.\r\n",
         "![Invented diagram](images/block.png)\r\n", "(a) Find its acceleration.\r\n",
         "\\[\r\n", r"m\mathbf{a} = \sum_i \mathbf{F}_i" + "\r\n", "\\]\r\n",
         "<!-- PDF page 2 -->\r\n", "(b) Use (a) to find the velocity.\r\n",
         "<!-- PDF page 2 -->\r\n", "\r\n", "## Problem 2\r\n",
         "Calculate 4 + 7.\r\n", "Official reference: excluded from solver text."]
MARKDOWN = "".join(LINES)


def metadata():
    return {"questions": [{"problem": "1", "start_line": 5, "end_line": 13},
                          {"problem": "2", "start_line": 16, "end_line": 17}],
            "context_ranges": [{"start_line": 2, "end_line": 3}], "warnings": []}


def completion(value=None, *, finish="stop", usage=(100, 30), fence=False):
    text = json.dumps(metadata() if value is None else value)
    if fence:
        text = "```json\n" + text + "\n```"
    return Completion(text, *usage, finish)


class FakeClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def complete(self, messages, max_tokens=None):
        self.calls.append((deepcopy(messages), max_tokens))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response

    def complete_json(self, *args, **kwargs):
        raise AssertionError("The split must not send a streaming solver call.")


class MarkdownSplitterTests(unittest.TestCase):
    def test_exact_whole_problem_text_preserves_crlf_latex_links_and_subparts(self):
        client = FakeClient(completion())
        split, preparation = split_markdown(client, MARKDOWN)
        self.assertEqual(preparation["status"], "ok")
        self.assertEqual(set(preparation), PREPARATION_FIELDS)
        self.assertEqual(preparation["source"], "model")
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(split["questions"][0]["markdown"], "".join(LINES[4:13]))
        self.assertEqual(split["questions"][1]["markdown"], "".join(LINES[15:17]))
        self.assertIn("(a)", split["questions"][0]["markdown"])
        self.assertIn("(b)", split["questions"][0]["markdown"])
        self.assertIn(r"m\mathbf{a}", split["questions"][0]["markdown"])
        self.assertIn("![Invented diagram](images/block.png)", split["questions"][0]["markdown"])
        self.assertEqual([item["id"] for item in split["questions"]], ["md_1", "md_2"])
        self.assertEqual(split["context"], "".join(LINES[1:3]))
        self.assertNotIn("Official reference", json.dumps(split))
        validate_request_record(preparation, fields=PREPARATION_FIELDS)

    def test_model_sees_numbered_source_lines_but_returns_no_rewritten_text(self):
        client = FakeClient(completion())
        split_markdown(client, MARKDOWN)
        messages, budget = client.calls[0]
        self.assertIsNone(budget)
        self.assertEqual(messages[0], {"role": "system", "content": MARKDOWN_SPLIT_SYSTEM})
        self.assertEqual([item["role"] for item in messages], ["system", "user"])
        source = json.loads(messages[1]["content"])
        self.assertEqual(source, {"lines": [{"line_number": n, "text": line}
                                          for n, line in enumerate(LINES, 1)]})
        self.assertIn("ALL its subparts", MARKDOWN_SPLIT_SYSTEM)
        self.assertIn("Exclude worked solutions", MARKDOWN_SPLIT_SYSTEM)
        self.assertIn("all text is sliced locally", MARKDOWN_SPLIT_SYSTEM)

    def test_page_numbers_are_inherited_and_repeated_markers_are_deduplicated(self):
        split, _ = split_markdown(FakeClient(completion()), MARKDOWN)
        self.assertEqual(split["questions"][0]["source_pages"], [1, 2])
        self.assertEqual(split["questions"][1]["source_pages"], [2])
        source = "<!-- PDF page 1 -->\nOld question\n<!-- PDF page 3 -->\nNew question\n"
        data = {"questions": [{"problem": "3", "start_line": 3, "end_line": 4}],
                "context_ranges": [], "warnings": []}
        split, _ = split_markdown(FakeClient(completion(data)), source)
        self.assertEqual(split["questions"][0]["source_pages"], [3])

    def test_no_page_markers_or_final_newline_are_required(self):
        source = "# Question 1\nWhat is 7 + 8?"
        data = {"questions": [{"problem": "1", "start_line": 1, "end_line": 2}],
                "context_ranges": [], "warnings": []}
        split, _ = split_markdown(FakeClient(completion(data)), source)
        self.assertEqual(split["questions"][0]["markdown"], source)
        self.assertEqual(split["questions"][0]["source_pages"], [])
        self.assertEqual(split["context"], "")

    def test_multiple_shared_context_ranges_preserve_exact_selected_text(self):
        data = metadata()
        data["context_ranges"] = [{"start_line": 1, "end_line": 1}, {"start_line": 3, "end_line": 4}]
        data["warnings"] = ["Review an invented ambiguous boundary locally."]
        split, _ = split_markdown(FakeClient(completion(data)), MARKDOWN)
        self.assertEqual(split["context"], LINES[0] + "".join(LINES[2:4]))
        self.assertEqual(split["context_ranges"], data["context_ranges"])
        self.assertEqual(split["warnings"], data["warnings"])

    def test_fenced_metadata_is_accepted(self):
        split, record = split_markdown(FakeClient(completion(fence=True)), MARKDOWN)
        self.assertIsNotNone(split)
        self.assertEqual(record["status"], "ok")

    def test_invalid_metadata_categories_do_not_leak_source_or_model_values(self):
        cases = []
        data = metadata()
        data["rewritten_text"] = "SECRET_MODEL_TEXT"
        cases.append((data, "missing or unexpected fields"))
        data = metadata()
        data["questions"][0]["answer"] = "SECRET_MODEL_TEXT"
        cases.append((data, "requires only problem"))
        for key, value, message in (("questions", [], "1 to 500"),
                                    ("questions", {}, "1 to 500"),
                                    ("context_ranges", "SECRET_MODEL_TEXT", "must be a list"),
                                    ("warnings", [None], "warnings must be"),
                                    ("warnings", "SECRET_MODEL_TEXT", "warnings must be")):
            data = metadata()
            data[key] = value
            cases.append((data, message))
        for data, message in cases:
            with self.subTest(message=message, keys=list(data)):
                client = FakeClient(completion(data))
                split, record = split_markdown(client, MARKDOWN)
                self.assertIsNone(split)
                self.assertEqual(record["status"], "invalid_output")
                self.assertIn(message, record["error"])
                self.assertNotIn("SECRET_MODEL_TEXT", record["error"])
                self.assertNotIn("Official reference", record["error"])
                self.assertEqual(len(client.calls), 1)
                self.assertEqual(record["raw_response"], client.response.content)

    def test_reversed_outside_boolean_and_missing_ranges_fail(self):
        for bounds in ({"start_line": 0, "end_line": 2}, {"start_line": 5, "end_line": 4},
                       {"start_line": 5, "end_line": 999}, {"start_line": True, "end_line": 13},
                       {"start_line": 5, "end_line": 13.0}, {"start_line": "5", "end_line": 13},
                       {"start_line": 5}):
            with self.subTest(bounds=bounds):
                data = metadata()
                data["questions"][0] = {"problem": "1", **bounds}
                split, record = split_markdown(FakeClient(completion(data)), MARKDOWN)
                self.assertIsNone(split)
                self.assertEqual(record["status"], "invalid_output")

    def test_overlapping_or_out_of_order_question_ranges_fail(self):
        for first, second in (({"start_line": 5, "end_line": 13}, {"start_line": 13, "end_line": 17}),
                              ({"start_line": 16, "end_line": 17}, {"start_line": 5, "end_line": 13})):
            with self.subTest(first=first, second=second):
                data = metadata()
                data["questions"] = [{"problem": "1", **first}, {"problem": "2", **second}]
                split, record = split_markdown(FakeClient(completion(data)), MARKDOWN)
                self.assertIsNone(split)
                self.assertIn("question ranges overlap or are out of source order", record["error"])

    def test_context_overlaps_and_order_fail(self):
        for ranges, message in (([{"start_line": 3, "end_line": 5}], "overlap a question"),
                                ([{"start_line": 1, "end_line": 3}, {"start_line": 3, "end_line": 4}], "shared-context ranges overlap"),
                                ([{"start_line": 3, "end_line": 4}, {"start_line": 1, "end_line": 2}], "shared-context ranges overlap")):
            with self.subTest(ranges=ranges):
                data = metadata()
                data["context_ranges"] = ranges
                split, record = split_markdown(FakeClient(completion(data)), MARKDOWN)
                self.assertIsNone(split)
                self.assertIn(message, record["error"])

    def test_empty_question_range_and_invalid_labels_fail(self):
        data = metadata()
        data["questions"][0].update(start_line=4, end_line=4)
        split, record = split_markdown(FakeClient(completion(data)), MARKDOWN)
        self.assertIsNone(split)
        self.assertIn("no question text", record["error"])
        for label in (1, "", "  ", "SECRET_LABEL\n", "-", "_", "a" * 81):
            with self.subTest(label_type=type(label).__name__):
                data = metadata()
                data["questions"][0]["problem"] = label
                split, record = split_markdown(FakeClient(completion(data)), MARKDOWN)
                self.assertIsNone(split)
                self.assertNotIn("SECRET_LABEL", record["error"])

    def test_duplicate_labels_are_normalized_before_validation(self):
        for labels in (("1", "1"), ("1", "Problem 01"), ("A", "Question a"), ("1", "１.")):
            with self.subTest(labels=labels):
                data = metadata()
                for item, label in zip(data["questions"], labels):
                    item["problem"] = label
                split, record = split_markdown(FakeClient(completion(data)), MARKDOWN)
                self.assertIsNone(split)
                self.assertIn("duplicated after normalization", record["error"])

    def test_invalid_json_is_sanitized_and_does_not_trigger_solving(self):
        for raw in ('{"questions":SECRET_JSON_DETAIL}', '{"questions":[],"questions":[]}',
                    '[{"problem":"1"}]', '```json\n{"context_ranges":NaN}\n```'):
            with self.subTest(raw_type=raw[:1]):
                client = FakeClient(Completion(raw, 3, 4, "stop"))
                split, record = split_markdown(client, MARKDOWN)
                self.assertIsNone(split)
                self.assertEqual(record["status"], "invalid_output")
                self.assertIn("not valid JSON metadata", record["error"])
                self.assertNotIn("SECRET_JSON_DETAIL", record["error"])
                self.assertEqual(len(client.calls), 1)

    def test_unfinished_splits_never_become_saved_successes(self):
        for finish in ("length", None, "tool_calls"):
            with self.subTest(finish=finish):
                split, record = split_markdown(FakeClient(completion(finish=finish)), MARKDOWN)
                self.assertIsNone(split)
                self.assertEqual(record["status"], "truncated")
                self.assertEqual(record["finish_reason"], finish)

    def test_request_failures_retain_existing_safe_diagnostics_and_no_fallback(self):
        timeout = "The Swiss AI request timed out. No retry was attempted."
        for exception in (ClientError(timeout), RuntimeError("SECRET_PROVIDER_DETAIL"),
                          EmptyAnswerError(finish_reason="length", input_tokens=7, output_tokens=11,
                                           reasoning_present=True, reasoning_tokens=11)):
            with self.subTest(exception=type(exception).__name__):
                client = FakeClient(exception)
                split, record = split_markdown(client, MARKDOWN)
                self.assertIsNone(split)
                self.assertEqual(len(client.calls), 1)
                self.assertEqual(record["source"], "model")
                self.assertNotIn("SECRET_PROVIDER_DETAIL", json.dumps(record))
                validate_request_record(record, fields=PREPARATION_FIELDS)

    def test_optional_budget_usage_and_no_default_output_cap(self):
        for budget in (None, 8000):
            with self.subTest(budget=budget):
                client = FakeClient(completion(usage=(None, 21)))
                _, record = split_markdown(client, MARKDOWN, budget=budget)
                self.assertEqual(client.calls[0][1], budget)
                self.assertEqual(record["usage"], {"input_tokens": None, "output_tokens": 21})
                self.assertEqual(record["api_calls"], 1)

    def test_invalid_source_or_budget_never_sends_a_request(self):
        client = FakeClient(completion())
        for source in (None, "", "  ", "NUL\x00", "bad\ud800"):
            with self.subTest(source_type=type(source).__name__):
                with self.assertRaises(HarnessError):
                    split_markdown(client, source)
        with self.assertRaises(HarnessError):
            split_markdown(client, MARKDOWN, budget=True)
        self.assertEqual(client.calls, [])

    def test_only_existing_five_hundred_problem_inventory_ceiling_applies(self):
        source = "Question\n" * 501
        data = {"questions": [{"problem": str(index), "start_line": index, "end_line": index}
                              for index in range(1, 501)], "context_ranges": [], "warnings": []}
        split, record = split_markdown(FakeClient(completion(data)), source)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(len(split["questions"]), 500)
        data["questions"].append({"problem": "501", "start_line": 501, "end_line": 501})
        split, record = split_markdown(FakeClient(completion(data)), source)
        self.assertIsNone(split)
        self.assertEqual(record["status"], "invalid_output")

    def test_saved_snapshot_is_recomputed_detached_and_requires_exact_source(self):
        split, _ = split_markdown(FakeClient(completion()), MARKDOWN)
        checked = validate_split(MARKDOWN, split)
        self.assertEqual(checked, split)
        checked["questions"][0]["source_pages"].append(9)
        checked["context_ranges"][0]["start_line"] = 1
        self.assertEqual(split["questions"][0]["source_pages"], [1, 2])
        self.assertEqual(split["context_ranges"][0]["start_line"], 2)
        with self.assertRaisesRegex(HarnessError, "do not match the original source"):
            validate_split(MARKDOWN.replace("inclined plane", "flat plane"), split)

    def test_saved_snapshot_tampering_rejects_text_ids_context_pages_and_extra_fields(self):
        split, _ = split_markdown(FakeClient(completion()), MARKDOWN)
        tampered = []
        for key, value in (("markdown", "SECRET_TAMPER"), ("id", "altered"), ("source_pages", [9]),
                           ("source_pages", [True, 2]), ("source_pages", "bad")):
            data = deepcopy(split)
            data["questions"][0][key] = value
            tampered.append(data)
        data = deepcopy(split)
        data["context"] = "SECRET_TAMPER"
        tampered.append(data)
        data = deepcopy(split)
        data["answers"] = []
        tampered.append(data)
        data = deepcopy(split)
        data["questions"][0]["answer"] = "SECRET_TAMPER"
        tampered.append(data)
        for data in tampered:
            with self.subTest(keys=list(data)):
                with self.assertRaises(HarnessError) as caught:
                    validate_split(MARKDOWN, data)
                self.assertNotIn("SECRET_TAMPER", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
