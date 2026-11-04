"""Synthetic source-provenance tests; no files, credentials, or network access."""

from copy import deepcopy
import json
import unittest

from eth_harness.answer_formatter import (ANSWER_FORMATTER_SYSTEM, DEFAULT_FORMATTER_MODEL,
                                           FORMATTER_FIELDS, MISSING_ANSWER, POLICY,
                                           format_answers, validate_formatting)
from eth_harness.client import ClientError, Completion, EmptyAnswerError
from eth_harness.storage import HarnessError


EXPECTED = [{"id": "q1a", "problem": "1", "subproblem": "1.1(a)"},
            {"id": "q1b", "problem": "1", "subproblem": "1.1(b)"}]
RAW = "Shared: x = 7.\r\n(a) The result is 2x = 14.\r\n(b) I get x + 3 = 11.\r\n"


def mapping(*entries):
    return {"answers": [{"id": identifier,
                         "ranges": [{"start_line": first, "end_line": last}
                                    for first, last in ranges]}
                        for identifier, ranges in entries]}


DEFAULT_MAP = mapping(("q1a", [(1, 2)]), ("q1b", [(1, 1), (3, 3)]))


class Client:
    model = DEFAULT_FORMATTER_MODEL

    def __init__(self, value=None, *, finish="stop"):
        self.value = deepcopy(DEFAULT_MAP) if value is None else value
        self.finish, self.calls = finish, []

    def complete(self, messages, max_tokens=None):
        self.calls.append((deepcopy(messages), max_tokens))
        if isinstance(self.value, Exception):
            raise self.value
        return Completion(self.value if isinstance(self.value, str) else json.dumps(self.value),
                          73, 19, self.finish)


class AnswerFormatterTests(unittest.TestCase):
    def test_one_uncapped_call_has_only_expected_labels_and_numbered_solver_output(self):
        client = Client()
        labels = deepcopy(EXPECTED)
        answers, record = format_answers(client, RAW, labels)
        self.assertEqual(labels, EXPECTED)
        self.assertEqual(len(client.calls), 1)
        messages, budget = client.calls[0]
        self.assertIsNone(budget)
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0], {"role": "system", "content": ANSWER_FORMATTER_SYSTEM})
        payload = json.loads(messages[1]["content"])
        self.assertEqual(set(payload), {"expected_answers", "lines"})
        self.assertEqual(payload["expected_answers"], EXPECTED)
        self.assertEqual(payload["lines"], [{"line_number": index, "text": line}
                                           for index, line in enumerate(RAW.splitlines(keepends=True), 1)])
        self.assertEqual(set(record), FORMATTER_FIELDS)
        self.assertEqual(record["model"], DEFAULT_FORMATTER_MODEL)
        self.assertEqual(record["policy"], POLICY)
        self.assertEqual(record["usage"], {"input_tokens": 73, "output_tokens": 19})
        self.assertEqual(record["api_calls"], 1)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(validate_formatting(RAW, EXPECTED, record), answers)
        self.assertEqual(len(client.calls), 1, "Validation must not make an API request.")

    def test_shared_working_and_mistakes_are_copied_exactly_in_source_order(self):
        answers, record = format_answers(Client(), RAW, EXPECTED)
        self.assertEqual(answers, [
            {**EXPECTED[0], "answer": "Shared: x = 7.\r\n(a) The result is 2x = 14.\r\n", "selected_option": None},
            {**EXPECTED[1], "answer": "Shared: x = 7.\r\n(b) I get x + 3 = 11.\r\n", "selected_option": None},
        ])
        self.assertEqual(record["missing_answer_ids"], [])

    def test_plain_text_invalid_json_and_latex_are_not_parsed_or_rewritten(self):
        raw = 'Answer (a):\\[\\frac{1}{2}m v^2\\]\n{"not": valid JSON,}\nOption B is correct. No terminal newline'
        expected = [EXPECTED[0]]
        answers, record = format_answers(Client(mapping(("q1a", [(1, 3)]))), raw, expected)
        self.assertEqual(answers, [{**expected[0], "answer": raw, "selected_option": None}])
        self.assertEqual(validate_formatting(raw, expected, record), answers)

    def test_original_markdown_and_nested_part_labels_survive(self):
        raw = "### 1.1(a)(i)\n`x = 4`\n### 1.1(a)(ii)\nTherefore **8**.\n"
        expected = [{**EXPECTED[0], "subproblem": "1.1(a)(i)"},
                    {**EXPECTED[1], "subproblem": "1.1(a)(ii)"}]
        answers, _ = format_answers(Client(mapping(("q1b", [(3, 4)]), ("q1a", [(1, 2)]))), raw, expected)
        self.assertEqual([item["id"] for item in answers], ["q1a", "q1b"])
        self.assertEqual(answers[0]["answer"], "### 1.1(a)(i)\n`x = 4`\n")
        self.assertEqual(answers[1]["subproblem"], "1.1(a)(ii)")

    def test_empty_ranges_explicitly_mark_missing_answers_without_invention(self):
        answers, record = format_answers(Client(mapping(("q1a", [(1, 2)]), ("q1b", []))), RAW, EXPECTED)
        self.assertEqual(answers[1], {**EXPECTED[1], "answer": MISSING_ANSWER, "selected_option": None})
        self.assertEqual(record["missing_answer_ids"], ["q1b"])
        self.assertEqual(validate_formatting(RAW, EXPECTED, record), answers)

    def test_all_answers_may_be_missing_but_each_id_is_still_explicit(self):
        answers, record = format_answers(Client(mapping(("q1b", []), ("q1a", []))), RAW, EXPECTED)
        self.assertEqual(record["missing_answer_ids"], ["q1a", "q1b"])
        self.assertTrue(all(item["answer"] == MISSING_ANSWER for item in answers))

    def test_fenced_formatter_json_is_accepted(self):
        value = "```json\n" + json.dumps(DEFAULT_MAP) + "\n```"
        answers, record = format_answers(Client(value), RAW, EXPECTED)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["raw_response"], value)
        self.assertEqual(len(answers), 2)

    def test_malformed_json_and_duplicate_json_keys_are_saved_as_invalid(self):
        for value in ("not JSON", "[]", '{"answers":[],"answers":[]}'):
            with self.subTest(value=value):
                answers, record = format_answers(Client(value), RAW, EXPECTED)
                self.assertEqual(answers, [])
                self.assertEqual(record["status"], "invalid_output")
                self.assertEqual(record["raw_response"], value)
                self.assertEqual(validate_formatting(RAW, EXPECTED, record), [])

    def test_missing_duplicate_and_unknown_ids_are_rejected(self):
        values = [mapping(("q1a", [(1, 2)])),
                  mapping(("q1a", [(1, 2)]), ("q1a", [(3, 3)])),
                  mapping(("q1a", [(1, 2)]), ("unknown", [(3, 3)])),
                  {"answers": [{"id": [], "ranges": []}]}]
        for value in values:
            with self.subTest(value=value):
                answers, record = format_answers(Client(value), RAW, EXPECTED)
                self.assertEqual(answers, [])
                self.assertEqual(record["status"], "invalid_output")

    def test_rewriting_or_extra_fields_are_rejected(self):
        for mutate in (
            lambda value: value.update(reason="Repaired calculation"),
            lambda value: value["answers"][0].update(answer="The correct answer is 10."),
            lambda value: value["answers"][0]["ranges"][0].update(text="New calculation"),
        ):
            value = deepcopy(DEFAULT_MAP)
            mutate(value)
            answers, record = format_answers(Client(value), RAW, EXPECTED)
            self.assertEqual(answers, [])
            self.assertEqual(record["status"], "invalid_output")

    def test_ranges_require_inclusive_in_bounds_integers(self):
        for first, last in ((0, 1), (-1, 2), (1, 4), (2, 1), (True, 2), (1, False), (1.0, 2), (1, "2")):
            with self.subTest(first=first, last=last):
                value = mapping(("q1a", [(first, last)]), ("q1b", [(3, 3)]))
                answers, record = format_answers(Client(value), RAW, EXPECTED)
                self.assertEqual(answers, [])
                self.assertEqual(record["status"], "invalid_output")

    def test_overlapping_or_reordered_ranges_within_one_answer_are_rejected(self):
        for ranges in ([(1, 2), (2, 3)], [(3, 3), (1, 1)], [(1, 2), (1, 2)]):
            answers, record = format_answers(Client(mapping(("q1a", ranges), ("q1b", []))), RAW, EXPECTED)
            self.assertEqual(answers, [])
            self.assertEqual(record["status"], "invalid_output")

    def test_whitespace_only_ranges_do_not_count_as_an_answer(self):
        raw = "\n \t\nActual answer\n"
        answers, record = format_answers(Client(mapping(("q1a", [(1, 2)]), ("q1b", [(3, 3)]))), raw, EXPECTED)
        self.assertEqual(answers, [])
        self.assertEqual(record["status"], "invalid_output")

    def test_cut_short_formatter_is_not_accepted_even_with_valid_mapping(self):
        for finish in ("length", "content_filter", None):
            with self.subTest(finish=finish):
                client = Client(finish=finish)
                answers, record = format_answers(client, RAW, EXPECTED)
                self.assertEqual(answers, [])
                self.assertEqual(record["status"], "truncated")
                self.assertEqual(record["finish_reason"], finish)
                self.assertEqual(record["raw_response"], json.dumps(DEFAULT_MAP))
                self.assertEqual(validate_formatting(RAW, EXPECTED, record), [])
                self.assertEqual(len(client.calls), 1)

    def test_client_failure_is_saved_without_retry_or_fallback(self):
        client = Client(ClientError("The Swiss AI request timed out."))
        answers, record = format_answers(client, RAW, EXPECTED)
        self.assertEqual(answers, [])
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["error"], "The Swiss AI request timed out.")
        self.assertEqual(record["raw_response"], "")
        self.assertEqual(record["usage"], {"input_tokens": None, "output_tokens": None})
        self.assertEqual(validate_formatting(RAW, EXPECTED, record), [])
        self.assertEqual(len(client.calls), 1)

    def test_unexpected_exception_details_are_suppressed(self):
        client = Client(RuntimeError("SYNTHETIC_SECRET_DO_NOT_PERSIST"))
        answers, record = format_answers(client, RAW, EXPECTED)
        self.assertEqual(answers, [])
        self.assertEqual(record["status"], "failed")
        self.assertNotIn("SYNTHETIC_SECRET_DO_NOT_PERSIST", json.dumps(record))

    def test_empty_answer_error_preserves_usage_and_diagnostics(self):
        error = EmptyAnswerError(finish_reason="length", input_tokens=99, output_tokens=42,
                                 reasoning_present=True, reasoning_tokens=41)
        answers, record = format_answers(Client(error), RAW, EXPECTED)
        self.assertEqual(answers, [])
        self.assertEqual(record["status"], "truncated")
        self.assertEqual(record["usage"], {"input_tokens": 99, "output_tokens": 42})
        self.assertEqual(record["response_diagnostics"], {"reasoning_present": True,
                         "reasoning_tokens": 41, "final_answer_present": False})
        self.assertEqual(validate_formatting(RAW, EXPECTED, record), [])

    def test_tampered_provenance_metadata_is_rejected(self):
        _, original = format_answers(Client(), RAW, EXPECTED)
        changes = [{"policy": "untrusted-rewriting"}, {"model": ""}, {"model": "bad\nmodel"},
                   {"api_calls": 0}, {"missing_answer_ids": ["q1a"]},
                   {"finish_reason": "length"}, {"usage": {"input_tokens": -1, "output_tokens": 19}}]
        for change in changes:
            with self.subTest(change=change):
                record = {**deepcopy(original), **change}
                with self.assertRaises(HarnessError):
                    validate_formatting(RAW, EXPECTED, record)

    def test_tampered_saved_mapping_is_revalidated_against_original_lines(self):
        _, original = format_answers(Client(), RAW, EXPECTED)
        for value in (mapping(("q1a", [(1, 999)]), ("q1b", [])),
                      mapping(("q1a", []), ("q1b", [])),
                      {"answers": [{"id": "q1a", "answer": "Rewritten answer"}]}):
            record = {**deepcopy(original), "raw_response": json.dumps(value)}
            with self.assertRaises(HarnessError):
                validate_formatting(RAW, EXPECTED, record)

    def test_failed_record_cannot_claim_accepted_missing_answers(self):
        _, record = format_answers(Client("malformed"), RAW, EXPECTED)
        record["missing_answer_ids"] = ["q1a"]
        with self.assertRaises(HarnessError):
            validate_formatting(RAW, EXPECTED, record)

    def test_invalid_input_metadata_fails_before_request(self):
        invalid = [[], [EXPECTED[0], EXPECTED[0]], [{**EXPECTED[0], "question": "Not allowed"}],
                   [{**EXPECTED[0], "id": "bad id"}], [{**EXPECTED[0], "problem": ""}],
                   [{**EXPECTED[0], "subproblem": "bad\nlabel"}]]
        for expected in invalid:
            client = Client()
            with self.assertRaises(HarnessError):
                format_answers(client, RAW, expected)
            self.assertEqual(client.calls, [])
        for raw in ("", " \n", "bad\x00text", "bad\ud800text"):
            client = Client()
            with self.assertRaises(HarnessError):
                format_answers(client, raw, EXPECTED)
            self.assertEqual(client.calls, [])

    def test_text_has_no_local_size_cap(self):
        raw = "x" * 200_001
        answers, record = format_answers(Client(mapping(("q1a", [(1, 1)]))), raw, [EXPECTED[0]])
        self.assertEqual(record["status"], "ok")
        self.assertEqual(answers[0]["answer"], raw)


if __name__ == "__main__":
    unittest.main()
