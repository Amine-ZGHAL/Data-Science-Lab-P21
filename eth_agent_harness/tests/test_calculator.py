"""Calculator correctness and hostile-input safety tests (no private data)."""

import math
import unittest
from unittest.mock import patch

from eth_harness.calculator import evaluate_calculations


class CalculatorTests(unittest.TestCase):
    def calculate(self, expression):
        return evaluate_calculations([{"name": "answer", "expression": expression}])[0]

    def test_engineering_calculation_with_dependencies(self):
        results = evaluate_calculations([
            {"name": "radius", "expression": "0.025"},
            {"name": "area", "expression": "pi * radius**2"},
            {"name": "stress", "expression": "1000 / area"},
        ])
        self.assertAlmostEqual(results[2]["value"], 1000 / (math.pi * .025**2))
        self.assertTrue(all(type(item["value"]) is float for item in results))

    def test_math_functions_and_operators(self):
        expressions = {
            "sqrt(9) + abs(-2)": 5,
            "sin(pi / 2) + cos(0) + tan(0)": 2,
            "asin(1) + acos(1) + atan(1)": 3 * math.pi / 4,
            "atan2(1, 0)": math.pi / 2,
            "log(e) + log10(100) + log(8, 2)": 6,
            "exp(0) + min(4, 2, 5) + max(3, 7)": 10,
            "(+9 // 2) + (7 % 3) - 2**-1": 4.5,
        }
        for expression, expected in expressions.items():
            with self.subTest(expression=expression):
                self.assertAlmostEqual(self.calculate(expression)["value"], expected)

    def test_injection_and_non_numeric_syntax_is_rejected(self):
        expressions = [
            "__import__('os').system('false')", "open('/tmp/private').read()",
            "(1).__class__", "[1][0]", "[x for x in (1, 2)]",
            "(lambda: 1)()", "'private text'", "True", "False", "1j",
            "1 if 1 else 0", "1 < 2", "1 and 2", "1 << 1000000",
            "(x := 1)", "sqrt(x=4)", "sqrt(*[4])", "{1: 2}",
        ]
        with patch("builtins.open", side_effect=AssertionError("Filesystem accessed")):
            for expression in expressions:
                with self.subTest(expression=expression):
                    result = self.calculate(expression)
                    self.assertIn("error", result)
                    self.assertNotIn("value", result)
                    self.assertNotIn("private", result["error"])

    def test_expensive_powers_and_numeric_limits(self):
        for expression in ["9**9**9", "2**1000000000", "2**-1000000000",
                           "1e101", "1e100 * 10", "1e999", "exp(1000)",
                           "(-1)**0.5", "0**-1", "9" * 999]:
            with self.subTest(expression=expression[:40]):
                self.assertIn("error", self.calculate(expression))

    def test_complexity_and_length_bounds(self):
        for expression in ["+" * 40 + "1", "+".join(["1"] * 110),
                           "1" * 1001, "(" * 300 + "1" + ")" * 300]:
            self.assertIn("error", self.calculate(expression))
        self.assertIsNone(self.calculate("1" * 1001)["expression"])

    def test_failure_does_not_create_a_dependency_or_stop_batch(self):
        results = evaluate_calculations([
            {"name": "bad", "expression": "1 / 0"},
            {"name": "dependent", "expression": "bad + 1"},
            {"name": "good", "expression": "2 + 2"},
            {"name": "bad", "expression": "good + 1"},
        ])
        self.assertIn("error", results[0])
        self.assertIn("error", results[1])
        self.assertEqual(results[3]["value"], 5)

    def test_reserved_and_duplicate_names_cannot_overwrite(self):
        results = evaluate_calculations([
            {"name": "pi", "expression": "1"},
            {"name": "sqrt", "expression": "2"},
            {"name": "x", "expression": "3"},
            {"name": "x", "expression": "99"},
            {"name": "check", "expression": "x + pi"},
        ])
        for index in (0, 1, 3):
            self.assertIn("error", results[index])
        self.assertAlmostEqual(results[4]["value"], 3 + math.pi)

    def test_domain_and_arity_errors_are_controlled(self):
        for expression in ["1/0", "sqrt(-1)", "log(0)", "log(2, 1)",
                           "sqrt()", "sin(1, 2)", "max(1)",
                           "max(" + ",".join(["1"] * 17) + ")"]:
            self.assertIn("error", self.calculate(expression))

    def test_invalid_top_level(self):
        for invalid in [None, {}, "private", (), [None] * 13]:
            with self.assertRaisesRegex(ValueError,
                                        "^Expected a list of at most 12 calculations\\.$"):
                evaluate_calculations(invalid)
        self.assertEqual(evaluate_calculations([]), [])

    def test_invalid_items_are_safe(self):
        items = [None, True, "private", {}, {"name": "class", "expression": "1"},
                 {"name": "__secret", "expression": "1"},
                 {"name": "x", "expression": 1},
                 {"name": ["private"], "expression": "1"}]
        for result in evaluate_calculations(items):
            self.assertIn("error", result)
            self.assertNotIn("private", result["error"])

    def test_state_does_not_leak_between_calls(self):
        self.calculate("7")
        self.assertIn("error", self.calculate("answer + 1"))


if __name__ == "__main__":
    unittest.main()
