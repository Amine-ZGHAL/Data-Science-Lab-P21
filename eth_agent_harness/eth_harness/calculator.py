"""PLACEHOLDER: preserved calculator for the deferred harness prototype.

The active baseline does not use this module.

Expressions are interpreted from a small AST allowlist. They never execute
Python code or gain access to Python objects, files, processes, or the network.
"""

from __future__ import annotations

import ast
import keyword
import math
import re
from typing import Callable


MAX_CALCULATIONS = 12
MAX_EXPRESSION_LENGTH = 1000
MAX_AST_NODES = 200
MAX_AST_DEPTH = 32
MAX_MAGNITUDE = 1e100
MAX_EXPONENT = 100.0
MAX_FUNCTION_ARGS = 16

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}\Z", re.ASCII)
_CONSTANTS = {"pi": math.pi, "e": math.e}
_FUNCTIONS: dict[str, tuple[Callable[..., float], int, int]] = {
    "sqrt": (math.sqrt, 1, 1),
    "sin": (math.sin, 1, 1),
    "cos": (math.cos, 1, 1),
    "tan": (math.tan, 1, 1),
    "asin": (math.asin, 1, 1),
    "acos": (math.acos, 1, 1),
    "atan": (math.atan, 1, 1),
    "atan2": (math.atan2, 2, 2),
    "exp": (math.exp, 1, 1),
    "log": (math.log, 1, 2),
    "log10": (math.log10, 1, 1),
    "abs": (abs, 1, 1),
    "min": (min, 2, MAX_FUNCTION_ARGS),
    "max": (max, 2, MAX_FUNCTION_ARGS),
}


class _CalculationError(ValueError):
    """A fixed, user-safe error which never includes input or exception text."""


def _number(value: object) -> float:
    # bool is an int subclass, so check exact types rather than isinstance.
    if type(value) not in (int, float):
        raise _CalculationError("Only real numbers are supported.")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise _CalculationError("Numeric value exceeds safety limits.") from None
    if not math.isfinite(number) or abs(number) > MAX_MAGNITUDE:
        raise _CalculationError("Numeric value exceeds safety limits.")
    return number


def _check_tree(tree: ast.AST) -> None:
    # Iterative traversal avoids exhausting Python's call stack on hostile ASTs.
    pending = [(tree, 1)]
    count = 0
    while pending:
        node, depth = pending.pop()
        count += 1
        if count > MAX_AST_NODES or depth > MAX_AST_DEPTH:
            raise _CalculationError("Expression exceeds complexity limits.")
        pending.extend((child, depth + 1) for child in ast.iter_child_nodes(node))


def _interpret(node: ast.AST, names: dict[str, float]) -> float:
    if isinstance(node, ast.Constant):
        return _number(node.value)
    if isinstance(node, ast.Name):
        if node.id not in names:
            raise _CalculationError("Unknown calculation name.")
        return names[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _interpret(node.operand, names)
        return _number(value if isinstance(node.op, ast.UAdd) else -value)
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div,
                                    ast.FloorDiv, ast.Mod, ast.Pow)):
            raise _CalculationError("Expression is not supported.")
        left = _interpret(node.left, names)
        right = _interpret(node.right, names)
        if isinstance(node.op, ast.Add):
            value = left + right
        elif isinstance(node.op, ast.Sub):
            value = left - right
        elif isinstance(node.op, ast.Mult):
            value = left * right
        elif isinstance(node.op, ast.Div):
            value = left / right
        elif isinstance(node.op, ast.FloorDiv):
            value = left // right
        elif isinstance(node.op, ast.Mod):
            value = left % right
        else:
            if abs(right) > MAX_EXPONENT:
                raise _CalculationError("Exponent exceeds safety limits.")
            # Operands are already bounded floats, never arbitrary-size integers.
            value = left ** right
        return _number(value)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
            raise _CalculationError("Function is not supported.")
        function, minimum, maximum = _FUNCTIONS[node.func.id]
        if node.keywords or not minimum <= len(node.args) <= maximum:
            raise _CalculationError("Invalid function arguments.")
        arguments = [_interpret(argument, names) for argument in node.args]
        return _number(function(*arguments))
    raise _CalculationError("Expression is not supported.")


def evaluate_calculations(calculations: list[dict]) -> list[dict]:
    """Evaluate up to twelve named expressions, in order.

    Each item must contain ``name`` (an ASCII identifier, at most 64 characters)
    and ``expression`` (at most 1000 characters). Successful values can be used
    by later expressions in the same call. Names cannot overwrite constants,
    functions, or earlier successful results. Results contain a finite float
    ``value`` or a fixed ``error`` message. Invalid field values are represented
    as ``None`` rather than copied into diagnostic output.

    Invalid top-level input raises ValueError with a fixed generic message.
    There is no state shared between calls.
    """
    if type(calculations) is not list or len(calculations) > MAX_CALCULATIONS:
        raise ValueError("Expected a list of at most 12 calculations.")
    names = dict(_CONSTANTS)
    results = []
    for item in calculations:
        name = item.get("name") if type(item) is dict else None
        expression = item.get("expression") if type(item) is dict else None
        valid_name = (type(name) is str and _NAME.fullmatch(name) is not None
                      and not keyword.iskeyword(name))
        valid_expression = (type(expression) is str
                            and 0 < len(expression) <= MAX_EXPRESSION_LENGTH)
        result = {
            "name": name if valid_name else None,
            "expression": expression if valid_expression else None,
        }
        try:
            if not valid_name or not valid_expression:
                raise _CalculationError("Invalid calculation name or expression.")
            if name in names or name in _FUNCTIONS:
                raise _CalculationError("Calculation name is already in use.")
            try:
                tree = ast.parse(expression.strip(), mode="eval")
            except (SyntaxError, ValueError, RecursionError):
                raise _CalculationError("Expression is not supported.") from None
            _check_tree(tree)
            value = _interpret(tree.body, names)
            names[name] = value
            result["value"] = value
        except _CalculationError as error:
            result["error"] = str(error)
        except (ArithmeticError, ValueError, TypeError, RecursionError):
            # Never expose exception text: it can include inputs or runtime data.
            result["error"] = "Calculation failed."
        results.append(result)
    return results
