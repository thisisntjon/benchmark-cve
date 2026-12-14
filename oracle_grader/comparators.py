"""Zero-dependency MIT comparators for deterministic code grading (Polygon doubleCompare + anti-spoof).

Fixes two upstream LiveCodeBench testing_util.py defects without introducing false accepts:
1. Missing float tolerance in grade_call_based & exact Decimal==Decimal in grade_stdio.
2. Unsafe `prediction == gt_out` allowing custom `__eq__` spoof objects or 17-digit int float collisions.
"""
from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from typing import Any

STRICT_INT_RE = re.compile(r"^[+-]?\d+$")


class SpoofTypeError(TypeError):
    """Raised when candidate code returns a non-primitive or subclassed object that could spoof __eq__."""


def double_compare_decimal(expected: Decimal | float | int, actual: Decimal | float | int, eps: float = 1e-5) -> bool:
    """Polygon testlib doubleCompare: |actual - expected| <= eps * max(1, |expected|).

    Uses high-precision Decimal arithmetic; rejects NaN and Inf unconditionally.
    """
    try:
        d_exp = expected if isinstance(expected, Decimal) else Decimal(str(expected))
        d_act = actual if isinstance(actual, Decimal) else Decimal(str(actual))
        d_eps = Decimal(str(eps))
    except (InvalidOperation, ValueError):
        return False

    if not d_exp.is_finite() or not d_act.is_finite() or not d_eps.is_finite() or d_eps < 0:
        return False

    diff = abs(d_act - d_exp)
    if diff <= d_eps:
        return True
    denom = max(Decimal(1), abs(d_exp))
    return diff <= d_eps * denom


def _assert_clean_primitive(val: Any, *, _seen: set[int] | None = None, _depth: int = 0) -> None:
    """Reject any user-defined object, primitive subclass, or cyclic/over-deep container (blocks __eq__ spoofing)."""
    if _depth > 64:
        raise SpoofTypeError("Disallowed excessive container nesting depth (>64)")
    t = type(val)
    if t in (type(None), bool, int, str):
        return
    if t is float:
        return
    if t in (list, tuple):
        seen = set() if _seen is None else _seen
        obj_id = id(val)
        if obj_id in seen:
            raise SpoofTypeError("Disallowed self-referential cyclic container")
        seen.add(obj_id)
        try:
            for item in val:
                _assert_clean_primitive(item, _seen=seen, _depth=_depth + 1)
        finally:
            seen.remove(obj_id)
        return
    if t is dict:
        seen = set() if _seen is None else _seen
        obj_id = id(val)
        if obj_id in seen:
            raise SpoofTypeError("Disallowed self-referential cyclic container")
        seen.add(obj_id)
        try:
            for k, v in val.items():
                _assert_clean_primitive(k, _seen=seen, _depth=_depth + 1)
                _assert_clean_primitive(v, _seen=seen, _depth=_depth + 1)
        finally:
            seen.remove(obj_id)
        return
    raise SpoofTypeError(f"Disallowed non-primitive return type: {t.__module__}.{t.__qualname__}")


def structural_equal(
    prediction: Any,
    expected: Any,
    *,
    float_tol: float | None = None,
) -> bool:
    """Strictly compare call-based prediction vs expected JSON ground truth without invoking user __eq__.

    Rules:
    - Rejects any non-primitive or primitive subclass (`SpoofTypeError` -> False in grader).
    - `bool` and `int` are NEVER equal (`True != 1`).
    - Exact `int` vs `int` ALWAYS uses arbitrary-precision integer equality (never float tolerance!),
      blocking 17-digit int collisions like `50000000000000000` vs `50000000000000001`.
    - When `expected` is `float` (or `prediction` is `float` and `expected` is `int`/`float`) and
      `float_tol is not None`, applies Polygon `double_compare_decimal`.
    - `tuple` and `list` are treated equivalently as sequences (matching LiveCodeBench).
    """
    _assert_clean_primitive(prediction)
    _assert_clean_primitive(expected)

    tp, te = type(prediction), type(expected)

    if tp is bool or te is bool:
        return tp is te and prediction is expected

    if tp is int and te is int:
        return prediction == expected

    if tp in (int, float) and te in (int, float):
        if tp is float and not math.isfinite(prediction):
            return False
        if te is float and not math.isfinite(expected):
            return False
        if float_tol is not None:
            return double_compare_decimal(expected, prediction, eps=float_tol)
        return Decimal(str(prediction)) == Decimal(str(expected))

    if tp in (list, tuple) and te in (list, tuple):
        if len(prediction) != len(expected):
            return False
        return all(structural_equal(a, b, float_tol=float_tol) for a, b in zip(prediction, expected))

    if tp is dict and te is dict:
        if prediction.keys() != expected.keys():
            return False
        return all(structural_equal(prediction[k], expected[k], float_tol=float_tol) for k in expected)

    if tp is te:
        return prediction == expected
    return False


def _stripped_lines(text: str) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    return [ln.strip() for ln in cleaned.splitlines()]


def compare_stdio_outputs(
    prediction: str,
    expected: str,
    *,
    float_tol: float | None = None,
    case_insensitive: bool = False,
) -> tuple[bool, str]:
    """Compare stdout strings line-by-line and token-by-token with exact-int + Polygon float tolerance.

    Crucial anti-collision guarantee:
    - If both tokens are exact integers (no decimal point/exponent), exact Python `int` equality is
      ALWAYS enforced even when `float_tol` is enabled (prevents 17-digit int float collapse).
    """
    pred_lines = _stripped_lines(prediction)
    exp_lines = _stripped_lines(expected)

    if len(pred_lines) != len(exp_lines):
        return False, f"Line count mismatch: got {len(pred_lines)}, expected {len(exp_lines)}"

    for line_idx, (p_line, e_line) in enumerate(zip(pred_lines, exp_lines)):
        if p_line == e_line:
            continue
        if case_insensitive and p_line.lower() == e_line.lower():
            continue

        p_toks = p_line.split()
        e_toks = e_line.split()
        if len(p_toks) != len(e_toks):
            return False, f"Token count mismatch on line {line_idx}: got {len(p_toks)}, expected {len(e_toks)}"

        for tok_idx, (pt, et) in enumerate(zip(p_toks, e_toks)):
            if pt == et:
                continue
            if case_insensitive and pt.lower() == et.lower():
                continue

            # Both strict integers -> exact arbitrary-precision integer equality ONLY!
            if STRICT_INT_RE.match(pt) and STRICT_INT_RE.match(et):
                if int(pt) != int(et):
                    return False, f"Exact integer mismatch at line {line_idx} token {tok_idx}: {pt!r} != {et!r}"
                continue

            # Numeric decimal comparison
            try:
                dp = Decimal(pt)
                de = Decimal(et)
            except InvalidOperation:
                return False, f"Token mismatch at line {line_idx} token {tok_idx}: {pt!r} != {et!r}"

            if not dp.is_finite() or not de.is_finite():
                return False, f"Non-finite numeric token at line {line_idx} token {tok_idx}: {pt!r}"

            if float_tol is not None:
                if not double_compare_decimal(de, dp, eps=float_tol):
                    return False, f"Float tolerance ({float_tol}) exceeded at line {line_idx} token {tok_idx}: {pt} vs {et}"
            else:
                if dp != de:
                    return False, f"Numeric mismatch at line {line_idx} token {tok_idx}: {pt} != {et}"

    return True, "OK"
