"""Standalone MIT oracle_grader fixing LiveCodeBench testing_util.py harness defects."""
from __future__ import annotations

from ssr_benchmark_cve.oracle_grader.comparators import (
    SpoofTypeError,
    compare_stdio_outputs,
    double_compare_decimal,
    structural_equal,
)
from ssr_benchmark_cve.oracle_grader.grader import QUARANTINED_CRITICAL_SUBCATEGORIES, GradeResult, grade_submission
from ssr_benchmark_cve.oracle_grader.sandbox_io import PatchedBuffer, PatchedStdinWithBuffer, PatchedStdoutCapture

__all__ = [
    "SpoofTypeError",
    "double_compare_decimal",
    "structural_equal",
    "compare_stdio_outputs",
    "PatchedBuffer",
    "PatchedStdinWithBuffer",
    "PatchedStdoutCapture",
    "QUARANTINED_CRITICAL_SUBCATEGORIES",
    "GradeResult",
    "grade_submission",
]
