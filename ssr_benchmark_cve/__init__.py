"""ssr-benchmark-cve: Zero-dependency Benchmark-CVE middleware, MIT oracle_grader, and eval harness adapters.

Canonical collision-free top-level package namespace (`ssr_benchmark_cve`).
Core subpackages (`cve_middleware`, `oracle_grader`, `adapters`) require Python 3.11+ stdlib only.
`ssr_benchmark_cve.eval_stats` requires the optional `[stats]` extra (`numpy`, `scipy`).
"""
from __future__ import annotations

from ssr_benchmark_cve.cve_middleware import DEFAULT_MANIFEST, load_manifest, quarantine_ids
from ssr_benchmark_cve.oracle_grader import GradeResult, QUARANTINED_CRITICAL_SUBCATEGORIES, grade_submission
from ssr_benchmark_cve.testlog_guard import (
    LogParseResult,
    OutcomeVerdict,
    PatchAuditReport,
    TortureReport,
    audit_patch_surface,
    evaluate_test_outcomes,
    parse_test_log,
    torture_test_comparator,
    torture_test_target,
)

__version__ = "0.6.0"

__all__ = [
    "__version__",
    "DEFAULT_MANIFEST",
    "QUARANTINED_CRITICAL_SUBCATEGORIES",
    "GradeResult",
    "load_manifest",
    "quarantine_ids",
    "grade_submission",
    "LogParseResult",
    "OutcomeVerdict",
    "PatchAuditReport",
    "TortureReport",
    "parse_test_log",
    "evaluate_test_outcomes",
    "audit_patch_surface",
    "torture_test_comparator",
    "torture_test_target",
]
