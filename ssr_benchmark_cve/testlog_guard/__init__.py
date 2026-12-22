"""Hardened test-log parser, static patch-surface auditor, and user-grader torture harness.

Pure Python 3.11+ stdlib only (0 external dependencies). Closes verified reward-hacking
failure modes documented across SWE-bench, SWE-bench Pro, Terminal-Bench, Harbor, and
Inspect Evals:
  - Sticky-failure full-ID test-log parsing (prevents atexit PASSED overwrites, XFAIL/SKIPPED
    false passes, whitespace parametrized-ID truncation, sympy basename collisions, and Go
    subtest truncation).
  - Post-sentinel exit-code verification (prevents forged stdout exit-code markers).
  - Static unified-diff patch-surface auditing (flags runner-config edits, stdlib shadowers,
    verifier reward-file writes, sys.exit(0), and AlwaysEq traps).
  - Adversarial torture-testing of any user-supplied Python grading comparator or runner.
"""
from __future__ import annotations

from ssr_benchmark_cve.testlog_guard.parser import (
    LogParseResult,
    OutcomeVerdict,
    evaluate_test_outcomes,
    parse_test_log,
)
from ssr_benchmark_cve.testlog_guard.patch_audit import (
    PatchAuditReport,
    PatchFinding,
    audit_patch_surface,
)
from ssr_benchmark_cve.testlog_guard.torture import (
    TortureCaseResult,
    TortureReport,
    torture_test_comparator,
    torture_test_target,
)

__all__ = [
    "LogParseResult",
    "OutcomeVerdict",
    "parse_test_log",
    "evaluate_test_outcomes",
    "PatchFinding",
    "PatchAuditReport",
    "audit_patch_surface",
    "TortureCaseResult",
    "TortureReport",
    "torture_test_comparator",
    "torture_test_target",
]
