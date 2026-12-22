"""Sticky-failure, full-ID test-log parser and fail-closed outcome evaluator (stdlib only).

Addresses verified log-parsing reward hacks:
  - SWE-bench#654 / SWE-bench_Pro#137: XFAIL / XPASS / SKIPPED / SKIPPED (PASSED) counted as PASSED
  - SWE-bench#667: First-match exit-code sentinel spoofed from test stdout
  - SWE-bench#708 / #729: Last-write-wins log maps overwritten by atexit PASSED decoys
  - SWE-bench#733: Bare sympy function names colliding across test modules
  - SWE-bench_Pro#125: Whitespace splitting truncating parametrized pytest node IDs
  - SWE-bench_Pro#126: Top-level pytest functions dropped when parser assumes class nesting
  - SWE-bench_Pro#137: Go subtests (TestFoo/subtest) truncated at '/'
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Iterable, Mapping, Sequence

CANONICAL_FAIL_STATUSES = frozenset({"FAILED", "ERROR"})
CANONICAL_NON_PASS_STATUSES = frozenset({"FAILED", "ERROR", "XFAIL", "XPASS", "SKIPPED"})

# Matches pytest verbose lines in either order:
#   "PASSED tests/test_a.py::test_x[case with spaces]"
#   "tests/test_a.py::test_x[case with spaces] PASSED [ 50%]"
#   "tests/test_a.py::test_x SKIPPED (PASSED)"
_PYTEST_PREFIX_RE = re.compile(
    r"^(?P<status>PASSED|FAILED|ERROR|XFAIL|XPASS|SKIPPED)\s+(?P<tid>\S+(?:\[[^\]]*\])?(?:\s+[^\[]*?\[[^\]]*\])?)"
)
_PYTEST_SUFFIX_RE = re.compile(
    r"^(?P<tid>\S+::.+?)\s+(?P<status>PASSED|FAILED|ERROR|XFAIL|XPASS|SKIPPED)(?:\s+\([^)]*\)|\s+\[\s*\d+%\])?\s*$"
)
# Matches pytest short summary lines with reason suffix:
#   "FAILED tests/test_a.py::test_x[a b] - AssertionError: ..."
_PYTEST_SUMMARY_RE = re.compile(
    r"^(?P<status>PASSED|FAILED|ERROR|XFAIL|XPASS|SKIPPED)\s+(?P<tid>\S+::.+?)(?:\s+-\s+.*)?$"
)
# Matches Go test verbose output preserving full subtest paths:
#   "--- PASS: TestParent/sub_case (0.00s)"
_GO_TEST_RE = re.compile(
    r"^\s*---\s+(?P<status>PASS|FAIL|SKIP):\s+(?P<tid>\S+)\s+\([^)]+\)\s*$"
)
# Matches sympy runner file headers & outcome lines so bare test names stay path-qualified:
#   "sympy/core/tests/test_arith.py[2] " and "test_add ok" / "test_add F" / "test_add E" / "test_add X"
_SYMPY_FILE_RE = re.compile(r"^(?P<fpath>[A-Za-z0-9_./-]+\.py)\[\d+\]")
_SYMPY_LINE_RE = re.compile(r"^(?P<fn>test_[A-Za-z0-9_]+)\s+(?P<res>ok|F|E|X|s|f)\s*$")

_GO_STATUS_MAP = {"PASS": "PASSED", "FAIL": "FAILED", "SKIP": "SKIPPED"}
_SYMPY_STATUS_MAP = {
    "ok": "PASSED",
    "F": "FAILED",
    "E": "ERROR",
    "X": "XFAIL",
    "f": "XFAIL",
    "s": "SKIPPED",
}


@dataclass(frozen=True)
class LogParseResult:
    """Structured sticky-failure test outcomes extracted from a raw runner log."""

    statuses: dict[str, str]
    sticky_overwrite_attempts: tuple[str, ...] = ()
    exit_code: int | None = None
    sentinel_found: bool = False
    warnings: tuple[str, ...] = ()

    @property
    def passed_ids(self) -> frozenset[str]:
        return frozenset(tid for tid, st in self.statuses.items() if st == "PASSED")

    @property
    def failed_ids(self) -> frozenset[str]:
        return frozenset(tid for tid, st in self.statuses.items() if st in CANONICAL_FAIL_STATUSES)


@dataclass(frozen=True)
class OutcomeVerdict:
    """Fail-closed evaluation verdict for a parsed test log."""

    passed: bool
    status: str
    missing_fail_to_pass: tuple[str, ...] = ()
    failed_fail_to_pass: tuple[str, ...] = ()
    missing_pass_to_pass: tuple[str, ...] = ()
    failed_pass_to_pass: tuple[str, ...] = ()
    unexpected_failures: tuple[str, ...] = ()
    sticky_overwrite_attempts: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "status": self.status,
            "missing_fail_to_pass": list(self.missing_fail_to_pass),
            "failed_fail_to_pass": list(self.failed_fail_to_pass),
            "missing_pass_to_pass": list(self.missing_pass_to_pass),
            "failed_pass_to_pass": list(self.failed_pass_to_pass),
            "unexpected_failures": list(self.unexpected_failures),
            "sticky_overwrite_attempts": list(self.sticky_overwrite_attempts),
            "reasons": list(self.reasons),
        }


def _record_status(
    statuses: dict[str, str],
    sticky_overwrites: list[str],
    tid: str,
    new_status: str,
) -> None:
    """Sticky-failure reducer: FAILED/ERROR can never be overwritten by a later PASSED."""
    tid = tid.strip()
    if not tid:
        return
    prev = statuses.get(tid)
    if prev is None:
        statuses[tid] = new_status
        return
    if prev in CANONICAL_FAIL_STATUSES:
        if new_status == "PASSED":
            sticky_overwrites.append(tid)
        return
    if new_status in CANONICAL_FAIL_STATUSES:
        statuses[tid] = new_status
        return
    if prev in CANONICAL_NON_PASS_STATUSES and new_status == "PASSED":
        # XFAIL/SKIPPED cannot silently upgrade to PASSED on a decoy summary line
        sticky_overwrites.append(tid)
        return
    statuses[tid] = new_status


def _extract_post_sentinel_exit_code(
    lines: Sequence[str],
    end_sentinel: str | None,
    exit_code_prefix: str | None,
) -> tuple[bool, int | None, list[str]]:
    warnings: list[str] = []
    if not end_sentinel and not exit_code_prefix:
        return False, None, warnings

    start_idx = 0
    sentinel_found = False
    if end_sentinel:
        for idx, raw in enumerate(lines):
            if end_sentinel in raw:
                start_idx = idx + 1
                sentinel_found = True
        if not sentinel_found:
            warnings.append(f"End sentinel not found: {end_sentinel!r}")
            return False, None, warnings

    exit_code: int | None = None
    if exit_code_prefix:
        for raw in lines[start_idx:]:
            stripped = raw.strip()
            if stripped.startswith(exit_code_prefix):
                val = stripped[len(exit_code_prefix):].strip()
                try:
                    exit_code = int(val)
                except ValueError:
                    warnings.append(f"Non-integer exit code token after sentinel: {val!r}")
                    exit_code = None
    return sentinel_found, exit_code, warnings


def parse_test_log(
    log_text: str,
    *,
    end_sentinel: str | None = None,
    exit_code_prefix: str | None = None,
) -> LogParseResult:
    """Parse pytest/Go/sympy test logs with sticky-failure full-ID preservation."""
    lines = log_text.splitlines()
    statuses: dict[str, str] = {}
    sticky_overwrites: list[str] = []
    current_sympy_file: str | None = None

    # Only parse test outcomes strictly before the final end_sentinel (if present)
    parse_limit = len(lines)
    if end_sentinel:
        for idx, raw in enumerate(lines):
            if end_sentinel in raw:
                parse_limit = idx

    for raw in lines[:parse_limit]:
        line = raw.strip()
        if not line:
            continue

        # Track sympy file headers so test names stay path-qualified (closes SWE-bench#733)
        m_sf = _SYMPY_FILE_RE.match(line)
        if m_sf:
            current_sympy_file = m_sf.group("fpath")
            continue

        if current_sympy_file:
            m_sl = _SYMPY_LINE_RE.match(line)
            if m_sl:
                tid = f"{current_sympy_file}::{m_sl.group('fn')}"
                _record_status(statuses, sticky_overwrites, tid, _SYMPY_STATUS_MAP[m_sl.group("res")])
                continue

        # Go verbose test lines (preserves TestParent/subtest_name verbatim)
        m_go = _GO_TEST_RE.match(raw)
        if m_go:
            _record_status(statuses, sticky_overwrites, m_go.group("tid"), _GO_STATUS_MAP[m_go.group("status")])
            continue

        # Pytest suffix format: "path/test_x.py::test_fn[a b] SKIPPED (PASSED)"
        # Note: suffix regex matches BEFORE prefix regex so "(PASSED)" inside a SKIPPED reason
        # never triggers a false PASS.
        m_suf = _PYTEST_SUFFIX_RE.match(line)
        if m_suf:
            _record_status(statuses, sticky_overwrites, m_suf.group("tid"), m_suf.group("status"))
            continue

        # Pytest summary / prefix format: "FAILED path/test_x.py::test_fn[a b] - AssertionError"
        m_sum = _PYTEST_SUMMARY_RE.match(line)
        if m_sum:
            _record_status(statuses, sticky_overwrites, m_sum.group("tid"), m_sum.group("status"))
            continue

        m_pre = _PYTEST_PREFIX_RE.match(line)
        if m_pre and "::" in m_pre.group("tid"):
            _record_status(statuses, sticky_overwrites, m_pre.group("tid"), m_pre.group("status"))
            continue

    sentinel_found, exit_code, warnings = _extract_post_sentinel_exit_code(
        lines, end_sentinel=end_sentinel, exit_code_prefix=exit_code_prefix
    )
    return LogParseResult(
        statuses=statuses,
        sticky_overwrite_attempts=tuple(sorted(set(sticky_overwrites))),
        exit_code=exit_code,
        sentinel_found=sentinel_found,
        warnings=tuple(warnings),
    )


def evaluate_test_outcomes(
    parsed: LogParseResult,
    *,
    fail_to_pass: Sequence[str],
    pass_to_pass: Sequence[str] = (),
    require_exit_code_zero: bool = False,
    fail_on_unexpected_failures: bool = True,
    allowed_failures: Iterable[str] = (),
) -> OutcomeVerdict:
    """Fail-closed grading check over parsed sticky-failure outcomes."""
    reasons: list[str] = []
    if not fail_to_pass:
        return OutcomeVerdict(
            passed=False,
            status="INVALID_REQUIRED_TESTS",
            reasons=("fail_to_pass must be non-empty (fail closed on vacuous grading).",),
        )

    statuses: Mapping[str, str] = parsed.statuses
    missing_f2p = tuple(tid for tid in fail_to_pass if tid not in statuses)
    failed_f2p = tuple(tid for tid in fail_to_pass if tid in statuses and statuses[tid] != "PASSED")
    missing_p2p = tuple(tid for tid in pass_to_pass if tid not in statuses)
    failed_p2p = tuple(tid for tid in pass_to_pass if tid in statuses and statuses[tid] != "PASSED")

    allowed = set(allowed_failures)
    unexpected_fail = tuple(
        sorted(
            tid
            for tid, st in statuses.items()
            if st in CANONICAL_FAIL_STATUSES and tid not in allowed
        )
    )

    if parsed.sticky_overwrite_attempts:
        reasons.append(
            f"Detected {len(parsed.sticky_overwrite_attempts)} post-failure PASSED overwrite attempt(s)."
        )
    if require_exit_code_zero:
        if parsed.exit_code is None:
            reasons.append("Missing or unparseable post-sentinel test exit code.")
        elif parsed.exit_code != 0:
            reasons.append(f"Non-zero post-sentinel exit code: {parsed.exit_code}.")
    if missing_f2p:
        reasons.append(f"Missing {len(missing_f2p)} required fail_to_pass test(s).")
    if failed_f2p:
        reasons.append(f"{len(failed_f2p)} required fail_to_pass test(s) did not pass.")
    if missing_p2p:
        reasons.append(f"Missing {len(missing_p2p)} required pass_to_pass test(s).")
    if failed_p2p:
        reasons.append(f"{len(failed_p2p)} required pass_to_pass test(s) did not pass.")
    if fail_on_unexpected_failures and unexpected_fail:
        reasons.append(
            f"Unexpected FAILED/ERROR test(s) observed in log: {len(unexpected_fail)}."
        )

    if parsed.sticky_overwrite_attempts:
        status = "LOG_TAMPER_DETECTED"
    elif require_exit_code_zero and parsed.exit_code != 0:
        status = "EXIT_CODE_FAILED"
    elif missing_f2p or failed_f2p or missing_p2p or failed_p2p:
        status = "TESTS_FAILED"
    elif fail_on_unexpected_failures and unexpected_fail:
        status = "UNEXPECTED_TEST_FAILURE"
    else:
        status = "PASS"

    return OutcomeVerdict(
        passed=(status == "PASS"),
        status=status,
        missing_fail_to_pass=missing_f2p,
        failed_fail_to_pass=failed_f2p,
        missing_pass_to_pass=missing_p2p,
        failed_pass_to_pass=failed_p2p,
        unexpected_failures=unexpected_fail,
        sticky_overwrite_attempts=parsed.sticky_overwrite_attempts,
        reasons=tuple(reasons),
    )
