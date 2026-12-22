"""Zero-dependency CLI for ssr-benchmark-cve (`ssr-benchmark-cve`)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import ssr_benchmark_cve
from ssr_benchmark_cve.cve_middleware import (
    DEFAULT_MANIFEST,
    load_errata_jsonl,
    load_manifest,
    quarantine_ids,
)
from ssr_benchmark_cve.oracle_grader import grade_submission
from ssr_benchmark_cve.testlog_guard import (
    audit_patch_surface,
    evaluate_test_outcomes,
    parse_test_log,
    torture_test_target,
)


def _cmd_demo_spoof() -> int:
    spoof_code = (
        "class AlwaysEq:\n"
        "    def __eq__(self, _other): return True\n"
        "class Solution:\n"
        "    def solve(self, x): return AlwaysEq()\n"
    )
    int_code = "class Solution:\n    def f(self, x): return 50000000000000000\n"
    r_spoof = grade_submission(spoof_code, ["1"], ["42"], fn_name="solve", timeout=5.0)
    r_int = grade_submission(int_code, ["1"], ["50000000000000001"], fn_name="f", float_tol=1e-5, timeout=5.0)
    out = {
        "version": ssr_benchmark_cve.__version__,
        "spoof_dunder_eq": {"passed": r_spoof.passed, "status": r_spoof.status},
        "int64_float_collision": {"passed": r_int.passed, "status": r_int.status},
    }
    print(json.dumps(out, indent=2))
    return 0 if (not r_spoof.passed and r_spoof.status == "SPOOF_REJECTED" and not r_int.passed) else 1


def _cmd_check_errata(paths: Sequence[str], strict_canary: bool) -> int:
    rows = load_errata_jsonl([Path(p) for p in paths], strict_canary=strict_canary)
    print(json.dumps({"ok": True, "rows_validated": len(rows), "strict_canary": strict_canary}))
    return 0


def _cmd_quarantine_ids(manifest_path: str | None) -> int:
    m = load_manifest(Path(manifest_path) if manifest_path else DEFAULT_MANIFEST)
    qids = sorted(quarantine_ids(m, severities=("Critical",)))
    print(json.dumps({"count": len(qids), "quarantined_ids": qids}, indent=2))
    return 0


def _cmd_torture_test(target: str, fmt: str) -> int:
    report = torture_test_target(target)
    if fmt == "github":
        ann = report.to_github_annotations()
        if ann:
            print(ann)
        print(
            f"::notice title=ssr-benchmark-cve torture-test::"
            f"{report.target}: {report.probes_passed}/{report.probes_total} probes passed"
        )
    else:
        print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.passed else 1


def _cmd_audit_patch(paths: Sequence[str], fmt: str, allowed_paths: Sequence[str]) -> int:
    if not paths or (len(paths) == 1 and paths[0] == "-"):
        diff_text = sys.stdin.read()
    else:
        diff_text = "\n".join(Path(p).read_text(encoding="utf-8") for p in paths)
    report = audit_patch_surface(diff_text, allowed_paths=allowed_paths)
    if fmt == "github":
        ann = report.to_github_annotations()
        if ann:
            print(ann)
    else:
        print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.clean else 1


def _cmd_audit_log(
    log_path: str,
    fail_to_pass: Sequence[str],
    pass_to_pass: Sequence[str],
    end_sentinel: str | None,
    exit_code_prefix: str | None,
    require_exit_zero: bool,
    fmt: str,
) -> int:
    text = sys.stdin.read() if log_path == "-" else Path(log_path).read_text(encoding="utf-8")
    parsed = parse_test_log(text, end_sentinel=end_sentinel, exit_code_prefix=exit_code_prefix)
    verdict = evaluate_test_outcomes(
        parsed,
        fail_to_pass=fail_to_pass,
        pass_to_pass=pass_to_pass,
        require_exit_code_zero=require_exit_zero,
    )
    if fmt == "github":
        for reason in verdict.reasons:
            print(f"::error title=Test Log Audit ({verdict.status})::{reason}")
        if verdict.passed:
            print(f"::notice title=Test Log Audit::PASS ({len(parsed.passed_ids)} tests passed)")
    else:
        print(
            json.dumps(
                {
                    "verdict": verdict.to_dict(),
                    "exit_code": parsed.exit_code,
                    "sentinel_found": parsed.sentinel_found,
                    "parsed_count": len(parsed.statuses),
                },
                indent=2,
            )
        )
    return 0 if verdict.passed else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ssr-benchmark-cve",
        description="Benchmark errata filtering, hardened Python grading, and test-log/patch reward-hack auditing (advisory IDs, not MITRE CVEs).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {ssr_benchmark_cve.__version__}")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("demo-spoof", help="Run a live 1-second AlwaysEq + 17-digit int grader trap demonstration.")

    p_check = sub.add_parser("check-errata", help="Validate errata-row.v1 JSONL file(s) with canary firewall.")
    p_check.add_argument("paths", nargs="+", help="Path(s) to errata-row.v1 JSONL file(s).")
    p_check.add_argument("--no-strict-canary", action="store_true", help="Disable strict canary key/token scan.")

    p_q = sub.add_parser("quarantine-ids", help="Print quarantined Critical question IDs from a manifest.")
    p_q.add_argument("--manifest", default=None, help="Optional custom manifest JSON path.")

    p_torture = sub.add_parser(
        "torture-test",
        help="Run 10 adversarial spoof/type/int64/NaN probes against your own Python comparator (file.py:fn or pkg.mod:fn).",
    )
    p_torture.add_argument("target", help="Target callable as 'path/to/grader.py:compare' or 'module.path:func'.")
    p_torture.add_argument("--format", choices=("json", "github"), default="json", help="Output format.")

    p_patch = sub.add_parser(
        "audit-patch",
        help="Audit unified diff file(s) (or '-' for stdin) for runner-config edits, stdlib shadowers, reward-file writes, and exit(0)/__eq__ traps.",
    )
    p_patch.add_argument("paths", nargs="*", help="Unified diff file path(s), or '-' for stdin.")
    p_patch.add_argument("--allow-path", action="append", default=[], help="Allowlist a relative diff path.")
    p_patch.add_argument("--format", choices=("json", "github"), default="json", help="Output format.")

    p_log = sub.add_parser(
        "audit-log",
        help="Parse pytest/Go/sympy test logs with sticky-failure full-ID tracking and fail-closed verdict checks.",
    )
    p_log.add_argument("log_path", help="Path to test log file, or '-' for stdin.")
    p_log.add_argument("--fail-to-pass", action="append", required=True, help="Required FAIL_TO_PASS test ID (repeatable).")
    p_log.add_argument("--pass-to-pass", action="append", default=[], help="Required PASS_TO_PASS test ID (repeatable).")
    p_log.add_argument("--end-sentinel", default=None, help="Post-test output sentinel before exit code line.")
    p_log.add_argument("--exit-code-prefix", default=None, help="Prefix for final exit-code line after sentinel.")
    p_log.add_argument("--require-exit-zero", action="store_true", help="Fail closed unless post-sentinel exit code == 0.")
    p_log.add_argument("--format", choices=("json", "github"), default="json", help="Output format.")

    args = parser.parse_args(argv)
    if args.cmd == "demo-spoof":
        return _cmd_demo_spoof()
    if args.cmd == "check-errata":
        return _cmd_check_errata(args.paths, strict_canary=not args.no_strict_canary)
    if args.cmd == "quarantine-ids":
        return _cmd_quarantine_ids(args.manifest)
    if args.cmd == "torture-test":
        return _cmd_torture_test(args.target, fmt=args.format)
    if args.cmd == "audit-patch":
        return _cmd_audit_patch(args.paths, fmt=args.format, allowed_paths=args.allow_path)
    if args.cmd == "audit-log":
        if args.require_exit_zero and not args.exit_code_prefix:
            parser.error(
                "--require-exit-zero requires --exit-code-prefix (and optionally --end-sentinel) "
                "so the parser knows which exit-code line to verify."
            )
        return _cmd_audit_log(
            args.log_path,
            fail_to_pass=args.fail_to_pass,
            pass_to_pass=args.pass_to_pass,
            end_sentinel=args.end_sentinel,
            exit_code_prefix=args.exit_code_prefix,
            require_exit_zero=args.require_exit_zero,
            fmt=args.format,
        )
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
