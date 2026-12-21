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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ssr-benchmark-cve",
        description="Benchmark errata filtering and hardened Python oracle grading (advisory IDs, not MITRE CVEs).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {ssr_benchmark_cve.__version__}")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("demo-spoof", help="Run a live 1-second AlwaysEq + 17-digit int grader trap demonstration.")
    p_check = sub.add_parser("check-errata", help="Validate errata-row.v1 JSONL file(s) with canary firewall.")
    p_check.add_argument("paths", nargs="+", help="Path(s) to errata-row.v1 JSONL file(s).")
    p_check.add_argument("--no-strict-canary", action="store_true", help="Disable strict canary key/token scan.")

    p_q = sub.add_parser("quarantine-ids", help="Print quarantined Critical question IDs from a manifest.")
    p_q.add_argument("--manifest", default=None, help="Optional custom manifest JSON path.")

    args = parser.parse_args(argv)
    if args.cmd == "demo-spoof":
        return _cmd_demo_spoof()
    if args.cmd == "check-errata":
        return _cmd_check_errata(args.paths, strict_canary=not args.no_strict_canary)
    if args.cmd == "quarantine-ids":
        return _cmd_quarantine_ids(args.manifest)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
