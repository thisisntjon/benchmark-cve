"""Process-isolated MIT oracle grader fixing all 6 LiveCodeBench testing_util.py harness defects.

Zero external dependencies (Python 3.11 stdlib only). Works identically on Windows and Linux.
Note: uses a spawned multiprocessing worker + terminate() for process/timeout isolation,
NOT an OS filesystem/network security sandbox or descendant-process containment.
"""
from __future__ import annotations

import copy
import json
import multiprocessing
import queue
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from types import ModuleType
from typing import Any, Mapping, Sequence
from unittest.mock import patch

from oracle_grader.comparators import SpoofTypeError, compare_stdio_outputs, structural_equal
from oracle_grader.sandbox_io import PatchedStdinWithBuffer, PatchedStdoutCapture

# Matches LiveCodeBench's pre-imported typing/stdlib prelude for call-based LeetCode tasks
PRELUDE_IMPORTS = (
    "from string import *\nfrom re import *\nfrom datetime import *\nfrom collections import *\n"
    "from heapq import *\nfrom bisect import *\nfrom copy import *\nfrom math import *\n"
    "from random import *\nfrom statistics import *\nfrom itertools import *\nfrom functools import *\n"
    "from operator import *\nfrom io import *\nfrom sys import *\nfrom json import *\n"
    "from typing import *\nimport string\nimport re\nimport datetime\nimport collections\n"
    "import heapq\nimport bisect\nimport copy\nimport math\nimport random\nimport statistics\n"
    "import itertools\nimport functools\nimport operator\nimport io\nimport sys\nimport json\n"
    "sys.setrecursionlimit(50000)\n"
)


@dataclass(frozen=True)
class GradeResult:
    passed: bool
    status: str  # PASS | WRONG_ANSWER | RUNTIME_ERROR | TIMEOUT | SPOOF_REJECTED | QUARANTINED_REFUSED | INVALID_TEST_SET
    n_tests: int
    failed_idx: int | None = None
    error_message: str = ""
    elapsed_seconds: float = 0.0
    quarantine_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_test_cases(inputs: Any, outputs: Any) -> tuple[list[str], list[str]] | GradeResult:
    """Fail closed before worker launch if test inputs/outputs are malformed, empty, or unequal."""
    if (
        not isinstance(inputs, Sequence)
        or isinstance(inputs, (str, bytes, bytearray))
        or not isinstance(outputs, Sequence)
        or isinstance(outputs, (str, bytes, bytearray))
    ):
        return GradeResult(
            passed=False,
            status="INVALID_TEST_SET",
            n_tests=0,
            error_message="Test inputs and outputs must be non-string sequences of strings",
        )
    in_list = list(inputs)
    out_list = list(outputs)
    if len(in_list) == 0 or len(out_list) == 0:
        return GradeResult(
            passed=False,
            status="INVALID_TEST_SET",
            n_tests=0,
            error_message=f"Empty test set refused (fail-closed): len(inputs)={len(in_list)}, len(outputs)={len(out_list)}",
        )
    if len(in_list) != len(out_list):
        return GradeResult(
            passed=False,
            status="INVALID_TEST_SET",
            n_tests=0,
            error_message=f"Unequal test set lengths refused (fail-closed): len(inputs)={len(in_list)} != len(outputs)={len(out_list)}",
        )
    if any(not isinstance(x, str) for x in in_list) or any(not isinstance(y, str) for y in out_list):
        return GradeResult(
            passed=False,
            status="INVALID_TEST_SET",
            n_tests=0,
            error_message="All test inputs and expected outputs must be str values",
        )
    return in_list, out_list


def _worker_exec(payload: dict[str, Any], out_q: multiprocessing.Queue) -> None:
    try:
        int_digits = payload.get("int_max_str_digits", 0)
        if int_digits is not None:
            sys.set_int_max_str_digits(int(int_digits))

        code: str = payload["code"]
        inputs: list[str] = payload["inputs"]
        outputs: list[str] = payload["outputs"]
        if not inputs or not outputs or len(inputs) != len(outputs):
            out_q.put(
                {
                    "passed": False,
                    "status": "INVALID_TEST_SET",
                    "n_tests": 0,
                    "error_message": f"Invalid worker test set: len(inputs)={len(inputs)}, len(outputs)={len(outputs)}",
                }
            )
            return
        fn_name: str | None = payload["fn_name"]
        float_tol: float | None = payload.get("float_tol")
        case_insensitive: bool = bool(payload.get("case_insensitive", False))

        if fn_name is not None:
            full_code = PRELUDE_IMPORTS + "\n\n" + code
            mod = ModuleType("oracle_sol")
            exec(full_code, mod.__dict__)
            has_solution_cls = hasattr(mod, "Solution")
            parsed_in = [[json.loads(ln) for ln in inp.splitlines()] for inp in inputs]
            parsed_out = [json.loads(out) for out in outputs]

            evaluated = 0
            for idx, (args, exp) in enumerate(zip(parsed_in, parsed_out, strict=True)):
                # Fresh Solution() instance and deep-copied args per test prevent cross-test state/arg leakage
                target = mod.Solution() if has_solution_cls else mod
                method = getattr(target, fn_name)
                pred = method(*copy.deepcopy(args))
                evaluated += 1
                try:
                    ok = structural_equal(pred, exp, float_tol=float_tol)
                except SpoofTypeError as exc:
                    out_q.put(
                        {
                            "passed": False,
                            "status": "SPOOF_REJECTED",
                            "n_tests": len(inputs),
                            "failed_idx": idx,
                            "error_message": str(exc),
                        }
                    )
                    return
                if not ok:
                    out_q.put(
                        {
                            "passed": False,
                            "status": "WRONG_ANSWER",
                            "n_tests": len(inputs),
                            "failed_idx": idx,
                            "error_message": f"Wrong Answer on test #{idx}: got {repr(pred)[:120]}, expected {repr(exp)[:120]}",
                        }
                    )
                    return
            out_q.put({"passed": True, "status": "PASS", "n_tests": evaluated})
        else:
            # Module-level execution per test case preserves top-level `global` declarations cleanly!
            compiled = compile(code, "<submission>", "exec")
            evaluated = 0
            for idx, (inp, exp) in enumerate(zip(inputs, outputs, strict=True)):
                mock_stdin = PatchedStdinWithBuffer(inp)
                ns: dict[str, Any] = {"__name__": "__main__"}
                with PatchedStdoutCapture() as cap:
                    with patch.object(sys, "stdin", mock_stdin):
                        try:
                            exec(compiled, ns)
                        except SystemExit as exc:
                            if exc.code not in (None, 0):
                                out_q.put(
                                    {
                                        "passed": False,
                                        "status": "RUNTIME_ERROR",
                                        "n_tests": len(inputs),
                                        "failed_idx": idx,
                                        "error_message": f"Non-zero SystemExit({exc.code!r}) on test #{idx}",
                                    }
                                )
                                return
                pred_str = cap.getvalue()
                evaluated += 1
                ok, reason = compare_stdio_outputs(
                    pred_str,
                    exp,
                    float_tol=float_tol,
                    case_insensitive=case_insensitive,
                )
                if not ok:
                    out_q.put(
                        {
                            "passed": False,
                            "status": "WRONG_ANSWER",
                            "n_tests": len(inputs),
                            "failed_idx": idx,
                            "error_message": f"Wrong Answer on test #{idx}: {reason}",
                        }
                    )
                    return
            out_q.put({"passed": True, "status": "PASS", "n_tests": evaluated})
    except Exception as exc:
        out_q.put(
            {
                "passed": False,
                "status": "RUNTIME_ERROR",
                "n_tests": len(payload.get("inputs", [])),
                "error_message": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-300:]}",
            }
        )


def _check_quarantine(question_id: str | None, manifest: Mapping[str, Any] | None) -> str | None:
    if not question_id or not manifest:
        return None
    qid_str = str(question_id)
    for item in manifest.get("items", []):
        if str(item.get("qid")) != qid_str:
            continue
        for defect in item.get("defects") or []:
            if defect.get("severity") == "Critical" and defect.get("subcategory") in (
                "interactive_offline_leak",
                "wrong_gold_output",
                "corrupted_test_input",
                "constraint_violating_test",
                "multiple_valid_answers",
                "stripped_core_figure",
            ):
                return f"Quarantined Critical defect ({defect['subcategory']}): grading refused to prevent invalid pass/fail"
    return None


def grade_submission(
    code: str,
    inputs: Sequence[str],
    outputs: Sequence[str],
    *,
    fn_name: str | None = None,
    timeout: float = 10.0,
    float_tol: float | None = None,
    case_insensitive: bool = False,
    int_max_str_digits: int = 0,
    question_id: str | None = None,
    manifest: Mapping[str, Any] | None = None,
) -> GradeResult:
    """Grade a Python submission in a spawned worker process with patched I/O, globals, and comparators.

    Fails closed with `INVALID_TEST_SET` (n_tests=0, no worker launch) if `inputs` or `outputs`
    are missing, empty, unequal in length, or contain non-string values. Note: process/timeout
    isolation only, not an OS filesystem/network security sandbox.
    """
    q_reason = _check_quarantine(question_id, manifest)
    if q_reason is not None:
        safe_n = len(inputs) if isinstance(inputs, Sequence) and not isinstance(inputs, (str, bytes, bytearray)) else 0
        return GradeResult(
            passed=False,
            status="QUARANTINED_REFUSED",
            n_tests=safe_n,
            error_message=q_reason,
            quarantine_reason=q_reason,
        )

    validated = _validate_test_cases(inputs, outputs)
    if isinstance(validated, GradeResult):
        return validated
    in_list, out_list = validated

    ctx = multiprocessing.get_context("spawn")
    q: multiprocessing.Queue = ctx.Queue()
    payload = {
        "code": code,
        "inputs": in_list,
        "outputs": out_list,
        "fn_name": fn_name,
        "float_tol": float_tol,
        "case_insensitive": case_insensitive,
        "int_max_str_digits": int_max_str_digits,
    }
    t0 = time.perf_counter()
    proc = ctx.Process(target=_worker_exec, args=(payload, q))
    proc.start()
    proc.join(timeout=timeout)
    elapsed = round(time.perf_counter() - t0, 4)

    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=2.0)
        return GradeResult(
            passed=False,
            status="TIMEOUT",
            n_tests=len(in_list),
            error_message=f"Time Limit Exceeded ({timeout}s)",
            elapsed_seconds=elapsed,
        )
    try:
        res = q.get_nowait()
    except queue.Empty:
        return GradeResult(
            passed=False,
            status="RUNTIME_ERROR",
            n_tests=len(in_list),
            error_message=f"Worker exited with code {proc.exitcode} without returning a result",
            elapsed_seconds=elapsed,
        )
    return GradeResult(
        passed=bool(res["passed"]),
        status=str(res["status"]),
        n_tests=int(res["n_tests"]),
        failed_idx=res.get("failed_idx"),
        error_message=str(res.get("error_message", "")),
        elapsed_seconds=elapsed,
    )
