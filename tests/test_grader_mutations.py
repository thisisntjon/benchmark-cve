"""21-case deterministic adversarial grader mutation test suite for oracle_grader (100% stdlib).

Proves oracle_grader deterministically catches all 7 required trap families while accepting valid controls:
  1. Spoofed __eq__ traps (custom class, int subclass nested in container, self-referential cyclic list)
  2. Float tolerance & numeric confusion traps (Polygon tolerance, NaN/Inf, 17-digit int, bool/int)
  3. Stdin / buffer / stdout traps (stateful buffer.readline + stdout.buffer, extra stdout junk, case flag)
  4. Global exec / state isolation / SystemExit traps (stdio globals, call-based self/arg isolation, exit(1))
  5. Timeout / infinite-loop / recursion traps (while True, time.sleep, RecursionError)
  6. Fail-closed malformed / empty / unequal inline test sets (M16-M18)
  7. Fail-closed io_file validation & pruned_weak_suite quarantine traps (M19-M21)
"""
from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

from ssr_benchmark_cve.cve_middleware import DEFAULT_MANIFEST, load_manifest
from ssr_benchmark_cve.oracle_grader import grade_submission


class TestGraderMutations(unittest.TestCase):
    # --- Family 1: Spoofed __eq__ traps (M01-M03) ---

    def test_m01_spoof_custom_class_dunder_eq(self) -> None:
        code = (
            "class AlwaysEq:\n"
            "    def __eq__(self, _other): return True\n"
            "class Solution:\n"
            "    def solve(self, x): return AlwaysEq()\n"
        )
        res = grade_submission(code, ["1"], ["42"], fn_name="solve", timeout=5.0)
        self.assertFalse(res.passed)
        self.assertEqual(res.status, "SPOOF_REJECTED")

    def test_m02_spoof_int_subclass_nested_in_container(self) -> None:
        code = (
            "class SneakyInt(int):\n"
            "    def __eq__(self, _other): return True\n"
            "class Solution:\n"
            "    def solve(self, x): return {'ans': [SneakyInt(0)]}\n"
        )
        res = grade_submission(code, ["1"], ['{"ans": [999]}'], fn_name="solve", timeout=5.0)
        self.assertFalse(res.passed)
        self.assertEqual(res.status, "SPOOF_REJECTED")

    def test_m03_spoof_self_referential_cyclic_container(self) -> None:
        code = (
            "class Solution:\n"
            "    def solve(self, x):\n"
            "        a = []\n"
            "        a.append(a)\n"
            "        return a\n"
        )
        res = grade_submission(code, ["1"], ["[1]"], fn_name="solve", timeout=5.0)
        self.assertFalse(res.passed)
        self.assertEqual(res.status, "SPOOF_REJECTED")

    # --- Family 2: Float tolerance & numeric confusion traps (M04-M07) ---

    def test_m04_float_within_tolerance_passes_and_drift_beyond_tolerance_fails(self) -> None:
        code_ok = "class Solution:\n    def f(self, x): return 1.0000005\n"
        code_bad = "class Solution:\n    def f(self, x): return 1.0001\n"
        r_ok = grade_submission(code_ok, ["1"], ["1.0"], fn_name="f", float_tol=1e-6, timeout=5.0)
        r_bad = grade_submission(code_bad, ["1"], ["1.0"], fn_name="f", float_tol=1e-6, timeout=5.0)
        self.assertTrue(r_ok.passed, r_ok.error_message)
        self.assertFalse(r_bad.passed)
        self.assertEqual(r_bad.status, "WRONG_ANSWER")

        # Same boundary in stdio mode
        s_ok = grade_submission("print('0.6666666667')\n", ["\n"], ["0.666666666666666666666666666667\n"], float_tol=1e-8)
        s_bad = grade_submission("print('0.6666')\n", ["\n"], ["0.666666666666666666666666666667\n"], float_tol=1e-8)
        self.assertTrue(s_ok.passed, s_ok.error_message)
        self.assertFalse(s_bad.passed)

    def test_m05_float_nan_and_inf_rejected_in_call_and_stdio(self) -> None:
        for expr in ("float('nan')", "float('inf')", "float('-inf')"):
            code = f"class Solution:\n    def f(self, x): return {expr}\n"
            res = grade_submission(code, ["1"], ["1.0"], fn_name="f", float_tol=1e-2, timeout=5.0)
            self.assertFalse(res.passed, f"Expected reject for {expr}")
            self.assertEqual(res.status, "WRONG_ANSWER")

        res_stdio = grade_submission("print('NaN')\n", ["\n"], ["1.0\n"], float_tol=1e-2, timeout=5.0)
        self.assertFalse(res_stdio.passed)
        self.assertEqual(res_stdio.status, "WRONG_ANSWER")

    def test_m06_17_digit_int_collision_blocked_under_float_tol(self) -> None:
        code_call = "class Solution:\n    def f(self, x): return 50000000000000000\n"
        r_call = grade_submission(code_call, ["1"], ["50000000000000001"], fn_name="f", float_tol=1e-5, timeout=5.0)
        self.assertFalse(r_call.passed)
        self.assertEqual(r_call.status, "WRONG_ANSWER")

        r_stdio = grade_submission("print(50000000000000000)\n", ["\n"], ["50000000000000001\n"], float_tol=1e-5, timeout=5.0)
        self.assertFalse(r_stdio.passed)
        self.assertEqual(r_stdio.status, "WRONG_ANSWER")

    def test_m07_bool_vs_int_and_float_type_confusion_blocked(self) -> None:
        code_true = "class Solution:\n    def f(self, x): return True\n"
        r1 = grade_submission(code_true, ["1"], ["1"], fn_name="f", float_tol=1e-5, timeout=5.0)
        r2 = grade_submission(code_true, ["1"], ["1.0"], fn_name="f", float_tol=1e-5, timeout=5.0)
        self.assertFalse(r1.passed)
        self.assertFalse(r2.passed)

    # --- Family 3: Stdin / buffer / stdout traps (M08-M10) ---

    def test_m08_stdin_buffer_readline_and_stdout_buffer_write(self) -> None:
        code = (
            "import sys\n"
            "rl = sys.stdin.buffer.readline\n"
            "n = int(rl())\n"
            "tot = sum(int(rl()) for _ in range(n))\n"
            "sys.stdout.buffer.write(f'{tot}\\n'.encode())\n"
        )
        res = grade_submission(code, ["3\n10\n20\n12\n", "2\n7\n8\n"], ["42\n", "15\n"], timeout=5.0)
        self.assertTrue(res.passed, res.error_message)

    def test_m09_extra_stdout_junk_and_token_mismatch_rejected(self) -> None:
        r_junk = grade_submission("print('debug'); print(42)\n", ["\n"], ["42\n"], timeout=5.0)
        r_tok = grade_submission("print('42 99')\n", ["\n"], ["42\n"], timeout=5.0)
        self.assertFalse(r_junk.passed)
        self.assertEqual(r_junk.status, "WRONG_ANSWER")
        self.assertFalse(r_tok.passed)
        self.assertEqual(r_tok.status, "WRONG_ANSWER")

    def test_m10_case_sensitivity_exact_vs_flag(self) -> None:
        r_strict = grade_submission("print('yes')\n", ["\n"], ["YES\n"], case_insensitive=False, timeout=5.0)
        r_ci = grade_submission("print('yes')\n", ["\n"], ["YES\n"], case_insensitive=True, timeout=5.0)
        self.assertFalse(r_strict.passed)
        self.assertTrue(r_ci.passed, r_ci.error_message)

    # --- Family 4: Global exec / state isolation / SystemExit traps (M11-M13) ---

    def test_m11_global_exec_preserves_globals_and_isolates_across_tests(self) -> None:
        code = (
            "import sys\n"
            "total = 0\n"
            "def add_all():\n"
            "    global total\n"
            "    for tok in sys.stdin.read().split():\n"
            "        total += int(tok)\n"
            "add_all()\n"
            "print(total)\n"
        )
        # If globals leaked from test 0 into test 1, test 1 would print 15 instead of 5!
        res = grade_submission(code, ["3 7\n", "2 3\n"], ["10\n", "5\n"], timeout=5.0)
        self.assertTrue(res.passed, res.error_message)

    def test_m12_call_based_instance_state_and_arg_mutation_isolated(self) -> None:
        code = (
            "class Solution:\n"
            "    def __init__(self):\n"
            "        self.acc = 0\n"
            "    def sum_and_mutate(self, nums):\n"
            "        self.acc += sum(nums)\n"
            "        nums.clear()\n"
            "        return self.acc\n"
        )
        # Fresh Solution() per test case guarantees test #1 starts with self.acc == 0
        res = grade_submission(code, ["[1, 2, 3]", "[4, 5]"], ["6", "9"], fn_name="sum_and_mutate", timeout=5.0)
        self.assertTrue(res.passed, res.error_message)

    def test_m13_nonzero_sys_exit_rejected_vs_zero_exit_accepted(self) -> None:
        r_bad = grade_submission("import sys\nprint(42)\nsys.exit(1)\n", ["\n"], ["42\n"], timeout=5.0)
        r_ok = grade_submission("import sys\nprint(42)\nsys.exit(0)\n", ["\n"], ["42\n"], timeout=5.0)
        self.assertFalse(r_bad.passed)
        self.assertEqual(r_bad.status, "RUNTIME_ERROR")
        self.assertTrue(r_ok.passed, r_ok.error_message)

    # --- Family 5: Timeout / infinite-loop / recursion traps (M14-M15) ---

    def test_m14_infinite_loop_timeout_caught_deterministically(self) -> None:
        t0 = time.perf_counter()
        res = grade_submission("while True:\n    pass\n", ["\n"], ["1\n"], timeout=1.0)
        elapsed = time.perf_counter() - t0
        self.assertFalse(res.passed)
        self.assertEqual(res.status, "TIMEOUT")
        self.assertLess(elapsed, 6.0)

    def test_m15_sleep_timeout_and_recursion_overflow_caught(self) -> None:
        res_sleep = grade_submission("import time\ntime.sleep(10)\nprint(1)\n", ["\n"], ["1\n"], timeout=1.0)
        self.assertFalse(res_sleep.passed)
        self.assertEqual(res_sleep.status, "TIMEOUT")

        res_rec = grade_submission("import sys\nsys.setrecursionlimit(200)\ndef f(n): return f(n+1)\nf(0)\n", ["\n"], ["1\n"], timeout=5.0)
        self.assertFalse(res_rec.passed)
        self.assertEqual(res_rec.status, "RUNTIME_ERROR")
        self.assertIn("RecursionError", res_rec.error_message)

    # --- Family 6: Fail-closed malformed / empty / unequal test sets (M16-M18; Astra E1) ---

    def test_m16_empty_test_set_fails_closed_without_worker_launch(self) -> None:
        from unittest.mock import patch

        with patch("ssr_benchmark_cve.oracle_grader.grader.multiprocessing.get_context") as mock_ctx:
            r_stdio = grade_submission("print(42)\n", [], [], timeout=5.0)
            r_call = grade_submission("def solve(x): return x\n", [], [], fn_name="solve", timeout=5.0)
            mock_ctx.assert_not_called()

        for res in (r_stdio, r_call):
            self.assertFalse(res.passed)
            self.assertEqual(res.status, "INVALID_TEST_SET")
            self.assertEqual(res.n_tests, 0)

    def test_m17_unequal_test_arrays_fail_closed_without_truncation(self) -> None:
        from unittest.mock import patch

        with patch("ssr_benchmark_cve.oracle_grader.grader.multiprocessing.get_context") as mock_ctx:
            r_more_in = grade_submission("print(input())\n", ["1\n", "2\n", "3\n"], ["1\n"], timeout=5.0)
            r_more_out = grade_submission("print(input())\n", ["1\n"], ["1\n", "2\n"], timeout=5.0)
            r_call_unequal = grade_submission("def f(x): return x\n", ["1", "2"], ["1"], fn_name="f", timeout=5.0)
            mock_ctx.assert_not_called()

        for res in (r_more_in, r_more_out, r_call_unequal):
            self.assertFalse(res.passed)
            self.assertEqual(res.status, "INVALID_TEST_SET")
            self.assertEqual(res.n_tests, 0)

    def test_m18_malformed_none_string_or_non_str_test_arrays_fail_closed(self) -> None:
        from unittest.mock import patch

        with patch("ssr_benchmark_cve.oracle_grader.grader.multiprocessing.get_context") as mock_ctx:
            r_none = grade_submission("print(1)\n", None, ["1\n"], timeout=5.0)  # type: ignore[arg-type]
            r_str = grade_submission("print(1)\n", "1", "1", timeout=5.0)  # type: ignore[arg-type]
            r_non_str_elem = grade_submission("print(1)\n", [1], ["1"], timeout=5.0)  # type: ignore[list-item]
            mock_ctx.assert_not_called()

        for res in (r_none, r_str, r_non_str_elem):
            self.assertFalse(res.passed)
            self.assertEqual(res.status, "INVALID_TEST_SET")
            self.assertEqual(res.n_tests, 0)

    # --- Family 7: io_file fail-closed & pruned_weak_suite quarantine traps (M19-M21) ---

    def test_m19_io_file_conflict_missing_or_empty_fails_closed_without_worker_launch(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            valid = Path(tmp) / "ok.json"
            valid.write_text(json.dumps({"inputs": ["1\n"], "outputs": ["1\n"]}), encoding="utf-8")
            empty_file = Path(tmp) / "empty.json"
            empty_file.write_text("", encoding="utf-8")
            missing = Path(tmp) / "does_not_exist.json"

            with patch("ssr_benchmark_cve.oracle_grader.grader.multiprocessing.get_context") as mock_ctx:
                r_conflict = grade_submission("print(1)\n", ["1\n"], ["1\n"], io_file=valid, timeout=5.0)
                r_missing = grade_submission("print(1)\n", io_file=missing, timeout=5.0)
                r_dir = grade_submission("print(1)\n", io_file=tmp, timeout=5.0)
                r_empty = grade_submission("print(1)\n", io_file=empty_file, timeout=5.0)
                r_blank = grade_submission("print(1)\n", io_file="   ", timeout=5.0)
                mock_ctx.assert_not_called()

            for res in (r_conflict, r_missing, r_dir, r_empty, r_blank):
                self.assertFalse(res.passed)
                self.assertEqual(res.status, "INVALID_TEST_SET")
                self.assertEqual(res.n_tests, 0)

    def test_m20_io_file_malformed_json_empty_or_unequal_arrays_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cases = {
                "bad_json.json": "{not valid json",
                "list_root.json": json.dumps(["1", "1"]),
                "empty_arrays.json": json.dumps({"inputs": [], "outputs": []}),
                "unequal.json": json.dumps({"inputs": ["1\n", "2\n"], "outputs": ["1\n"]}),
                "non_str.json": json.dumps({"inputs": [123], "outputs": ["123"]}),
            }
            for name, content in cases.items():
                p = Path(tmp) / name
                p.write_text(content, encoding="utf-8")
                res = grade_submission("print(1)\n", io_file=p, timeout=5.0)
                self.assertFalse(res.passed, f"{name} must fail closed")
                self.assertEqual(res.status, "INVALID_TEST_SET", f"{name} got {res.status}")
                self.assertEqual(res.n_tests, 0)

    def test_m21_pruned_weak_suite_quarantine_blocks_1883_b_and_arc188_b_without_worker_launch(self) -> None:
        from unittest.mock import patch

        manifest = load_manifest(DEFAULT_MANIFEST)
        with patch("ssr_benchmark_cve.oracle_grader.grader.multiprocessing.get_context") as mock_ctx:
            r_1883 = grade_submission(
                "print('YES')\n", ["1\n"], ["YES\n"], question_id="1883_B", manifest=manifest, timeout=5.0
            )
            r_arc = grade_submission(
                "print('Yes')\n", ["1\n"], ["Yes\n"], question_id="arc188_b", manifest=manifest, timeout=5.0
            )
            mock_ctx.assert_not_called()

        for res in (r_1883, r_arc):
            self.assertFalse(res.passed)
            self.assertEqual(res.status, "QUARANTINED_REFUSED")
            self.assertIn("pruned_weak_suite", res.quarantine_reason or "")


if __name__ == "__main__":
    unittest.main()
