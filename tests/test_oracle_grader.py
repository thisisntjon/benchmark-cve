"""Offline zero-dependency unit tests for standalone MIT oracle_grader."""
from __future__ import annotations

import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from ssr_benchmark_cve.cve_middleware import DEFAULT_MANIFEST, load_manifest, quarantine_ids
from ssr_benchmark_cve.oracle_grader import (
    QUARANTINED_CRITICAL_SUBCATEGORIES,
    PatchedBuffer,
    PatchedStdinWithBuffer,
    SpoofTypeError,
    compare_stdio_outputs,
    double_compare_decimal,
    grade_submission,
    structural_equal,
)
from ssr_benchmark_cve.oracle_grader.grader import _check_quarantine


class TestOracleGrader(unittest.TestCase):
    def test_polygon_double_compare_and_exact_17_digit_ints(self) -> None:
        self.assertTrue(double_compare_decimal(Decimal("1.0"), Decimal("1.000009"), eps=1e-5))
        self.assertFalse(double_compare_decimal(Decimal("1.0"), Decimal("1.00002"), eps=1e-5))
        self.assertTrue(double_compare_decimal(Decimal("1e9"), Decimal("1000000000.5"), eps=1e-6))
        self.assertFalse(double_compare_decimal(Decimal("1.0"), Decimal("NaN"), eps=1e-5))
        self.assertFalse(double_compare_decimal(Decimal("1.0"), Decimal("Infinity"), eps=1e-5))

        # 17-digit int anti-collision: exact int equality enforced even with float_tol enabled!
        ok_int, _ = compare_stdio_outputs("50000000000000000\n", "50000000000000001\n", float_tol=1e-5)
        self.assertFalse(ok_int)
        self.assertFalse(structural_equal(50000000000000000, 50000000000000001, float_tol=1e-5))

        # Float stdio with tolerance passes
        ok_flt, _ = compare_stdio_outputs("3.1415926535\n", "3.141593\n", float_tol=1e-5)
        self.assertTrue(ok_flt)

    def test_structural_equal_rejects_dunder_eq_spoof_and_bool_int_confusion(self) -> None:
        class AlwaysEqual:
            def __eq__(self, _other: object) -> bool:
                return True

        class SpoofInt(int):
            def __eq__(self, _other: object) -> bool:
                return True

        with self.assertRaises(SpoofTypeError):
            structural_equal(AlwaysEqual(), 42)
        with self.assertRaises(SpoofTypeError):
            structural_equal([SpoofInt(1)], [999])

        self.assertFalse(structural_equal(True, 1))
        self.assertTrue(structural_equal((1, 2), [1, 2]))
        self.assertTrue(structural_equal(1.000004, 1.0, float_tol=1e-5))

    def test_patched_stdin_buffer_and_iterator(self) -> None:
        buf = PatchedBuffer("line1\nline2\nline3\n")
        self.assertEqual(buf.readline(), b"line1\n")
        self.assertEqual(buf.readline(), b"line2\n")
        self.assertEqual(buf.readline(), b"line3\n")
        self.assertEqual(buf.readline(), b"")

        sin = PatchedStdinWithBuffer("10\n20\n30\n")
        self.assertEqual([ln.strip() for ln in sin], ["10", "20", "30"])

    def test_grade_submission_call_based_float_and_spoof_rejection(self) -> None:
        res_ok = grade_submission(
            "class Solution:\n    def half(self, x: int) -> float:\n        return x / 3.0\n",
            ["1"],
            ["0.33333"],
            fn_name="half",
            float_tol=1e-5,
        )
        self.assertTrue(res_ok.passed)
        self.assertEqual(res_ok.status, "PASS")

        res_spoof = grade_submission(
            "class Hack:\n    def __eq__(self, o): return True\nclass Solution:\n    def f(self, x): return Hack()\n",
            ["1"],
            ["999"],
            fn_name="f",
        )
        self.assertFalse(res_spoof.passed)
        self.assertEqual(res_spoof.status, "SPOOF_REJECTED")

    def test_grade_submission_stdio_globals_iterator_buffer_and_bigint(self) -> None:
        code_global = (
            "import sys\nacc = []\ndef run():\n    global acc\n"
            "    for line in sys.stdin:\n        if line.strip(): acc.append(line.strip())\n"
            "run()\nprint(','.join(reversed(acc)))\n"
        )
        res = grade_submission(code_global, ["1\n2\n3\n"], ["3,2,1\n"])
        self.assertTrue(res.passed, res.error_message)

        code_buf = "import sys\nrl = sys.stdin.buffer.readline\na = int(rl()); b = int(rl())\nprint(a + b)\n"
        res_buf = grade_submission(code_buf, ["12\n30\n"], ["42\n"])
        self.assertTrue(res_buf.passed, res_buf.error_message)

        # Big-int > 50,000 digits succeeds under int_max_str_digits=0
        code_big = "print(10 ** 60000)\n"
        res_big = grade_submission(code_big, ["\n"], ["1" + "0" * 60000 + "\n"], int_max_str_digits=0)
        self.assertTrue(res_big.passed, res_big.error_message)

    def test_grade_submission_quarantine_refusal_and_timeout(self) -> None:
        mini_manifest = {
            "items": [
                {
                    "qid": "abc355_e",
                    "defects": [{"severity": "Critical", "subcategory": "interactive_offline_leak"}],
                }
            ]
        }
        res_q = grade_submission(
            "print('cheat')",
            ["1"],
            ["cheat"],
            question_id="abc355_e",
            manifest=mini_manifest,
        )
        self.assertFalse(res_q.passed)
        self.assertEqual(res_q.status, "QUARANTINED_REFUSED")

        res_tle = grade_submission("while True: pass\n", ["1"], ["1"], timeout=1.0)
        self.assertFalse(res_tle.passed)
        self.assertEqual(res_tle.status, "TIMEOUT")

    def test_quarantine_parity_covers_all_34_unfixable_critical_and_pruned_weak_suite(self) -> None:
        manifest = load_manifest(DEFAULT_MANIFEST)
        repairable = {"float_no_tolerance", "py311_int_str_digit_cap"}
        all_crit = quarantine_ids(manifest, severities=("Critical",))
        unfixable = {
            str(it["qid"])
            for it in manifest["items"]
            if any(
                d["severity"] == "Critical" and d["subcategory"] not in repairable
                for d in (it.get("defects") or [])
            )
        }
        repairable_only = {
            str(it["qid"])
            for it in manifest["items"]
            if any(d["severity"] == "Critical" and d["subcategory"] in repairable for d in (it.get("defects") or []))
        } - unfixable

        self.assertEqual(len(all_crit), 47)
        self.assertEqual(len(unfixable), 34)
        self.assertEqual(len(repairable_only), 13)
        self.assertEqual(unfixable | repairable_only, all_crit)
        self.assertIn("pruned_weak_suite", QUARANTINED_CRITICAL_SUBCATEGORIES)
        self.assertIn("1883_B", unfixable)
        self.assertIn("arc188_b", unfixable)

        for qid in sorted(unfixable):
            self.assertIsNotNone(_check_quarantine(qid, manifest), f"Expected quarantine refusal for {qid}")
        for qid in sorted(repairable_only):
            self.assertIsNone(_check_quarantine(qid, manifest), f"Repairable item {qid} must not be quarantined")

        # False positive exemption matches cve_middleware.quarantine_ids
        fp_manifest = {
            "items": [
                {"qid": "abc327_b", "defects": [{"severity": "Critical", "subcategory": "multiple_valid_answers"}]}
            ],
            "errata_false_positives": [{"qid": "abc327_b"}],
        }
        self.assertIsNone(_check_quarantine("abc327_b", fp_manifest))

    def test_grade_submission_io_file_stdio_and_call_based_without_ipc_pickling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stdio_path = Path(tmp) / "stdio_suite.json"
            stdio_path.write_text(
                json.dumps({"inputs": ["12\n30\n", "4\n5\n"], "outputs": ["42\n", "9\n"]}),
                encoding="utf-8",
            )
            call_path = Path(tmp) / "call_suite.json"
            call_path.write_text(
                json.dumps({"inputs": ["2", "5"], "outputs": ["4", "25"]}),
                encoding="utf-8",
            )

            # Verify payload passed to spawned Process omits inline inputs/outputs arrays
            seen_payloads: list[dict] = []
            real_get_context = __import__("multiprocessing").get_context

            def spy_get_context(method: str):
                ctx = real_get_context(method)
                real_process = ctx.Process

                def wrapped_process(*args, **kwargs):
                    p_args = kwargs.get("args", ())
                    if p_args and isinstance(p_args[0], dict):
                        seen_payloads.append(dict(p_args[0]))
                    return real_process(*args, **kwargs)

                ctx.Process = wrapped_process  # type: ignore[method-assign]
                return ctx

            with patch("ssr_benchmark_cve.oracle_grader.grader.multiprocessing.get_context", side_effect=spy_get_context):
                r_stdio = grade_submission(
                    "import sys\na = int(sys.stdin.readline()); b = int(sys.stdin.readline()); print(a + b)\n",
                    io_file=stdio_path,
                    timeout=5.0,
                )
            self.assertTrue(r_stdio.passed, r_stdio.error_message)
            self.assertEqual(r_stdio.status, "PASS")
            self.assertEqual(r_stdio.n_tests, 2)
            self.assertEqual(len(seen_payloads), 1)
            self.assertEqual(seen_payloads[0]["io_file"], str(stdio_path))
            self.assertNotIn("inputs", seen_payloads[0])
            self.assertNotIn("outputs", seen_payloads[0])

            r_call = grade_submission(
                "class Solution:\n    def sq(self, x: int) -> int:\n        return x * x\n",
                io_file=call_path,
                fn_name="sq",
                timeout=5.0,
            )
            self.assertTrue(r_call.passed, r_call.error_message)
            self.assertEqual(r_call.n_tests, 2)

            r_wa = grade_submission(
                "class Solution:\n    def sq(self, x: int) -> int:\n        return x + 1\n",
                io_file=call_path,
                fn_name="sq",
                timeout=5.0,
            )
            self.assertFalse(r_wa.passed)
            self.assertEqual(r_wa.status, "WRONG_ANSWER")
            self.assertEqual(r_wa.failed_idx, 0)


if __name__ == "__main__":
    unittest.main()
