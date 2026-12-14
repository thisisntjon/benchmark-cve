"""Offline zero-dependency unit tests for standalone MIT oracle_grader."""
from __future__ import annotations

import unittest
from decimal import Decimal

from oracle_grader import (
    PatchedBuffer,
    PatchedStdinWithBuffer,
    SpoofTypeError,
    compare_stdio_outputs,
    double_compare_decimal,
    grade_submission,
    structural_equal,
)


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


if __name__ == "__main__":
    unittest.main()
