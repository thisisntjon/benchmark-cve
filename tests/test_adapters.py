"""Offline zero-dependency tests for Inspect AI and EleutherAI lm-evaluation-harness adapters & examples."""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

from adapters.inspect_ai import (
    extract_python_code,
    filter_and_patch_inspect_samples,
    make_inspect_oracle_scorer,
)
from adapters.lm_eval import (
    filter_lmeval_docs,
    grade_lmeval_result,
    process_docs_livecodebench,
    process_results_livecodebench,
)
from cve_middleware import CanaryViolationError, validate_errata_v1_row

REPO_ROOT = Path(__file__).resolve().parent.parent


class _DuckHFDataset:
    """Minimal duck-typed Hugging Face Dataset stub supporting .filter() and .map()."""

    def __init__(self, rows: list[dict]) -> None:
        self._rows = list(rows)

    def filter(self, fn) -> "_DuckHFDataset":
        return _DuckHFDataset([r for r in self._rows if fn(r)])

    def map(self, fn) -> "_DuckHFDataset":
        return _DuckHFDataset([fn(r) for r in self._rows])

    def to_list(self) -> list[dict]:
        return list(self._rows)


class TestAdapters(unittest.TestCase):
    def test_extract_python_code_fenced_and_raw(self) -> None:
        comp = "Here is the fix:\n```python\nprint(42)\n```\nDone."
        self.assertEqual(extract_python_code(comp), "print(42)")
        self.assertEqual(extract_python_code("print(7)\n"), "print(7)")

    def test_inspect_ai_filter_patch_and_scorer(self) -> None:
        orig_sample = SimpleNamespace(
            id="1873_A",
            metadata={"contest_date": "2023-08-21", "inputs": ["1\nabc\n"], "outputs": ["YES\n"], "case_insensitive": True},
        )
        bad_sample = SimpleNamespace(id="abc355_e", metadata={"contest_date": "2024-05-25"})
        kept, rep = filter_and_patch_inspect_samples([orig_sample, bad_sample], patch_dates=True)
        self.assertEqual(rep["dropped_ids"], ["abc355_e"])
        self.assertEqual(rep["dates_patched_count"], 1)
        self.assertEqual(kept[0].metadata["contest_date"], "2023-09-21")
        # Original sample must not be mutated
        self.assertEqual(orig_sample.metadata["contest_date"], "2023-08-21")

        scorer = make_inspect_oracle_scorer(timeout=5.0)
        st_ok = SimpleNamespace(
            sample_id="1873_A",
            metadata=kept[0].metadata,
            output=SimpleNamespace(completion="```python\nprint('yes')\n```"),
        )
        sc_ok = scorer(st_ok, None)
        self.assertEqual(sc_ok.value, "C")
        self.assertEqual(sc_ok.metadata["status"], "PASS")

        st_quar = SimpleNamespace(
            sample_id="abc355_e",
            metadata={"inputs": ["1"], "outputs": ["0"]},
            output=SimpleNamespace(completion="print(0)"),
        )
        sc_quar = scorer(st_quar, None)
        self.assertEqual(sc_quar.value, "I")
        self.assertEqual(sc_quar.metadata["status"], "QUARANTINED_REFUSED")

    def test_lmeval_process_docs_and_process_results(self) -> None:
        raw_docs = [
            {"question_id": "1873_A", "contest_date": "2023-08-21", "inputs": ["1\nabc\n"], "outputs": ["YES\n"], "case_insensitive": True},
            {"question_id": "3344", "contest_date": "2024-03-31", "inputs": ["[[0,0]]"], "outputs": ["0"]},
        ]
        kept_list, rep = filter_lmeval_docs(raw_docs, patch_dates=True)
        self.assertEqual(rep["dropped_ids"], ["3344"])
        self.assertEqual(kept_list[0]["contest_date"], "2023-09-21")

        # Duck-typed Hugging Face Dataset path
        hf_out = process_docs_livecodebench(_DuckHFDataset(raw_docs)).to_list()
        self.assertEqual([r["question_id"] for r in hf_out], ["1873_A"])
        self.assertEqual(hf_out[0]["contest_date"], "2023-09-21")

        res_ok = process_results_livecodebench(hf_out[0], ["```python\nprint('yes')\n```"])
        self.assertEqual(res_ok["pass@1"], 1.0)
        self.assertEqual(res_ok["status"], "PASS")

        res_q = grade_lmeval_result(raw_docs[1], ["print(0)"])
        self.assertEqual(res_q["pass@1"], 0.0)
        self.assertTrue(res_q["quarantined"])

    def test_case_insensitive_canary_firewall_blocks_uppercase_keys(self) -> None:
        bc_row = {
            "erratum_id": "SSR-2026-BC-0001",
            "audit_id": "browsecomp-audit-2026",
            "domain": "ai_benchmark",
            "target_id": "sha256:test123",
            "target_uri": "https://github.com/openai/simple-evals",
            "locator": "row:1",
            "severity": "T1_CRITICAL",
            "category": "ambiguous_target",
            "action": "exclude",
            "summary": "Row 1: T1_CRITICAL ambiguous_target.",
            "evidence": {"observed": "confidence=HIGH"},
            "canary_policy": "hash_keyed_no_verbatim",
            "license": "CC-BY-4.0",
            "verified_date": "2026-12-14",
            "metadata": {"Gold_Answer": "secret"},
        }
        with self.assertRaises(CanaryViolationError):
            validate_errata_v1_row(bc_row, strict_canary=True)

    def test_runnable_adapter_examples_exit_zero(self) -> None:
        for script in (
            REPO_ROOT / "examples" / "inspect_ai_livecodebench_task.py",
            REPO_ROOT / "examples" / "lm_eval_livecodebench_hook.py",
        ):
            proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"{script.name} failed:\n{proc.stdout}\n{proc.stderr}")


if __name__ == "__main__":
    unittest.main()
