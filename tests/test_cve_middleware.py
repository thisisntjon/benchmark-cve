"""Offline unit tests for cve_middleware using only the bundled public JSON manifest."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from ssr_benchmark_cve.cve_middleware import (
    CanaryViolationError,
    DEFAULT_MANIFEST,
    FORBIDDEN_CANARY_KEYS,
    apply_date_patches,
    errata_quarantine_ids,
    filter_by_errata_rows,
    filter_samples,
    inspect_ai_errata_filter,
    inspect_ai_filter,
    load_errata_jsonl,
    load_manifest,
    quarantine_ids,
    validate_errata_v1_row,
)

MANIFEST_PATH = DEFAULT_MANIFEST


class TestPublicCVEMiddleware(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = load_manifest(MANIFEST_PATH)

    def test_exact_quarantine_counts_and_errata_schema(self) -> None:
        crit = quarantine_ids(self.manifest, severities=("Critical",))
        self.assertEqual(len(crit), 47)
        any_excl = quarantine_ids(self.manifest, severities=("Critical", "Minor"))
        self.assertEqual(len(any_excl), 83)
        any_incl = quarantine_ids(self.manifest, severities=("Critical", "Minor"), include_major_date_leaks=True)
        self.assertEqual(len(any_incl), 91)
        self.assertEqual(len(self.manifest["errata_rows_v1"]), 47)

    def test_zero_false_drops(self) -> None:
        all_drop = quarantine_ids(self.manifest, severities=("Critical", "Minor"), include_major_date_leaks=True)
        self.assertNotIn("abc327_b", all_drop)
        for clean_hard in ("abc399_e", "abc376_g", "arc196_a", "3527"):
            self.assertNotIn(clean_hard, all_drop)

    def test_subcategory_isolation(self) -> None:
        self.assertEqual(len(quarantine_ids(self.manifest, severities=("Critical",), subcategories=["float_no_tolerance"])), 12)
        self.assertEqual(quarantine_ids(self.manifest, severities=("Critical",), subcategories=["wrong_gold_output"]), {"abc350_c", "abc397_d", "arc189_a"})
        multi = quarantine_ids(self.manifest, severities=("Critical",), categories=["Multiple Valid Answers"])
        self.assertEqual(len(multi), 23)
        self.assertNotIn("1883_B", multi)

    def test_filter_and_date_patching(self) -> None:
        samples = [
            {"question_id": "1873_A", "contest_date": "2023-08-21"},
            {"question_id": "3344", "contest_date": "2024-03-31"},
            {"question_id": "abc327_b", "contest_date": "2023-11-04"},
        ]
        clean, rep = filter_samples(samples, self.manifest, severities=("Critical",), patch_dates=True)
        self.assertEqual(rep["dropped_ids"], ["3344"])
        self.assertEqual(rep["kept_count"], 2)
        by_id = {s["question_id"]: s for s in clean}
        self.assertEqual(by_id["1873_A"]["contest_date"], "2023-09-21")
        _, n_patched = apply_date_patches(samples, self.manifest)
        self.assertEqual(n_patched, 1)

    def test_inspect_ai_filter(self) -> None:
        keep = inspect_ai_filter(self.manifest, severities=("Critical",))
        self.assertFalse(keep(SimpleNamespace(id="3344")))
        self.assertTrue(keep(SimpleNamespace(id="abc327_b")))

    def test_inspect_ai_dict_prefilter_parity_and_id_key_precedence(self) -> None:
        all_91 = sorted(
            quarantine_ids(self.manifest, severities=("Critical", "Minor"), include_major_date_leaks=True)
        )
        self.assertEqual(len(all_91), 91)

        keep_manifest = inspect_ai_filter(self.manifest, severities=("Critical",))
        keep_errata = inspect_ai_errata_filter(self.manifest["errata_rows_v1"])

        obj_samples = [
            SimpleNamespace(id=idx, metadata={"question_id": qid}) for idx, qid in enumerate(all_91, start=1)
        ]
        dict_samples = [
            {"id": idx, "metadata": {"question_id": qid}} for idx, qid in enumerate(all_91, start=1)
        ]
        qid_dict_samples = [
            {"id": idx, "metadata": {"qid": qid}} for idx, qid in enumerate(all_91, start=1)
        ]

        obj_mask = [keep_manifest(s) for s in obj_samples]
        dict_mask = [keep_manifest(s) for s in dict_samples]
        qid_dict_mask = [keep_manifest(s) for s in qid_dict_samples]
        errata_dict_mask = [keep_errata(s) for s in dict_samples]

        self.assertEqual(obj_mask.count(False), 47)
        self.assertEqual(dict_mask, obj_mask)
        self.assertEqual(qid_dict_mask, obj_mask)
        self.assertEqual(errata_dict_mask, obj_mask)

        # Top-level explicit id is NOT overridden by generic metadata.id
        self.assertFalse(keep_manifest({"id": "3344", "metadata": {"id": "internal_row_1"}}))
        self.assertTrue(keep_manifest({"id": "abc327_b", "metadata": {"id": "3344"}}))

        # Explicit custom id_key still takes precedence over metadata.question_id
        keep_custom = inspect_ai_filter(self.manifest, severities=("Critical",), id_key="custom_id")
        self.assertFalse(keep_custom({"custom_id": "3344", "metadata": {"question_id": "abc327_b"}}))
        self.assertTrue(keep_custom({"custom_id": "abc327_b", "metadata": {"question_id": "3344"}}))

        # filter_samples default id_key="question_id" resolves metadata.question_id over auto id=1
        kept, rep = filter_samples(
            [{"id": 1, "metadata": {"question_id": "3344"}}, {"id": 2, "metadata": {"question_id": "abc327_b"}}],
            self.manifest,
        )
        self.assertEqual(rep["dropped_ids"], ["3344"])
        self.assertEqual(len(kept), 1)

    def test_post_freeze_arc192_b_erratum_and_hygiene(self) -> None:
        raw = MANIFEST_PATH.read_text(encoding="utf-8")
        self.assertNotIn(chr(0x2014), raw)
        errata = self.manifest.get("post_freeze_errata", [])
        self.assertEqual(len(errata), 1)
        self.assertEqual(errata[0]["target_id"], "arc192_b")
        self.assertEqual(errata[0]["corrected_status"], "wrong_gold_private_test_17")
        z53 = self.manifest["zero_pct_frontier_cohort_53"]
        self.assertEqual(z53["clean_genuinely_hard_count"], 24)
        self.assertNotIn("arc192_b", z53["clean_qids"])
        self.assertEqual(z53["post_freeze_reclassified_qids"], ["arc192_b"])
        nov = self.manifest["novelty_reconciliation"]
        self.assertEqual(nov["max_strictly_novel_critical_items"], 25)
        r3230 = next(r for r in self.manifest["errata_rows_v1"] if r["target_id"] == "3230")
        self.assertEqual(r3230["metadata"]["platform"], "leetcode")
        self.assertEqual(r3230["metadata"]["difficulty"], "medium")
        self.assertEqual(r3230["metadata"]["version_slice"], "v1")

    def test_generic_errata_v1_loader_and_canary_firewall(self) -> None:
        rows = self.manifest["errata_rows_v1"]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rows.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            loaded = load_errata_jsonl(p)
            self.assertEqual(len(loaded), 47)
            self.assertEqual(len(errata_quarantine_ids(loaded)), 47)
            kept, rep = filter_by_errata_rows([{"question_id": "3344"}, {"question_id": "clean"}], loaded)
            self.assertEqual([s["question_id"] for s in kept], ["clean"])
            self.assertEqual(rep["dropped_ids"], ["3344"])
            keep_fn = inspect_ai_errata_filter(loaded)
            self.assertFalse(keep_fn(SimpleNamespace(id="3344")))
            self.assertTrue(keep_fn(SimpleNamespace(id="clean")))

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
            "verified_date": "2026-12-12",
        }
        validate_errata_v1_row(bc_row, strict_canary=True)
        for bad_k in sorted(FORBIDDEN_CANARY_KEYS):
            with self.assertRaises(CanaryViolationError):
                validate_errata_v1_row({**bc_row, "metadata": {bad_k: "leak"}}, strict_canary=True)


if __name__ == "__main__":
    unittest.main()
