"""Offline unit tests for cve_middleware using only the bundled public JSON manifest."""
from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

from cve_middleware import apply_date_patches, filter_samples, inspect_ai_filter, load_manifest, quarantine_ids

MANIFEST_PATH = Path(__file__).resolve().parent.parent / "manifests" / "livecodebench-audit-2026.json"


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


if __name__ == "__main__":
    unittest.main()
