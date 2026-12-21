"""Offline zero-dependency tests for Inspect AI and EleutherAI lm-evaluation-harness adapters & examples."""
from __future__ import annotations

import asyncio
import inspect
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import ssr_benchmark_cve
from ssr_benchmark_cve.adapters.inspect_ai import (
    bind_inspect_oracle_scorer,
    extract_python_code,
    filter_and_patch_inspect_samples,
    make_inspect_oracle_scorer,
    score_inspect_state_sync,
)
from ssr_benchmark_cve.adapters.lm_eval import (
    filter_lmeval_docs,
    grade_lmeval_result,
    process_docs_livecodebench,
    process_results_livecodebench,
)
from ssr_benchmark_cve.cve_middleware import (
    CanaryViolationError,
    DEFAULT_MANIFEST,
    load_manifest,
    quarantine_ids,
    validate_errata_v1_row,
)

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
        self.assertTrue(inspect.iscoroutinefunction(scorer))
        st_ok = SimpleNamespace(
            sample_id="1873_A",
            metadata=kept[0].metadata,
            output=SimpleNamespace(completion="```python\nprint('yes')\n```"),
        )
        sc_ok = asyncio.run(scorer(st_ok, None))
        self.assertEqual(sc_ok.value, "C")
        self.assertEqual(sc_ok.metadata["status"], "PASS")
        self.assertEqual(sc_ok.metadata["n_tests"], 1)

        # Explicit synchronous helper parity
        sc_sync = score_inspect_state_sync(st_ok, None, timeout=5.0)
        self.assertEqual(sc_sync.value, "C")
        self.assertEqual(sc_sync.metadata["status"], "PASS")

        st_quar = SimpleNamespace(
            sample_id="abc355_e",
            metadata={"inputs": ["1"], "outputs": ["0"]},
            output=SimpleNamespace(completion="print(0)"),
        )
        sc_quar = asyncio.run(scorer(st_quar, None))
        self.assertEqual(sc_quar.value, "I")
        self.assertEqual(sc_quar.metadata["status"], "QUARANTINED_REFUSED")

        # E1 fail-closed: missing/empty/unequal test sets must return value="I" and INVALID_TEST_SET
        st_empty = SimpleNamespace(
            sample_id="1873_A",
            metadata={"inputs": [], "outputs": []},
            output=SimpleNamespace(completion="print('yes')"),
        )
        sc_empty = asyncio.run(scorer(st_empty, None))
        self.assertEqual(sc_empty.value, "I")
        self.assertEqual(sc_empty.metadata["status"], "INVALID_TEST_SET")
        self.assertEqual(sc_empty.metadata["n_tests"], 0)

        st_unequal = SimpleNamespace(
            sample_id="1873_A",
            metadata={"inputs": ["1\n", "2\n"], "outputs": ["1\n"]},
            output=SimpleNamespace(completion="print(input())"),
        )
        sc_unequal = asyncio.run(scorer(st_unequal, None))
        self.assertEqual(sc_unequal.value, "I")
        self.assertEqual(sc_unequal.metadata["status"], "INVALID_TEST_SET")
        self.assertEqual(sc_unequal.metadata["n_tests"], 0)

    def test_inspect_ai_scorer_registration_protocol(self) -> None:
        """Protocol-faithful registration check mirroring inspect_ai.scorer.scorer_wrapper."""
        registered: list[dict] = []

        def fake_accuracy():
            return "accuracy_metric_token"

        def fake_scorer(*, metrics=None):
            def decorator(factory):
                def wrapped(*args, **kwargs):
                    inner = factory(*args, **kwargs)
                    # Matches UKGovernmentBEIS/inspect_ai scorer_wrapper is_callable_coroutine check
                    if not inspect.iscoroutinefunction(inner):
                        raise TypeError("Scorer must be an async coroutine function")
                    registered.append({"name": factory.__name__, "metrics": list(metrics or [])})
                    return inner

                return wrapped

            return decorator

        registered_factory = bind_inspect_oracle_scorer(
            scorer_decorator=fake_scorer,
            accuracy_metric=fake_accuracy,
        )
        scorer = registered_factory(timeout=5.0)
        self.assertEqual(len(registered), 1)
        self.assertEqual(registered[0]["metrics"], ["accuracy_metric_token"])
        self.assertTrue(inspect.iscoroutinefunction(scorer))

        st_ok = SimpleNamespace(
            sample_id="clean_reg_1",
            metadata={"inputs": ["5\n"], "outputs": ["5\n"]},
            output=SimpleNamespace(completion="print(input())"),
        )
        sc_ok = asyncio.run(scorer(st_ok, None))
        self.assertEqual(sc_ok.value, "C")
        self.assertEqual(sc_ok.metadata["status"], "PASS")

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

        # process_results_livecodebench must return strictly numeric metrics for lm-eval v0.4.x aggregation
        res_ok = process_results_livecodebench(hf_out[0], ["```python\nprint('yes')\n```"])
        self.assertEqual(res_ok, {"pass@1": 1.0})
        res_q_hook = process_results_livecodebench(raw_docs[1], ["print(0)"])
        self.assertEqual(res_q_hook, {"pass@1": 0.0})
        # Simulate lm-eval v0.4.13 evaluator.py default mean aggregation over every returned key
        collected: dict[str, list] = {}
        for row in (res_ok, res_q_hook):
            for k, v in row.items():
                self.assertIsInstance(v, (int, float))
                self.assertNotIsInstance(v, bool)
                collected.setdefault(k, []).append(v)
        means = {k: sum(vals) / len(vals) for k, vals in collected.items()}
        self.assertAlmostEqual(means["pass@1"], 0.5)

        res_diag = grade_lmeval_result(hf_out[0], ["```python\nprint('yes')\n```"])
        self.assertEqual(res_diag["pass@1"], 1.0)
        self.assertEqual(res_diag["status"], "PASS")
        self.assertTrue(res_diag["quarantine_checked"])

        res_q = grade_lmeval_result(raw_docs[1], ["print(0)"])
        self.assertEqual(res_q["pass@1"], 0.0)
        self.assertTrue(res_q["quarantined"])
        self.assertTrue(res_q["quarantine_checked"])

        # E1 fail-closed on lm-eval docs with missing/empty or unequal test arrays
        res_empty = grade_lmeval_result({"question_id": "clean_missing"}, ["print(42)"])
        self.assertEqual(res_empty["pass@1"], 0.0)
        self.assertEqual(res_empty["status"], "INVALID_TEST_SET")
        self.assertEqual(res_empty["n_tests"], 0)

        res_unequal = grade_lmeval_result(
            {"question_id": "clean_unequal", "inputs": ["1\n", "2\n"], "outputs": ["1\n"]},
            ["print(input())"],
        )
        self.assertEqual(res_unequal["pass@1"], 0.0)
        self.assertEqual(res_unequal["status"], "INVALID_TEST_SET")
        self.assertEqual(res_unequal["n_tests"], 0)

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

    def test_enforce_quarantine_opt_out_and_io_file_across_inspect_and_lmeval(self) -> None:
        manifest = load_manifest(DEFAULT_MANIFEST)
        st_pruned = SimpleNamespace(
            sample_id="1883_B",
            metadata={"inputs": ["1\n"], "outputs": ["YES\n"], "case_insensitive": True},
            output=SimpleNamespace(completion="```python\nprint('yes')\n```"),
        )

        # Default enforce_quarantine=True refuses pruned_weak_suite (1883_B)
        sc_default = asyncio.run(make_inspect_oracle_scorer(timeout=5.0)(st_pruned, None))
        self.assertEqual(sc_default.value, "I")
        self.assertEqual(sc_default.metadata["status"], "QUARANTINED_REFUSED")
        self.assertTrue(sc_default.metadata["quarantine_enforced"])

        # Explicit enforce_quarantine=False grades cleanly without needing a synthetic empty manifest
        sc_optout = asyncio.run(
            make_inspect_oracle_scorer(manifest=manifest, enforce_quarantine=False, timeout=5.0)(st_pruned, None)
        )
        self.assertEqual(sc_optout.value, "C")
        self.assertEqual(sc_optout.metadata["status"], "PASS")
        self.assertFalse(sc_optout.metadata["quarantine_enforced"])

        sc_sync_optout = score_inspect_state_sync(st_pruned, None, enforce_quarantine=False, timeout=5.0)
        self.assertEqual(sc_sync_optout.value, "C")
        self.assertFalse(sc_sync_optout.metadata["quarantine_enforced"])

        # Same parity in lm-evaluation-harness adapter
        lm_doc = {"question_id": "1883_B", "inputs": ["1\n"], "outputs": ["YES\n"], "case_insensitive": True}
        lm_default = grade_lmeval_result(lm_doc, ["print('yes')"], timeout=5.0)
        self.assertEqual(lm_default["pass@1"], 0.0)
        self.assertTrue(lm_default["quarantined"])
        self.assertTrue(lm_default["quarantine_enforced"])

        lm_optout = grade_lmeval_result(lm_doc, ["print('yes')"], manifest=manifest, enforce_quarantine=False, timeout=5.0)
        self.assertEqual(lm_optout["pass@1"], 1.0)
        self.assertEqual(lm_optout["status"], "PASS")
        self.assertFalse(lm_optout["quarantined"])
        self.assertFalse(lm_optout["quarantine_enforced"])

        # io_file forwarding through both adapters + fail-closed conflict
        with tempfile.TemporaryDirectory() as tmp:
            io_path = Path(tmp) / "suite.json"
            io_path.write_text(json.dumps({"inputs": ["7\n"], "outputs": ["14\n"]}), encoding="utf-8")

            st_io = SimpleNamespace(
                sample_id="clean_io_1",
                metadata={"io_file": str(io_path)},
                output=SimpleNamespace(completion="print(int(input()) * 2)\n"),
            )
            sc_io = asyncio.run(make_inspect_oracle_scorer(timeout=5.0)(st_io, SimpleNamespace(text="ignored")))
            self.assertEqual(sc_io.value, "C")
            self.assertEqual(sc_io.metadata["status"], "PASS")
            self.assertEqual(sc_io.metadata["n_tests"], 1)

            lm_io = grade_lmeval_result(
                {"question_id": "clean_io_1", "io_file": str(io_path)},
                ["print(int(input()) * 2)\n"],
                timeout=5.0,
            )
            self.assertEqual(lm_io["pass@1"], 1.0)
            self.assertEqual(lm_io["n_tests"], 1)

            # Conflict (both io_file and inline inputs) fails closed
            lm_conflict = grade_lmeval_result(
                {"question_id": "clean_io_1", "io_file": str(io_path), "inputs": ["7\n"], "outputs": ["14\n"]},
                ["print(int(input()) * 2)\n"],
                timeout=5.0,
            )
            self.assertEqual(lm_conflict["pass@1"], 0.0)
            self.assertEqual(lm_conflict["status"], "INVALID_TEST_SET")

    def test_lmeval_qid_parity_across_dataset_and_missing_id_honesty(self) -> None:
        manifest = load_manifest(DEFAULT_MANIFEST)
        all_91 = sorted(quarantine_ids(manifest, severities=("Critical", "Minor"), include_major_date_leaks=True))
        self.assertEqual(len(all_91), 91)
        qid_only_rows = [{"qid": qid, "contest_date": "2023-08-21" if qid == "1873_A" else "2024-01-01"} for qid in all_91]

        kept_list = process_docs_livecodebench(qid_only_rows)
        kept_ds = process_docs_livecodebench(_DuckHFDataset(qid_only_rows)).to_list()
        self.assertEqual(len(kept_list), 44)  # 91 - 47 Critical
        self.assertEqual(len(kept_ds), 44)
        self.assertEqual([r["qid"] for r in kept_ds], [r["qid"] for r in kept_list])
        patched_1873 = next(r for r in kept_ds if r["qid"] == "1873_A")
        self.assertEqual(patched_1873["contest_date"], "2023-09-21")

        # grade_lmeval_result resolves qid cleanly and refuses quarantined item
        r_qid = grade_lmeval_result({"qid": "1883_B", "inputs": ["1\n"], "outputs": ["YES\n"]}, ["print('YES')"])
        self.assertTrue(r_qid["quarantined"])
        self.assertTrue(r_qid["quarantine_enforced"])
        self.assertTrue(r_qid["quarantine_checked"])
        self.assertEqual(r_qid["question_id"], "1883_B")

        # Missing ID reports quarantine_checked=False honestly
        r_noid = grade_lmeval_result({"inputs": ["1\n"], "outputs": ["1\n"]}, ["print(input())"], timeout=5.0)
        self.assertEqual(r_noid["pass@1"], 1.0)
        self.assertTrue(r_noid["quarantine_enforced"])
        self.assertFalse(r_noid["quarantine_checked"])
        self.assertIsNone(r_noid["question_id"])

    def test_inspect_ai_auto_numeric_sample_id_does_not_mask_metadata_question_id(self) -> None:
        manifest = load_manifest(DEFAULT_MANIFEST)
        repairable = {"float_no_tolerance", "py311_int_str_digit_cap"}
        all_91 = sorted(quarantine_ids(manifest, severities=("Critical", "Minor"), include_major_date_leaks=True))
        unfixable_34 = sorted(
            {
                str(it["qid"])
                for it in manifest["items"]
                if any(
                    d["severity"] == "Critical" and d["subcategory"] not in repairable
                    for d in (it.get("defects") or [])
                )
            }
        )
        self.assertEqual(len(unfixable_34), 34)

        # Inspect AI 0.3.295+ assigns 1-based integer ids when Sample.id is omitted
        auto_samples = [
            SimpleNamespace(id=idx, metadata={"question_id": qid, "contest_date": "2023-08-21" if qid == "1873_A" else "2024-01-01"})
            for idx, qid in enumerate(all_91, start=1)
        ]
        kept, rep = filter_and_patch_inspect_samples(auto_samples, manifest=manifest, patch_dates=True)
        self.assertEqual(rep["dropped_count"], 47)
        self.assertEqual(len(kept), 44)
        patched = next(s for s in kept if s.metadata["question_id"] == "1873_A")
        self.assertEqual(patched.metadata["contest_date"], "2023-09-21")

        # Scorer alone with auto-assigned integer sample_id=1..34 must refuse all 34/34 unfixable items
        refused = 0
        for idx, qid in enumerate(unfixable_34, start=1):
            st = SimpleNamespace(
                sample_id=idx,
                metadata={"question_id": qid, "inputs": ["1\n"], "outputs": ["1\n"]},
                output=SimpleNamespace(completion="print(1)\n"),
            )
            sc = score_inspect_state_sync(st, None, manifest=manifest, timeout=5.0)
            self.assertEqual(sc.value, "I")
            self.assertEqual(sc.metadata["status"], "QUARANTINED_REFUSED")
            self.assertEqual(sc.metadata["question_id"], qid)
            self.assertTrue(sc.metadata["quarantine_checked"])
            refused += 1
        self.assertEqual(refused, 34)

        # Missing ID reports quarantine_checked=False honestly
        st_noid = SimpleNamespace(
            sample_id=None,
            metadata={"inputs": ["1\n"], "outputs": ["1\n"]},
            output=SimpleNamespace(completion="print(1)\n"),
        )
        sc_noid = score_inspect_state_sync(st_noid, None, manifest=manifest, timeout=5.0)
        self.assertEqual(sc_noid.value, "C")
        self.assertTrue(sc_noid.metadata["quarantine_enforced"])
        self.assertFalse(sc_noid.metadata["quarantine_checked"])
        self.assertIsNone(sc_noid.metadata["question_id"])

    def test_inspect_ai_dict_prefilter_matches_object_samples_across_all_47_critical(self) -> None:
        manifest = load_manifest(DEFAULT_MANIFEST)
        all_91 = sorted(quarantine_ids(manifest, severities=("Critical", "Minor"), include_major_date_leaks=True))
        self.assertEqual(len(all_91), 91)

        obj_samples = [
            SimpleNamespace(
                id=idx,
                metadata={"question_id": qid, "contest_date": "2023-08-21" if qid == "1873_A" else "2024-01-01"},
            )
            for idx, qid in enumerate(all_91, start=1)
        ]
        dict_samples = [
            {
                "id": idx,
                "metadata": {"question_id": qid, "contest_date": "2023-08-21" if qid == "1873_A" else "2024-01-01"},
            }
            for idx, qid in enumerate(all_91, start=1)
        ]

        kept_obj, rep_obj = filter_and_patch_inspect_samples(obj_samples, manifest=manifest, patch_dates=True)
        kept_dict, rep_dict = filter_and_patch_inspect_samples(dict_samples, manifest=manifest, patch_dates=True)

        self.assertEqual(rep_obj["dropped_count"], 47)
        self.assertEqual(rep_dict["dropped_count"], 47)
        self.assertEqual(rep_dict["kept_count"], 44)
        self.assertEqual(rep_dict["dropped_ids"], rep_obj["dropped_ids"])
        self.assertEqual(
            [s["metadata"]["question_id"] for s in kept_dict],
            [s.metadata["question_id"] for s in kept_obj],
        )
        self.assertEqual(rep_dict["dates_patched_count"], rep_obj["dates_patched_count"])
        self.assertGreaterEqual(rep_dict["dates_patched_count"], 1)
        patched_dict = next(s for s in kept_dict if s["metadata"]["question_id"] == "1873_A")
        self.assertEqual(patched_dict["metadata"]["contest_date"], "2023-09-21")
        # Original dict sample must not be mutated
        orig_1873 = next(s for s in dict_samples if s["metadata"]["question_id"] == "1873_A")
        self.assertEqual(orig_1873["metadata"]["contest_date"], "2023-08-21")

        # Same 47/47 parity when metadata uses `qid` instead of `question_id`
        qid_dict_samples = [
            {"id": idx, "metadata": {"qid": qid, "contest_date": "2023-08-21" if qid == "1873_A" else "2024-01-01"}}
            for idx, qid in enumerate(all_91, start=1)
        ]
        kept_qid_dict, rep_qid_dict = filter_and_patch_inspect_samples(
            qid_dict_samples, manifest=manifest, patch_dates=True
        )
        self.assertEqual(rep_qid_dict["dropped_count"], 47)
        self.assertEqual(rep_qid_dict["dropped_ids"], rep_obj["dropped_ids"])
        self.assertEqual(len(kept_qid_dict), 44)
        self.assertEqual(rep_qid_dict["dates_patched_count"], rep_obj["dates_patched_count"])

        # Same 47/47 parity via errata_rows_v1 path on auto-assigned integer-id dicts
        kept_errata, rep_errata = filter_and_patch_inspect_samples(
            dict_samples, manifest=manifest, errata_rows=manifest["errata_rows_v1"], patch_dates=True
        )
        self.assertEqual(rep_errata["dropped_count"], 47)
        self.assertEqual(rep_errata["dropped_ids"], rep_obj["dropped_ids"])
        self.assertEqual(len(kept_errata), 44)

    def test_runnable_adapter_examples_exit_zero(self) -> None:
        examples_dir = REPO_ROOT / "examples"
        if not examples_dir.is_dir():
            self.skipTest("examples/ directory not bundled alongside standalone wheel tests")
        expected_pkg = str(Path(ssr_benchmark_cve.__file__).resolve())
        for script in (
            examples_dir / "inspect_ai_livecodebench_task.py",
            examples_dir / "lm_eval_livecodebench_hook.py",
        ):
            proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"{script.name} failed:\n{proc.stdout}\n{proc.stderr}")
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["package_file"], expected_pkg)

    def test_v050_inspect_errata_severities_lmeval_factory_registry_and_cli(self) -> None:
        from ssr_benchmark_cve import _registry, cli
        from ssr_benchmark_cve.adapters.lm_eval import make_lmeval_hooks

        # 1. filter_and_patch_inspect_samples forwards explicit severities/actions on errata_rows
        rows = [
            {
                "erratum_id": "SSR-TEST-1",
                "audit_id": "test-audit",
                "domain": "math",
                "target_id": "q_t1",
                "target_uri": "https://example.org/q1",
                "locator": "row:1",
                "severity": "T1_CRITICAL",
                "category": "wrong_gold",
                "action": "exclude",
                "summary": "t1",
                "evidence": {"observed": "err"},
                "canary_policy": "public_verbatim",
                "license": "MIT",
                "verified_date": "2026-12-19",
            },
            {
                "erratum_id": "SSR-TEST-2",
                "audit_id": "test-audit",
                "domain": "math",
                "target_id": "q_t2",
                "target_uri": "https://example.org/q2",
                "locator": "row:2",
                "severity": "T2_SUBSTANTIVE",
                "category": "ambiguous",
                "action": "exclude",
                "summary": "t2",
                "evidence": {"observed": "err"},
                "canary_policy": "public_verbatim",
                "license": "MIT",
                "verified_date": "2026-12-19",
            },
        ]
        samples = [SimpleNamespace(id="q_t1", metadata={}), SimpleNamespace(id="q_t2", metadata={})]
        kept_default, rep_def = filter_and_patch_inspect_samples(samples, errata_rows=rows)
        self.assertEqual([s.id for s in kept_default], ["q_t2"])
        self.assertEqual(rep_def["dropped_ids"], ["q_t1"])

        kept_both, rep_both = filter_and_patch_inspect_samples(
            samples, errata_rows=rows, severities=("T1_CRITICAL", "T2_SUBSTANTIVE")
        )
        self.assertEqual(kept_both, [])
        self.assertEqual(rep_both["dropped_ids"], ["q_t1", "q_t2"])

        # 2. make_lmeval_hooks factory returns numeric-only process_results and working process_docs
        hooks = make_lmeval_hooks(timeout=5.0)
        docs_out = hooks["process_docs"]([{"question_id": "abc355_e"}, {"question_id": "clean_1"}])
        self.assertEqual([d["question_id"] for d in docs_out], ["clean_1"])
        res_num = hooks["process_results"](
            {"question_id": "clean_1", "inputs": ["5\n"], "outputs": ["5\n"]}, ["print(input())"]
        )
        self.assertEqual(res_num, {"pass@1": 1.0})

        # 3. _registry exposes livecodebench_oracle cleanly with or without inspect_ai installed
        self.assertTrue(callable(_registry.livecodebench_oracle))
        sc_fn = _registry.livecodebench_oracle(timeout=5.0)
        self.assertTrue(inspect.iscoroutinefunction(sc_fn))

        # 4. Zero-dep CLI works end-to-end
        self.assertEqual(cli.main(["demo-spoof"]), 0)
        self.assertEqual(cli.main(["quarantine-ids"]), 0)


if __name__ == "__main__":
    unittest.main()
