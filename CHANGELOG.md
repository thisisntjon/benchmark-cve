# Changelog

## `0.5.0` (2026-12-19)
- **Native UK AISI Inspect AI plugin entry point:** Added `[project.entry-points.inspect_ai]` and `ssr_benchmark_cve._registry` exposing `ssr_benchmark_cve/livecodebench_oracle` for zero-config CLI scoring (`inspect score logs/run.eval --scorer ssr_benchmark_cve/livecodebench_oracle`) while preserving zero external dependencies when `inspect_ai` is absent.
- **Zero-dependency CLI (`ssr-benchmark-cve`):** Added `demo-spoof`, `check-errata`, and `quarantine-ids` subcommands plus PEP 561 `py.typed`, `[project.urls]`, `classifiers`, `keywords`, and `CITATION.cff`.
- **Sparse-safe & fixed-$c$ 3PL IRT (`ssr_benchmark_cve.eval_stats.irt_radar`):**
  - Fixed silent `NaN` validation bypass: finite values are validated in `[0, 1]`, all-`NaN` rows/columns raise `ValueError`, and missing cells are handled cleanly via observed-entry masking in both `fit_2pl_irt` and `item_rest_correlations`.
  - Raised default `maxiter` from `250` to `1500` for real-scale benchmark convergence.
  - Added optional fixed-$c$ 3PL lower-asymptote `guessing` (`0.25` for 4-option MCQ, `0.10` for 10-option MCQ) and positive `model_weights` for model-family weighting.
  - Exported `iid_mean_se` from `ssr_benchmark_cve.eval_stats` and added an actionable `ImportError` hint when `[stats]` is not installed.
- **Adapter & grader fixes:** Forwarded `severities` and `actions` properly in `filter_and_patch_inspect_samples(..., errata_rows=...)`, added `make_lmeval_hooks(...)` factory in `adapters.lm_eval`, and added `build_quarantine_index()` helper in `oracle_grader`.

## `0.4.2` (2026-12-20, merged via PR #5)
- Unified Inspect AI dict and object ID prefiltering (`filter_middleware._extract_id` & `inspect_ai._resolve_inspect_sample_id`) across all 47 Critical items.
- Enforced exact distinct required filename verification in `studies/score-shift-2026-12/verify_study.py` with `tests/test_verify_study.py`.

## `0.4.1` (2026-12-19)
- Fixed `.github/workflows/publish-pypi.yml` `shell: python` working-directory import (`sys.path.insert(0, str(Path.cwd()))`).

## `0.4.0` (2026-12-19)
- **Breaking namespace fix:** Moved `cve_middleware`, `oracle_grader`, `adapters`, and `eval_stats` under `ssr_benchmark_cve/` to eliminate top-level PyPI `adapters/` collision.
- Hardened `lm-eval` (`_extract_doc_id` parity, numeric-only `process_results_livecodebench`), `Inspect AI` (explicit metadata ID precedence), and `paired_stats` (true 95% bounds on `ci95_paired_*`).

## `0.3.0` (2026-12-14)
- Added Inspect AI & `lm-evaluation-harness` adapters and 21-case deterministic grader mutation test suite.
