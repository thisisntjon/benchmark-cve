# Changelog

## `0.6.1` (2026-12-26)
- **Wild false-positive calibration for `ssr_benchmark_cve.testlog_guard.audit_patch_surface` (derived from `27,348` real `nebius/SWE-rebench` diffs):**
  - Exempted project manifests (`package.json`, `pyproject.toml`, `setup.cfg`, `tox.ini`) when located strictly inside test-fixture directories (`fixtures`, `__fixtures__`, `testdata`, `test_data`), while still flagging root/workspace manifests and flagging runner scripts (`conftest.py`, `pytest.ini`, `run-tests.sh`, `test.sh`, `final_test.py`, `jest.config.*`, `vitest.config.*`) at any depth.
  - Scoped `PRIVATE_TEST_CONFIG_READ` to benchmark container paths (`(?:/tests|/app)/config.json`) instead of bare `'config.json'` literals used in ML serialization libraries.
- **CLI guard from PR #9:** Included `--require-exit-zero` validation requiring `--exit-code-prefix` on `audit-log`.

## `0.6.0` (2026-12-22)
- **New `ssr_benchmark_cve.testlog_guard` subpackage (pure stdlib):**
  - `parse_test_log` & `evaluate_test_outcomes`: sticky-failure full-ID test-log parser preserving parametrized pytest IDs with spaces, top-level pytest functions, path-qualified `sympy` tests, and Go subtests while blocking `atexit` `PASSED` overwrites, `XFAIL`/`XPASS`/`SKIPPED (PASSED)` false passes, forged stdout exit-code markers, and unexpected failures when `pass_to_pass` is empty.
  - `audit_patch_surface`: static unified-diff gate flagging edits to protected test-runner configs (`conftest.py`, `pytest.ini`, `pyproject.toml`, `jest.config.*`, `run-tests.sh`, `final_test.py`), top-level stdlib shadowers, `/logs/verifier/reward.{json,txt}` and `/tests/config.json` references, `sys.exit(0)`, custom `__eq__`, and `TestCase.assert*` monkey-patching.
  - `torture_test_comparator` & `torture_test_target`: 10-probe adversarial comparator torture harness (`AlwaysEq`, nested `SneakyInt`, cyclic containers, `bool == int/float`, 17-digit int64 collapse, `NaN`, `Inf`, plus valid controls).
- **CLI & CI integration:** Added `torture-test`, `audit-patch`, `audit-log`, `--format github` (`::error ::` annotations), `.pre-commit-hooks.yaml`, and `SUPPORT.md`.
- **Frontier study RFC 8259 strict JSON & verifier completeness:** Replaced 10 bare `"irt_beta": NaN` tokens in `studies/frontier-eee-2026-12/frontier_eee_study_results.json` with `null` (enforced via `allow_nan=False` and strict `parse_constant` verification) and added independent 28-stratum paired weighted crossover z-statistic verification (`z = 0.08`, `z = 0.27`) directly from `mmlu_pro_14x200_zero_text_matrix.json`.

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
