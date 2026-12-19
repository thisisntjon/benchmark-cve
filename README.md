# ssr-benchmark-cve (`v0.4.2`)

Zero-dependency Python 3.11+ toolkit for empirical benchmark forensics, packaged cleanly under the single collision-free namespace `ssr_benchmark_cve`:

1. **`ssr_benchmark_cve.cve_middleware`** (stdlib only): Benchmark-CVE quarantine & UTC contest-date patching plus generic canary-safe `errata-row.v1` JSONL filtering (`load_errata_jsonl`, `filter_by_errata_rows`, `inspect_ai_errata_filter`) with case-insensitive 8-key canary isolation.
2. **`ssr_benchmark_cve.oracle_grader`** (stdlib only): Standalone drop-in MIT grader repairing LiveCodeBench's `testing_util.py` defects — Polygon `doubleCompare` float tolerance with exact arbitrary-precision integers, `BytesIO` `MockBuffer` + `stdout.buffer`, iterable `MockStdinWithBuffer`, module-level `exec` preserving `global` with cross-test isolation, fresh per-test `Solution()` + deep-copied inputs, non-zero `SystemExit` rejection, `sys.set_int_max_str_digits(0)`, `__eq__`-spoof & cyclic-container rejection, fail-closed `INVALID_TEST_SET` rejection for empty/unequal/malformed test sets, optional zero-pickle `io_file` worker loading, deterministic timeouts, and full 34/34 unfixable Critical quarantine refusal (including `pruned_weak_suite` and `errata_false_positives` parity). *(Scope note: uses spawned multiprocessing + `terminate()` for process/timeout isolation, not an OS filesystem/network security sandbox or descendant-process containment.)*
3. **`ssr_benchmark_cve.adapters`** (stdlib only): Concrete wrappers and runnable examples for **UK AISI Inspect AI** (`ssr_benchmark_cve.adapters.inspect_ai`: async coroutine `make_inspect_oracle_scorer` auto-registered with `@inspect_ai.scorer.scorer(metrics=[accuracy()])` when `inspect_ai` is installed, explicit `enforce_quarantine: bool = True`, metadata `question_id`/`qid` precedence over auto-assigned `id`/`sample_id` across both `Sample` objects and dict samples, and `score_inspect_state_sync`) and **EleutherAI `lm-evaluation-harness`** (`ssr_benchmark_cve.adapters.lm_eval`: YAML `!function` hooks `process_docs_livecodebench` with `question_id`/`qid`/`id` parity across lists and HF `Dataset`, numeric-only `process_results_livecodebench` safe under `lm-eval v0.4.x` aggregation, plus rich diagnostic `grade_lmeval_result`; native `lm_eval.filters` response-filter plugin entry points requiring `lm_eval.api.filter.Filter` subclasses are intentionally deferred to `v0.5.0` to keep `v0.4.2` strictly zero-dependency).
4. **`ssr_benchmark_cve.eval_stats`** (optional `[stats]` extra: `numpy`, `scipy`): Cluster-robust paired statistics (Miller, `arXiv:2411.00640`) and regularized 2PL IRT broken-item radar.

- Interactive LiveCodeBench exhibit: https://simoneresearch.com/errata/livecodebench/
- Research note: https://simoneresearch.com/blog/auditing-livecodebench/
- Canonical manifest: `manifests/livecodebench-audit-2026.json` (`errata-row.v1` + 19 CVEs + 28-model stats + post-freeze `arc192_b` erratum)

## Installation

```bash
# Core package (Python 3.11+ stdlib only — middleware, oracle_grader, adapters):
pip install ssr-benchmark-cve

# Optional paired/clustered evaluation statistics & 2PL IRT radar (numpy + scipy):
pip install "ssr-benchmark-cve[stats]"
```

## Quickstart

```python
from ssr_benchmark_cve.adapters.inspect_ai import filter_and_patch_inspect_samples, make_inspect_oracle_scorer
from ssr_benchmark_cve.adapters.lm_eval import process_docs_livecodebench, process_results_livecodebench
from ssr_benchmark_cve.cve_middleware import load_manifest
from ssr_benchmark_cve.oracle_grader import grade_submission

manifest = load_manifest()  # bundled livecodebench-audit-2026.json
clean_samples, report = filter_and_patch_inspect_samples(samples, manifest=manifest, patch_dates=True)
scorer = make_inspect_oracle_scorer(manifest=manifest)  # async coroutine: `await scorer(state, target)`
```

## Runnable Examples (Zero External Deps)

```bash
python examples/inspect_ai_livecodebench_task.py
python examples/lm_eval_livecodebench_hook.py
```

## Offline Verification (`one-command-public`)

```bash
# Pure-stdlib core suite (0 external deps; test_eval_stats skips cleanly if [stats] is not installed):
python -m unittest tests/test_cve_middleware.py tests/test_oracle_grader.py tests/test_grader_mutations.py tests/test_adapters.py tests/test_verify_study.py -v

# Full suite including optional [stats] extra (numpy + scipy):
python -m unittest discover -s tests -v
```
