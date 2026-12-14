# ssr-benchmark-cve (`v0.3.0`)

Zero-dependency Python 3.11+ toolkit for empirical benchmark forensics:
1. **`cve_middleware`** (stdlib only): Benchmark-CVE quarantine & UTC contest-date patching plus generic canary-safe `errata-row.v1` JSONL filtering (`load_errata_jsonl`, `filter_by_errata_rows`, `inspect_ai_errata_filter`) with case-insensitive 8-key canary isolation.
2. **`oracle_grader`** (stdlib only): Standalone drop-in MIT grader repairing LiveCodeBench's `testing_util.py` defects — Polygon `doubleCompare` float tolerance with exact arbitrary-precision integers, `BytesIO` `MockBuffer` + `stdout.buffer`, iterable `MockStdinWithBuffer`, module-level `exec` preserving `global` with cross-test isolation, fresh per-test `Solution()` + deep-copied inputs, non-zero `SystemExit` rejection, `sys.set_int_max_str_digits(0)`, `__eq__`-spoof & cyclic-container rejection, fail-closed `INVALID_TEST_SET` rejection for empty/unequal/malformed test arrays, deterministic timeouts, and interactive quarantine refusal. *(Scope note: uses spawned multiprocessing + `terminate()` for process/timeout isolation, not an OS filesystem/network security sandbox or descendant-process containment.)*
3. **`adapters`** (stdlib only): Concrete wrappers and runnable examples for **UK AISI Inspect AI** (`adapters.inspect_ai`: async coroutine `make_inspect_oracle_scorer` auto-registered with `@inspect_ai.scorer.scorer(metrics=[accuracy()])` when `inspect_ai` is installed, plus explicit `score_inspect_state_sync` helper; offline CI verifies coroutine compliance & registration protocol via stdlib stubs without installing `inspect_ai`) and **EleutherAI `lm-evaluation-harness`** (`adapters.lm_eval`, `examples/lm_eval_livecodebench_hook.py`).
4. **`eval_stats`** (optional `[stats]` extra): Cluster-robust paired statistics (Miller, `arXiv:2411.00640`) and regularized 2PL IRT broken-item radar.

- Interactive LiveCodeBench exhibit: https://simoneresearch.com/errata/livecodebench/
- Research note: https://simoneresearch.com/blog/auditing-livecodebench/
- Canonical manifest: `manifests/livecodebench-audit-2026.json` (`errata-row.v1` + 19 CVEs + 28-model stats + post-freeze `arc192_b` erratum)

## Quickstart

```python
from adapters.inspect_ai import filter_and_patch_inspect_samples, make_inspect_oracle_scorer
from adapters.lm_eval import process_docs_livecodebench, process_results_livecodebench
from cve_middleware import load_manifest
from oracle_grader import grade_submission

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
python -m pytest tests -v
# or pure stdlib:
python -m unittest discover -s tests -v
```
