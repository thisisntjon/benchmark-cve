# ssr-benchmark-cve (`v0.5.0`)

Zero-dependency Python 3.11+ toolkit for **tamper-resistant Python code grading**, **canary-safe benchmark errata overlays (`errata-row.v1`)**, **native UK AISI Inspect AI & EleutherAI `lm-evaluation-harness` adapters**, and **sparse-safe 2PL/fixed-$c$ 3PL IRT + clustered evaluation statistics**.

*(Terminology note: `ssr-benchmark-cve` assigns structured advisory IDs for reproducible evaluation-harness and dataset defects; it is an empirical benchmark-errata registry, not a MITRE CVE numbering authority.)*

## Why It Exists: 6-Line Grader Spoof Demo

Naive Python `actual == expected` and float64 tolerance checks fail silently on real coding benchmarks:

```python
from ssr_benchmark_cve.oracle_grader import grade_submission

spoof = """
class AlwaysEq:
    def __eq__(self, _other): return True
class Solution:
    def solve(self, x): return AlwaysEq()
"""
res = grade_submission(spoof, ["1"], ["42"], fn_name="solve", timeout=5.0)
print(res.passed, res.status)  # False SPOOF_REJECTED

# Also blocks 17-digit int collisions under float_tol and bool/int confusion:
big_int = "class Solution:\n    def f(self, x): return 50000000000000000\n"
res2 = grade_submission(big_int, ["1"], ["50000000000000001"], fn_name="f", float_tol=1e-5)
print(res2.passed, res2.status)  # False WRONG_ANSWER
```

Or run the built-in 1-second CLI demo after installing:

```bash
pip install ssr-benchmark-cve
ssr-benchmark-cve demo-spoof
```

Install optional statistics and 2PL/fixed-$c$ 3PL IRT radar (`numpy` + `scipy`):

```bash
pip install "ssr-benchmark-cve[stats]"
```

## Native UK AISI Inspect AI & `lm-evaluation-harness` Integration

When installed alongside `inspect-ai`, `ssr-benchmark-cve` automatically registers its `[project.entry-points.inspect_ai]` scorer plugin:

```bash
inspect score logs/run.eval --scorer ssr_benchmark_cve/livecodebench_oracle
```

Python adapter usage:

```python
from ssr_benchmark_cve.adapters.inspect_ai import (
    filter_and_patch_inspect_samples,
    make_inspect_oracle_scorer,
)
from ssr_benchmark_cve.adapters.lm_eval import make_lmeval_hooks
from ssr_benchmark_cve.cve_middleware import load_errata_jsonl, load_manifest

manifest = load_manifest()  # bundled livecodebench-audit-2026.json (34 unfixable Critical IDs)
sample_rows = [{"id": "1873_A", "contest_date": "2023-08-21"}, {"id": "abc355_e"}]
clean_samples, report = filter_and_patch_inspect_samples(sample_rows, manifest=manifest, patch_dates=True)
scorer = make_inspect_oracle_scorer(manifest=manifest)  # async scorer: await scorer(state, target)

# Custom EleutherAI lm-evaluation-harness hooks (numeric-only process_results safe for lm-eval v0.4.x):
hooks = make_lmeval_hooks(manifest=manifest, timeout=10.0)
```

## Sparse-Safe 2PL / Fixed-$c$ 3PL IRT & Clustered Evaluation Statistics (`[stats]`)

```python
import numpy as np
from ssr_benchmark_cve.eval_stats import fit_2pl_irt, item_rest_correlations, paired_comparison

# Y has shape (M models, N items) with values in [0, 1]; np.nan allowed for sparse matrices.
# Use guessing=0.25 for 4-option MCQ (GPQA) or guessing=0.10 for 10-option MCQ (MMLU-Pro),
# and pass model_weights (1 / family_size) to mitigate sibling-checkpoint non-independence.
fit = fit_2pl_irt(Y, guessing=0.25, model_weights=family_weights, maxiter=1500)
r_it = item_rest_correlations(Y, model_weights=family_weights)
```

## Core Modules

1. **`ssr_benchmark_cve.cve_middleware`** (stdlib only): Benchmark-CVE quarantine & UTC contest-date patching plus generic canary-safe `errata-row.v1` JSONL filtering (`load_errata_jsonl`, `filter_by_errata_rows`, `inspect_ai_errata_filter`) with case-insensitive 8-key canary isolation.
2. **`ssr_benchmark_cve.oracle_grader`** (stdlib only): Standalone drop-in MIT grader repairing LiveCodeBench's `testing_util.py` defects — Polygon `doubleCompare` float tolerance with exact arbitrary-precision integers, `BytesIO` `MockBuffer` + `stdout.buffer`, iterable `MockStdinWithBuffer`, module-level `exec` preserving `global` with cross-test isolation, fresh per-test `Solution()` + deep-copied inputs, non-zero `SystemExit` rejection, `sys.set_int_max_str_digits(0)`, `__eq__`-spoof & cyclic-container rejection, fail-closed `INVALID_TEST_SET`, optional zero-pickle `io_file`, deterministic timeouts, and 34/34 unfixable Critical quarantine refusal. *(Scope note: uses spawned multiprocessing + `terminate()` for process/timeout isolation, not an OS filesystem/network security sandbox.)*
3. **`ssr_benchmark_cve.adapters` & `_registry`** (stdlib only): Native Inspect AI entry-point plugin (`ssr_benchmark_cve/livecodebench_oracle`), explicit `enforce_quarantine=True`, metadata ID precedence, and `lm-evaluation-harness` `make_lmeval_hooks` / `process_docs_livecodebench` / numeric-only `process_results_livecodebench`.
4. **`ssr_benchmark_cve.eval_stats`** (optional `[stats]` extra): Cluster-robust paired statistics (Miller, `arXiv:2411.00640`), Wilson CIs, and sparse-safe regularized 2PL / fixed-$c$ 3PL IRT + weighted item-rest correlations.

## Migration from `v0.3.x` to `v0.4+` / `v0.5.0`

Starting in `v0.4.0`, all subpackages live under the single collision-free top-level namespace `ssr_benchmark_cve` (eliminating conflicts with PyPI's top-level `adapters` package):

- `from cve_middleware import ...` -> `from ssr_benchmark_cve.cve_middleware import ...`
- `from oracle_grader import ...` -> `from ssr_benchmark_cve.oracle_grader import ...`
- `from adapters.inspect_ai import ...` -> `from ssr_benchmark_cve.adapters.inspect_ai import ...`
- `from eval_stats import ...` -> `from ssr_benchmark_cve.eval_stats import ...`

## Links & Offline Verification

- Interactive Frontier Forensics & Grader Lab: https://simoneresearch.com/errata/frontier/
- Frontier `EEE_datastore` Study Receipts (`181,474` judgments, `$0` API, canary-safe): [`studies/frontier-eee-2026-12/`](studies/frontier-eee-2026-12/README.md) (`python -O -I studies/frontier-eee-2026-12/verify_frontier_study.py`)
- Upstream `Every Eval Ever` Governance RFC: https://github.com/evaleval/every_eval_ever/issues/411
- Verify or dispute an erratum: [`DISPUTED.md`](DISPUTED.md)
- LiveCodeBench Audit Exhibit: https://simoneresearch.com/errata/livecodebench/
- Canonical manifest: `manifests/livecodebench-audit-2026.json` (`errata-row.v1` + 19 defect advisories + 28-model stats)

```bash
# Pure-stdlib core suite (0 external deps):
python -m unittest tests/test_cve_middleware.py tests/test_oracle_grader.py tests/test_grader_mutations.py tests/test_adapters.py -v

# Full suite including optional [stats] extra (numpy + scipy):
python -m unittest discover -s tests -v
```
