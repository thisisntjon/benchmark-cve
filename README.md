# ssr-benchmark-cve

Zero-dependency Python 3.11+ toolkit for empirical benchmark forensics:
1. **`cve_middleware`** (stdlib only): Benchmark-CVE quarantine & UTC contest-date patching plus generic canary-safe `errata-row.v1` JSONL filtering (`load_errata_jsonl`, `filter_by_errata_rows`, `inspect_ai_errata_filter`).
2. **`oracle_grader`** (stdlib only): Standalone drop-in MIT grader repairing LiveCodeBench's `testing_util.py` defects (Polygon `doubleCompare` float tolerance with exact arbitrary-precision integers, `BytesIO` `MockBuffer`, iterable `MockStdinWithBuffer`, module-level `exec` preserving `global`, `sys.set_int_max_str_digits(0)`, `__eq__`-spoof rejection, and interactive quarantine refusal).
3. **`eval_stats`** (optional `[stats]` extra): Cluster-robust paired statistics (Miller, `arXiv:2411.00640`) and regularized 2PL IRT broken-item radar.

- Interactive LiveCodeBench exhibit: https://simoneresearch.com/errata/livecodebench/
- Research note: https://simoneresearch.com/blog/auditing-livecodebench/
- Canonical manifest: `manifests/livecodebench-audit-2026.json` (`errata-row.v1` + 19 CVEs + 28-model stats + post-freeze `arc192_b` erratum)

## Quickstart

```python
from cve_middleware import load_manifest, filter_samples, inspect_ai_filter, load_errata_jsonl
from oracle_grader import grade_submission

manifest = load_manifest()  # uses bundled livecodebench-audit-2026.json
clean_samples, report = filter_samples(samples, manifest, severities=("Critical",), patch_dates=True)
keep_fn = inspect_ai_filter(manifest, severities=("Critical",))
```

## Offline Verification (`one-command-public`)

```bash
python -m unittest discover -s tests -v
```
