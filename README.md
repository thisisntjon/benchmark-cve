# ssr-benchmark-cve

Machine-readable Benchmark-CVE quarantine and contest-date patch middleware (`cve_middleware`, Python 3.11+ stdlib only) paired with contest-clustered paired evaluation statistics and a 2PL IRT broken-item radar (`eval_stats`).

- Interactive LiveCodeBench exhibit: https://simoneresearch.com/errata/livecodebench/
- Research note: https://simoneresearch.com/blog/auditing-livecodebench/
- Canonical manifest: `manifests/livecodebench-audit-2026.json` (`errata-row.v1` + 19 CVEs + 28-model stats)

## Quickstart

```python
from cve_middleware import load_manifest, filter_samples, inspect_ai_filter

manifest = load_manifest("manifests/livecodebench-audit-2026.json")
clean_samples, report = filter_samples(samples, manifest, severities=("Critical",), patch_dates=True)
# For UK AISI inspect_ai:
keep_fn = inspect_ai_filter(manifest, severities=("Critical",))
```

## Offline Verification (`one-command-public`)

```bash
python -m unittest discover -s tests -v
```
