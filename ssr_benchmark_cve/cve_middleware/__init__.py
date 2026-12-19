"""MOD-02-CVE-SCHEMA: Machine-readable Benchmark-CVE manifest & drop-in filter middleware.

Zero external runtime dependencies (Python 3.11 stdlib only) so downstream eval harnesses
(lcb_runner, inspect_ai, hal-harness, lm-evaluation-harness) can filter quarantined items
and patch corrupted contest dates in <10ms.
"""
from __future__ import annotations

from ssr_benchmark_cve.cve_middleware.filter_middleware import (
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
from ssr_benchmark_cve.cve_middleware.schema import (
    CVEEntry,
    DatePatch,
    ErrataFalsePositive,
    ItemDefectRecord,
    ManifestMetadata,
    SCHEMA_VERSION,
)

__all__ = [
    "SCHEMA_VERSION",
    "ManifestMetadata",
    "CVEEntry",
    "ItemDefectRecord",
    "DatePatch",
    "ErrataFalsePositive",
    "CanaryViolationError",
    "DEFAULT_MANIFEST",
    "FORBIDDEN_CANARY_KEYS",
    "load_manifest",
    "quarantine_ids",
    "filter_samples",
    "apply_date_patches",
    "inspect_ai_filter",
    "validate_errata_v1_row",
    "load_errata_jsonl",
    "errata_quarantine_ids",
    "filter_by_errata_rows",
    "inspect_ai_errata_filter",
]
