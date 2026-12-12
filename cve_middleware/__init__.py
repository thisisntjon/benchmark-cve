"""MOD-02-CVE-SCHEMA: Machine-readable Benchmark-CVE manifest & drop-in filter middleware.

Zero external runtime dependencies (Python 3.11 stdlib only) so downstream eval harnesses
(lcb_runner, inspect_ai, hal-harness, lm-evaluation-harness) can filter quarantined items
and patch corrupted contest dates in <10ms.
"""
from __future__ import annotations

from cve_middleware.filter_middleware import (
    apply_date_patches,
    filter_samples,
    inspect_ai_filter,
    load_manifest,
    quarantine_ids,
)
from cve_middleware.schema import (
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
    "load_manifest",
    "quarantine_ids",
    "filter_samples",
    "apply_date_patches",
    "inspect_ai_filter",
]
