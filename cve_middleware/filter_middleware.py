"""Drop-in filter and date-patch middleware for LiveCodeBench evaluation runners.

Compatible with:
- Raw dicts (Hugging Face datasets, lcb_runner JSONL, lm-evaluation-harness docs)
- Objects with `.id` / `.question_id` / `.metadata` attributes (UK AISI inspect_ai Sample)
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

DEFAULT_MANIFEST = Path(__file__).resolve().parent.parent / "manifests" / "livecodebench-audit-2026.json"


def load_manifest(path: Path | str = DEFAULT_MANIFEST) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "items" not in data or "cves" not in data or "date_patches" not in data:
        raise ValueError(f"Invalid Benchmark-CVE manifest structure at {path}")
    return data


def quarantine_ids(
    manifest: dict[str, Any],
    *,
    severities: Sequence[str] = ("Critical",),
    categories: Iterable[str] | None = None,
    subcategories: Iterable[str] | None = None,
    include_major_date_leaks: bool = False,
    exclude_errata_false_positives: bool = True,
) -> set[str]:
    """Return the deterministic set of question IDs to exclude under the chosen filter policy."""
    sev_set = set(severities)
    cat_set = set(categories) if categories is not None else None
    sub_set = set(subcategories) if subcategories is not None else None

    quarantined: set[str] = set()
    for item in manifest["items"]:
        defects = item.get("defects") or []
        matched = False
        for d in defects:
            if d["severity"] not in sev_set:
                continue
            if cat_set is not None and d["category"] not in cat_set:
                continue
            if sub_set is not None and d["subcategory"] not in sub_set:
                continue
            matched = True
            break
        if matched:
            quarantined.add(str(item["qid"]))

    if include_major_date_leaks:
        for patch in manifest["date_patches"]:
            if str(patch["qid"]) == "3026" or abs(int(patch["diff_days"])) > 1:
                quarantined.add(str(patch["qid"]))

    if exclude_errata_false_positives:
        fp_ids = {str(fp["qid"]) for fp in manifest.get("errata_false_positives", [])}
        quarantined -= fp_ids

    return quarantined


def _extract_id(sample: Any, id_key: str) -> str:
    if isinstance(sample, dict):
        if id_key in sample:
            return str(sample[id_key])
        if "qid" in sample:
            return str(sample["qid"])
        if "id" in sample:
            return str(sample["id"])
        raise KeyError(f"Sample dict missing '{id_key}'/'qid'/'id'")
    for attr in (id_key, "id", "question_id", "qid"):
        if hasattr(sample, attr) and getattr(sample, attr) is not None:
            return str(getattr(sample, attr))
    raise AttributeError(f"Sample object has no '{id_key}'/'id'/'question_id' attribute")


def apply_date_patches(
    samples: Sequence[dict[str, Any]],
    manifest: dict[str, Any],
    *,
    id_key: str = "question_id",
    date_key: str = "contest_date",
    only_gt_1_day: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """Return shallow-copied sample dicts with corrected official UTC contest timestamps."""
    patch_map = {
        str(p["qid"]): p["true_utc_date"]
        for p in manifest["date_patches"]
        if (not only_gt_1_day) or abs(int(p["diff_days"])) > 1
    }
    patched: list[dict[str, Any]] = []
    n_patched = 0
    for sample in samples:
        qid = _extract_id(sample, id_key)
        row = copy.copy(sample)
        if qid in patch_map and date_key in row:
            row[date_key] = patch_map[qid]
            n_patched += 1
        patched.append(row)
    return patched, n_patched


def filter_samples(
    samples: Sequence[dict[str, Any]],
    manifest: dict[str, Any],
    *,
    id_key: str = "question_id",
    date_key: str = "contest_date",
    severities: Sequence[str] = ("Critical",),
    categories: Iterable[str] | None = None,
    subcategories: Iterable[str] | None = None,
    include_major_date_leaks: bool = False,
    patch_dates: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter out quarantined items and optionally patch corrupted contest dates.

    Returns `(clean_samples, report)` without mutating input samples.
    """
    qids_to_drop = quarantine_ids(
        manifest,
        severities=severities,
        categories=categories,
        subcategories=subcategories,
        include_major_date_leaks=include_major_date_leaks,
    )
    kept: list[dict[str, Any]] = []
    dropped: list[str] = []
    for sample in samples:
        qid = _extract_id(sample, id_key)
        if qid in qids_to_drop:
            dropped.append(qid)
        else:
            kept.append(sample)

    n_patched = 0
    if patch_dates:
        kept, n_patched = apply_date_patches(
            kept, manifest, id_key=id_key, date_key=date_key, only_gt_1_day=True
        )

    report = {
        "manifest_id": manifest["metadata"]["manifest_id"],
        "input_count": len(samples),
        "kept_count": len(kept),
        "dropped_count": len(dropped),
        "dropped_ids": sorted(dropped),
        "dates_patched_count": n_patched,
    }
    return kept, report


def inspect_ai_filter(
    manifest: dict[str, Any],
    *,
    severities: Sequence[str] = ("Critical",),
    categories: Iterable[str] | None = None,
    subcategories: Iterable[str] | None = None,
    include_major_date_leaks: bool = False,
    id_key: str = "id",
) -> Callable[[Any], bool]:
    """Return a predicate `keep(sample) -> bool` for `inspect_ai.dataset.Dataset.filter()`."""
    drop_set = quarantine_ids(
        manifest,
        severities=severities,
        categories=categories,
        subcategories=subcategories,
        include_major_date_leaks=include_major_date_leaks,
    )

    def _keep(sample: Any) -> bool:
        return _extract_id(sample, id_key) not in drop_set

    return _keep
