"""Drop-in filter and date-patch middleware for LiveCodeBench evaluation runners.

Compatible with:
- Raw dicts (Hugging Face datasets, lcb_runner JSONL, lm-evaluation-harness docs)
- Objects with `.id` / `.question_id` / `.metadata` attributes (UK AISI inspect_ai Sample)
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

_PACKAGED_MANIFEST = Path(__file__).resolve().parent / "data" / "livecodebench-audit-2026.json"
_REPO_MANIFEST = Path(__file__).resolve().parent.parent.parent / "manifests" / "livecodebench-audit-2026.json"
DEFAULT_MANIFEST = _PACKAGED_MANIFEST if _PACKAGED_MANIFEST.exists() else _REPO_MANIFEST

ERRATA_V1_REQUIRED_KEYS = frozenset(
    {
        "erratum_id",
        "audit_id",
        "domain",
        "target_id",
        "target_uri",
        "locator",
        "severity",
        "category",
        "action",
        "summary",
        "evidence",
        "canary_policy",
        "license",
        "verified_date",
    }
)
ERRATA_V1_ALLOWED_KEYS = ERRATA_V1_REQUIRED_KEYS | {"metadata"}
ERRATA_V1_SEVERITIES = frozenset(
    {"T1_DETERMINISTIC", "T1_CRITICAL", "T2_SUBSTANTIVE", "T2_HAZARD", "T3_MINOR"}
)
ERRATA_V1_ACTIONS = frozenset({"exclude", "rekey", "patch_harness", "flag_only", "retract_alert"})
ERRATA_V1_CANARY_POLICIES = frozenset({"public_verbatim", "hash_keyed_no_verbatim"})
FORBIDDEN_CANARY_KEYS = frozenset(
    {
        "prompt",
        "problem",
        "question_text",
        "question_prompt",
        "gold_answer",
        "answer_text",
        "verbatim_prompt",
        "plaintext_answer",
    }
)
CANARY_LEAK_TOKEN_RE = re.compile(r"paraphrase|HASHED_GOLD", re.IGNORECASE)
DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class CanaryViolationError(ValueError):
    """Raised when a hash_keyed_no_verbatim errata-row.v1 record leaks verbatim/paraphrase fields."""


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


def _first_nonempty(getter: Callable[[str], Any], keys: Sequence[str]) -> str | None:
    for key in keys:
        val = getter(key)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    return None


def _extract_id(sample: Any, id_key: str) -> str:
    is_mapping = isinstance(sample, Mapping)
    get_top: Callable[[str], Any] = sample.get if is_mapping else (lambda k: getattr(sample, k, None))
    meta = sample.get("metadata") if is_mapping else getattr(sample, "metadata", None)
    meta_map = meta if isinstance(meta, Mapping) else None

    if id_key == "id":
        # Inspect AI 0.3.295+ auto-assigns 1-based integer ids when Sample.id is omitted;
        # prefer explicit question_id/qid (in metadata or top-level) over generic id for
        # both Mapping/dict samples and object samples identically.
        if meta_map is not None:
            found = _first_nonempty(meta_map.get, ("question_id", "qid"))
            if found is not None:
                return found
        found = _first_nonempty(get_top, ("question_id", "qid", "id"))
        if found is not None:
            return found
        if meta_map is not None:
            found = _first_nonempty(meta_map.get, ("id",))
            if found is not None:
                return found
    else:
        found = _first_nonempty(get_top, (id_key, "question_id", "qid"))
        if found is not None:
            return found
        if meta_map is not None:
            found = _first_nonempty(meta_map.get, (id_key, "question_id", "qid"))
            if found is not None:
                return found
        found = _first_nonempty(get_top, ("id",))
        if found is not None:
            return found
        if meta_map is not None:
            found = _first_nonempty(meta_map.get, ("id",))
            if found is not None:
                return found

    if is_mapping:
        raise KeyError(f"Sample mapping missing '{id_key}'/'question_id'/'qid'/'id'")
    raise AttributeError(f"Sample object has no '{id_key}'/'id'/'question_id'/'qid' attribute")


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


def _scan_canary_safety(obj: Any, erratum_id: str) -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            key_str = str(k)
            if key_str.lower() in FORBIDDEN_CANARY_KEYS:
                raise CanaryViolationError(
                    f"Canary firewall rejected forbidden key {key_str!r} on {erratum_id}"
                )
            _scan_canary_safety(v, erratum_id)
    elif isinstance(obj, list):
        for item in obj:
            _scan_canary_safety(item, erratum_id)
    elif isinstance(obj, str):
        if CANARY_LEAK_TOKEN_RE.search(obj):
            raise CanaryViolationError(
                f"Canary firewall rejected forbidden paraphrase/HASHED_GOLD marker on {erratum_id}"
            )


def validate_errata_v1_row(row: Mapping[str, Any], *, strict_canary: bool = True) -> dict[str, Any]:
    """Validate a single errata-row.v1 mapping and enforce hash_keyed_no_verbatim canary isolation."""
    if not isinstance(row, Mapping):
        raise ValueError("errata-row.v1 record must be a JSON object")
    keys = set(row.keys())
    missing = ERRATA_V1_REQUIRED_KEYS - keys
    if missing:
        raise ValueError(f"errata-row.v1 missing required keys: {sorted(missing)}")
    extra = keys - ERRATA_V1_ALLOWED_KEYS
    if extra:
        raise ValueError(f"errata-row.v1 has disallowed extra keys: {sorted(extra)}")

    erratum_id = str(row["erratum_id"])
    if row["severity"] not in ERRATA_V1_SEVERITIES:
        raise ValueError(f"Invalid severity on {erratum_id}: {row['severity']!r}")
    if row["action"] not in ERRATA_V1_ACTIONS:
        raise ValueError(f"Invalid action on {erratum_id}: {row['action']!r}")
    if row["canary_policy"] not in ERRATA_V1_CANARY_POLICIES:
        raise ValueError(f"Invalid canary_policy on {erratum_id}: {row['canary_policy']!r}")
    if not DATE_ONLY_RE.match(str(row["verified_date"])):
        raise ValueError(f"verified_date must be YYYY-MM-DD on {erratum_id}: {row['verified_date']!r}")
    if not isinstance(row["evidence"], Mapping) or not row["evidence"].get("observed"):
        raise ValueError(f"evidence.observed required on {erratum_id}")

    if strict_canary and row["canary_policy"] == "hash_keyed_no_verbatim":
        _scan_canary_safety(row, erratum_id)

    return dict(row)


def load_errata_jsonl(
    paths: Path | str | Sequence[Path | str],
    *,
    strict_canary: bool = True,
) -> list[dict[str, Any]]:
    """Load and validate one or more Pillar 1 errata-row.v1 JSONL files (zero external deps)."""
    if isinstance(paths, (Path, str)):
        path_list: list[Path] = [Path(paths)]
    else:
        path_list = [Path(p) for p in paths]

    rows: list[dict[str, Any]] = []
    for p in path_list:
        for lineno, raw_line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {p.name}:{lineno}: {exc}") from exc
            rows.append(validate_errata_v1_row(parsed, strict_canary=strict_canary))
    return rows


def errata_quarantine_ids(
    errata_rows: Sequence[Mapping[str, Any]],
    *,
    severities: Sequence[str] = ("T1_DETERMINISTIC", "T1_CRITICAL"),
    actions: Sequence[str] = ("exclude", "patch_harness"),
    audit_ids: Iterable[str] | None = None,
    categories: Iterable[str] | None = None,
) -> set[str]:
    """Return the deterministic target_id set matching the chosen errata-row.v1 policy."""
    sev_set = set(severities)
    act_set = set(actions)
    audit_set = set(audit_ids) if audit_ids is not None else None
    cat_set = set(categories) if categories is not None else None

    out: set[str] = set()
    for row in errata_rows:
        if row["severity"] not in sev_set:
            continue
        if row["action"] not in act_set:
            continue
        if audit_set is not None and row["audit_id"] not in audit_set:
            continue
        if cat_set is not None and row["category"] not in cat_set:
            continue
        out.add(str(row["target_id"]))
    return out


def filter_by_errata_rows(
    samples: Sequence[dict[str, Any]],
    errata_rows: Sequence[Mapping[str, Any]],
    *,
    id_key: str = "question_id",
    severities: Sequence[str] = ("T1_DETERMINISTIC", "T1_CRITICAL"),
    actions: Sequence[str] = ("exclude", "patch_harness"),
    audit_ids: Iterable[str] | None = None,
    categories: Iterable[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter samples against any Pillar 1 errata-row.v1 collection without mutating inputs."""
    drop_set = errata_quarantine_ids(
        errata_rows,
        severities=severities,
        actions=actions,
        audit_ids=audit_ids,
        categories=categories,
    )
    kept: list[dict[str, Any]] = []
    dropped: list[str] = []
    for sample in samples:
        sid = _extract_id(sample, id_key)
        if sid in drop_set:
            dropped.append(sid)
        else:
            kept.append(sample)

    report = {
        "schema_version": "errata-row.v1",
        "audit_ids": sorted({str(r["audit_id"]) for r in errata_rows}),
        "input_count": len(samples),
        "kept_count": len(kept),
        "dropped_count": len(dropped),
        "dropped_ids": sorted(dropped),
    }
    return kept, report


def inspect_ai_errata_filter(
    errata_rows: Sequence[Mapping[str, Any]],
    *,
    severities: Sequence[str] = ("T1_DETERMINISTIC", "T1_CRITICAL"),
    actions: Sequence[str] = ("exclude", "patch_harness"),
    audit_ids: Iterable[str] | None = None,
    categories: Iterable[str] | None = None,
    id_key: str = "id",
) -> Callable[[Any], bool]:
    """Return a `keep(sample) -> bool` predicate for `inspect_ai.dataset.Dataset.filter()`."""
    drop_set = errata_quarantine_ids(
        errata_rows,
        severities=severities,
        actions=actions,
        audit_ids=audit_ids,
        categories=categories,
    )

    def _keep(sample: Any) -> bool:
        return _extract_id(sample, id_key) not in drop_set

    return _keep
