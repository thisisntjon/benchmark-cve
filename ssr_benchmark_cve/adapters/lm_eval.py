"""Drop-in EleutherAI lm-evaluation-harness adapter for ssr-benchmark-cve + oracle_grader.

Designed for direct use as `process_docs` and `process_results` hooks in lm-evaluation-harness
task configs (e.g., LiveCodeBench integrations such as EleutherAI/lm-evaluation-harness#4735).
Zero external dependencies (Python 3.11 stdlib only).
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from ssr_benchmark_cve.adapters.inspect_ai import extract_python_code
from ssr_benchmark_cve.cve_middleware import (
    DEFAULT_MANIFEST,
    filter_by_errata_rows,
    filter_samples,
    load_manifest,
    quarantine_ids,
)
from ssr_benchmark_cve.oracle_grader import GradeResult, grade_submission


def _extract_doc_id(doc: Mapping[str, Any]) -> str | None:
    """Extract a canonical benchmark ID consistently from `question_id`, `qid`, or `id`."""
    for key in ("question_id", "qid", "id"):
        val = doc.get(key)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    return None


def filter_lmeval_docs(
    docs: Sequence[dict[str, Any]],
    *,
    manifest: dict[str, Any] | None = None,
    errata_rows: Sequence[Mapping[str, Any]] | None = None,
    id_key: str = "question_id",
    date_key: str = "contest_date",
    severities: Sequence[str] = ("Critical",),
    include_major_date_leaks: bool = False,
    patch_dates: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter and date-patch an lm-eval document sequence without mutating inputs."""
    if errata_rows is not None:
        kept, rep = filter_by_errata_rows(docs, errata_rows, id_key=id_key)
        rep["adapter"] = "lm_evaluation_harness"
        return kept, rep

    active_manifest = manifest if manifest is not None else load_manifest(DEFAULT_MANIFEST)
    kept, rep = filter_samples(
        docs,
        active_manifest,
        id_key=id_key,
        date_key=date_key,
        severities=severities,
        include_major_date_leaks=include_major_date_leaks,
        patch_dates=patch_dates,
    )
    rep["adapter"] = "lm_evaluation_harness"
    return kept, rep


def process_docs_livecodebench(dataset: Any) -> Any:
    """Drop-in lm-eval YAML `process_docs` function for LiveCodeBench tasks.

    Accepts either a Hugging Face `Dataset` (supporting `.filter`/`.map`) or a plain Python list of dicts.
    Quarantines Critical defects and patches Codeforces -1 month UTC contest_date drift.
    """
    manifest = load_manifest(DEFAULT_MANIFEST)
    if isinstance(dataset, (list, tuple)):
        kept, _ = filter_lmeval_docs(list(dataset), manifest=manifest, patch_dates=True)
        return kept

    # Duck-typed Hugging Face Dataset path without importing `datasets`
    drop_ids = quarantine_ids(manifest, severities=("Critical",))
    date_map = {
        str(p["qid"]): p["true_utc_date"]
        for p in manifest.get("date_patches", [])
        if abs(int(p["diff_days"])) > 1
    }
    filtered = dataset.filter(lambda row: (_extract_doc_id(row) or "") not in drop_ids)

    def _patch_row(row: dict[str, Any]) -> dict[str, Any]:
        qid = _extract_doc_id(row)
        if qid is not None and qid in date_map and "contest_date" in row:
            out = dict(row)
            out["contest_date"] = date_map[qid]
            return out
        return row

    return filtered.map(_patch_row)


def grade_lmeval_result(
    doc: Mapping[str, Any],
    results: Sequence[str],
    *,
    manifest: dict[str, Any] | None = None,
    enforce_quarantine: bool = True,
    timeout: float = 10.0,
    default_float_tol: float | None = 1e-6,
    default_case_insensitive: bool = False,
) -> dict[str, Any]:
    """Grade one lm-eval generation response via oracle_grader with structured diagnostics."""
    active_manifest = (
        None
        if not enforce_quarantine
        else (manifest if manifest is not None else load_manifest(DEFAULT_MANIFEST))
    )
    qid = _extract_doc_id(doc)
    raw_completion = results[0] if results else ""
    code = extract_python_code(str(raw_completion))

    io_file = doc.get("io_file")
    if io_file is not None:
        inputs = doc.get("inputs")
        outputs = doc.get("outputs")
    else:
        inputs = doc.get("inputs", [])
        outputs = doc.get("outputs", [])
    fn_name = doc.get("fn_name")
    float_tol = doc.get("float_tol", default_float_tol)
    case_insensitive = bool(doc.get("case_insensitive", default_case_insensitive))

    res: GradeResult = grade_submission(
        code,
        inputs,
        outputs,
        io_file=io_file,
        fn_name=fn_name,
        timeout=timeout,
        float_tol=float_tol,
        case_insensitive=case_insensitive,
        question_id=qid,
        manifest=active_manifest,
    )
    return {
        "pass@1": 1.0 if res.passed else 0.0,
        "status": res.status,
        "quarantined": res.status == "QUARANTINED_REFUSED",
        "quarantine_enforced": bool(enforce_quarantine),
        "quarantine_checked": bool(enforce_quarantine and qid is not None),
        "question_id": qid,
        "n_tests": res.n_tests,
        "failed_idx": res.failed_idx,
        "elapsed_seconds": res.elapsed_seconds,
        "error_message": res.error_message,
    }


def process_results_livecodebench(doc: Mapping[str, Any], results: Sequence[str]) -> dict[str, float]:
    """Drop-in lm-eval YAML `process_results` hook returning numeric-only metrics (`pass@1`).

    lm-evaluation-harness v0.4.x collects every key returned by `process_results` and defaults
    unconfigured keys to numeric `mean` aggregation, so returning string/None fields raises
    `TypeError`. Use `grade_lmeval_result()` when you need rich per-item diagnostic metadata.
    """
    diag = grade_lmeval_result(doc, results)
    return {"pass@1": float(diag["pass@1"])}


def make_lmeval_hooks(
    *,
    manifest: dict[str, Any] | None = None,
    enforce_quarantine: bool = True,
    timeout: float = 10.0,
    default_float_tol: float | None = 1e-6,
    default_case_insensitive: bool = False,
    patch_dates: bool = True,
) -> dict[str, Any]:
    """Build custom-configured `process_docs` and numeric-only `process_results` hooks for lm-eval."""
    active_manifest = manifest if manifest is not None else load_manifest(DEFAULT_MANIFEST)
    drop_ids = quarantine_ids(active_manifest, severities=("Critical",))
    date_map = {
        str(p["qid"]): p["true_utc_date"]
        for p in active_manifest.get("date_patches", [])
        if abs(int(p["diff_days"])) > 1
    }

    def _process_docs(dataset: Any) -> Any:
        if isinstance(dataset, (list, tuple)):
            kept, _ = filter_lmeval_docs(
                list(dataset), manifest=active_manifest, patch_dates=patch_dates
            )
            return kept
        filtered = dataset.filter(lambda row: (_extract_doc_id(row) or "") not in drop_ids)
        if not patch_dates:
            return filtered

        def _patch_row(row: dict[str, Any]) -> dict[str, Any]:
            qid = _extract_doc_id(row)
            if qid is not None and qid in date_map and "contest_date" in row:
                out = dict(row)
                out["contest_date"] = date_map[qid]
                return out
            return row

        return filtered.map(_patch_row)

    def _process_results(doc: Mapping[str, Any], results: Sequence[str]) -> dict[str, float]:
        diag = grade_lmeval_result(
            doc,
            results,
            manifest=active_manifest,
            enforce_quarantine=enforce_quarantine,
            timeout=timeout,
            default_float_tol=default_float_tol,
            default_case_insensitive=default_case_insensitive,
        )
        return {"pass@1": float(diag["pass@1"])}

    return {"process_docs": _process_docs, "process_results": _process_results}
