"""Drop-in UK AISI Inspect AI adapter for ssr-benchmark-cve + oracle_grader.

Zero external runtime dependencies:
- When `inspect_ai` is installed, `make_inspect_oracle_scorer` is registered with
  `@inspect_ai.scorer.scorer(metrics=[accuracy()])` and returns an async coroutine
  `async def score(state, target) -> Score`, matching Inspect AI's custom scorer
  interface (`is_callable_coroutine` + registry).
- When `inspect_ai` is not installed, `make_inspect_oracle_scorer` still returns
  the exact same `async def score(state, target) -> InspectScore` coroutine for
  offline `asyncio.run(...)` testing, and `score_inspect_state_sync` provides an
  explicit synchronous helper.
- Note: offline CI verifies async coroutine compliance and decorator registration
  against stdlib + protocol-faithful stubs without installing `inspect_ai`.
"""
from __future__ import annotations

import asyncio
import copy
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Iterable, Mapping, Sequence

from ssr_benchmark_cve.cve_middleware import (
    DEFAULT_MANIFEST,
    inspect_ai_errata_filter,
    inspect_ai_filter,
    load_manifest,
)
from ssr_benchmark_cve.oracle_grader import GradeResult, grade_submission

_FENCED_PY_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class InspectScore:
    """Stdlib drop-in mirror of `inspect_ai.scorer.Score` when inspect_ai is not installed."""

    value: str  # "C" (correct) | "I" (incorrect)
    answer: str
    explanation: str
    metadata: dict[str, Any] = field(default_factory=dict)


def extract_python_code(completion: str) -> str:
    """Extract the last fenced Python code block, or return the stripped completion if unfenced."""
    matches = _FENCED_PY_RE.findall(completion or "")
    if matches:
        return matches[-1].strip()
    return (completion or "").strip()


def _build_score(value: str, answer: str, explanation: str, metadata: dict[str, Any]) -> Any:
    try:
        from inspect_ai.scorer import Score  # type: ignore[import-not-found]

        return Score(value=value, answer=answer, explanation=explanation, metadata=metadata)
    except ImportError:
        return InspectScore(value=value, answer=answer, explanation=explanation, metadata=metadata)


def _resolve_inspect_sample_id(sample: Any, id_key: str = "id") -> str:
    """Resolve sample ID preferring explicit metadata question_id/qid over auto-assigned Sample.id."""
    if isinstance(sample, Mapping):
        meta = sample.get("metadata")
        if id_key == "id" and isinstance(meta, Mapping):
            for key in ("question_id", "qid"):
                val = meta.get(key)
                if val is not None and str(val).strip() != "":
                    return str(val).strip()
        for key in (id_key, "question_id", "qid", "id"):
            val = sample.get(key)
            if val is not None and str(val).strip() != "":
                return str(val).strip()
        if isinstance(meta, Mapping):
            for key in ("question_id", "qid", "id"):
                val = meta.get(key)
                if val is not None and str(val).strip() != "":
                    return str(val).strip()
        return ""
    meta = getattr(sample, "metadata", None)
    if id_key == "id" and isinstance(meta, Mapping):
        for key in ("question_id", "qid"):
            val = meta.get(key)
            if val is not None and str(val).strip() != "":
                return str(val).strip()
    for attr in (id_key, "id", "question_id", "qid"):
        val = getattr(sample, attr, None)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    if isinstance(meta, Mapping):
        for key in ("question_id", "qid", "id"):
            val = meta.get(key)
            if val is not None and str(val).strip() != "":
                return str(val).strip()
    return ""


def _resolve_inspect_qid(state: Any, meta: Mapping[str, Any]) -> str | None:
    """Resolve question_id for scoring, preferring explicit metadata IDs over auto-generated sample_id.

    Inspect AI 0.3.295+ assigns 1-based integer `sample_id` values to static samples lacking
    explicit `Sample.id`; checking `metadata.question_id` / `metadata.qid` / `metadata.id` first
    prevents auto-assigned integers from masking manifest question IDs during quarantine lookup.
    """
    for key in ("question_id", "qid", "id"):
        val = meta.get(key)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    sample_id = getattr(state, "sample_id", None)
    if sample_id is not None and str(sample_id).strip() != "":
        return str(sample_id).strip()
    return None


def filter_and_patch_inspect_samples(
    samples: Sequence[Any],
    *,
    manifest: dict[str, Any] | None = None,
    errata_rows: Sequence[Mapping[str, Any]] | None = None,
    severities: Sequence[str] | None = None,
    actions: Sequence[str] | None = None,
    include_major_date_leaks: bool = False,
    patch_dates: bool = True,
    date_key: str = "contest_date",
    id_key: str = "id",
) -> tuple[list[Any], dict[str, Any]]:
    """Filter Inspect AI Sample objects (or dicts) and patch corrupted contest_date metadata.

    Never mutates input samples in place. When `errata_rows` is supplied, `severities` defaults
    to `("T1_DETERMINISTIC", "T1_CRITICAL")` and `actions` to `("exclude", "patch_harness")`
    (explicit caller values are forwarded cleanly instead of ignored). When using a Benchmark-CVE
    `manifest`, `severities` defaults to `("Critical",)`.
    """
    active_manifest = manifest if manifest is not None else load_manifest(DEFAULT_MANIFEST)
    if errata_rows is not None:
        eff_severities = (
            ("T1_DETERMINISTIC", "T1_CRITICAL") if severities is None else tuple(severities)
        )
        eff_actions = ("exclude", "patch_harness") if actions is None else tuple(actions)
        keep_fn = inspect_ai_errata_filter(
            errata_rows,
            severities=eff_severities,
            actions=eff_actions,
            id_key=id_key,
        )
    else:
        eff_severities = ("Critical",) if severities is None else tuple(severities)
        keep_fn = inspect_ai_filter(
            active_manifest,
            severities=eff_severities,
            include_major_date_leaks=include_major_date_leaks,
            id_key=id_key,
        )

    date_patch_map = {
        str(p["qid"]): p["true_utc_date"]
        for p in active_manifest.get("date_patches", [])
        if abs(int(p["diff_days"])) > 1
    }

    kept: list[Any] = []
    dropped_ids: list[str] = []
    dates_patched = 0

    for sample in samples:
        sid = _resolve_inspect_sample_id(sample, id_key=id_key)
        if not keep_fn(sample):
            dropped_ids.append(sid)
            continue

        cloned = copy.deepcopy(sample)
        if patch_dates and sid in date_patch_map:
            if isinstance(cloned, dict):
                if date_key in cloned:
                    cloned[date_key] = date_patch_map[sid]
                    dates_patched += 1
                elif isinstance(cloned.get("metadata"), dict) and date_key in cloned["metadata"]:
                    cloned["metadata"][date_key] = date_patch_map[sid]
                    dates_patched += 1
            else:
                meta = getattr(cloned, "metadata", None)
                if isinstance(meta, dict) and date_key in meta:
                    meta[date_key] = date_patch_map[sid]
                    dates_patched += 1
        kept.append(cloned)

    report = {
        "adapter": "inspect_ai",
        "input_count": len(samples),
        "kept_count": len(kept),
        "dropped_count": len(dropped_ids),
        "dropped_ids": sorted(dropped_ids),
        "dates_patched_count": dates_patched,
    }
    return kept, report


def score_inspect_state_sync(
    state: Any,
    target: Any = None,
    *,
    manifest: dict[str, Any] | None = None,
    enforce_quarantine: bool = True,
    timeout: float = 10.0,
    default_float_tol: float | None = 1e-6,
    default_case_insensitive: bool = False,
) -> Any:
    """Explicit synchronous helper grading one Inspect AI-shaped TaskState via oracle_grader.

    When `enforce_quarantine=True` (default), `manifest=None` loads `DEFAULT_MANIFEST` so
    unfixable Critical items fail closed with `QUARANTINED_REFUSED`. Set `enforce_quarantine=False`
    for explicit grader-only ablations without passing a synthetic empty manifest.
    Fails closed (`value='I'`, `status='INVALID_TEST_SET'`, `n_tests=0`) if test cases are
    missing, conflicting, empty, or unequal in length.
    """
    active_manifest = (
        None
        if not enforce_quarantine
        else (manifest if manifest is not None else load_manifest(DEFAULT_MANIFEST))
    )
    meta = getattr(state, "metadata", None) or {}
    qid = _resolve_inspect_qid(state, meta)
    output_obj = getattr(state, "output", None)
    completion = getattr(output_obj, "completion", None) if output_obj is not None else str(state)
    code = extract_python_code(str(completion or ""))

    io_file = meta.get("io_file")
    if io_file is not None:
        inputs = meta.get("inputs")
        outputs = meta.get("outputs")
    else:
        inputs = meta.get("inputs", [])
        if "outputs" in meta:
            outputs = meta["outputs"]
        elif target is not None:
            outputs = [str(getattr(target, "text", target))]
        else:
            outputs = []
    fn_name = meta.get("fn_name")
    float_tol = meta.get("float_tol", default_float_tol)
    case_insensitive = bool(meta.get("case_insensitive", default_case_insensitive))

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
    val = "C" if res.passed else "I"
    explanation = res.error_message if res.error_message else f"PASS ({res.n_tests} tests)"
    return _build_score(
        value=val,
        answer=code,
        explanation=explanation,
        metadata={
            "status": res.status,
            "n_tests": res.n_tests,
            "failed_idx": res.failed_idx,
            "elapsed_seconds": res.elapsed_seconds,
            "quarantine_reason": res.quarantine_reason,
            "quarantine_enforced": bool(enforce_quarantine),
            "quarantine_checked": bool(enforce_quarantine and qid is not None),
            "question_id": qid,
        },
    )


def _make_inspect_oracle_scorer_impl(
    *,
    manifest: dict[str, Any] | None = None,
    enforce_quarantine: bool = True,
    timeout: float = 10.0,
    default_float_tol: float | None = 1e-6,
    default_case_insensitive: bool = False,
) -> Callable[[Any, Any], Awaitable[Any]]:
    """Create an async Inspect AI scorer (`async def score(state, target) -> Score`).

    Runs `oracle_grader.grade_submission` via `asyncio.to_thread` so blocking subprocess
    grading does not stall Inspect AI's asyncio event loop.
    """
    active_manifest = (
        None
        if not enforce_quarantine
        else (manifest if manifest is not None else load_manifest(DEFAULT_MANIFEST))
    )

    async def score(state: Any, target: Any = None) -> Any:
        return await asyncio.to_thread(
            score_inspect_state_sync,
            state,
            target,
            manifest=active_manifest,
            enforce_quarantine=enforce_quarantine,
            timeout=timeout,
            default_float_tol=default_float_tol,
            default_case_insensitive=default_case_insensitive,
        )

    return score


def bind_inspect_oracle_scorer(
    scorer_decorator: Callable[..., Any] | None = None,
    accuracy_metric: Callable[[], Any] | None = None,
) -> Callable[..., Callable[[Any, Any], Awaitable[Any]]]:
    """Bind `_make_inspect_oracle_scorer_impl` to Inspect AI's `@scorer(metrics=[accuracy()])` if available."""
    if scorer_decorator is None or accuracy_metric is None:
        try:
            from inspect_ai.scorer import accuracy as _accuracy  # type: ignore[import-not-found]
            from inspect_ai.scorer import scorer as _scorer  # type: ignore[import-not-found]

            scorer_decorator = _scorer
            accuracy_metric = _accuracy
        except ImportError:
            return _make_inspect_oracle_scorer_impl
    return scorer_decorator(metrics=[accuracy_metric()])(_make_inspect_oracle_scorer_impl)


make_inspect_oracle_scorer = bind_inspect_oracle_scorer()
