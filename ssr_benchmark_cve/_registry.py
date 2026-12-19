"""UK AISI Inspect AI plugin entry point (`[project.entry-points.inspect_ai]`).

When `inspect_ai` is installed in the same environment, Inspect automatically discovers
`ssr_benchmark_cve` scorers via this registry so users can invoke:

    inspect score logs/run.eval --scorer ssr_benchmark_cve/livecodebench_oracle

Importing this module when `inspect_ai` is absent succeeds cleanly with zero external deps.
"""
from __future__ import annotations

from typing import Any

from ssr_benchmark_cve.adapters.inspect_ai import (
    _make_inspect_oracle_scorer_impl,
    make_inspect_oracle_scorer,
)

try:
    from inspect_ai.scorer import accuracy as _accuracy  # type: ignore[import-not-found]
    from inspect_ai.scorer import scorer as _scorer  # type: ignore[import-not-found]

    @_scorer(name="livecodebench_oracle", metrics=[_accuracy()])
    def livecodebench_oracle(
        *,
        enforce_quarantine: bool = True,
        timeout: float = 10.0,
        default_float_tol: float | None = 1e-6,
        default_case_insensitive: bool = False,
    ) -> Any:
        """Hardened LiveCodeBench oracle scorer with 34/34 Critical quarantine refusal."""
        return _make_inspect_oracle_scorer_impl(
            enforce_quarantine=enforce_quarantine,
            timeout=timeout,
            default_float_tol=default_float_tol,
            default_case_insensitive=default_case_insensitive,
        )

    INSPECT_AI_AVAILABLE = True
except ImportError:  # pragma: no cover - verified in isolated zero-dep wheel venv
    livecodebench_oracle = make_inspect_oracle_scorer
    INSPECT_AI_AVAILABLE = False

__all__ = ["livecodebench_oracle", "INSPECT_AI_AVAILABLE"]
