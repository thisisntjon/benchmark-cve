"""MOD-05-STAT-IRT-RADAR: Paired & contest-clustered evaluation statistics + 2PL/fixed-c 3PL IRT radar."""
from __future__ import annotations

try:
    from ssr_benchmark_cve.eval_stats.irt_radar import fit_2pl_irt, item_rest_correlations
    from ssr_benchmark_cve.eval_stats.paired_stats import (
        clustered_mean_se,
        iid_mean_se,
        paired_comparison,
        wilson_ci,
    )
except ModuleNotFoundError as exc:  # pragma: no cover - verified in isolated zero-dep wheel venv
    if exc.name in ("numpy", "scipy"):
        raise ImportError(
            f"ssr_benchmark_cve.eval_stats requires optional [stats] dependencies ({exc.name}). "
            'Install with: pip install "ssr-benchmark-cve[stats]"'
        ) from exc
    raise

__all__ = [
    "iid_mean_se",
    "wilson_ci",
    "clustered_mean_se",
    "paired_comparison",
    "fit_2pl_irt",
    "item_rest_correlations",
]
