"""Paired question-level statistics and cluster-robust standard errors (Evan Miller, arXiv:2411.00640)."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Sequence

from scipy import stats


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for binomial proportion k/n (returned in 0..100%)."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2))


def iid_mean_se(values: Sequence[float]) -> tuple[float, float]:
    """Return (mean, i.i.d. standard error of the mean)."""
    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    mean = sum(values) / n
    if n == 1:
        return (mean, 0.0)
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return (mean, math.sqrt(var / n))


def clustered_mean_se(values: Sequence[float], clusters: Sequence[str]) -> tuple[float, float]:
    """Cluster-robust sandwich standard error of the mean (Liang-Zeger / Miller arXiv:2411.00640).

    When every item has a unique cluster ID (G == N), reduces identically to iid_mean_se.
    """
    n = len(values)
    if n != len(clusters):
        raise ValueError(f"values ({n}) and clusters ({len(clusters)}) must have equal length")
    if n == 0:
        return (0.0, 0.0)
    mean = sum(values) / n
    if n == 1:
        return (mean, 0.0)

    cluster_sums: dict[str, float] = defaultdict(float)
    for v, c in zip(values, clusters):
        cluster_sums[str(c)] += v - mean

    g = len(cluster_sums)
    if g <= 1:
        return iid_mean_se(values)

    sum_sq = sum(s * s for s in cluster_sums.values())
    var_hat = (g / (g - 1)) * (sum_sq / (n * n))
    return (mean, math.sqrt(max(0.0, var_hat)))


def paired_comparison(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    clusters: Sequence[str] | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute paired question-level difference, i.i.d. and cluster-robust CIs/p-values, and McNemar sign test.

    Scores may be in [0, 1] or [0, 100]; returned means/diffs/SEs preserve the input scale.
    """
    n = len(scores_a)
    if n != len(scores_b):
        raise ValueError("scores_a and scores_b must have equal length")
    if n == 0:
        raise ValueError("Cannot compare empty score sequences")
    if clusters is not None and len(clusters) != n:
        raise ValueError("clusters must match score length")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly between 0 and 1, got {alpha!r}")

    diffs = [a - b for a, b in zip(scores_a, scores_b)]
    mean_a = sum(scores_a) / n
    mean_b = sum(scores_b) / n
    mean_diff, se_iid = iid_mean_se(diffs)

    # Unpaired naive SE for contrast (demonstrating variance reduction from pairing)
    _, se_a = iid_mean_se(scores_a)
    _, se_b = iid_mean_se(scores_b)
    se_unpaired = math.sqrt(se_a * se_a + se_b * se_b)

    df_iid = max(1, n - 1)
    t_crit_iid_alpha = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_iid))
    t_crit_iid_95 = float(stats.t.ppf(0.975, df=df_iid))
    if se_iid > 0:
        t_iid = mean_diff / se_iid
        p_iid = float(2.0 * stats.t.sf(abs(t_iid), df=df_iid))
    else:
        t_iid = 0.0
        p_iid = 1.0

    if clusters is not None:
        _, se_clust = clustered_mean_se(diffs, clusters)
        n_clusters = len(set(clusters))
        df_clust = max(1, n_clusters - 1)
    else:
        se_clust = se_iid
        n_clusters = n
        df_clust = df_iid

    t_crit_clust_alpha = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_clust))
    t_crit_clust_95 = float(stats.t.ppf(0.975, df=df_clust))
    if se_clust > 0:
        t_clust = mean_diff / se_clust
        p_clust = float(2.0 * stats.t.sf(abs(t_clust), df=df_clust))
    else:
        t_clust = 0.0
        p_clust = 1.0

    wins_a = sum(1 for d in diffs if d > 1e-12)
    wins_b = sum(1 for d in diffs if d < -1e-12)
    ties = n - wins_a - wins_b
    discordant = wins_a + wins_b
    if discordant > 0:
        p_sign = float(stats.binomtest(wins_a, discordant, p=0.5, alternative="two-sided").pvalue)
    else:
        p_sign = 1.0

    return {
        "n": n,
        "n_clusters": n_clusters,
        "alpha": float(alpha),
        "mean_a": round(mean_a, 4),
        "mean_b": round(mean_b, 4),
        "diff": round(mean_diff, 4),
        "se_unpaired_naive": round(se_unpaired, 4),
        "se_paired_iid": round(se_iid, 4),
        "se_paired_clustered": round(se_clust, 4),
        "ci_paired_iid": [
            round(mean_diff - t_crit_iid_alpha * se_iid, 4),
            round(mean_diff + t_crit_iid_alpha * se_iid, 4),
        ],
        "ci_paired_clustered": [
            round(mean_diff - t_crit_clust_alpha * se_clust, 4),
            round(mean_diff + t_crit_clust_alpha * se_clust, 4),
        ],
        "ci95_paired_iid": [
            round(mean_diff - t_crit_iid_95 * se_iid, 4),
            round(mean_diff + t_crit_iid_95 * se_iid, 4),
        ],
        "ci95_paired_clustered": [
            round(mean_diff - t_crit_clust_95 * se_clust, 4),
            round(mean_diff + t_crit_clust_95 * se_clust, 4),
        ],
        "p_paired_iid": round(p_iid, 6),
        "p_paired_clustered": round(p_clust, 6),
        "significant_clustered": bool(p_clust < alpha),
        "significant_clustered_05": bool(p_clust < 0.05),
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "p_mcnemar_sign": round(p_sign, 6),
    }
