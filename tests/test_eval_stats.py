"""Standalone offline unit tests for MOD-05-STAT-IRT-RADAR (paired/clustered stats + 2PL IRT)."""
from __future__ import annotations

import math
import unittest

import numpy as np

from eval_stats.irt_radar import fit_2pl_irt, item_rest_correlations
from eval_stats.paired_stats import clustered_mean_se, iid_mean_se, paired_comparison, wilson_ci


class TestEvalStats(unittest.TestCase):
    def test_clustered_se_reduces_identically_to_iid_for_singletons(self) -> None:
        vals = [100.0, 0.0, 50.0, 100.0, 20.0, 80.0, 10.0, 90.0]
        singletons = [f"c{i}" for i in range(len(vals))]
        m_iid, se_iid = iid_mean_se(vals)
        m_cl, se_cl = clustered_mean_se(vals, singletons)
        self.assertAlmostEqual(m_iid, m_cl, places=10)
        self.assertAlmostEqual(se_iid, se_cl, places=10)

    def test_clustered_se_inflates_for_correlated_clusters(self) -> None:
        # 4 clusters of 5 identical items each -> effective sample size is 4, not 20!
        vals = [100.0] * 5 + [0.0] * 5 + [100.0] * 5 + [0.0] * 5
        clusters = ["g1"] * 5 + ["g2"] * 5 + ["g3"] * 5 + ["g4"] * 5
        _, se_iid = iid_mean_se(vals)
        _, se_cl = clustered_mean_se(vals, clusters)
        # Exact theoretical ratio: cluster mean SE of [100,0,100,0] is sqrt(var/4) = sqrt(3333.33/4) = 28.8675
        self.assertAlmostEqual(se_cl, math.sqrt((4 / 3) * (4 * (250.0 ** 2)) / (20 ** 2)), places=6)
        self.assertGreater(se_cl, 2.0 * se_iid)

    def test_paired_comparison_beats_naive_unpaired_se(self) -> None:
        # Two models strongly correlated on item difficulty, Model A beats Model B by +5pp on every second item
        rng = np.random.default_rng(42)
        base = rng.choice([0.0, 100.0], size=200)
        scores_b = base.copy()
        scores_a = base.copy()
        # Model A flips 16 items from 0 -> 100, Model B flips 2 items from 0 -> 100
        zero_idx = np.where(base == 0.0)[0]
        scores_a[zero_idx[:16]] = 100.0
        scores_b[zero_idx[16:18]] = 100.0
        res = paired_comparison(scores_a.tolist(), scores_b.tolist())
        self.assertLess(res["se_paired_iid"], res["se_unpaired_naive"] * 0.6)
        self.assertEqual(res["wins_a"], 16)
        self.assertEqual(res["wins_b"], 2)
        self.assertLess(res["p_paired_iid"], 0.01)
        self.assertLess(res["p_mcnemar_sign"], 0.01)

    def test_wilson_ci_matches_known_values(self) -> None:
        lo, hi = wilson_ci(4, 120)
        self.assertAlmostEqual(lo, 1.30, places=2)
        self.assertAlmostEqual(hi, 8.26, places=2)

    def test_2pl_irt_flags_adversarial_broken_item_negative_alpha(self) -> None:
        # Synthetic 30 models x 60 items: 59 normal items (alpha ~ +2.0), 1 broken item (alpha = -2.0)
        rng = np.random.default_rng(2026)
        theta_true = np.linspace(-2.0, 2.0, 30)
        alpha_true = np.full(60, 2.0)
        alpha_true[59] = -2.0  # Broken/inverted item (weaker models pass, stronger models fail!)
        beta_true = rng.uniform(-1.5, 1.5, size=60)
        beta_true[59] = 0.0

        logits = np.outer(theta_true, alpha_true) - alpha_true[None, :] * beta_true[None, :]
        probs = 1.0 / (1.0 + np.exp(-logits))
        # Simulate 10-trial fractional pass rates (just like LiveCodeBench!)
        Y = rng.binomial(10, probs) / 10.0

        irt = fit_2pl_irt(Y)
        self.assertTrue(irt["converged"])
        self.assertLess(irt["alpha"][59], -0.5, "Inverted broken item must receive negative discrimination alpha")
        self.assertGreater(float(np.median(irt["alpha"][:59])), 0.8)
        r_it = item_rest_correlations(Y)
        self.assertLess(r_it[59], -0.3)


if __name__ == "__main__":
    unittest.main()
