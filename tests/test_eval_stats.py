"""Standalone offline unit tests for MOD-05-STAT-IRT-RADAR (paired/clustered stats + 2PL IRT)."""
from __future__ import annotations

import math
import unittest

try:
    import numpy as np
    from ssr_benchmark_cve.eval_stats.irt_radar import fit_2pl_irt, item_rest_correlations
    from ssr_benchmark_cve.eval_stats.paired_stats import clustered_mean_se, iid_mean_se, paired_comparison, wilson_ci

    _HAS_STATS = True
except ImportError:
    _HAS_STATS = False


@unittest.skipUnless(_HAS_STATS, "requires optional [stats] extra (numpy, scipy)")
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

    def test_paired_comparison_nondefault_alpha_preserves_true_95_ci_and_05_flag(self) -> None:
        # 28 clusters with 3 positive shifts -> df=27, clustered p ~= 0.0825 (strictly between 0.05 and 0.10)
        scores_b = [0.0] * 28
        scores_a = [100.0, 100.0, 100.0] + [0.0] * 25
        clusters = [f"c{i}" for i in range(28)]

        res_05 = paired_comparison(scores_a, scores_b, clusters=clusters, alpha=0.05)
        res_10 = paired_comparison(scores_a, scores_b, clusters=clusters, alpha=0.10)

        self.assertGreater(res_10["p_paired_clustered"], 0.05)
        self.assertLess(res_10["p_paired_clustered"], 0.10)
        self.assertEqual(res_10["alpha"], 0.10)
        # Requested alpha=0.10 flags significant & emits narrower 90% CI excluding 0
        self.assertTrue(res_10["significant_clustered"])
        self.assertGreater(res_10["ci_paired_clustered"][0], 0.0)
        # True 95% fields remain genuine 95% CIs (identical to alpha=0.05 run) & cross 0
        self.assertFalse(res_10["significant_clustered_05"])
        self.assertEqual(res_10["ci95_paired_clustered"], res_05["ci95_paired_clustered"])
        self.assertEqual(res_10["ci95_paired_iid"], res_05["ci95_paired_iid"])
        self.assertLess(res_10["ci95_paired_clustered"][0], 0.0)

        for bad_alpha in (0.0, 1.0, -0.05, 1.5):
            with self.assertRaises(ValueError):
                paired_comparison(scores_a, scores_b, alpha=bad_alpha)

    def test_irt_sparse_nan_masking_and_validation(self) -> None:
        rng = np.random.default_rng(77)
        theta = np.linspace(-2.0, 2.0, 24)
        alpha = np.full(30, 1.8)
        alpha[29] = -2.0
        beta = rng.uniform(-1.0, 1.0, size=30)
        beta[29] = 0.0
        probs = 1.0 / (1.0 + np.exp(-(np.outer(theta, alpha) - alpha[None, :] * beta[None, :])))
        Y = rng.binomial(10, probs) / 10.0
        # Inject 10% missing entries (np.nan) cleanly
        miss_mask = rng.random(Y.shape) < 0.10
        Y[miss_mask] = np.nan
        # Guarantee no all-NaN row/col
        Y[:, 0] = np.where(np.isnan(Y[:, 0]), 0.5, Y[:, 0])
        Y[0, :] = np.where(np.isnan(Y[0, :]), 0.5, Y[0, :])

        irt = fit_2pl_irt(Y)
        self.assertTrue(irt["converged"])
        self.assertGreater(irt["n_missing"], 0)
        self.assertTrue(np.all(np.isfinite(irt["alpha"])))
        self.assertLess(irt["alpha"][29], -0.4)
        self.assertLess(irt["item_rest_r"][29], -0.25)

        # Reject all-NaN column, +/-inf, and out-of-range finite entries
        Y_bad_col = Y.copy()
        Y_bad_col[:, 0] = np.nan
        with self.assertRaises(ValueError):
            fit_2pl_irt(Y_bad_col)

        Y_inf = Y.copy()
        Y_inf[0, 0] = np.inf
        with self.assertRaises(ValueError):
            fit_2pl_irt(Y_inf)

        Y_oob = np.array([[0.0, 1.2], [1.0, 0.5]])
        with self.assertRaises(ValueError):
            fit_2pl_irt(Y_oob)

    def test_fixed_c_3pl_and_model_weights_and_exports(self) -> None:
        import ssr_benchmark_cve.eval_stats as es

        self.assertIn("iid_mean_se", es.__all__)
        rng = np.random.default_rng(123)
        theta = np.linspace(-2.0, 2.0, 28)
        alpha = np.full(32, 2.2)
        alpha[31] = -2.2
        beta = rng.uniform(-1.0, 1.0, size=32)
        beta[31] = 0.0
        c = 0.25
        sig = 1.0 / (1.0 + np.exp(-(np.outer(theta, alpha) - alpha[None, :] * beta[None, :])))
        probs = c + (1.0 - c) * sig
        Y = rng.binomial(10, probs) / 10.0
        weights = np.array([1.0] * 14 + [0.5] * 14)

        irt = fit_2pl_irt(Y, guessing=c, model_weights=weights)
        self.assertTrue(irt["converged"])
        self.assertAlmostEqual(irt["guessing"], 0.25)
        self.assertLess(irt["alpha"][31], -0.5)
        r_w = item_rest_correlations(Y, model_weights=weights)
        self.assertLess(r_w[31], -0.3)

        with self.assertRaises(ValueError):
            fit_2pl_irt(Y, guessing=1.0)
        with self.assertRaises(ValueError):
            fit_2pl_irt(Y, model_weights=np.zeros(28))


if __name__ == "__main__":
    unittest.main()
