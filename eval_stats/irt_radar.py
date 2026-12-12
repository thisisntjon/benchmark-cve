"""2-Parameter Logistic (2PL) IRT & item-rest correlation broken-item radar.

Fits P(pass | theta_m, alpha_i, beta_i) = sigmoid(alpha_i * (theta_m - beta_i))
via regularized fractional-Bernoulli MLE (L-BFGS-B) with exact analytical gradients.
Items with negative or near-zero discrimination (alpha_i <= 0 or low item-rest r)
violate monotonicity with model ability and are flagged as broken-item candidates.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def item_rest_correlations(Y: np.ndarray) -> np.ndarray:
    """Leave-one-out Pearson correlation between each item's pass rates and model total score.

    Args:
        Y: (M, N) array of pass rates in [0, 1].
    Returns:
        r: (N,) array of item-rest correlations (np.nan for constant 0% or 100% items).
    """
    Y = np.asarray(Y, dtype=np.float64)
    M, N = Y.shape
    totals = Y.sum(axis=1)  # (M,)
    out = np.full(N, np.nan, dtype=np.float64)
    for j in range(N):
        y_j = Y[:, j]
        if np.std(y_j) < 1e-12:
            continue
        rest = (totals - y_j) / max(1, N - 1)
        if np.std(rest) < 1e-12:
            continue
        out[j] = float(np.corrcoef(y_j, rest)[0, 1])
    return out


def fit_2pl_irt(
    Y: np.ndarray,
    *,
    l2_alpha: float = 0.05,
    l2_beta: float = 0.05,
    l2_theta: float = 0.10,
    maxiter: int = 250,
) -> dict[str, Any]:
    """Fit regularized 2PL IRT on fractional pass-rate matrix Y of shape (M models, N items).

    Uses reparameterization logit = alpha_i * theta_m + d_i (where beta_i = -d_i / alpha_i
    when |alpha_i| > 1e-6) so the objective is smooth everywhere including alpha_i <= 0.
    Model abilities theta are standardized to mean 0, std 1 (oriented with raw model mean)
    after optimization so alpha_i signs are strictly identifiable.
    """
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim != 2:
        raise ValueError("Y must be a 2D (M, N) matrix")
    if np.any((Y < -1e-9) | (Y > 1.0 + 1e-9)):
        raise ValueError("Y entries must lie in [0, 1]")
    Y = np.clip(Y, 0.0, 1.0)
    M, N = Y.shape

    # Initialize theta from standardized model means; alpha from clipped item-rest sign
    raw_means = Y.mean(axis=1)
    theta0 = (raw_means - raw_means.mean()) / (raw_means.std() + 1e-8)
    item_means = np.clip(Y.mean(axis=0), 0.02, 0.98)
    d0 = np.log(item_means / (1.0 - item_means))
    r_it = item_rest_correlations(Y)
    alpha0 = np.where(np.isnan(r_it), 0.0, np.clip(2.0 * r_it, -2.0, 3.0))

    x0 = np.concatenate([theta0, alpha0, d0])

    def loss_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        theta = x[:M]
        alpha = x[M : M + N]
        d = x[M + N :]

        logits = np.outer(theta, alpha) + d[None, :]  # (M, N)
        # Stable softplus: log(1 + exp(z)) = max(z,0) + log1p(exp(-|z|))
        abs_z = np.abs(logits)
        log1p_exp = np.maximum(logits, 0.0) + np.log1p(np.exp(-abs_z))
        nll = float(np.sum(log1p_exp - Y * logits))
        reg = 0.5 * (
            l2_theta * float(np.sum(theta * theta))
            + l2_alpha * float(np.sum(alpha * alpha))
            + l2_beta * float(np.sum(d * d))
        )

        probs = _sigmoid(logits)
        err = probs - Y  # (M, N)

        g_theta = err @ alpha + l2_theta * theta
        g_alpha = err.T @ theta + l2_alpha * alpha
        g_d = err.sum(axis=0) + l2_beta * d

        return nll + reg, np.concatenate([g_theta, g_alpha, g_d])

    res = minimize(
        loss_and_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "ftol": 1e-9},
    )

    theta = res.x[:M].copy()
    alpha = res.x[M : M + N].copy()
    d = res.x[M + N :].copy()

    # Enforce identifiability: orient theta positively with raw_means, mean 0, std 1
    if np.corrcoef(theta, raw_means)[0, 1] < 0:
        theta = -theta
        alpha = -alpha
    t_mean = float(theta.mean())
    t_std = float(theta.std()) + 1e-12
    # Preserve logits: alpha * (theta) + d = (alpha * t_std) * ((theta - t_mean)/t_std) + (d + alpha * t_mean)
    d = d + alpha * t_mean
    alpha = alpha * t_std
    theta = (theta - t_mean) / t_std

    # Difficulty beta_i = -d_i / alpha_i (capped for near-zero alpha)
    beta = np.where(np.abs(alpha) > 0.1, np.clip(-d / alpha, -8.0, 8.0), np.nan)

    return {
        "converged": bool(res.success),
        "nit": int(res.nit),
        "loss": float(res.fun),
        "theta": theta,
        "alpha": alpha,
        "intercept": d,
        "beta": beta,
        "item_rest_r": r_it,
    }
