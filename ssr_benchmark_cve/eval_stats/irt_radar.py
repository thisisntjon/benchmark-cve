"""2-Parameter Logistic (2PL) / Fixed-c 3PL IRT & item-rest correlation broken-item radar.

Fits P(pass | theta_m, alpha_i, beta_i, c_i) = c_i + (1 - c_i) * sigmoid(alpha_i * theta_m + d_i)
via regularized fractional-Bernoulli MLE (L-BFGS-B) with exact analytical gradients.
Supports sparse matrices with NaN missing entries (masked observed-entry likelihood) and
optional model-family weights to mitigate sibling-checkpoint non-independence.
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


def _validate_matrix(Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(Y, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError("Y must be a 2D (M >= 2, N >= 2) matrix")
    if np.any(np.isinf(arr)):
        raise ValueError("Y must not contain +/-inf entries")
    mask = np.isfinite(arr)
    if not np.all(mask.any(axis=1)):
        raise ValueError("Y contains an all-NaN model row")
    if not np.all(mask.any(axis=0)):
        raise ValueError("Y contains an all-NaN item column")
    finite_vals = arr[mask]
    if np.any((finite_vals < -1e-9) | (finite_vals > 1.0 + 1e-9)):
        raise ValueError("Y finite entries must lie in [0, 1]")
    clipped = np.where(mask, np.clip(arr, 0.0, 1.0), np.nan)
    return clipped, mask


def _normalize_model_weights(model_weights: np.ndarray | None, M: int) -> np.ndarray:
    if model_weights is None:
        return np.ones(M, dtype=np.float64)
    w = np.asarray(model_weights, dtype=np.float64)
    if w.shape != (M,) or not np.all(np.isfinite(w)) or np.any(w <= 0.0):
        raise ValueError(f"model_weights must be a finite positive 1D array of length {M}")
    return w * (M / float(np.sum(w)))


def item_rest_correlations(
    Y: np.ndarray,
    *,
    model_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Leave-one-out Pearson correlation between each item's pass rates and model total score.

    Handles missing entries (`np.nan`) via pairwise observed masking and supports optional
    positive `model_weights` (e.g., inverse model-family size for lineage weighting).

    Args:
        Y: (M, N) array of pass rates in [0, 1] (np.nan permitted for unobserved cells).
        model_weights: Optional (M,) positive weights per model.
    Returns:
        r: (N,) array of item-rest correlations (np.nan for constant or <3-observation items).
    """
    arr, mask = _validate_matrix(Y)
    M, N = arr.shape
    w_all = _normalize_model_weights(model_weights, M)

    y_zero = np.where(mask, arr, 0.0)
    row_sum = y_zero.sum(axis=1)
    row_cnt = mask.sum(axis=1)
    out = np.full(N, np.nan, dtype=np.float64)

    for j in range(N):
        obs = mask[:, j]
        if int(obs.sum()) < 3:
            continue
        other_cnt = row_cnt[obs] - 1
        valid = other_cnt >= 1
        if int(valid.sum()) < 3:
            continue
        idx = np.flatnonzero(obs)[valid]
        y_j = arr[idx, j]
        rest = (row_sum[idx] - y_j) / other_cnt[valid]
        w = w_all[idx]
        w = w / float(np.sum(w))
        my = float(np.sum(w * y_j))
        mr = float(np.sum(w * rest))
        dy = y_j - my
        dr = rest - mr
        vy = float(np.sum(w * dy * dy))
        vr = float(np.sum(w * dr * dr))
        if vy < 1e-12 or vr < 1e-12:
            continue
        out[j] = float(np.sum(w * dy * dr) / np.sqrt(vy * vr))
    return out


def fit_2pl_irt(
    Y: np.ndarray,
    *,
    l2_alpha: float = 0.05,
    l2_beta: float = 0.05,
    l2_theta: float = 0.10,
    maxiter: int = 1500,
    guessing: float | np.ndarray = 0.0,
    model_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit regularized 2PL (or fixed-c 3PL) IRT on pass-rate matrix Y of shape (M models, N items).

    Uses smooth reparameterization logit = alpha_i * theta_m + d_i (where beta_i = -d_i / alpha_i
    when |alpha_i| > 0.1) so the objective is smooth everywhere including alpha_i <= 0.
    Supports missing (`np.nan`) cells via observed-entry masking, fixed lower-asymptote guessing
    floor `guessing` (e.g., 0.25 for 4-option MCQ, 0.10 for 10-option MCQ), and optional
    `model_weights` for family-clustered weighting.
    """
    arr, mask = _validate_matrix(Y)
    M, N = arr.shape
    w = _normalize_model_weights(model_weights, M)

    c_arr = np.broadcast_to(np.asarray(guessing, dtype=np.float64), (N,)).copy()
    if not np.all(np.isfinite(c_arr)) or np.any((c_arr < 0.0) | (c_arr >= 1.0)):
        raise ValueError("guessing must lie in [0, 1)")
    use_3pl = bool(np.any(c_arr > 0.0))

    y_filled = np.where(mask, arr, 0.0)
    mask_f = mask.astype(np.float64)
    w_mask = w[:, None] * mask_f  # (M, N)

    # Initialize theta from observed model means; alpha from clipped item-rest sign
    raw_means = y_filled.sum(axis=1) / mask_f.sum(axis=1)
    theta0 = (raw_means - raw_means.mean()) / (raw_means.std() + 1e-8)
    item_means = np.clip(y_filled.sum(axis=0) / mask_f.sum(axis=0), 0.02, 0.98)
    adj_means = np.clip((item_means - c_arr) / np.maximum(1.0 - c_arr, 1e-6), 0.02, 0.98)
    d0 = np.log(adj_means / (1.0 - adj_means))
    r_it = item_rest_correlations(arr, model_weights=model_weights)
    alpha0 = np.where(np.isnan(r_it), 0.0, np.clip(2.0 * r_it, -2.0, 3.0))

    x0 = np.concatenate([theta0, alpha0, d0])
    eps = 1e-12

    def loss_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        theta = x[:M]
        alpha = x[M : M + N]
        d = x[M + N :]

        logits = np.outer(theta, alpha) + d[None, :]  # (M, N)
        sig = _sigmoid(logits)

        if not use_3pl:
            abs_z = np.abs(logits)
            log1p_exp = np.maximum(logits, 0.0) + np.log1p(np.exp(-abs_z))
            nll = float(np.sum(w_mask * (log1p_exp - y_filled * logits)))
            err = w_mask * (sig - y_filled)
        else:
            p = c_arr[None, :] + (1.0 - c_arr[None, :]) * sig
            p_clip = np.clip(p, eps, 1.0 - eps)
            nll = float(
                -np.sum(
                    w_mask * (y_filled * np.log(p_clip) + (1.0 - y_filled) * np.log(1.0 - p_clip))
                )
            )
            dL_dp = -(y_filled / p_clip - (1.0 - y_filled) / (1.0 - p_clip))
            dp_dz = (1.0 - c_arr[None, :]) * sig * (1.0 - sig)
            err = w_mask * (dL_dp * dp_dz)

        reg = 0.5 * (
            l2_theta * float(np.sum(theta * theta))
            + l2_alpha * float(np.sum(alpha * alpha))
            + l2_beta * float(np.sum(d * d))
        )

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
    if float(np.std(theta)) > 1e-12 and float(np.std(raw_means)) > 1e-12:
        if float(np.corrcoef(theta, raw_means)[0, 1]) < 0:
            theta = -theta
            alpha = -alpha
    t_mean = float(theta.mean())
    t_std = float(theta.std()) + 1e-12
    d = d + alpha * t_mean
    alpha = alpha * t_std
    theta = (theta - t_mean) / t_std

    beta = np.where(np.abs(alpha) > 0.1, np.clip(-d / alpha, -8.0, 8.0), np.nan)

    return {
        "converged": bool(res.success),
        "nit": int(res.nit),
        "loss": float(res.fun),
        "n_observed": int(mask.sum()),
        "n_missing": int(mask.size - mask.sum()),
        "guessing": float(c_arr[0]) if np.allclose(c_arr, c_arr[0]) else c_arr,
        "theta": theta,
        "alpha": alpha,
        "intercept": d,
        "beta": beta,
        "item_rest_r": r_it,
    }
