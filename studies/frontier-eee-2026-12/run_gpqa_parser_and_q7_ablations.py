"""Step 1 ($0 CPU, Canary-Safe):
1. Stream GPQA-Diamond raw completions from pinned evaleval/EEE_datastore@f3886fda in RAM ONLY
   to test whether the 10 negative-alpha items (esp. top-quartile 0/16 items 090f76b92c72 and
   b62d19cdcc9b) are parser/extraction bugs (None/empty) OR genuine unanimous consensus on a
   different option letter! Zero GPQA prompt, option, or answer text is ever printed or saved.
2. Run Track B Q7 psychometric robustness checks on GPQA-Diamond (66 x 198) & MMLU-Pro (14 x 12,029):
   - Model-family weighted item-rest r_it (clustering sibling OpenAI/Google/Anthropic/Qwen/Meta/DeepSeek/Mistral models)
   - Fixed-c 3PL IRT (c=0.25 GPQA-Diamond, c=0.10 MMLU-Pro)
   - 2PL MAP L2 prior sensitivity sweep (l2_alpha in {0.05, 0.5, 5.0}) -> Spearman rho rank stability
   - Subsampling curve on GPQA-Diamond (N in {14, 20, 30, 50, 66}) directly testing Jiang et al. (arXiv:2607.15190)
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import mannwhitneyu, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ssr_benchmark_cve.eval_stats.irt_radar import fit_2pl_irt, item_rest_correlations  # noqa: E402

PINNED_SHA = "f3886fdaf954b581475c80254cd6fbf396f85e4f"
HF_RESOLVE = f"https://huggingface.co/datasets/evaleval/EEE_datastore/resolve/{PINNED_SHA}"


def family_of(model_key: str) -> str:
    prefix = model_key.split("/", 1)[0].lower()
    mapping = {
        "openai": "openai",
        "anthropic": "anthropic",
        "google": "google",
        "deepseek": "deepseek",
        "qwen": "qwen",
        "meta": "meta",
        "meta-llama": "meta",
        "mistral": "mistral",
        "mistralai": "mistral",
        "zai-org": "zai",
        "moonshot": "moonshot",
        "minimax": "minimax",
        "cohere": "cohere",
        "x-ai": "xai",
        "grok": "xai",
        "xiaomi": "xiaomi",
        "amazon": "amazon",
        "nvidia": "nvidia",
        "allenai": "allenai",
    }
    return mapping.get(prefix, prefix)


def fit_fixed_c_3pl(
    Y: np.ndarray,
    c: float = 0.0,
    l2_alpha: float = 0.05,
    l2_beta: float = 0.05,
    l2_theta: float = 0.5,
    maxiter: int = 1500,
    model_weights: np.ndarray | None = None,
) -> dict:
    """2PL / fixed-c 3PL MAP estimator with optional model-family weights."""
    M, N = Y.shape
    w = np.ones(M, dtype=np.float64) if model_weights is None else np.asarray(model_weights, dtype=np.float64)
    w = w * (M / np.sum(w))
    eps = 1e-12

    p_m = np.clip(Y.mean(axis=1), 0.02, 0.98)
    theta0 = np.log(p_m / (1.0 - p_m))
    theta0 -= theta0.mean()
    s = float(theta0.std())
    if s > 1e-6:
        theta0 /= s
    alpha0 = np.ones(N, dtype=np.float64)
    p_j = np.clip(Y.mean(axis=0), 0.02, 0.98)
    beta0 = -np.log(p_j / (1.0 - p_j))
    x0 = np.concatenate([theta0, alpha0, beta0])

    def loss_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        theta = x[:M]
        alpha = x[M : M + N]
        beta = x[M + N :]
        z = np.clip(theta[:, None] * alpha[None, :] - beta[None, :], -30.0, 30.0)
        sig = 1.0 / (1.0 + np.exp(-z))
        p = c + (1.0 - c) * sig
        p_clip = np.clip(p, eps, 1.0 - eps)

        nll = -np.sum(w[:, None] * (Y * np.log(p_clip) + (1.0 - Y) * np.log(1.0 - p_clip)))
        reg = (
            0.5 * l2_theta * float(np.sum(theta * theta))
            + 0.5 * l2_alpha * float(np.sum(alpha * alpha))
            + 0.5 * l2_beta * float(np.sum(beta * beta))
        )
        # d(-log L)/dz = -(Y/p - (1-Y)/(1-p)) * (1-c)*sig*(1-sig)
        # Note for c=0 this simplifies to (sig - Y)
        dL_dp = -(Y / p_clip - (1.0 - Y) / (1.0 - p_clip))
        dp_dz = (1.0 - c) * sig * (1.0 - sig)
        diff = w[:, None] * (dL_dp * dp_dz)

        g_theta = np.sum(diff * alpha[None, :], axis=1) + l2_theta * theta
        g_alpha = np.sum(diff * theta[:, None], axis=0) + l2_alpha * alpha
        g_beta = -np.sum(diff, axis=0) + l2_beta * beta
        return float(nll + reg), np.concatenate([g_theta, g_alpha, g_beta])

    res = minimize(loss_and_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    theta = res.x[:M].copy()
    alpha = res.x[M : M + N].copy()
    beta = res.x[M + N :].copy()

    raw_scores = Y.mean(axis=1)
    if float(np.corrcoef(theta, raw_scores)[0, 1]) < 0:
        theta = -theta
        alpha = -alpha
        beta = -beta
    sd = float(theta.std())
    if sd > 1e-8:
        mu = float(theta.mean())
        theta = (theta - mu) / sd
        beta = beta - alpha * mu
        alpha = alpha * sd
    return {"converged": bool(res.success), "nit": int(res.nit), "alpha": alpha, "theta": theta}


def weighted_item_rest_r(Y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    M, N = Y.shape
    w = weights / np.sum(weights)
    totals = Y.sum(axis=1)
    out = np.full(N, np.nan, dtype=np.float64)
    for j in range(N):
        y = Y[:, j]
        r = (totals - y) / max(N - 1, 1)
        my = float(np.sum(w * y))
        mr = float(np.sum(w * r))
        dy = y - my
        dr = r - mr
        vy = float(np.sum(w * dy * dy))
        vr = float(np.sum(w * dr * dr))
        if vy > 1e-12 and vr > 1e-12:
            out[j] = float(np.sum(w * dy * dr) / math.sqrt(vy * vr))
    return out


def main() -> None:
    study = json.loads((STUDY_DIR / "frontier_eee_study_results.json").read_text(encoding="utf-8"))
    gpqa = study["gpqa_diamond_69_models"]
    top_q_set = set(gpqa["top_quartile_models"])
    bot_q_set = set(gpqa["bottom_quartile_models"])
    target_hashes = {it["item_hash"] for it in gpqa["top_25_lowest_alpha_items"][:10]}
    target_meta = {it["item_hash"]: it for it in gpqa["top_25_lowest_alpha_items"][:10]}

    # Stream all 66 unique GPQA files to inspect parse/answer behavior on target 10 hashes (ZERO text stored!)
    manifest = gpqa["file_manifest"]
    print(f"=== PART 1: GPQA-DIAMOND PARSER VS CONSENSUS AUDIT ({len(manifest)} models x 198 items) ===")
    # Per target hash: record structural stats only (no text, no option content — only normalized choice slot A/B/C/D or PARSE_NONE/OTHER)
    stats_all: dict[str, Counter] = {h: Counter() for h in target_hashes}
    stats_top: dict[str, Counter] = {h: Counter() for h in target_hashes}
    stats_bot: dict[str, Counter] = {h: Counter() for h in target_hashes}
    gold_slot: dict[str, Counter] = {h: Counter() for h in target_hashes}
    score_check: dict[str, list[int]] = {h: [] for h in target_hashes}
    sample_fields_seen: set[str] = set()

    # Also reconstruct the exact 66 x 198 binary matrix for Q7 ablations!
    model_names: list[str] = []
    item_hashes_order: list[str] = [it["item_hash"] for it in gpqa["all_items"]]
    hash_to_col = {h: i for i, h in enumerate(item_hashes_order)}
    Y_gpqa = np.zeros((len(manifest), len(item_hashes_order)), dtype=np.float64)

    def extract_choice_from_raw(raw_out) -> str:
        """Extract ONLY the opaque choice letter OPT_A..OPT_D or PARSE_NONE from raw text in RAM."""
        if raw_out is None:
            return "RAW_NONE"
        if isinstance(raw_out, list):
            raw_out = raw_out[0] if raw_out else ""
        s = str(raw_out).strip()
        if not s:
            return "RAW_EMPTY"
        # Look for canonical answer patterns near the end of the response
        tail = s[-400:]
        patterns = [
            r"(?:final\s+answer|correct\s+answer|the\s+answer)\s*(?:is|:)\s*\*?\*?\s*\(?([A-D])\)?\b",
            r"\\boxed\{\s*\(?([A-D])\)?\s*\}",
            r"\bANSWER\s*:\s*\(?([A-D])\)?\b",
            r"^\s*\(?([A-D])\)?\s*\.?\s*$",
        ]
        for pat in patterns:
            matches = re.findall(pat, tail, flags=re.IGNORECASE | re.MULTILINE)
            if matches:
                return f"OPT_{matches[-1].upper()}"
        # Fallback: last standalone capital A-D in last 80 chars
        tail_short = s[-80:]
        m2 = re.findall(r"(?<![A-Za-z])[\(\[\*]*([A-D])[\)\]\*]*(?![A-Za-z])", tail_short)
        if m2:
            return f"OPT_{m2[-1]}"
        return "NO_LETTER_PARSED"

    for mi, entry in enumerate(manifest):
        mkey = entry["model_key"]
        model_names.append(mkey)
        url = f"{HF_RESOLVE}/{entry['path']}"
        req = urllib.request.Request(url, headers={"User-Agent": "ssr-forensics-audit/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            for raw_line in resp:
                row = json.loads(raw_line.decode("utf-8"))
                if mi == 0 and len(sample_fields_seen) == 0:
                    sample_fields_seen.update(row.keys())
                    if isinstance(row.get("output"), dict):
                        sample_fields_seen.update("output." + k for k in row["output"].keys())
                    if isinstance(row.get("evaluation"), dict):
                        sample_fields_seen.update("evaluation." + k for k in row["evaluation"].keys())
                    if isinstance(row.get("input"), dict):
                        sample_fields_seen.update("input." + k for k in row["input"].keys())
                # Match the exact hash scheme used by run_frontier_eee_study.py
                sid = str(row.get("sample_id") or row.get("sample_hash") or "")
                h = "sha256:" + hashlib.sha256(sid.encode("utf-8")).hexdigest()
                col = hash_to_col.get(h)
                ev = row.get("evaluation") or {}
                is_corr = 1.0 if (ev.get("is_correct") or float(ev.get("score") or 0) >= 0.5) else 0.0
                if col is not None:
                    Y_gpqa[mi, col] = is_corr
                if h in target_hashes:
                    score_check[h].append(int(is_corr))
                    out_obj = row.get("output") or {}
                    inp_obj = row.get("input") or {}
                    ref = inp_obj.get("reference")
                    raw_out = out_obj.get("raw")
                    tag = extract_choice_from_raw(raw_out)
                    ref_s = str(ref[0] if isinstance(ref, list) and ref else ref or "").strip().upper()
                    ref_norm = f"OPT_{ref_s}" if ref_s in ("A", "B", "C", "D") else f"REF_{len(ref_s)}"
                    gold_slot[h][ref_norm] += 1
                    stats_all[h][tag] += 1
                    if mkey in top_q_set:
                        stats_top[h][tag] += 1
                    if mkey in bot_q_set:
                        stats_bot[h][tag] += 1
        if (mi + 1) % 22 == 0 or mi + 1 == len(manifest):
            print(f"  Streamed {mi+1}/{len(manifest)} GPQA files")

    print("  Row schema fields seen (keys only):", sorted(sample_fields_seen))

    gpqa_parser_report = []
    for it in gpqa["top_25_lowest_alpha_items"][:10]:
        h = it["item_hash"]
        top_c = dict(stats_top[h])
        bot_c = dict(stats_bot[h])
        all_c = dict(stats_all[h])
        top_n = sum(top_c.values())
        top_parse_fail = sum(v for k, v in top_c.items() if "NONE" in k or "EMPTY" in k)
        top_letter_counts = {k: v for k, v in top_c.items() if k.startswith("OPT_")}
        top_modal_share = max(top_letter_counts.values(), default=0) / max(top_n, 1)
        diagnosis = (
            "PARSER_EXTRACTION_FAILURE"
            if top_parse_fail >= max(4, top_n // 2)
            else "UNANIMOUS_OR_STRONG_ALT_OPTION_CONSENSUS"
            if top_modal_share >= 0.75 and it["pass_rate_top_quartile"] <= 12.5
            else "MIXED_DISTRACTOR_OR_AMBIGUOUS"
        )
        rec = {
            "hash_prefix": h[7:19],
            "domain": it["domain"],
            "irt_alpha": it["irt_alpha"],
            "top_q_pass_pct": it["pass_rate_top_quartile"],
            "bot_q_pass_pct": it["pass_rate_bottom_quartile"],
            "top_q_parse_fail_count": top_parse_fail,
            "top_q_total": top_n,
            "top_q_slot_distribution": top_c,
            "bot_q_slot_distribution": bot_c,
            "gold_slot_counts": dict(gold_slot[h]),
            "diagnosis": diagnosis,
        }
        gpqa_parser_report.append(rec)
        print(
            f"  {rec['hash_prefix']} ({rec['domain']:9s}) alpha={rec['irt_alpha']:6.3f} "
            f"TopQ={rec['top_q_pass_pct']:5.1f}% BotQ={rec['bot_q_pass_pct']:5.1f}% | "
            f"TopParseFail={top_parse_fail}/{top_n} | TopDist={top_c} | Gold={dict(gold_slot[h])} -> {diagnosis}"
        )

    # === PART 2: Q7 PSYCHOMETRIC ABLATIONS ON GPQA (66 x 198) ===
    print("\n=== PART 2: Q7 PSYCHOMETRIC ABLATIONS ON GPQA-DIAMOND (66 x 198) ===")
    fams = [family_of(m) for m in model_names]
    fam_counts = Counter(fams)
    fam_weights = np.array([1.0 / fam_counts[f] for f in fams], dtype=np.float64)
    print(f"  Unique model families ({len(fam_counts)}): {dict(fam_counts)}")

    fit_2pl_005 = fit_fixed_c_3pl(Y_gpqa, c=0.0, l2_alpha=0.05)
    fit_2pl_050 = fit_fixed_c_3pl(Y_gpqa, c=0.0, l2_alpha=0.5)
    fit_2pl_500 = fit_fixed_c_3pl(Y_gpqa, c=0.0, l2_alpha=5.0)
    fit_3pl_025 = fit_fixed_c_3pl(Y_gpqa, c=0.25, l2_alpha=0.05)
    fit_2pl_fam = fit_fixed_c_3pl(Y_gpqa, c=0.0, l2_alpha=0.05, model_weights=fam_weights)
    fit_3pl_fam = fit_fixed_c_3pl(Y_gpqa, c=0.25, l2_alpha=0.05, model_weights=fam_weights)
    rit_unw = item_rest_correlations(Y_gpqa)
    rit_fam = weighted_item_rest_r(Y_gpqa, fam_weights)

    rho_005_050 = float(spearmanr(fit_2pl_005["alpha"], fit_2pl_050["alpha"]).statistic)
    rho_005_500 = float(spearmanr(fit_2pl_005["alpha"], fit_2pl_500["alpha"]).statistic)
    rho_2pl_3pl = float(spearmanr(fit_2pl_005["alpha"], fit_3pl_025["alpha"]).statistic)
    rho_2pl_fam = float(spearmanr(fit_2pl_005["alpha"], fit_2pl_fam["alpha"]).statistic)
    rho_rit_fam = float(spearmanr(rit_unw, rit_fam).statistic)

    top10_2pl = set(np.argsort(fit_2pl_005["alpha"])[:10].tolist())
    top10_3pl = set(np.argsort(fit_3pl_025["alpha"])[:10].tolist())
    top10_fam = set(np.argsort(fit_2pl_fam["alpha"])[:10].tolist())
    top10_3pl_fam = set(np.argsort(fit_3pl_fam["alpha"])[:10].tolist())
    top10_rit_fam = set(np.argsort(rit_fam)[:10].tolist())

    print(f"  Prior sweep Spearman rho: (0.05 vs 0.5)={rho_005_050:.4f}, (0.05 vs 5.0)={rho_005_500:.4f}")
    print(f"  2PL vs Fixed-c=0.25 3PL: Spearman rho={rho_2pl_3pl:.4f}, neg_alpha 3PL={int(np.sum(fit_3pl_025['alpha']<0))}, top-10 overlap={len(top10_2pl & top10_3pl)}/10")
    print(f"  2PL vs Family-weighted 2PL: Spearman rho={rho_2pl_fam:.4f}, neg_alpha={int(np.sum(fit_2pl_fam['alpha']<0))}, top-10 overlap={len(top10_2pl & top10_fam)}/10")
    print(f"  2PL vs Family-weighted 3PL(c=0.25): neg_alpha={int(np.sum(fit_3pl_fam['alpha']<0))}, top-10 overlap={len(top10_2pl & top10_3pl_fam)}/10")
    print(f"  Unweighted r_it vs Family-weighted r_it: Spearman rho={rho_rit_fam:.4f}, neg_r_it_fam={int(np.sum(rit_fam<0))}, top-10 overlap={len(top10_2pl & top10_rit_fam)}/10")

    # Subsampling stability curve (N in {14, 20, 30, 50} vs full N=66) — answering Jiang et al. (2607.15190)
    rng = np.random.default_rng(20261219)
    ref_top10 = set(np.argsort(fit_3pl_fam["alpha"])[:10].tolist())
    subsample_results = {}
    for n_sub in (14, 20, 30, 50):
        recalls_rit = []
        recalls_2pl = []
        for _ in range(25):
            idx = rng.choice(Y_gpqa.shape[0], size=n_sub, replace=False)
            Ys = Y_gpqa[idx]
            rs = item_rest_correlations(Ys)
            # Replace NaN (constant items) with +1.0 for negative-tail sorting
            rs_rank = np.where(np.isfinite(rs), rs, 1.0)
            top10_r = set(np.argsort(rs_rank)[:10].tolist())
            recalls_rit.append(len(top10_r & ref_top10) / 10.0)
            f2 = fit_fixed_c_3pl(Ys, c=0.0, l2_alpha=0.5, maxiter=400)
            top10_a = set(np.argsort(f2["alpha"])[:10].tolist())
            recalls_2pl.append(len(top10_a & ref_top10) / 10.0)
        subsample_results[str(n_sub)] = {
            "mean_top10_recall_rit": round(float(np.mean(recalls_rit)), 4),
            "mean_top10_recall_2pl": round(float(np.mean(recalls_2pl)), 4),
        }
        print(f"  Subsample N={n_sub:2d} (25 draws vs N=66 family-3PL top-10): r_it recall={np.mean(recalls_rit):.3f} vs 2PL recall={np.mean(recalls_2pl):.3f}")

    # === PART 3: Q7 ABLATIONS ON MMLU-PRO 14x200 ZERO-TEXT MATRIX ===
    print("\n=== PART 3: Q7 PSYCHOMETRIC ABLATIONS ON MMLU-PRO (14 models x 200 audited) ===")
    mat = json.loads((STUDY_DIR / "mmlu_pro_14x200_zero_text_matrix.json").read_text(encoding="utf-8"))
    mmlu_models = list(mat["models"])
    labels = list(mat["audit_actions"])
    Y_m = np.asarray(mat["raw_hits"], dtype=np.float64)

    m_fams = [family_of(mk) for mk in mmlu_models]
    m_fam_counts = Counter(m_fams)
    m_fam_w = np.array([1.0 / m_fam_counts[f] for f in m_fams], dtype=np.float64)
    print(f"  MMLU-Pro model families ({len(m_fam_counts)}): {dict(m_fam_counts)}")

    m_2pl_005 = fit_fixed_c_3pl(Y_m, c=0.0, l2_alpha=0.05)
    m_2pl_050 = fit_fixed_c_3pl(Y_m, c=0.0, l2_alpha=0.5)
    m_2pl_500 = fit_fixed_c_3pl(Y_m, c=0.0, l2_alpha=5.0)
    m_3pl_010 = fit_fixed_c_3pl(Y_m, c=0.10, l2_alpha=0.5)
    m_3pl_fam = fit_fixed_c_3pl(Y_m, c=0.10, l2_alpha=0.5, model_weights=m_fam_w)
    # Also test simple pass-rate baseline (upper-asymptote proxy: universal-0% broken items!)
    pass_rate = Y_m.mean(axis=0)
    pass_rate_fam = (Y_m * (m_fam_w[:, None] / m_fam_w.sum())).sum(axis=0)

    clean_idx = [j for j, a in enumerate(labels) if a == "clean"]
    broken_idx = [j for j, a in enumerate(labels) if a in ("exclude", "rekey")]
    rekey_idx = [j for j, a in enumerate(labels) if a == "rekey"]

    def auroc_low(scores: np.ndarray, pos_idx: list[int], neg_idx: list[int]) -> tuple[float, float]:
        pos = scores[pos_idx]
        neg = scores[neg_idx]
        u = mannwhitneyu(pos, neg, alternative="less")
        auroc = 1.0 - float(u.statistic) / (len(pos) * len(neg))
        return round(auroc, 4), float(u.pvalue)

    mmlu_ablations = {}
    for name, vec in [
        ("2PL_l2_0.05", m_2pl_005["alpha"]),
        ("2PL_l2_0.50", m_2pl_050["alpha"]),
        ("2PL_l2_5.00", m_2pl_500["alpha"]),
        ("FixedC3PL_c0.10_l2_0.50", m_3pl_010["alpha"]),
        ("FamilyWeighted_3PL_c0.10", m_3pl_fam["alpha"]),
        ("RawPassRate_CeilingProxy", pass_rate),
        ("FamilyWeighted_PassRate", pass_rate_fam),
    ]:
        auc_b, p_b = auroc_low(vec, broken_idx, clean_idx)
        auc_r, p_r = auroc_low(vec, rekey_idx, clean_idx)
        mmlu_ablations[name] = {
            "broken59_vs_clean137_auroc": auc_b,
            "broken59_vs_clean137_p": p_b,
            "rekey8_vs_clean137_auroc": auc_r,
            "rekey8_vs_clean137_p": p_r,
        }
        print(f"  {name:26s} | Broken59 AUROC={auc_b:.4f} (p={p_b:.2e}) | Rekey8 AUROC={auc_r:.4f} (p={p_r:.2e})")

    out_path = STUDY_DIR / "gpqa_parser_and_q7_ablations.json"
    out = {
        "schema": "ssr-q7-ablation-and-gpqa-parser-audit-v1",
        "pinned_eee_commit": PINNED_SHA,
        "canary_guarantee": "zero GPQA prompt, option, or answer text persisted; only opaque option slot labels (OPT_A..D / NONE) and aggregate statistics",
        "gpqa_top10_parser_vs_consensus": gpqa_parser_report,
        "gpqa_q7_ablations": {
            "n_models": len(model_names),
            "n_families": len(fam_counts),
            "family_counts": dict(fam_counts),
            "prior_sweep_rho_005_050": round(rho_005_050, 4),
            "prior_sweep_rho_005_500": round(rho_005_500, 4),
            "rho_2pl_vs_3pl_c025": round(rho_2pl_3pl, 4),
            "rho_2pl_vs_family_2pl": round(rho_2pl_fam, 4),
            "rho_rit_unw_vs_family": round(rho_rit_fam, 4),
            "neg_alpha_2pl": int(np.sum(fit_2pl_005["alpha"] < 0)),
            "neg_alpha_3pl_c025": int(np.sum(fit_3pl_025["alpha"] < 0)),
            "neg_alpha_family_2pl": int(np.sum(fit_2pl_fam["alpha"] < 0)),
            "neg_alpha_family_3pl": int(np.sum(fit_3pl_fam["alpha"] < 0)),
            "top10_overlap_2pl_3pl": len(top10_2pl & top10_3pl),
            "top10_overlap_2pl_fam2pl": len(top10_2pl & top10_fam),
            "top10_overlap_2pl_fam3pl": len(top10_2pl & top10_3pl_fam),
            "subsampling_vs_n66_fam3pl": subsample_results,
        },
        "mmlu_pro_200_q7_ablations": {
            "n_models": len(mmlu_models),
            "n_families": len(m_fam_counts),
            "family_counts": dict(m_fam_counts),
            "n_clean": len(clean_idx),
            "n_broken": len(broken_idx),
            "n_rekey": len(rekey_idx),
            "estimators": mmlu_ablations,
        },
    }
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
