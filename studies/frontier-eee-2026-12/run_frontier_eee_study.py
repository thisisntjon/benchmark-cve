"""Zero-cost ($0 API), canary-safe empirical frontier benchmark forensics study using evaleval/EEE_datastore (MIT).

Uses ssr_benchmark_cve (v0.4.0 local candidate @ 7a460707):
  Track 1: 69-model frontier 2PL IRT Broken-Item Radar on GPQA-Diamond (hash-keyed, 0 prompt text persisted)
  Track 2: 14-model frontier Raw vs. Rekey-Only vs. Full-Clean MMLU-Pro re-score (paired 28-stratum clustered CIs +
           Horvitz-Thompson population estimates) + 14x12,032 2PL IRT out-of-panel validation against audited broken items.

Streams JSONL directly from a pinned Hugging Face commit SHA of evaleval/EEE_datastore; never writes raw prompt,
option, answer-text, or chain-of-thought strings to disk.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import sys
import time
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

import numpy as np
from scipy import stats as scipy_stats

REPO_CANDIDATE = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_CANDIDATE) not in sys.path:
    sys.path.insert(0, str(REPO_CANDIDATE))

import ssr_benchmark_cve
from ssr_benchmark_cve.eval_stats.irt_radar import fit_2pl_irt, item_rest_correlations
from ssr_benchmark_cve.eval_stats.paired_stats import paired_comparison, wilson_ci

COHORT_200_PATH = pathlib.Path(os.environ.get("SSR_MMLU_COHORT_200", "mmlu_pro_sample_200.jsonl"))
HYGIENE_PATCH_PATH = pathlib.Path(os.environ.get("SSR_MMLU_HYGIENE_PATCH", "hygiene_patch_b189ec76.json"))
OUT_DIR = pathlib.Path(os.environ.get("SSR_FRONTIER_STUDY_OUT", str(pathlib.Path(__file__).resolve().parent)))
UA = {"User-Agent": "SSR-Errata-Frontier-Study/0.1"}


def http_json(url: str) -> Any:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def stream_jsonl(url: str):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line:
                yield json.loads(line)


def normalize_letter(val: Any) -> str | None:
    if isinstance(val, list):
        if not val:
            return None
        val = val[0]
    if val is None:
        return None
    s = str(val).strip().upper()
    if len(s) == 1 and "A" <= s <= "J":
        return s
    return None


def sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_gpqa_track(hf_sha: str) -> dict[str, Any]:
    print("\n=== TRACK 1: GPQA-DIAMOND (evaleval/EEE_datastore) 2PL IRT RADAR ===")
    tree_url = f"https://huggingface.co/api/datasets/evaleval/EEE_datastore/tree/{hf_sha}/data/gpqa-diamond?recursive=true"
    entries = http_json(tree_url)
    sample_files = sorted(
        [e for e in entries if e.get("path", "").endswith("_samples.jsonl")],
        key=lambda x: x["path"],
    )
    print(f"Found {len(sample_files)} GPQA-Diamond _samples.jsonl files at pinned commit {hf_sha[:12]}")

    # Deduplicate multiple runs of identical provider/model deterministically (keep lexicographically last path)
    by_model_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in sample_files:
        parts = e["path"].split("/")
        # data/gpqa-diamond/<provider>/<model>/<uuid>_samples.jsonl
        model_key = f"{parts[2]}/{parts[3]}" if len(parts) >= 5 else e["path"]
        by_model_key[model_key].append(e)

    selected_files: list[tuple[str, dict[str, Any]]] = []
    skipped_duplicates: list[str] = []
    for mk in sorted(by_model_key):
        runs = sorted(by_model_key[mk], key=lambda x: x["path"])
        selected_files.append((mk, runs[-1]))
        for dup in runs[:-1]:
            skipped_duplicates.append(dup["path"])

    print(f"Unique models: {len(selected_files)} (skipped {len(skipped_duplicates)} duplicate runs)")

    model_scores: dict[str, dict[str, float]] = {}
    item_domains: dict[str, str] = {}
    file_manifest: list[dict[str, Any]] = []

    for idx, (mk, entry) in enumerate(selected_files, start=1):
        path = entry["path"]
        url = f"https://huggingface.co/datasets/evaleval/EEE_datastore/resolve/{hf_sha}/{path}"
        scores: dict[str, float] = {}
        n_rows = 0
        for row in stream_jsonl(url):
            n_rows += 1
            sid_raw = str(row.get("sample_id", ""))
            # Immediately hash sample_id in RAM; NEVER store raw GPQA prompt text!
            ihash = "sha256:" + sha256_str(sid_raw)
            ev = row.get("evaluation") or {}
            sc = ev.get("score")
            if sc is None:
                sc = 1.0 if ev.get("is_correct") else 0.0
            scores[ihash] = float(sc)
            meta = row.get("metadata") or {}
            dom = str(meta.get("domain") or "Unknown")
            if ihash not in item_domains:
                item_domains[ihash] = dom
        model_scores[mk] = scores
        file_manifest.append({"model_key": mk, "path": path, "size_bytes": entry.get("size"), "n_rows": n_rows, "n_unique_items": len(scores)})
        if idx % 15 == 0 or idx == len(selected_files):
            print(f"  Streamed {idx}/{len(selected_files)} models ({mk}: {len(scores)} items)")

    # Keep models with complete common item intersection
    item_counts: dict[str, int] = defaultdict(int)
    for sc in model_scores.values():
        for h in sc:
            item_counts[h] += 1
    max_cov = max(item_counts.values())
    common_items = sorted([h for h, c in item_counts.items() if c == max_cov])
    complete_models = sorted([mk for mk, sc in model_scores.items() if all(h in sc for h in common_items)])
    print(f"Complete matrix: {len(complete_models)} models x {len(common_items)} items (max coverage={max_cov})")

    Y = np.array([[model_scores[mk][h] for h in common_items] for mk in complete_models], dtype=float)
    model_means = Y.mean(axis=1)
    # Sort models by raw accuracy descending for quartile comparisons
    order = np.argsort(-model_means)
    q_size = max(1, len(complete_models) // 4)
    top_q_idx = order[:q_size]
    bot_q_idx = order[-q_size:]

    irt = fit_2pl_irt(Y)
    r_it = item_rest_correlations(Y)
    alpha = irt["alpha"]
    beta = irt["beta"]
    theta = irt["theta"]

    item_rows = []
    for j, h in enumerate(common_items):
        p_all = float(Y[:, j].mean())
        p_top = float(Y[top_q_idx, j].mean())
        p_bot = float(Y[bot_q_idx, j].mean())
        item_rows.append(
            {
                "item_hash": h,
                "domain": item_domains.get(h, "Unknown"),
                "pass_rate_all": round(p_all * 100.0, 2),
                "pass_rate_top_quartile": round(p_top * 100.0, 2),
                "pass_rate_bottom_quartile": round(p_bot * 100.0, 2),
                "top_minus_bottom_pp": round((p_top - p_bot) * 100.0, 2),
                "irt_alpha": round(float(alpha[j]), 4),
                "irt_beta": round(float(beta[j]), 4) if math.isfinite(float(beta[j])) else None,
                "item_rest_r": round(float(r_it[j]), 4) if not math.isnan(float(r_it[j])) else None,
            }
        )

    item_rows_by_alpha = sorted(item_rows, key=lambda x: x["irt_alpha"])
    neg_alpha = [r for r in item_rows_by_alpha if r["irt_alpha"] < 0.0]
    neg_rit = [r for r in item_rows_by_alpha if r["item_rest_r"] is not None and r["item_rest_r"] < 0.0]
    inverted_quartile = [r for r in item_rows_by_alpha if r["top_minus_bottom_pp"] < 0.0]
    near_zero_alpha = [r for r in item_rows_by_alpha if abs(r["irt_alpha"]) < 0.25]

    model_summary = [
        {
            "rank": rank + 1,
            "model_key": complete_models[i],
            "raw_accuracy_pct": round(float(model_means[i]) * 100.0, 2),
            "n_correct": int(round(float(Y[i].sum()))),
            "n_items": len(common_items),
            "irt_theta": round(float(theta[i]), 4),
        }
        for rank, i in enumerate(order)
    ]

    print(
        f"GPQA-Diamond IRT converged={irt['converged']}: "
        f"neg_alpha={len(neg_alpha)}/{len(common_items)}, "
        f"neg_r_it={len(neg_rit)}/{len(common_items)}, "
        f"top_q_worse_than_bot_q={len(inverted_quartile)}/{len(common_items)}"
    )
    return {
        "benchmark": "gpqa-diamond",
        "source_dataset": "evaleval/EEE_datastore",
        "source_commit_sha": hf_sha,
        "source_license": "MIT",
        "canary_policy": "hash_keyed_no_verbatim",
        "n_files_discovered": len(sample_files),
        "skipped_duplicate_runs": skipped_duplicates,
        "n_models_matrix": len(complete_models),
        "n_items_matrix": len(common_items),
        "total_model_item_judgments": int(Y.size),
        "top_quartile_models": [complete_models[i] for i in top_q_idx],
        "bottom_quartile_models": [complete_models[i] for i in bot_q_idx],
        "irt_converged": bool(irt["converged"]),
        "irt_summary": {
            "median_alpha": round(float(np.median(alpha)), 4),
            "min_alpha": round(float(np.min(alpha)), 4),
            "max_alpha": round(float(np.max(alpha)), 4),
            "n_negative_alpha": len(neg_alpha),
            "n_negative_item_rest_r": len(neg_rit),
            "n_top_quartile_worse_than_bottom_quartile": len(inverted_quartile),
            "n_flat_or_inverted_alpha_lt_0_25": sum(1 for r in item_rows if r["irt_alpha"] < 0.25),
        },
        "top_25_lowest_alpha_items": item_rows_by_alpha[:25],
        "top_10_models": model_summary[:10],
        "bottom_5_models": model_summary[-5:],
        "all_items": item_rows_by_alpha,
        "all_models": model_summary,
        "file_manifest": file_manifest,
    }


def run_mmlu_pro_track(hf_sha: str) -> dict[str, Any]:
    print("\n=== TRACK 2: MMLU-PRO (14 FRONTIER MODELS) ERRATA RE-SCORE + 2PL IRT VALIDATION ===")
    cohort_rows = [json.loads(l) for l in COHORT_200_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    cohort_by_qid = {str(r["question_id"]): r for r in cohort_rows}
    cohort_sha = hashlib.sha256(COHORT_200_PATH.read_bytes()).hexdigest()

    hygiene_data = json.loads(HYGIENE_PATCH_PATH.read_text(encoding="utf-8"))
    trailing_space_qids = {
        str(p["question_id"])
        for p in hygiene_data.get("patches", [])
        if p.get("track") == "track_1a_trailing_whitespace_options" and p.get("gold_affected") is True
    }
    print(f"Loaded cohort N={len(cohort_by_qid)} (sha256={cohort_sha[:12]}), trailing_space_gold_qids={len(trailing_space_qids)}")

    tree_url = f"https://huggingface.co/api/datasets/evaleval/EEE_datastore/tree/{hf_sha}/data/MMLU-Pro?recursive=true"
    entries = http_json(tree_url)
    sample_files = sorted(
        [e for e in entries if e.get("path", "").endswith("_samples.jsonl")],
        key=lambda x: x["path"],
    )
    print(f"Found {len(sample_files)} MMLU-Pro _samples.jsonl files at pinned commit {hf_sha[:12]}")

    # Store compact per-model results: only qid -> (is_correct, pred_letter, ref_letter)
    model_all: dict[str, dict[str, tuple[int, str | None, str | None]]] = {}
    file_manifest: list[dict[str, Any]] = []
    ref_parity_checks: dict[str, dict[str, int]] = {}

    for idx, entry in enumerate(sample_files, start=1):
        path = entry["path"]
        parts = path.split("/")
        mk = f"{parts[2]}/{parts[3]}" if len(parts) >= 5 else path
        url = f"https://huggingface.co/datasets/evaleval/EEE_datastore/resolve/{hf_sha}/{path}"
        per_q: dict[str, tuple[int, str | None, str | None]] = {}
        n_rows = 0
        for row in stream_jsonl(url):
            n_rows += 1
            qid = str(row.get("sample_id", "")).strip()
            ev = row.get("evaluation") or {}
            ok = 1 if (ev.get("is_correct") is True or (ev.get("score") or 0) >= 0.5) else 0
            inp = row.get("input") or {}
            out = row.get("output") or {}
            ref_l = normalize_letter(inp.get("reference") if isinstance(inp, dict) else None)
            pred_l = normalize_letter(out.get("raw") if isinstance(out, dict) else None)
            per_q[qid] = (ok, pred_l, ref_l)
        model_all[mk] = per_q

        # Verify unshuffled option-letter parity on the 200-item audited cohort!
        matched = 0
        mismatched = 0
        missing_200 = 0
        for qid, crow in cohort_by_qid.items():
            if qid not in per_q:
                missing_200 += 1
                continue
            _, _, ref_l = per_q[qid]
            if ref_l == str(crow["original_gold"]).strip().upper():
                matched += 1
            else:
                mismatched += 1
        ref_parity_checks[mk] = {"matched": matched, "mismatched": mismatched, "missing": missing_200}
        file_manifest.append({"model_key": mk, "path": path, "size_bytes": entry.get("size"), "n_rows": n_rows, "n_unique_qids": len(per_q)})
        print(f"  [{idx}/{len(sample_files)}] {mk}: n={len(per_q)}, ref_parity={matched}/200 (mismatch={mismatched}, missing={missing_200})")

    # Check strict 200/200 unshuffled reference parity before rekeying
    all_unshuffled = all(v["matched"] == 200 and v["mismatched"] == 0 for v in ref_parity_checks.values())
    print(f"STRICT UNSHUFFLED 200/200 REFERENCE PARITY ACROSS ALL 14 MODELS: {all_unshuffled}")

    # Track 2A: Stratified N=200 Raw vs Rekey-Only vs Full-Clean across all 14 frontier models
    ordered_200_qids = [str(r["question_id"]) for r in cohort_rows]
    clean_149_qids = [str(r["question_id"]) for r in cohort_rows if r["audit_action"] != "exclude"]
    rekey_8_qids = [str(r["question_id"]) for r in cohort_rows if r["audit_action"] == "rekey"]
    exclude_51_qids = [str(r["question_id"]) for r in cohort_rows if r["audit_action"] == "exclude"]

    model_results_200: list[dict[str, Any]] = []
    for mk in sorted(model_all):
        per_q = model_all[mk]
        # Full 12,032 raw score for context
        full_n = len(per_q)
        full_hits = sum(v[0] for v in per_q.values())
        full_raw_pct = full_hits / full_n * 100.0 if full_n else 0.0

        # Trailing-space 140 items vs rest
        ts_present = [qid for qid in trailing_space_qids if qid in per_q]
        ts_acc = (sum(per_q[q][0] for q in ts_present) / len(ts_present) * 100.0) if ts_present else 0.0

        raw_200: list[float] = []
        rekey_200: list[float] = []
        clusters_200: list[str] = []
        weights_200: list[float] = []
        raw_149: list[float] = []
        clean_149: list[float] = []
        weights_149: list[float] = []
        rekey_flips_pos = 0
        rekey_flips_neg = 0
        rekey_unparsed = 0

        for qid in ordered_200_qids:
            crow = cohort_by_qid[qid]
            w = float(crow["weight"])
            st_id = str(crow["stratum_id"])
            ok, pred_l, ref_l = per_q[qid]
            raw_val = 100.0 if ok else 0.0

            if crow["audit_action"] == "rekey" and all_unshuffled:
                rep_gold = str(crow["repaired_gold"]).strip().upper()
                if pred_l is None:
                    rekey_unparsed += 1
                    rk_val = 0.0
                else:
                    rk_val = 100.0 if pred_l == rep_gold else 0.0
                if rk_val > raw_val:
                    rekey_flips_pos += 1
                elif rk_val < raw_val:
                    rekey_flips_neg += 1
            else:
                rk_val = raw_val

            raw_200.append(raw_val)
            rekey_200.append(rk_val)
            clusters_200.append(st_id)
            weights_200.append(w)

            if crow["audit_action"] != "exclude":
                raw_149.append(raw_val)
                clean_149.append(rk_val)
                weights_149.append(w)

        pc_rekey = paired_comparison(rekey_200, raw_200, clusters=clusters_200, alpha=0.05)

        # Exact Horvitz-Thompson population estimates (N_pop = sum(weights_200) = 12,032)
        w_sum_200 = sum(weights_200)
        w_sum_149 = sum(weights_149)
        ht_raw = sum(w * x for w, x in zip(weights_200, raw_200)) / w_sum_200
        ht_rekey = sum(w * x for w, x in zip(weights_200, rekey_200)) / w_sum_200
        ht_clean = sum(w * x for w, x in zip(weights_149, clean_149)) / w_sum_149

        unw_raw = sum(raw_200) / len(raw_200)
        unw_rekey = sum(rekey_200) / len(rekey_200)
        unw_clean = sum(clean_149) / len(clean_149)

        model_results_200.append(
            {
                "model_key": mk,
                "full_12032_raw_pct": round(full_raw_pct, 2),
                "full_12032_hits": full_hits,
                "full_12032_n": full_n,
                "trailing_space_140_acc_pct": round(ts_acc, 2),
                "sample_200_raw_pct": round(unw_raw, 2),
                "sample_200_rekey_only_pct": round(unw_rekey, 2),
                "sample_200_rekey_delta_pp": round(unw_rekey - unw_raw, 2),
                "sample_200_rekey_ci95_clustered": pc_rekey["ci95_paired_clustered"],
                "sample_200_rekey_p_clustered": pc_rekey["p_paired_clustered"],
                "sample_200_rekey_p_mcnemar": pc_rekey["p_mcnemar_sign"],
                "rekey_flips_pos": rekey_flips_pos,
                "rekey_flips_neg": rekey_flips_neg,
                "rekey_unparsed": rekey_unparsed,
                "clean_149_pct": round(unw_clean, 2),
                "unweighted_clean_minus_raw_pp": round(unw_clean - unw_raw, 2),
                "ht_raw_pct": round(ht_raw, 2),
                "ht_rekey_only_pct": round(ht_rekey, 2),
                "ht_rekey_delta_pp": round(ht_rekey - ht_raw, 2),
                "ht_clean_pct": round(ht_clean, 2),
                "ht_clean_delta_pp": round(ht_clean - ht_raw, 2),
            }
        )

    # Compute 14-model rank correlations (Raw HT vs Rekey HT vs Clean HT, and Raw 200 vs Clean 149)
    models_sorted_raw_ht = [m["model_key"] for m in sorted(model_results_200, key=lambda x: -x["ht_raw_pct"])]
    models_sorted_rekey_ht = [m["model_key"] for m in sorted(model_results_200, key=lambda x: -x["ht_rekey_only_pct"])]
    models_sorted_clean_ht = [m["model_key"] for m in sorted(model_results_200, key=lambda x: -x["ht_clean_pct"])]

    raw_vec = [m["ht_raw_pct"] for m in model_results_200]
    rekey_vec = [m["ht_rekey_only_pct"] for m in model_results_200]
    clean_vec = [m["ht_clean_pct"] for m in model_results_200]
    tau_rk, p_tau_rk = scipy_stats.kendalltau(raw_vec, rekey_vec)
    rho_rk, p_rho_rk = scipy_stats.spearmanr(raw_vec, rekey_vec)
    tau_cl, p_tau_cl = scipy_stats.kendalltau(raw_vec, clean_vec)
    rho_cl, p_rho_cl = scipy_stats.spearmanr(raw_vec, clean_vec)

    rank_changes_clean = []
    for m in model_results_200:
        r_raw = models_sorted_raw_ht.index(m["model_key"]) + 1
        r_cl = models_sorted_clean_ht.index(m["model_key"]) + 1
        m["rank_ht_raw"] = r_raw
        m["rank_ht_rekey"] = models_sorted_rekey_ht.index(m["model_key"]) + 1
        m["rank_ht_clean"] = r_cl
        if r_raw != r_cl:
            rank_changes_clean.append({"model_key": m["model_key"], "rank_ht_raw": r_raw, "rank_ht_clean": r_cl, "delta": r_raw - r_cl})

    model_results_200.sort(key=lambda x: -x["ht_raw_pct"])

    # Track 2B: Full 14 x 12,032 2PL IRT Radar + Out-of-Panel Validation against Audited Broken Items!
    common_qids = sorted(set.intersection(*(set(per_q.keys()) for per_q in model_all.values())), key=lambda x: int(x) if x.isdigit() else x)
    ordered_models = sorted(model_all.keys())
    Y_mp = np.array([[float(model_all[mk][q][0]) for q in common_qids] for mk in ordered_models], dtype=float)
    print(f"Fitting 2PL IRT on MMLU-Pro matrix: {Y_mp.shape[0]} frontier models x {Y_mp.shape[1]} items ({Y_mp.size:,} judgments)...")
    t0 = time.perf_counter()
    irt_mp = fit_2pl_irt(Y_mp, maxiter=1500)
    r_it_mp = item_rest_correlations(Y_mp)
    dt_irt = round(time.perf_counter() - t0, 2)
    print(f"MMLU-Pro 2PL IRT done in {dt_irt}s, converged={irt_mp['converged']}, nit={irt_mp['nit']}")

    qid_to_idx = {q: i for i, q in enumerate(common_qids)}
    alpha_mp = irt_mp["alpha"]
    beta_mp = irt_mp["beta"]

    # Out-of-panel psychometric validation on the N=200 audited cohort (BOTH 2PL alpha AND closed-form non-parametric item_rest_r!)
    alphas_clean = [float(alpha_mp[qid_to_idx[q]]) for q in ordered_200_qids if cohort_by_qid[q]["audit_action"] == "clean" and q in qid_to_idx]
    alphas_excl = [float(alpha_mp[qid_to_idx[q]]) for q in exclude_51_qids if q in qid_to_idx]
    alphas_rekey = [float(alpha_mp[qid_to_idx[q]]) for q in rekey_8_qids if q in qid_to_idx]
    alphas_broken_59 = alphas_excl + alphas_rekey

    u_stat, p_mwu = scipy_stats.mannwhitneyu(alphas_broken_59, alphas_clean, alternative="less")
    auroc_broken = 1.0 - float(u_stat) / (len(alphas_broken_59) * len(alphas_clean))
    u_rk, p_mwu_rk = scipy_stats.mannwhitneyu(alphas_rekey, alphas_clean, alternative="less")
    auroc_rekey = 1.0 - float(u_rk) / (len(alphas_rekey) * len(alphas_clean))

    # Closed-form non-parametric item-rest correlation r_it (zero optimization convergence assumptions!)
    rit_clean = [float(r_it_mp[qid_to_idx[q]]) for q in ordered_200_qids if cohort_by_qid[q]["audit_action"] == "clean" and q in qid_to_idx and not math.isnan(float(r_it_mp[qid_to_idx[q]]))]
    rit_excl = [float(r_it_mp[qid_to_idx[q]]) for q in exclude_51_qids if q in qid_to_idx and not math.isnan(float(r_it_mp[qid_to_idx[q]]))]
    rit_rekey = [float(r_it_mp[qid_to_idx[q]]) for q in rekey_8_qids if q in qid_to_idx and not math.isnan(float(r_it_mp[qid_to_idx[q]]))]
    rit_broken = rit_excl + rit_rekey
    u_rit_b, p_rit_b = scipy_stats.mannwhitneyu(rit_broken, rit_clean, alternative="less")
    auroc_rit_broken = 1.0 - float(u_rit_b) / (len(rit_broken) * len(rit_clean))
    u_rit_r, p_rit_r = scipy_stats.mannwhitneyu(rit_rekey, rit_clean, alternative="less")
    auroc_rit_rekey = 1.0 - float(u_rit_r) / (len(rit_rekey) * len(rit_clean))

    neg_rate_clean = sum(1 for a in alphas_clean if a < 0.0) / len(alphas_clean)
    neg_rate_excl = sum(1 for a in alphas_excl if a < 0.0) / len(alphas_excl)
    neg_rate_rekey = sum(1 for a in alphas_rekey if a < 0.0) / len(alphas_rekey)
    neg_rate_broken = sum(1 for a in alphas_broken_59 if a < 0.0) / len(alphas_broken_59)
    neg_rit_clean = sum(1 for r in rit_clean if r < 0.0) / len(rit_clean)
    neg_rit_excl = sum(1 for r in rit_excl if r < 0.0) / len(rit_excl)
    neg_rit_rekey = sum(1 for r in rit_rekey if r < 0.0) / len(rit_rekey)

    # Full 12,032 negative-alpha discovery counts
    all_neg_alpha_idx = [i for i in range(len(common_qids)) if float(alpha_mp[i]) < 0.0]
    all_neg_rit_idx = [i for i in range(len(common_qids)) if not math.isnan(float(r_it_mp[i])) and float(r_it_mp[i]) < 0.0]
    top_25_lowest_mp = []
    for i in np.argsort(alpha_mp)[:25]:
        q = common_qids[int(i)]
        c_info = cohort_by_qid.get(q)
        top_25_lowest_mp.append(
            {
                "question_id": q,
                "pass_rate_14_frontier_pct": round(float(Y_mp[:, int(i)].mean()) * 100.0, 2),
                "irt_alpha": round(float(alpha_mp[int(i)]), 4),
                "irt_beta": round(float(beta_mp[int(i)]), 4) if math.isfinite(float(beta_mp[int(i)])) else None,
                "item_rest_r": round(float(r_it_mp[int(i)]), 4) if not math.isnan(float(r_it_mp[int(i)])) else None,
                "in_audited_200": c_info is not None,
                "audit_action": c_info["audit_action"] if c_info else "unaudited_candidate",
                "audit_category": c_info["audit_category"] if c_info else None,
            }
        )

    print(
        f"OUT-OF-PANEL VALIDATION (14 unseen frontier models on N=200 audited MMLU-Pro):\n"
        f"  [2PL IRT alpha, converged={irt_mp['converged']}, nit={irt_mp['nit']}]\n"
        f"    Clean (n={len(alphas_clean)}):  median alpha={np.median(alphas_clean):+.3f}, alpha<0={neg_rate_clean*100:.1f}%\n"
        f"    Exclude (n={len(alphas_excl)}): median alpha={np.median(alphas_excl):+.3f}, alpha<0={neg_rate_excl*100:.1f}%\n"
        f"    Rekey (n={len(alphas_rekey)}):   median alpha={np.median(alphas_rekey):+.3f}, alpha<0={neg_rate_rekey*100:.1f}%\n"
        f"    Broken59 vs Clean137: p={p_mwu:.2e}, AUROC={auroc_broken:.4f} | Rekey8 vs Clean137: p={p_mwu_rk:.2e}, AUROC={auroc_rekey:.4f}\n"
        f"  [Closed-form item-rest r_it, non-parametric]\n"
        f"    Clean (n={len(rit_clean)}):   median r_it={np.median(rit_clean):+.3f}, r_it<0={neg_rit_clean*100:.1f}%\n"
        f"    Exclude (n={len(rit_excl)}):  median r_it={np.median(rit_excl):+.3f}, r_it<0={neg_rit_excl*100:.1f}%\n"
        f"    Rekey (n={len(rit_rekey)}):    median r_it={np.median(rit_rekey):+.3f}, r_it<0={neg_rit_rekey*100:.1f}%\n"
        f"    Broken vs Clean: p={p_rit_b:.2e}, AUROC={auroc_rit_broken:.4f} | Rekey vs Clean: p={p_rit_r:.2e}, AUROC={auroc_rit_rekey:.4f}\n"
        f"  Full 12,029 corpus: alpha<0={len(all_neg_alpha_idx)} ({len(all_neg_alpha_idx)/len(common_qids)*100:.2f}%), r_it<0={len(all_neg_rit_idx)} ({len(all_neg_rit_idx)/len(common_qids)*100:.2f}%)"
    )

    # Save zero-text compact numeric matrices for standalone offline verification
    matrix_200 = {
        "models": ordered_models,
        "qids": ordered_200_qids,
        "audit_actions": [cohort_by_qid[q]["audit_action"] for q in ordered_200_qids],
        "weights": [float(cohort_by_qid[q]["weight"]) for q in ordered_200_qids],
        "strata": [str(cohort_by_qid[q]["stratum_id"]) for q in ordered_200_qids],
        "raw_hits": [[int(model_all[mk][q][0]) for q in ordered_200_qids] for mk in ordered_models],
        "rekey_hits": [
            [
                (
                    1
                    if (
                        cohort_by_qid[q]["audit_action"] == "rekey"
                        and all_unshuffled
                        and model_all[mk][q][1] == str(cohort_by_qid[q]["repaired_gold"]).strip().upper()
                    )
                    else (0 if cohort_by_qid[q]["audit_action"] == "rekey" else int(model_all[mk][q][0]))
                )
                for q in ordered_200_qids
            ]
            for mk in ordered_models
        ],
    }
    (OUT_DIR / "mmlu_pro_14x200_zero_text_matrix.json").write_text(json.dumps(matrix_200, indent=2) + "\n", encoding="utf-8")

    return {
        "benchmark": "MMLU-Pro",
        "source_dataset": "evaleval/EEE_datastore",
        "source_commit_sha": hf_sha,
        "source_license": "MIT",
        "overlay_cohort_sha256": cohort_sha,
        "trailing_space_gold_qids_count": len(trailing_space_qids),
        "strict_200_unshuffled_reference_parity": all_unshuffled,
        "reference_parity_per_model": ref_parity_checks,
        "n_models": len(ordered_models),
        "n_common_items": len(common_qids),
        "total_model_item_judgments": int(Y_mp.size),
        "rank_stability_ht": {
            "raw_vs_rekey_kendall_tau": round(float(tau_rk), 4),
            "raw_vs_rekey_spearman_rho": round(float(rho_rk), 4),
            "raw_vs_clean_kendall_tau": round(float(tau_cl), 4),
            "raw_vs_clean_spearman_rho": round(float(rho_cl), 4),
            "rank_swaps_raw_vs_clean": rank_changes_clean,
        },
        "models_stratified_200": model_results_200,
        "irt_validation_on_audited_200": {
            "irt_converged": bool(irt_mp["converged"]),
            "irt_nit": int(irt_mp["nit"]),
            "irt_fit_seconds": dt_irt,
            "full_corpus_n_negative_alpha": len(all_neg_alpha_idx),
            "full_corpus_pct_negative_alpha": round(len(all_neg_alpha_idx) / len(common_qids) * 100.0, 2),
            "full_corpus_n_negative_item_rest_r": len(all_neg_rit_idx),
            "full_corpus_pct_negative_item_rest_r": round(len(all_neg_rit_idx) / len(common_qids) * 100.0, 2),
            "clean_137": {
                "n": len(alphas_clean),
                "median_alpha": round(float(np.median(alphas_clean)), 4),
                "pct_negative_alpha": round(neg_rate_clean * 100.0, 2),
                "n_nonconst_r_it": len(rit_clean),
                "median_item_rest_r": round(float(np.median(rit_clean)), 4),
                "pct_negative_item_rest_r": round(neg_rit_clean * 100.0, 2),
            },
            "exclude_51": {
                "n": len(alphas_excl),
                "median_alpha": round(float(np.median(alphas_excl)), 4),
                "pct_negative_alpha": round(neg_rate_excl * 100.0, 2),
                "n_nonconst_r_it": len(rit_excl),
                "median_item_rest_r": round(float(np.median(rit_excl)), 4),
                "pct_negative_item_rest_r": round(neg_rit_excl * 100.0, 2),
            },
            "rekey_8": {
                "n": len(alphas_rekey),
                "median_alpha": round(float(np.median(alphas_rekey)), 4),
                "pct_negative_alpha": round(neg_rate_rekey * 100.0, 2),
                "n_nonconst_r_it": len(rit_rekey),
                "median_item_rest_r": round(float(np.median(rit_rekey)), 4),
                "pct_negative_item_rest_r": round(neg_rit_rekey * 100.0, 2),
            },
            "broken_59_vs_clean_137_mwu_p": float(f"{p_mwu:.4e}"),
            "broken_59_vs_clean_137_auroc": round(auroc_broken, 4),
            "rekey_8_vs_clean_137_mwu_p": float(f"{p_mwu_rk:.4e}"),
            "rekey_8_vs_clean_137_auroc": round(auroc_rekey, 4),
            "item_rest_r_broken_vs_clean_mwu_p": float(f"{p_rit_b:.4e}"),
            "item_rest_r_broken_vs_clean_auroc": round(auroc_rit_broken, 4),
            "item_rest_r_rekey_vs_clean_mwu_p": float(f"{p_rit_r:.4e}"),
            "item_rest_r_rekey_vs_clean_auroc": round(auroc_rit_rekey, 4),
            "top_25_lowest_alpha_across_12032": top_25_lowest_mp,
        },
        "file_manifest": file_manifest,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds_meta = http_json("https://huggingface.co/api/datasets/evaleval/EEE_datastore")
    hf_sha = str(ds_meta["sha"])
    run_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"Pinned evaleval/EEE_datastore commit SHA: {hf_sha} (run_utc={run_utc})")

    gpqa_res = run_gpqa_track(hf_sha)
    mmlu_res = run_mmlu_pro_track(hf_sha)

    results = {
        "schema": "ssr-frontier-eee-study-v1",
        "generated_utc": run_utc,
        "ssr_benchmark_cve_version": ssr_benchmark_cve.__version__,
        "canary_guarantee": "zero prompt, option, answer-text, or chain-of-thought fields persisted; GPQA items are SHA-256 hash-keyed only",
        "gpqa_diamond_69_models": gpqa_res,
        "mmlu_pro_14_models": mmlu_res,
    }

    json_path = OUT_DIR / "frontier_eee_study_results.json"
    raw_json = json.dumps(results, indent=2, allow_nan=False)
    # Canary firewall self-check: ensure ZERO GPQA canary or forbidden prompt/text keys leaked
    for forbidden in ("gpqa:4b24", "Schrödinger cat", "verbatim_prompt", "question_prompt", "plaintext_answer"):
        if forbidden in raw_json:
            raise RuntimeError(f"CANARY LEAK DETECTED: {forbidden}")
    json_path.write_text(raw_json + "\n", encoding="utf-8")

    # Write concise human-readable Markdown report
    lines = [
        "# Frontier Benchmark Forensics on `evaleval/EEE_datastore` (`$0` API, Canary-Safe)",
        "",
        f"- **Generated (UTC):** `{run_utc}`",
        f"- **Pinned Upstream Corpus:** `evaleval/EEE_datastore` @ `{hf_sha}` (`MIT` license, ungated)",
        f"- **Analysis Engine:** `ssr_benchmark_cve` `v{ssr_benchmark_cve.__version__}` (local candidate `7a460707`)",
        "- **Cost & Canary Safety:** `$0.00` API spend, CPU-only, `0` raw GPQA/MMLU prompts or answers persisted (GPQA items SHA-256 hash-keyed in RAM).",
        "",
        "## Track 1: 69-Frontier-Model 2PL IRT Broken-Item Radar on `GPQA-Diamond`",
        f"- **Matrix:** `{gpqa_res['n_models_matrix']}` unique models (spanning `gemma-2-2b-it` through `claude-opus-4-6`, `gemini-3-1-pro-preview`, `deepseek-v4-pro`) x `{gpqa_res['n_items_matrix']}` items = **`{gpqa_res['total_model_item_judgments']:,}` real model judgments**.",
        f"- **2PL IRT Fit:** converged=`{gpqa_res['irt_converged']}`, median discrimination `alpha = {gpqa_res['irt_summary']['median_alpha']}` (range `[{gpqa_res['irt_summary']['min_alpha']}, {gpqa_res['irt_summary']['max_alpha']}]`).",
        f"- **Psychometric Anomaly Flags (unverified candidates — requires domain review, not ground-truth proof):**",
        f"  - Negative IRT discrimination (`alpha < 0`): **`{gpqa_res['irt_summary']['n_negative_alpha']}/{gpqa_res['n_items_matrix']}`** items",
        f"  - Negative item-rest correlation (`r_it < 0`): **`{gpqa_res['irt_summary']['n_negative_item_rest_r']}/{gpqa_res['n_items_matrix']}`** items",
        f"  - Top-quartile frontier models score LOWER than bottom-quartile models: **`{gpqa_res['irt_summary']['n_top_quartile_worse_than_bottom_quartile']}/{gpqa_res['n_items_matrix']}`** items",
        "",
        "### Top 10 Lowest-Discrimination GPQA-Diamond Candidates (Hash-Keyed Only)",
        "| Item Hash (prefix) | Domain | All-Model Pass % | Top-Q Pass % | Bot-Q Pass % | Top-Bot (pp) | IRT `alpha` | Item-Rest `r_it` |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in gpqa_res["top_25_lowest_alpha_items"][:10]:
        lines.append(
            f"| `{r['item_hash'][:19]}...` | {r['domain']} | {r['pass_rate_all']:.1f}% | "
            f"{r['pass_rate_top_quartile']:.1f}% | {r['pass_rate_bottom_quartile']:.1f}% | "
            f"{r['top_minus_bottom_pp']:+.1f} | {r['irt_alpha']:+.3f} | {r['item_rest_r'] if r['item_rest_r'] is not None else 'N/A'} |"
        )

    iv = mmlu_res["irt_validation_on_audited_200"]
    rs = mmlu_res["rank_stability_ht"]
    lines += [
        "",
        "## Track 2: 14-Frontier-Model MMLU-Pro Errata Re-Score & 2PL IRT Out-of-Panel Validation",
        f"- **Matrix:** `{mmlu_res['n_models']}` frontier models x `{mmlu_res['n_common_items']:,}` items = **`{mmlu_res['total_model_item_judgments']:,}` real model judgments**.",
        f"- **Unshuffled Option-Letter Guard:** `200/200` exact `reference == original_gold` match across all 14 models = **`{mmlu_res['strict_200_unshuffled_reference_parity']}`**.",
        f"- **Attribution Split (Headline Guard):** Positive clean deltas reflect BOTH excluding `51` broken items AND rekeying `8` wrong-gold items; unweighted rekey-only deltas and 28-stratum clustered 95% CIs are shown separately.",
        f"- **14-Model Rank Stability (HT):** Raw vs Rekey `tau={rs['raw_vs_rekey_kendall_tau']}`, `rho={rs['raw_vs_rekey_spearman_rho']}`; Raw vs Clean `tau={rs['raw_vs_clean_kendall_tau']}`, `rho={rs['raw_vs_clean_spearman_rho']}` (`{len(rs['rank_swaps_raw_vs_clean'])}` rank swaps).",
        "",
        "| Model | Full 12k Raw | HT Raw | HT Rekey-Only (Delta) | HT Full-Clean (Delta) | Unw Rekey Delta [95% Clust CI] | Flips (+/-) | Rank Raw->Clean |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for m in mmlu_res["models_stratified_200"]:
        ci = m["sample_200_rekey_ci95_clustered"]
        lines.append(
            f"| `{m['model_key']}` | {m['full_12032_raw_pct']:.2f}% | {m['ht_raw_pct']:.2f}% | "
            f"{m['ht_rekey_only_pct']:.2f}% ({m['ht_rekey_delta_pp']:+.2f} pp) | "
            f"{m['ht_clean_pct']:.2f}% ({m['ht_clean_delta_pp']:+.2f} pp) | "
            f"{m['sample_200_rekey_delta_pp']:+.2f} pp [{ci[0]:+.2f}, {ci[1]:+.2f}] | "
            f"+{m['rekey_flips_pos']}/-{m['rekey_flips_neg']} | #{m['rank_ht_raw']}->#{m['rank_ht_clean']} |"
        )

    lines += [
        "",
        "### Out-of-Panel Psychometric Validation (`14` Unseen Frontier Models x `12,029` Items)",
        f"- **2PL IRT Fit (`converged={iv['irt_converged']}`, `nit={iv['irt_nit']}`, `{iv['irt_fit_seconds']}s`):**",
        f"  - Clean Audited Items (`n={iv['clean_137']['n']}`): median `alpha = {iv['clean_137']['median_alpha']:+.4f}`, `alpha < 0` = **`{iv['clean_137']['pct_negative_alpha']:.1f}%`**",
        f"  - Excluded Broken Items (`n={iv['exclude_51']['n']}`): median `alpha = {iv['exclude_51']['median_alpha']:+.4f}`, `alpha < 0` = **`{iv['exclude_51']['pct_negative_alpha']:.1f}%`**",
        f"  - Rekeyed Wrong-Gold Items (`n={iv['rekey_8']['n']}`): median `alpha = {iv['rekey_8']['median_alpha']:+.4f}`, `alpha < 0` = **`{iv['rekey_8']['pct_negative_alpha']:.1f}%`**",
        f"  - Mann-Whitney U (1-sided, broken < clean): All 59 Broken vs 137 Clean **`p = {iv['broken_59_vs_clean_137_mwu_p']:.3e}`, `AUROC = {iv['broken_59_vs_clean_137_auroc']:.4f}`**; 8 Rekeyed vs 137 Clean **`p = {iv['rekey_8_vs_clean_137_mwu_p']:.3e}`, `AUROC = {iv['rekey_8_vs_clean_137_auroc']:.4f}`**.",
        f"- **Closed-Form Non-Parametric Item-Rest Correlation (`r_it`, zero optimization assumptions):**",
        f"  - Clean (`n_nonconst={iv['clean_137']['n_nonconst_r_it']}`): median `r_it = {iv['clean_137']['median_item_rest_r']:+.4f}`, `r_it < 0` = **`{iv['clean_137']['pct_negative_item_rest_r']:.1f}%`**",
        f"  - Excluded (`n_nonconst={iv['exclude_51']['n_nonconst_r_it']}`): median `r_it = {iv['exclude_51']['median_item_rest_r']:+.4f}`, `r_it < 0` = **`{iv['exclude_51']['pct_negative_item_rest_r']:.1f}%`**",
        f"  - Rekeyed (`n_nonconst={iv['rekey_8']['n_nonconst_r_it']}`): median `r_it = {iv['rekey_8']['median_item_rest_r']:+.4f}`, `r_it < 0` = **`{iv['rekey_8']['pct_negative_item_rest_r']:.1f}%`**",
        f"  - Mann-Whitney U (1-sided, broken < clean): All Broken vs Clean **`p = {iv['item_rest_r_broken_vs_clean_mwu_p']:.3e}`, `AUROC = {iv['item_rest_r_broken_vs_clean_auroc']:.4f}`**; Rekeyed vs Clean **`p = {iv['item_rest_r_rekey_vs_clean_mwu_p']:.3e}`, `AUROC = {iv['item_rest_r_rekey_vs_clean_auroc']:.4f}`**.",
        f"- **Full `12,029`-item Discovery Queue:** **`{iv['full_corpus_n_negative_alpha']}` items (`{iv['full_corpus_pct_negative_alpha']:.2f}%`)** have `alpha < 0`, and **`{iv['full_corpus_n_negative_item_rest_r']}` (`{iv['full_corpus_pct_negative_item_rest_r']:.2f}%`)** have `r_it < 0` across these 14 frontier models.",
        "",
        "### Limits & Honest Scope",
        "- GPQA-Diamond negative-discrimination flags are **psychometric anomaly candidates** only; they do not by themselves prove ground-truth key errors without domain verification.",
        "- MMLU-Pro `data/MMLU-Pro` in `EEE_datastore` covers 14 models (2024-2025 generation); newer 2026 models are represented in the 66-model GPQA-Diamond panel (`claude-opus-4-6`, `gemini-3-1-pro-preview`, `deepseek-v4-pro`).",
    ]
    md_path = OUT_DIR / "FRONTIER_EEE_STUDY_REPORT.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    sums_path = OUT_DIR / "SHA256SUMS.txt"
    sum_lines = []
    for p in (json_path, md_path, OUT_DIR / "mmlu_pro_14x200_zero_text_matrix.json", pathlib.Path(__file__)):
        sum_lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}")
    sums_path.write_text("\n".join(sum_lines) + "\n", encoding="utf-8")

    print(f"\nSAVED RECEIPTS TO {OUT_DIR}:")
    print("\n".join(sum_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
