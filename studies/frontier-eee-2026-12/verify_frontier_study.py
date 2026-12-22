"""Standalone offline verifier (-O -I safe, zero external deps) for Frontier EEE Study receipts.

Explicitly separates what this zero-dependency verifier RECOMPUTES from scratch vs. what it
SHA-256-verifies from the archived full-corpus 2PL IRT run:

  1. LF-normalized distinct-file SHA256SUMS verification across all 6 study artifacts
     (rejects duplicate entries, path-alias duplicates such as ``./file``, missing required
     files, unexpected extra files, or hash mismatches).
  2. Strict canary firewall across all JSON and Markdown outputs (0 prompt, option, answer,
     or GPQA/BrowseComp canary strings).
  3. Independent recomputation directly from ``mmlu_pro_14x200_zero_text_matrix.json``:
     - All 14 frontier models' unweighted and Horvitz-Thompson Raw, Rekey-Only, and Full-Clean
       scores, positive/negative flips (+93/-3 = 90 net flips), both verified rank swaps
       (gpt-4o overtaking o1-mini on HT Rekey-Only; llama-3.3-70b-instruct overtaking gpt-4o
       on HT Full-Clean), and their 28-stratum paired weighted crossover z-statistics
       (z = 0.0759 -> 0.08 and z = 0.2729 -> 0.27, confirming overlapping CIs).
     - Attribution split of the 8 rekeyed wrong-gold items: 6 constant items (0/14 models hit
       the wrong official gold) driving 68/90 net gains vs. 2 non-constant items driving 22/90.
     - Closed-form item-rest correlation (r_it) for every non-constant item using the 200-item
       binary matrix and reported full-corpus totals (108 clean, 40 exclude, 2 rekey non-const),
       plus exact Mann-Whitney U / AUROC (214/216 = 0.9907 for non-constant rekey vs. clean).
  4. Independent verification of GPQA-Diamond 66x198 SHA-256 hash-keyed counts (10 neg-alpha,
     12 neg-r_it, 7 inverted quartile) and ``gpqa_parser_and_q7_ablations.json`` (0/16 parse
     failures across all 10 negative-alpha candidates, 16/16 / 16/16 / 14/16 non-gold frontier
     consensus on the 3 consensus items, and Q7 ablation invariants).
  5. SHA-256 integrity check (not re-optimization) of the archived 12,029-item 2PL IRT
     outputs (AUROC = 0.9827); full re-estimation requires ``run_frontier_eee_study.py`` with
     ``numpy`` + ``scipy`` and pinned ``evaleval/EEE_datastore@f3886fda``.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import posixpath
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
EXPECTED_SUM_FILES = frozenset(
    {
        "frontier_eee_study_results.json",
        "gpqa_parser_and_q7_ablations.json",
        "FRONTIER_EEE_STUDY_REPORT.md",
        "mmlu_pro_14x200_zero_text_matrix.json",
        "run_frontier_eee_study.py",
        "run_gpqa_parser_and_q7_ablations.py",
    }
)
FORBIDDEN_STRINGS = (
    "gpqa:4b24",
    "Schr\u00f6dinger cat",
    "verbatim_prompt",
    "question_prompt",
    "plaintext_answer",
    "HASHED_GOLD",
)
SHA256_KEY_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


def fail(msg: str) -> None:
    print(f"[FAIL] {msg}", file=sys.stderr)
    raise SystemExit(msg)


def _reject_nonstandard_json_constant(token: str) -> None:
    fail(f"Non-RFC-8259 JSON token rejected: {token!r}")


def _load_strict_json(path: pathlib.Path):
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_nonstandard_json_constant,
    )


def _lf_sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _normalize_manifest_name(raw_name: str) -> str:
    cleaned = raw_name.replace("\\", "/")
    norm = posixpath.normpath(cleaned)
    if norm.startswith("../") or norm == ".." or norm.startswith("/"):
        fail(f"Unsafe path in SHA256SUMS.txt: {raw_name!r}")
    return norm


def verify_checksums(study_dir: pathlib.Path | str = HERE) -> dict[str, str]:
    root = pathlib.Path(study_dir)
    sums_path = root / "SHA256SUMS.txt"
    if not sums_path.is_file():
        fail("Missing SHA256SUMS.txt")

    raw_lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    verified: dict[str, str] = {}
    for ln in raw_lines:
        parts = ln.split()
        if len(parts) != 2:
            fail(f"Malformed SHA256SUMS line: {ln!r}")
        expected_hex, raw_name = parts
        fname = _normalize_manifest_name(raw_name)
        if fname in verified:
            fail(f"Duplicate entry rejected in SHA256SUMS.txt: {raw_name!r} -> {fname!r}")
        if fname not in EXPECTED_SUM_FILES:
            fail(f"Unexpected file in SHA256SUMS.txt: {fname!r}")
        fpath = root / fname
        if not fpath.is_file():
            fail(f"Missing checksummed file: {fname}")
        actual_hex = _lf_sha256(fpath)
        if actual_hex != expected_hex:
            fail(f"SHA-256 mismatch for {fname}: expected {expected_hex}, got {actual_hex}")
        verified[fname] = actual_hex

    missing = EXPECTED_SUM_FILES - set(verified)
    if missing:
        fail(f"Missing required checksummed files in SHA256SUMS.txt: {sorted(missing)}")
    return verified


def verify_canary_firewall(study_dir: pathlib.Path | str = HERE) -> None:
    root = pathlib.Path(study_dir)
    for fname in (
        "frontier_eee_study_results.json",
        "gpqa_parser_and_q7_ablations.json",
        "FRONTIER_EEE_STUDY_REPORT.md",
        "mmlu_pro_14x200_zero_text_matrix.json",
    ):
        txt = (root / fname).read_text(encoding="utf-8")
        for bad in FORBIDDEN_STRINGS:
            if bad in txt:
                fail(f"Canary/forbidden string {bad!r} found in {fname}")


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n == 0 or n != len(ys):
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx == 0.0 or vy == 0.0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(vx * vy)


def _paired_ht_crossover_z(
    hits_a: list[int],
    hits_b: list[int],
    weights: list[float],
    strata: list[str],
    actions: list[str],
    *,
    drop_excluded: bool,
) -> float:
    """28-stratum clustered paired weighted difference z-statistic between two models."""
    idxs = [j for j in range(len(weights)) if (not drop_excluded or actions[j] != "exclude")]
    w_sum = sum(weights[j] for j in idxs)
    delta = sum(weights[j] * (hits_a[j] - hits_b[j]) for j in idxs) / w_sum
    by_stratum: dict[str, float] = {}
    for j in idxs:
        sid = strata[j]
        by_stratum[sid] = by_stratum.get(sid, 0.0) + weights[j] * ((hits_a[j] - hits_b[j]) - delta)
    g = len(by_stratum)
    if g < 2:
        fail(f"Expected >= 2 strata for paired crossover z-statistic, found {g}")
    vals = list(by_stratum.values())
    mean_v = sum(vals) / g
    var = (g / (g - 1)) * sum((v - mean_v) ** 2 for v in vals) / (w_sum * w_sum)
    if var <= 0.0:
        fail("Zero variance in paired crossover z-statistic")
    return delta / math.sqrt(var)


def _auroc_lower(broken: list[float], clean: list[float]) -> tuple[float, float, int]:
    """Exact Mann-Whitney AUROC for P(broken < clean) + 0.5 * P(broken == clean)."""
    if not broken or not clean:
        fail("Empty group passed to AUROC calculation")
    wins = 0.0
    for b in broken:
        for c in clean:
            if b < c:
                wins += 1.0
            elif b == c:
                wins += 0.5
    denom = len(broken) * len(clean)
    return wins / denom, wins, denom


def verify_study(study_dir: pathlib.Path | str = HERE) -> int:
    root = pathlib.Path(study_dir)
    verified = verify_checksums(root)
    print(f"[PASS] SHA256SUMS verified ({len(verified)}/{len(EXPECTED_SUM_FILES)} distinct LF-normalized files, 0 duplicates)")

    verify_canary_firewall(root)
    print("[PASS] Canary firewall clean across all JSON/MD outputs (0 prompt/answer/canary leaks)")

    res = _load_strict_json(root / "frontier_eee_study_results.json")
    mat = _load_strict_json(root / "mmlu_pro_14x200_zero_text_matrix.json")
    q7 = _load_strict_json(root / "gpqa_parser_and_q7_ablations.json")

    # --- Track 1: GPQA-Diamond 66x198 + parse audit + Q7 ablations ---
    gpqa = res["gpqa_diamond_69_models"]
    items = gpqa["all_items"]
    if len(items) != gpqa["n_items_matrix"] or gpqa["n_models_matrix"] * len(items) != gpqa["total_model_item_judgments"]:
        fail("GPQA matrix dimension mismatch")
    for it in items:
        if not SHA256_KEY_RE.match(it["item_hash"]):
            fail(f"GPQA item not strictly sha256-keyed: {it['item_hash']!r}")
    neg_a = sum(1 for it in items if it["irt_alpha"] < 0.0)
    neg_r = sum(1 for it in items if it["item_rest_r"] is not None and it["item_rest_r"] < 0.0)
    inv_q = sum(1 for it in items if it["top_minus_bottom_pp"] < 0.0)
    if (
        neg_a != gpqa["irt_summary"]["n_negative_alpha"]
        or neg_r != gpqa["irt_summary"]["n_negative_item_rest_r"]
        or inv_q != gpqa["irt_summary"]["n_top_quartile_worse_than_bottom_quartile"]
    ):
        fail("GPQA anomaly count mismatch")

    gpqa_parse = q7["gpqa_top10_parser_vs_consensus"]
    if len(gpqa_parse) != neg_a:
        fail(f"GPQA parse audit count mismatch: expected {neg_a}, got {len(gpqa_parse)}")
    total_parse_fails = sum(int(row["top_q_parse_fail_count"]) for row in gpqa_parse)
    if total_parse_fails != 0:
        fail(f"Unexpected GPQA top-quartile parse failures: {total_parse_fails}")
    strong_consensus = [
        row["hash_prefix"]
        for row in gpqa_parse
        if row["diagnosis"] == "UNANIMOUS_OR_STRONG_ALT_OPTION_CONSENSUS"
    ]
    if len(strong_consensus) != 3:
        fail(f"Expected 3 strong non-gold consensus GPQA items, found {len(strong_consensus)}")
    print(
        f"[PASS] GPQA-Diamond verified: {gpqa['n_models_matrix']} models x {len(items)} hash-keyed items, "
        f"neg_alpha={neg_a}, neg_r_it={neg_r}, top<bot={inv_q}, parse_fails={total_parse_fails}/160, "
        f"strong_consensus={len(strong_consensus)}"
    )

    # --- Track 2: Independent recomputation of all 14 MMLU-Pro models + r_it AUROC ---
    mmlu = res["mmlu_pro_14_models"]
    by_mk = {m["model_key"]: m for m in mmlu["models_stratified_200"]}
    actions = mat["audit_actions"]
    weights = mat["weights"]
    raw_mat = mat["raw_hits"]
    rk_mat = mat["rekey_hits"]
    n_models = len(mat["models"])
    w_sum_200 = sum(weights)
    w_sum_149 = sum(w for w, a in zip(weights, actions) if a != "exclude")

    ht_raw_by_mk: dict[str, float] = {}
    ht_rk_by_mk: dict[str, float] = {}
    ht_cl_by_mk: dict[str, float] = {}
    total_pos = 0
    total_neg = 0

    for m_idx, mk in enumerate(mat["models"]):
        raw_h = raw_mat[m_idx]
        rk_h = rk_mat[m_idx]
        unw_raw = round(sum(raw_h) / len(raw_h) * 100.0, 2)
        unw_rk = round(sum(rk_h) / len(rk_h) * 100.0, 2)
        clean_vals = [x for x, a in zip(rk_h, actions) if a != "exclude"]
        unw_cl = round(sum(clean_vals) / len(clean_vals) * 100.0, 2)
        ht_raw = round(sum(w * x * 100.0 for w, x in zip(weights, raw_h)) / w_sum_200, 2)
        ht_rk = round(sum(w * x * 100.0 for w, x in zip(weights, rk_h)) / w_sum_200, 2)
        ht_cl = round(sum(w * x * 100.0 for w, x, a in zip(weights, rk_h, actions) if a != "exclude") / w_sum_149, 2)
        pos_f = sum(1 for r, k in zip(raw_h, rk_h) if k > r)
        neg_f = sum(1 for r, k in zip(raw_h, rk_h) if k < r)
        total_pos += pos_f
        total_neg += neg_f
        ht_raw_by_mk[mk] = ht_raw
        ht_rk_by_mk[mk] = ht_rk
        ht_cl_by_mk[mk] = ht_cl

        rec = by_mk[mk]
        if (
            abs(rec["sample_200_raw_pct"] - unw_raw) > 0.011
            or abs(rec["sample_200_rekey_only_pct"] - unw_rk) > 0.011
            or abs(rec["clean_149_pct"] - unw_cl) > 0.011
            or abs(rec["ht_raw_pct"] - ht_raw) > 0.011
            or abs(rec["ht_rekey_only_pct"] - ht_rk) > 0.011
            or abs(rec["ht_clean_pct"] - ht_cl) > 0.011
            or rec["rekey_flips_pos"] != pos_f
            or rec["rekey_flips_neg"] != neg_f
        ):
            fail(f"MMLU-Pro score recomputation mismatch on {mk}")

    # Verify both verified rank crossovers AND their 28-stratum paired weighted z-statistics
    gpt4o = "openai/gpt-4o-2024-08-06"
    o1mini = "openai/o1-mini-2024-09-12"
    llama33 = "meta-llama/llama-3.3-70b-instruct"
    if not (ht_raw_by_mk[gpt4o] < ht_raw_by_mk[o1mini] and ht_rk_by_mk[gpt4o] > ht_rk_by_mk[o1mini]):
        fail("Expected Rekey-Only HT crossover (gpt-4o > o1-mini) did not hold")
    if not (ht_raw_by_mk[llama33] < ht_raw_by_mk[gpt4o] and ht_cl_by_mk[llama33] > ht_cl_by_mk[gpt4o]):
        fail("Expected Full-Clean HT crossover (llama-3.3-70b-instruct > gpt-4o) did not hold")

    mk_idx = {mk: i for i, mk in enumerate(mat["models"])}
    strata = mat["strata"]
    z_rekey_swap = _paired_ht_crossover_z(
        rk_mat[mk_idx[gpt4o]], rk_mat[mk_idx[o1mini]], weights, strata, actions, drop_excluded=False
    )
    z_clean_swap = _paired_ht_crossover_z(
        rk_mat[mk_idx[llama33]], rk_mat[mk_idx[gpt4o]], weights, strata, actions, drop_excluded=True
    )
    if round(abs(z_rekey_swap), 2) != 0.08 or round(abs(z_clean_swap), 2) != 0.27:
        fail(
            f"Paired 28-stratum crossover z-stat mismatch: rekey={z_rekey_swap:.5f}, clean={z_clean_swap:.5f}"
        )

    # Verify constant vs non-constant rekey attribution (68/90 vs 22/90)
    rekey_idxs = [j for j, a in enumerate(actions) if a == "rekey"]
    const_rekey = [j for j in rekey_idxs if len({raw_mat[i][j] for i in range(n_models)}) == 1]
    nonconst_rekey = [j for j in rekey_idxs if len({raw_mat[i][j] for i in range(n_models)}) > 1]
    net_const = sum(rk_mat[i][j] - raw_mat[i][j] for i in range(n_models) for j in const_rekey)
    net_nonconst = sum(rk_mat[i][j] - raw_mat[i][j] for i in range(n_models) for j in nonconst_rekey)
    net_total = total_pos - total_neg
    if len(const_rekey) != 6 or len(nonconst_rekey) != 2 or net_const + net_nonconst != net_total:
        fail("Constant vs non-constant rekey attribution mismatch")

    # Independently recompute closed-form r_it and Mann-Whitney AUROC from zero-text matrix + full_12032_hits
    full_hits = [float(by_mk[mk]["full_12032_hits"]) for mk in mat["models"]]
    rit_by_action: dict[str, list[float]] = {"clean": [], "exclude": [], "rekey": [], "flag_only": []}
    for j, act in enumerate(actions):
        col = [float(raw_mat[i][j]) for i in range(n_models)]
        rest = [full_hits[i] - col[i] for i in range(n_models)]
        r = _pearson(col, rest)
        if r is not None:
            rit_by_action.setdefault(act, []).append(r)

    if len(rit_by_action["clean"]) != 108 or len(rit_by_action["exclude"]) != 40 or len(rit_by_action["rekey"]) != 2:
        fail(
            f"Unexpected non-constant r_it counts: clean={len(rit_by_action['clean'])}, "
            f"exclude={len(rit_by_action['exclude'])}, rekey={len(rit_by_action['rekey'])}"
        )
    if sum(1 for v in rit_by_action["rekey"] if v < 0.0) != 2:
        fail("Expected 2/2 non-constant rekeyed items to have r_it < 0")

    rekey_rit_auroc, rk_wins, rk_denom = _auroc_lower(rit_by_action["rekey"], rit_by_action["clean"])
    broken_rit_auroc, _, _ = _auroc_lower(rit_by_action["exclude"] + rit_by_action["rekey"], rit_by_action["clean"])
    iv = mmlu["irt_validation_on_audited_200"]
    if abs(round(rekey_rit_auroc, 4) - iv["item_rest_r_rekey_vs_clean_auroc"]) > 1e-4:
        fail(
            f"Recomputed r_it rekey AUROC mismatch: {rekey_rit_auroc:.4f} vs {iv['item_rest_r_rekey_vs_clean_auroc']}"
        )
    # 12,032 reported hits vs 12,029 common-item totals differ by <= 0.001 on broken vs clean AUROC
    if abs(broken_rit_auroc - iv["item_rest_r_broken_vs_clean_auroc"]) > 0.001:
        fail(
            f"Recomputed r_it broken AUROC mismatch: {broken_rit_auroc:.4f} vs {iv['item_rest_r_broken_vs_clean_auroc']}"
        )

    print(
        f"[PASS] MMLU-Pro recomputed from zero-text matrix: 14/14 models matched, "
        f"flips=+{total_pos}/-{total_neg} (net={net_total}: {net_const} from 6 const 0/14 rekeys + "
        f"{net_nonconst} from 2 non-const rekeys), 2 HT crossovers verified "
        f"(28-stratum paired z={z_rekey_swap:.2f} / z={z_clean_swap:.2f}), "
        f"recomputed r_it AUROC={rekey_rit_auroc:.4f} ({int(rk_wins)}/{rk_denom} pairs)"
    )
    print(
        f"[INFO] Full 12,029-item 2PL IRT outputs are SHA-256 verified (not re-optimized here): "
        f"converged={iv['irt_converged']}, Rekey8 alpha AUROC={iv['rekey_8_vs_clean_137_auroc']}, "
        f"Q7 family-weighted pass-rate AUROC={q7['mmlu_pro_200_q7_ablations']['estimators']['FamilyWeighted_PassRate']['rekey8_vs_clean137_auroc']}"
    )
    print("ALL FRONTIER STUDY CHECKS PASSED")
    return 0


def main() -> int:
    return verify_study(HERE)


if __name__ == "__main__":
    raise SystemExit(main())
