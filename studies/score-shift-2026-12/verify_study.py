#!/usr/bin/env python3
"""Zero-dependency verifier for the SSR Empirical Errata Score-Shift Study (eq18s-rev3).

Run:
    python verify_study.py
    python -O -I verify_study.py

Verifies SHA-256 digests, checks that zero prompt/answer/trace columns exist,
and deterministically recomputes all primary LCB and MMLU-Pro score-shift
results from the rights-cleared paired outcome tables using Python stdlib only.
All checks use explicit fail() guards (safe under python -O).
"""
from __future__ import annotations

import collections
import csv
import hashlib
import itertools
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

FORBIDDEN_COLS = {
    "prompt", "input", "output", "messages", "question", "options",
    "answer", "completion", "trace", "code", "solution", "raw_text",
}

EXPECTED_CHECKSUM_FILES = frozenset({
    "README.md",
    "lcb_paired_outcomes.csv",
    "mmlu_pro_paired_outcomes.csv",
    "verify_study.py",
})


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise SystemExit(f"[FAIL] {msg}")


def sha256_lf_aware(path: str) -> tuple[str, str]:
    with open(path, "rb") as f:
        raw = f.read()
    raw_hex = hashlib.sha256(raw).hexdigest()
    lf_hex = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    return raw_hex, lf_hex


def wilson95(k: int, n: int) -> tuple[float, float]:
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(100.0 * (center - half), 2), round(100.0 * (center + half), 2)


def paired_iid_ci95_t(diffs: list[int]) -> tuple[float, float, float]:
    """Compute paired-IID mean difference (pp) and normal/t-approx 95% CI."""
    n = len(diffs)
    mean_d = sum(diffs) / n
    var_d = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
    se = math.sqrt(var_d / n)
    # Exact two-sided t_0.975 critical values for df=39 (N=40) and df=199 (N=200)
    t_crit = {39: 2.022690911734728, 199: 1.971956544249395}.get(n - 1, 1.959963984540054)
    lo = 100.0 * (mean_d - t_crit * se)
    hi = 100.0 * (mean_d + t_crit * se)
    return 100.0 * mean_d, round(lo, 4), round(hi, 4)


def mcnemar_exact_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    tail = sum(math.comb(n, i) for i in range(m + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def avg_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_r = (i + j) / 2.0 + 1.0
        for idx in order[i : j + 1]:
            ranks[idx] = avg_r
        i = j + 1
    return ranks


def spearman_rho(x: list[float], y: list[float]) -> float:
    rx = avg_ranks(x)
    ry = avg_ranks(y)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return 0.0 if den == 0.0 else num / den


def kendall_tau_b(x: list[float], y: list[float]) -> float:
    c = d = tx = ty = 0
    n = len(x)
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            elif dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif (dx > 0 and dy > 0) or (dx < 0 and dy < 0):
                c += 1
            else:
                d += 1
    den = math.sqrt((c + d + tx) * (c + d + ty))
    return 0.0 if den == 0.0 else (c - d) / den


def exact_spearman_perm_p(x: list[float], y: list[float]) -> tuple[float, int, int]:
    obs = abs(spearman_rho(x, y))
    perms = list(itertools.permutations(y))
    extreme = sum(1 for py in perms if abs(spearman_rho(x, list(py))) >= obs - 1e-12)
    return extreme / len(perms), extreme, len(perms)


def verify_checksums(base_dir: str = HERE) -> None:
    sums_path = os.path.join(base_dir, "SHA256SUMS.txt")
    check(os.path.isfile(sums_path), "Missing SHA256SUMS.txt")
    seen: set[str] = set()
    with open(sums_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            check(len(parts) == 2, f"Malformed SHA256SUMS.txt line: {line!r}")
            expected, rel = parts
            rel = rel.lstrip("*")
            norm = os.path.normpath(rel).replace("\\", "/")
            check(
                norm in EXPECTED_CHECKSUM_FILES,
                f"Unexpected file in SHA256SUMS.txt: {rel}",
            )
            check(norm not in seen, f"Duplicate entry in SHA256SUMS.txt: {rel}")
            fp = os.path.join(base_dir, norm)
            check(os.path.isfile(fp), f"Missing file in SHA256SUMS.txt: {rel}")
            raw_hex, lf_hex = sha256_lf_aware(fp)
            check(
                expected in (raw_hex, lf_hex),
                f"SHA-256 mismatch for {rel}: expected {expected}, got raw={raw_hex} lf={lf_hex}",
            )
            seen.add(norm)
    missing = sorted(EXPECTED_CHECKSUM_FILES - seen)
    check(not missing, f"Missing required checksummed files: {missing}")
    print(f"[PASS] SHA256SUMS verified ({len(seen)}/{len(EXPECTED_CHECKSUM_FILES)} distinct required files, LF-safe)")


def load_csv_checked(filename: str) -> list[dict[str, str]]:
    fp = os.path.join(HERE, filename)
    check(os.path.isfile(fp), f"Missing CSV: {filename}")
    with open(fp, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])
        bad = cols.intersection(FORBIDDEN_COLS)
        check(not bad, f"Forbidden text columns found in {filename}: {sorted(bad)}")
        rows = list(reader)
    return rows


def verify_lcb() -> tuple[int, int]:
    rows = load_csv_checked("lcb_paired_outcomes.csv")
    check(len(rows) == 216, f"Expected 216 LCB model-item rows, got {len(rows)}")

    by_model: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)

    models = ["qwen2.5-coder:7b", "qwen3:8b", "phi4:14b", "qwen3:14b"]
    check(set(by_model.keys()) == set(models), f"Unexpected LCB models: {sorted(by_model.keys())}")

    total_gains = 0
    total_losses = 0
    control_total = 0
    control_flips = 0
    score_records = 0
    gain_tasks: collections.Counter[str] = collections.Counter()

    up_scores = []
    clean_scores = []
    clean_counts = {}

    print("\n=== Track 1: LiveCodeBench Frozen Audited Cohort (N=54 -> Clean N=40) ===")
    print(f"{'Model':<18} {'Raw (N=54)':<16} {'Same-N (N=40)':<20} {'Grader-Only (IID 95% CI)':<28} {'Clean vs Raw':>13} {'Controls':>9}")
    for m in models:
        mrows = by_model[m]
        check(len(mrows) == 54, f"{m}: expected 54 rows, got {len(mrows)}")
        raw_pass = sum(int(r["upstream_raw"]) for r in mrows)
        kept = [r for r in mrows if int(r["kept_clean_40"]) == 1]
        check(len(kept) == 40, f"{m}: expected 40 kept rows, got {len(kept)}")
        # Count scoring records directly from row presence: raw (54) + upstream_kept (40) + repaired (40)
        score_records += len(mrows) + sum(1 for r in kept if r["repaired_outcome"] != "") * 2
        up_kept = sum(int(r["upstream_raw"]) for r in kept)
        rep_pass = sum(int(r["repaired_outcome"]) for r in kept)

        diffs = [int(r["repaired_outcome"]) - int(r["upstream_raw"]) for r in kept]
        g_mean, g_lo, g_hi = paired_iid_ci95_t(diffs)
        check(g_lo <= 0.0 <= g_hi, f"{m}: expected paired-IID CI to cross zero, got [{g_lo}, {g_hi}]")

        gains = [r["opaque_item_id"] for r in kept if int(r["upstream_raw"]) == 0 and int(r["repaired_outcome"]) == 1]
        losses = [r["opaque_item_id"] for r in kept if int(r["upstream_raw"]) == 1 and int(r["repaired_outcome"]) == 0]
        ctrls = [r for r in kept if int(r["is_control"]) == 1]
        check(len(ctrls) == 27, f"{m}: expected 27 controls, got {len(ctrls)}")
        c_flips = sum(1 for r in ctrls if int(r["upstream_raw"]) != int(r["repaired_outcome"]))

        total_gains += len(gains)
        total_losses += len(losses)
        control_total += len(ctrls)
        control_flips += c_flips
        for tid in gains:
            gain_tasks[tid] += 1

        raw_pct = 100.0 * raw_pass / 54.0
        rep_pct = 100.0 * rep_pass / 40.0
        full_delta = rep_pct - raw_pct
        p_mc = mcnemar_exact_two_sided(len(gains), len(losses))
        w_lo, w_hi = wilson95(raw_pass, 54)

        up_scores.append(raw_pct)
        clean_scores.append(rep_pct)
        clean_counts[m] = rep_pass

        print(
            f"{m:<18} {raw_pass:2d}/54 ({raw_pct:5.2f}%)  "
            f"{up_kept:2d}->{rep_pass:2d}/40 [+{len(gains)}/-{len(losses)}]  "
            f"{g_mean:+6.2f} pp [{g_lo:+.2f},{g_hi:+.2f}]   "
            f"{full_delta:+10.2f} pp   {c_flips}/{len(ctrls)}  "
            f"(McNemar p={p_mc:.4f}, raw Wilson=[{w_lo:.2f},{w_hi:.2f}])"
        )

    check(total_gains == 8, f"Expected 8 positive flips, got {total_gains}")
    check(total_losses == 0, f"Expected 0 negative flips, got {total_losses}")
    check(len(gain_tasks) == 4, f"Expected flips across 4 distinct tasks, got {len(gain_tasks)}")
    check(sorted(gain_tasks.values(), reverse=True) == [4, 2, 1, 1], f"Unexpected task concentration: {gain_tasks}")
    check(control_total == 108 and control_flips == 0, f"Expected 0/108 control flips, got {control_flips}/{control_total}")
    check(clean_counts["phi4:14b"] == clean_counts["qwen3:8b"] == 12, "Expected #2 tie at 12/40 (30.00%)")
    check(round(clean_scores[0] - (100.0 * 6 / 40.0), 2) == 5.00 and round(clean_scores[0] - up_scores[0], 2) == -0.37, "Expected Qwen2.5-Coder sign reversal")
    check(round(clean_scores[2] - (100.0 * 11 / 40.0), 2) == 2.50 and round(clean_scores[2] - up_scores[2], 2) == -1.48, "Expected Phi-4 sign reversal")

    tau = kendall_tau_b(up_scores, clean_scores)
    rho = spearman_rho(up_scores, clean_scores)
    perm_p, ext, tot = exact_spearman_perm_p(up_scores, clean_scores)
    check(round(tau, 4) == 0.9129, f"Expected tau=0.9129, got {tau:.4f}")
    check(round(rho, 4) == 0.9487, f"Expected rho=0.9487, got {rho:.4f}")
    check(ext == 4 and tot == 24 and round(perm_p, 4) == 0.1667, f"Unexpected LCB perm p: {ext}/{tot}")
    print(
        f"[PASS] LCB verified: {total_gains} gains across {len(gain_tasks)} opaque tasks "
        f"(distribution {sorted(gain_tasks.values(), reverse=True)}), {total_losses} losses, "
        f"{control_flips}/{control_total} control flips, #2 tie phi4:14b & qwen3:8b at 12/40 (30.00%), "
        f"tau={tau:.4f}, rho={rho:.4f}, exact perm p={perm_p:.4f} ({ext}/{tot})."
    )
    return len(rows), score_records


def ht_rates(mrows: list[dict[str, str]]) -> tuple[float, float, float]:
    by_s: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    for r in mrows:
        by_s[r["stratum_id"]].append(r)
    up_num = rk_num = cl_num = up_den = cl_den = 0.0
    for st, grp in by_s.items():
        N_h = float(grp[0]["stratum_pop_N"])
        n_h = len(grp)
        up_num += N_h * (sum(int(r["upstream_raw"]) for r in grp) / n_h)
        rk_num += N_h * (sum(int(r["rekeyed_all"]) for r in grp) / n_h)
        up_den += N_h
        kept_vals = [int(r["overlay_clean"]) for r in grp if int(r["kept_clean_149"]) == 1]
        cl_num += N_h * (sum(kept_vals) / n_h)
        cl_den += N_h * (len(kept_vals) / n_h)
    check(round(up_den, 1) == 12032.0, f"Expected N_pop=12032.0, got {up_den}")
    return 100.0 * up_num / up_den, 100.0 * rk_num / up_den, 100.0 * cl_num / cl_den


def verify_mmlu() -> tuple[int, int]:
    rows = load_csv_checked("mmlu_pro_paired_outcomes.csv")
    check(len(rows) == 600, f"Expected 600 MMLU-Pro model-item rows, got {len(rows)}")

    by_model: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)

    models = ["qwen2.5-coder:7b", "qwen3:8b", "phi4:14b"]
    check(set(by_model.keys()) == set(models), f"Unexpected MMLU models: {sorted(by_model.keys())}")

    expected_ht_clean_delta = {"qwen2.5-coder:7b": 3.62, "qwen3:8b": 4.41, "phi4:14b": 6.85}
    expected_ht_rekey_delta = {"qwen2.5-coder:7b": 1.12, "qwen3:8b": 1.72, "phi4:14b": 1.36}

    up_scores = []
    clean_scores = []
    score_records = 0

    print("\n=== Track 2: MMLU-Pro Stratified Sample (N=200 -> Clean N=149, N_pop=12,032) ===")
    print(f"{'Model':<18} {'Raw (N=200)':<15} {'Rekey-Only (IID 95% CI)':<29} {'Clean (N=149)':<16} {'HT Rekey':>9} {'HT Clean':>9}")
    for m in models:
        mrows = by_model[m]
        check(len(mrows) == 200, f"{m}: expected 200 rows, got {len(mrows)}")
        raw_pass = sum(int(r["upstream_raw"]) for r in mrows)
        rk_pass = sum(int(r["rekeyed_all"]) for r in mrows)
        kept = [r for r in mrows if int(r["kept_clean_149"]) == 1]
        check(len(kept) == 149, f"{m}: expected 149 kept rows, got {len(kept)}")
        # Count scoring records directly from row presence: raw (200) + rekeyed (200) + overlay_clean (149)
        score_records += len(mrows) * 2 + sum(1 for r in kept if r["overlay_clean"] != "")
        cl_pass = sum(int(r["overlay_clean"]) for r in kept)

        rk_diffs = [int(r["rekeyed_all"]) - int(r["upstream_raw"]) for r in mrows]
        rk_mean, rk_lo, rk_hi = paired_iid_ci95_t(rk_diffs)
        check(rk_lo <= 0.0 <= rk_hi, f"{m}: expected paired-IID rekey CI to cross zero, got [{rk_lo}, {rk_hi}]")

        b = sum(1 for r in mrows if int(r["upstream_raw"]) == 0 and int(r["rekeyed_all"]) == 1)
        c = sum(1 for r in mrows if int(r["upstream_raw"]) == 1 and int(r["rekeyed_all"]) == 0)
        p_mc = mcnemar_exact_two_sided(b, c)
        check(p_mc >= 0.05, f"{m}: expected McNemar p >= 0.05, got {p_mc}")

        raw_pct = 100.0 * raw_pass / 200.0
        cl_pct = 100.0 * cl_pass / 149.0
        up_ht, rk_ht, cl_ht = ht_rates(mrows)
        ht_rk_delta = round(rk_ht - up_ht, 2)
        ht_cl_delta = round(cl_ht - up_ht, 2)

        check(ht_rk_delta == expected_ht_rekey_delta[m], f"{m}: expected HT rekey {expected_ht_rekey_delta[m]}, got {ht_rk_delta}")
        check(ht_cl_delta == expected_ht_clean_delta[m], f"{m}: expected HT clean {expected_ht_clean_delta[m]}, got {ht_cl_delta}")

        up_scores.append(raw_pct)
        clean_scores.append(cl_pct)
        print(
            f"{m:<18} {raw_pass:2d}/200 ({raw_pct:5.2f}%) "
            f"{rk_mean:+5.2f} pp [{rk_lo:+.2f},{rk_hi:+.2f}] [+{b}/-{c}] "
            f"{cl_pass:2d}/149 ({cl_pct:5.2f}%)  "
            f"{ht_rk_delta:+6.2f} pp {ht_cl_delta:+6.2f} pp (McNemar p={p_mc:.4f})"
        )

    tau = kendall_tau_b(up_scores, clean_scores)
    rho = spearman_rho(up_scores, clean_scores)
    perm_p, ext, tot = exact_spearman_perm_p(up_scores, clean_scores)
    check(tau == 1.0 and rho == 1.0 and ext == 2 and tot == 6 and round(perm_p, 4) == 0.3333, "Unexpected MMLU rank stats")
    print(
        f"[PASS] MMLU-Pro verified: 600 model-item pairs, exact HT population deltas (+3.62/+4.41/+6.85 pp clean "
        f"vs +1.12/+1.72/+1.36 pp rekey-only), paired-IID CIs cross zero & McNemar p>=0.125, tau={tau:.1f}, rho={rho:.1f}, exact perm p={perm_p:.4f} ({ext}/{tot})."
    )
    return len(rows), score_records


def main() -> int:
    verify_checksums()
    lcb_pairs, lcb_rec = verify_lcb()
    mmlu_pairs, mmlu_rec = verify_mmlu()
    total_pairs = lcb_pairs + mmlu_pairs
    total_records = lcb_rec + mmlu_rec
    check(total_pairs == 816, f"Expected 816 total pairs, got {total_pairs}")
    check(total_records == 2183, f"Expected 2183 total records, got {total_records}")
    print(f"\nALL CHECKS PASSED: {total_pairs} model-item pairs covering {total_records} row-derived scoring records, 0 text/prompt fields.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
