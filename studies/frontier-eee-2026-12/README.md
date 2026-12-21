# Frontier EEE Study Receipts (`evaleval/EEE_datastore@f3886fda`, `$0` API)

Offline, zero-API-cost, canary-safe forensic study covering **`181,474` real frontier model judgments** from pinned [`evaleval/EEE_datastore@f3886fdaf954b581475c80254cd6fbf396f85e4f`](https://huggingface.co/datasets/evaleval/EEE_datastore/tree/f3886fdaf954b581475c80254cd6fbf396f85e4f) (`MIT`):

- **Track 1 — GPQA-Diamond (`66` unique models across `16` families x `198` SHA-256 hash-keyed items = `13,068` judgments):**
  Zero GPQA prompt, choice, or answer text is stored. In-RAM inspection of raw completions confirms `0/16` parse failures across all `10` negative-$\alpha$ candidates; `3/198` items (`sha256:090f76b92c72...`, `sha256:b62d19cdcc9b...`, `sha256:d75e9deee22a...`) show `16/16`, `16/16`, and `14/16` top-quartile frontier models converging on a single non-gold option slot (psychometric candidates pending domain-expert review via the official GPQA correction channel).
- **Track 2 — MMLU-Pro (`14` unseen models x `12,029` items = `168,406` judgments):**
  Verified `200/200` unshuffled reference parity against `thisisntjon/mmlu-pro-audit-2026` (`51` excluded invalid items, `8` wrong-gold rekeys). Rekey-Only raises unweighted accuracy significantly on `11/14` models (`+93/-3` = `90` net flips, of which `68/90` come from `6` constant `0/14` wrong-gold items and `22/90` from `2` non-constant items) and causes `gpt-4o` to overtake `o1-mini` (`#8 -> #7` population-weighted); Full-Clean causes `llama-3.3-70b-instruct` to overtake `gpt-4o-2024-08-06` (`#9 -> #8`, `78.87%` vs `78.27%`).

## 1-Second Offline Verification (Zero Dependencies)

```bash
python -O -I studies/frontier-eee-2026-12/verify_frontier_study.py
```

What `verify_frontier_study.py` **recomputes from scratch** (pure stdlib):
- Distinct LF-normalized SHA-256 checksums across all 6 files in `SHA256SUMS.txt` (rejecting duplicates and path aliases).
- Strict canary firewall across all JSON and Markdown files (`0` prompt/answer/canary leaks).
- All 14 MMLU-Pro models' unweighted and Horvitz-Thompson Raw, Rekey-Only, and Full-Clean scores, flips (`+93/-3`), `68/90` constant-rekey attribution, and both HT rank crossovers directly from `mmlu_pro_14x200_zero_text_matrix.json`.
- Closed-form item-rest correlation (`r_it`) for all non-constant audited items (`108` clean, `40` exclude, `2` rekey) and exact Mann-Whitney U / AUROC (`214/216 = 0.9907`).
- All `66 x 198` GPQA-Diamond hash-key counts (`10` neg-$\alpha$, `12` neg-$r_{it}$, `7` inverted quartile) and `0/16` parse-failure checks in `gpqa_parser_and_q7_ablations.json`.

What it **SHA-256 hash-verifies** (rather than re-optimizing):
- Full `12,029`-item 2PL IRT estimates (`AUROC = 0.9827`) and Q7 multi-estimator ablations (`numpy` + `scipy`), reproducible end-to-end by re-running `run_frontier_eee_study.py` and `run_gpqa_parser_and_q7_ablations.py` against `evaleval/EEE_datastore@f3886fda`.

## Related Links

- Interactive explorer & grader spoof lab: https://simoneresearch.com/errata/frontier/
- Upstream governance RFC: https://github.com/evaleval/every_eval_ever/issues/411
- Dispute or verify any erratum: [DISPUTED.md](../../DISPUTED.md)
