# Empirical Errata Score-Shift Study (December 2026, `eq18s-rev3`)

This self-contained, zero-dependency verification package lets any researcher reproduce the core score-shift calculations from our four-model empirical errata study without private benchmark text, credentials, or model inference.

## Key Finding: Correction Method Can Reverse Score Direction

Using the exact same saved model outputs on our frozen LiveCodeBench audited cohort (`lcb_frozen_54_v1`, `N=54` items, `40` kept after excluding `14` invalid items, `27` clean controls), repairing the execution grader alone versus repairing the grader and excluding invalid items changes the sign of the reported delta on two of four models:

| Model | Grader Correction Alone (`N=40` Same-N) | Grader Correction + Task Filtering (`N=40` vs `N=54` Raw) | Clean Control Flips (`N=27`) |
| --- | ---: | ---: | ---: |
| `qwen2.5-coder:7b` | `+5.00 pp` (`6/40 -> 8/40`) | `-0.37 pp` (`11/54 -> 8/40`) | `0/27` |
| `qwen3:8b` | `+5.00 pp` (`10/40 -> 12/40`) | `+2.22 pp` (`15/54 -> 12/40`) | `0/27` |
| `phi4:14b` | `+2.50 pp` (`11/40 -> 12/40`) | `-1.48 pp` (`17/54 -> 12/40`) | `0/27` |
| `qwen3:14b` | `+7.50 pp` (`14/40 -> 17/40`) | `+7.31 pp` (`19/54 -> 17/40`) | `0/27` |

- **Flip concentration and control invariance:** Across all four models, the `8` positive grader-repair flips (`0` negative flips) occur across `4` distinct opaque tasks (counts `4, 2, 1, 1`), with `0/108` flips on clean controls at equal timeout (`18.0s`).
- **Introduced tie:** Full errata cleaning introduces a tie at rank `#2` between `phi4:14b` and `qwen3:8b` (`12/40`, `30.00%` each; upstream had `phi4:14b` at `17/54` ahead of `qwen3:8b` at `15/54`).
- **MMLU-Pro stratified sample (`N=200 -> 149`, `N_pop=12,032`):** Full overlay cleaning (excluding `51` invalid items plus rekeying `8`) yields Horvitz-Thompson population-weighted deltas of `+3.62 pp` (`qwen2.5-coder:7b`), `+4.41 pp` (`qwen3:8b`), and `+6.85 pp` (`phi4:14b`). Unweighted rekeying alone (`N=200`, zero exclusions) yields `+1.50 / +2.50 / +2.00 pp` (HT-weighted `+1.12 / +1.72 / +1.36 pp`): none of the three reaches exact two-sided McNemar `p < 0.05` (`p = 0.3750, 0.1250, 0.2188`), and all three paired-IID 95% CIs cross zero (note: the stratum-clustered 95% CI for `qwen3:8b` is `[+0.10, +4.90] pp`, `p = 0.0419`).

## Scope and Limits

- `lcb_frozen_54_v1` is a 50/50 difficulty-matched enriched audit cohort (`13` `patch_harness`, `14` `exclude`, `27` clean controls), not an unweighted 1,055-corpus sample.
- Individual same-task confidence intervals on LiveCodeBench include zero; these measurements do not establish that the models improved, nor general leaderboard reordering across larger model panels (`n=4` LCB exact Spearman permutation `p=0.1667`; `n=3` MMLU-Pro exact permutation `p=0.3333`).
- To respect benchmark canary and redistribution hygiene, this package contains **no prompts, no model answers, and no raw execution traces** (`opaque_item_id` SHA-256 hashes and binary outcomes only). The underlying `816` model-item pairs (`2,183` validated `evaleval/every_eval_ever@8ac62fb1` v0.3.0 scoring records) were executed locally with `inspect-ai==0.3.295` and `ssr-benchmark-cve v0.3.0@e2b11ec4` on Ollama (`temperature=0.0`, `seed=20261215`, `$0` API spend).

## Reproduce in One Command (Python 3 Standard Library Only)

```bash
python verify_study.py
```

Expected exit code `0`: checks `SHA256SUMS.txt`, asserts zero forbidden text columns, and reproduces every count, flip distribution, control invariance (`0/108`), sign reversal, introduced `#2` tie, Wilson 95% CI, exact McNemar `p`, Kendall `tau`, Spearman `rho`, exact permutation `p`, and Horvitz-Thompson population-weighted rate.
