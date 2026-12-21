# Frontier Benchmark Forensics on `evaleval/EEE_datastore` (`$0` API, Canary-Safe)

- **Generated (UTC):** `2026-12-19T04:17:55Z`
- **Pinned Upstream Corpus:** `evaleval/EEE_datastore` @ `f3886fdaf954b581475c80254cd6fbf396f85e4f` (`MIT` license, ungated)
- **Analysis Engine:** `ssr_benchmark_cve` `v0.4.0` (local candidate `7a460707`)
- **Cost & Canary Safety:** `$0.00` API spend, CPU-only, `0` raw GPQA/MMLU prompts or answers persisted (GPQA items SHA-256 hash-keyed in RAM).

## Track 1: 69-Frontier-Model 2PL IRT Broken-Item Radar on `GPQA-Diamond`
- **Matrix:** `66` unique models (spanning `gemma-2-2b-it` through `claude-opus-4-6`, `gemini-3-1-pro-preview`, `deepseek-v4-pro`) x `198` items = **`13,068` real model judgments**.
- **2PL IRT Fit:** converged=`True`, median discrimination `alpha = 2.8076` (range `[-3.5362, 12.0]`).
- **Psychometric Anomaly Flags (unverified candidates — requires domain review, not ground-truth proof):**
  - Negative IRT discrimination (`alpha < 0`): **`10/198`** items
  - Negative item-rest correlation (`r_it < 0`): **`12/198`** items
  - Top-quartile frontier models score LOWER than bottom-quartile models: **`7/198`** items

### Top 10 Lowest-Discrimination GPQA-Diamond Candidates (Hash-Keyed Only)
| Item Hash (prefix) | Domain | All-Model Pass % | Top-Q Pass % | Bot-Q Pass % | Top-Bot (pp) | IRT `alpha` | Item-Rest `r_it` |
|---|---|---:|---:|---:|---:|---:|---:|
| `sha256:090f76b92c72...` | Biology | 16.7% | 0.0% | 56.2% | -56.2 | -3.536 | -0.6051 |
| `sha256:b62d19cdcc9b...` | Physics | 24.2% | 0.0% | 43.8% | -43.8 | -1.690 | -0.4174 |
| `sha256:3b4db5bc8511...` | Chemistry | 10.6% | 6.2% | 18.8% | -12.5 | -0.922 | -0.225 |
| `sha256:774cc2294da6...` | Chemistry | 27.3% | 12.5% | 43.8% | -31.2 | -0.493 | -0.1779 |
| `sha256:d75e9deee22a...` | Biology | 1.5% | 0.0% | 0.0% | +0.0 | -0.455 | 0.0211 |
| `sha256:a94c5f10f902...` | Chemistry | 7.6% | 6.2% | 12.5% | -6.2 | -0.436 | -0.1224 |
| `sha256:8c9941788457...` | Chemistry | 30.3% | 25.0% | 43.8% | -18.8 | -0.399 | -0.2107 |
| `sha256:9a5a427fca84...` | Chemistry | 10.6% | 6.2% | 12.5% | -6.2 | -0.332 | -0.0801 |
| `sha256:ba059fb3b9e2...` | Chemistry | 36.4% | 37.5% | 37.5% | +0.0 | -0.091 | -0.0605 |
| `sha256:9d8eb4e311d3...` | Chemistry | 37.9% | 43.8% | 37.5% | +6.2 | -0.073 | -0.0302 |

## Track 2: 14-Frontier-Model MMLU-Pro Errata Re-Score & 2PL IRT Out-of-Panel Validation
- **Matrix:** `14` frontier models x `12,029` items = **`168,406` real model judgments**.
- **Unshuffled Option-Letter Guard:** `200/200` exact `reference == original_gold` match across all 14 models = **`True`**.
- **Attribution Split (Headline Guard):** Positive clean deltas reflect BOTH excluding `51` broken items AND rekeying `8` wrong-gold items; unweighted rekey-only deltas and 28-stratum clustered 95% CIs are shown separately.
- **14-Model Rank Stability (HT):** Raw vs Rekey `tau=0.978`, `rho=0.9956`; Raw vs Clean `tau=0.978`, `rho=0.9956` (`2` rank swaps).

| Model | Full 12k Raw | HT Raw | HT Rekey-Only (Delta) | HT Full-Clean (Delta) | Unw Rekey Delta [95% Clust CI] | Flips (+/-) | Rank Raw->Clean |
|---|---:|---:|---:|---:|---|---:|---:|
| `openai/o4-mini-2025-04-16` | 82.74% | 82.10% | 84.21% (+2.11 pp) | 90.21% (+8.11 pp) | +4.00 pp [+1.39, +6.61] | +8/-0 | #1->#1 |
| `openai/o3-mini-2025-01-31` | 79.15% | 80.58% | 82.54% (+1.96 pp) | 90.18% (+9.59 pp) | +3.50 pp [+1.39, +5.61] | +7/-0 | #2->#2 |
| `google/gemini-2.0-flash-001` | 78.11% | 80.03% | 81.77% (+1.74 pp) | 89.21% (+9.18 pp) | +3.50 pp [+0.86, +6.14] | +7/-0 | #3->#3 |
| `anthropic/claude-3-7-sonnet-20250219` | 80.91% | 79.32% | 81.43% (+2.11 pp) | 87.54% (+8.22 pp) | +4.00 pp [+1.39, +6.61] | +8/-0 | #4->#4 |
| `deepseek/deepseek-chat` | 74.66% | 74.49% | 76.45% (+1.96 pp) | 83.86% (+9.37 pp) | +3.50 pp [+1.39, +5.61] | +7/-0 | #5->#5 |
| `grok/grok-2-1212` | 74.12% | 74.27% | 76.23% (+1.96 pp) | 82.62% (+8.35 pp) | +3.50 pp [+1.39, +5.61] | +7/-0 | #6->#6 |
| `openai/o1-mini-2024-09-12` | 74.18% | 72.38% | 73.74% (+1.36 pp) | 81.01% (+8.63 pp) | +2.00 pp [-0.34, +4.34] | +5/-1 | #7->#7 |
| `openai/gpt-4o-2024-08-06` | 73.77% | 71.96% | 74.07% (+2.11 pp) | 78.27% (+6.31 pp) | +4.00 pp [+1.39, +6.61] | +8/-0 | #8->#9 |
| `meta-llama/llama-3.3-70b-instruct` | 70.97% | 71.48% | 73.07% (+1.59 pp) | 78.87% (+7.39 pp) | +3.00 pp [+0.92, +5.08] | +6/-0 | #9->#8 |
| `mistral/mistral-large-latest` | 69.86% | 67.91% | 69.73% (+1.81 pp) | 75.43% (+7.52 pp) | +3.50 pp [+0.89, +6.11] | +7/-0 | #10->#10 |
| `qwen/qwen-2.5-vl-72b-instruct` | 64.94% | 62.13% | 63.49% (+1.36 pp) | 69.62% (+7.49 pp) | +2.00 pp [-0.34, +4.34] | +5/-1 | #11->#11 |
| `mistral/mistral-small-latest` | 66.52% | 60.15% | 62.26% (+2.11 pp) | 67.91% (+7.75 pp) | +4.00 pp [+1.39, +6.61] | +8/-0 | #12->#12 |
| `openai/gpt-4o-mini-2024-07-18` | 62.88% | 59.25% | 60.70% (+1.45 pp) | 64.75% (+5.49 pp) | +3.00 pp [+0.40, +5.60] | +6/-0 | #13->#13 |
| `meta-llama/llama-3.2-90b-vision-instruct` | 61.85% | 55.14% | 55.77% (+0.63 pp) | 61.43% (+6.29 pp) | +1.50 pp [-0.63, +3.63] | +4/-1 | #14->#14 |

### Out-of-Panel Psychometric Validation (`14` Unseen Frontier Models x `12,029` Items)
- **2PL IRT Fit (`converged=True`, `nit=975`, `11.09s`):**
  - Clean Audited Items (`n=137`): median `alpha = +4.2881`, `alpha < 0` = **`10.9%`**
  - Excluded Broken Items (`n=51`): median `alpha = -0.0296`, `alpha < 0` = **`51.0%`**
  - Rekeyed Wrong-Gold Items (`n=8`): median `alpha = -26.3459`, `alpha < 0` = **`100.0%`**
  - Mann-Whitney U (1-sided, broken < clean): All 59 Broken vs 137 Clean **`p = 6.988e-14`, `AUROC = 0.8328`**; 8 Rekeyed vs 137 Clean **`p = 2.207e-06`, `AUROC = 0.9827`**.
- **Closed-Form Non-Parametric Item-Rest Correlation (`r_it`, zero optimization assumptions):**
  - Clean (`n_nonconst=108`): median `r_it = +0.4113`, `r_it < 0` = **`7.4%`**
  - Excluded (`n_nonconst=40`): median `r_it = +0.2356`, `r_it < 0` = **`30.0%`**
  - Rekeyed (`n_nonconst=2`): median `r_it = -0.3242`, `r_it < 0` = **`100.0%`**
  - Mann-Whitney U (1-sided, broken < clean): All Broken vs Clean **`p = 1.472e-05`, `AUROC = 0.7201`**; Rekeyed vs Clean **`p = 9.120e-03`, `AUROC = 0.9907`**.
- **Full `12,029`-item Discovery Queue:** **`2064` items (`17.16%`)** have `alpha < 0`, and **`1434` (`11.92%`)** have `r_it < 0` across these 14 frontier models.

### Limits & Honest Scope
- GPQA-Diamond negative-discrimination flags are **psychometric anomaly candidates** only; they do not by themselves prove ground-truth key errors without domain verification.
- MMLU-Pro `data/MMLU-Pro` in `EEE_datastore` covers 14 models (2024-2025 generation); newer 2026 models are represented in the 66-model GPQA-Diamond panel (`claude-opus-4-6`, `gemini-3-1-pro-preview`, `deepseek-v4-pro`).
