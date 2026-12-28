# Offline Queue Evaluation, Short-Interval Calibration, and Model Trade-Offs

This report documents an end-to-end empirical study of Wortzeit's German vocabulary recall model on the prepared Duolingo learning traces (`1,452,597` sessions across `1,162,072` training, `145,264` validation, and `145,261` test rows). It addresses two questions left open by earlier iterations:

1. **Offline Queue / Ranking Evaluation:** How effectively does predicted forgetting risk prioritize words learners actually miss within a realistic daily review budget (such as Wortzeit's default cap of `10` cards/day) or within a single study session, compared to elapsed-time due-order, historical error rate, random order, calibrated Half-Life Regression (HLR), and gradient-boosted trees?
2. **Short-Interval Over-Calibration & Model Trade-Offs:** Why did the previous logistic regression (`v1`) overestimate recall by `+14.05` percentage points (pp) on intervals under one minute (`< 1 min`), can a compact browser-ready model fix it without regressing elsewhere, and how much predictive quality is sacrificed relative to heavyweight tabular models (`HistGradientBoosting`, `LightGBM`) and calibrated `HLR`?

> **Evaluation discipline note:** All exploratory diagnostics, feature design, regularization choices, and model selection were locked strictly on the chronological `train` and `validation` splits (`hlr-comparison/data/expected_splits.json`), with leak-free chronological post-calibration (`train_fit` -> `train_cal`) for two-stage baselines. As documented in [evaluation/README.md](README.md), the chronological `test` split was already used in earlier project iterations; here it serves as a single locked verification run for pre-committed choices rather than a brand-new unseen cohort.

---

## Executive Summary

- **Offline queue ordering beats elapsed-time and random order by a wide, statistically significant margin.** On held-out test daily unique-word queues where the daily budget binds (`n > 10`, `2,218` user-days with forgetting events), Wortzeit's new compact model (`pwl_interactions_v3`, `116` scalar weights, `9.7 KB` browser bundle) catches **31.55%** of all forgotten words inside the top-10 daily slots (95% user-cluster bootstrap CI `[30.17%, 33.08%]`), compared to **26.62%** for random order (`+4.93 pp` / `+18.5%` relative, CI `[+4.32, +5.61] pp`) and **25.19%** for sorting by longest elapsed time (`+6.36 pp` / `+25.2%` relative, CI `[+5.57, +7.17] pp`). Within-day NDCG@10 rises from `0.2671` (elapsed time) and `0.2844` (random) to **`0.3515`**, and the model outperforms elapsed-time ranking for **58.5%** of individual learners on AUROC (`2,703` learners) and **52.8% vs. 27.8% loss** on Capture@10 (`1,975` learners; `19.4%` ties).
- **Simpson's paradox explains why naive elapsed-time due-order underperforms random within a day.** Across the full pooled dataset, longer elapsed time correlates positively with forgetting (`r = +0.0401`, pooled AUROC `0.5561`). Within a single learner's day, however, words with longer gaps have higher prior accuracy (`mean r = +0.0766` across `2,632` user-days) because well-mastered words earn longer spacing; consequently, sorting by elapsed time alone yields within-day AUROC **`0.4887`** (`95% CI [0.4823, 0.4954]`), slightly worse than random (`0.5000`), even when restricted strictly to multi-day due-like intervals (`delta >= 1 day`, AUROC `0.4821`).
- **The `< 1 min` calibration bias (`+14.05 pp`) is caused by forcing global monotonicity onto an observational retry dip.** Fine-grained interval profiling shows that observed recall is **non-monotonic below 3 minutes** on both `train` and `validation` (and confirmed on `test`): recall drops sharply to **69.2–78.5%** at `30–90 s` (associated with shorter aborted/failed lessons and ~2× higher prior error rates), recovers to **92.0–93.0%** at `2–5 min`, and decays smoothly from `3 min` onward. Even heavyweight globally monotonic GBDTs (`LightGBM mono` and `HistGradientBoosting mono`) stay stuck at **`+12.37` to `+13.43 pp`** bias on `< 1 min`.
- **Our validation-selected compact model (`pwl_interactions_v3`) closes 75% of the test log-loss gap to `LightGBM` at ~90× lower weight and cuts `< 1 min` bias to `+0.73 pp`.** Using piecewise-linear time segments (flat `<= 30 s`, unconstrained `30–180 s`, strictly non-increasing `>= 180 s`), history/word-length splines, and major-POS interactions (`116` scalar parameters, `9.7 KB` in `web/model-parameters.js`), test log loss drops from **`0.32815`** (`v1`) to **`0.32679`** (`-0.00136`, 95% user-cluster CI `[-0.00183, -0.00090]` across `3,327` learners), outperforming both globally monotonic GBDT models (`0.32709` / `0.32714`) and landing just `0.00046` behind `1,019 KB` unconstrained `LightGBM` (`0.32633`). On `< 1 min`, bias drops from **`+14.05 pp`** to **`+0.73 pp`** and log loss drops from **`0.61668`** to **`0.49402`** (`-0.12266`, 95% CI `[-0.22023, -0.04390]`, beating every benchmarked model including `LightGBM`), while also improving long-interval (`>= 1 day`) log loss (`0.35837 -> 0.35787`).
- **Word-specific difficulty — not model architecture — is the main remaining ceiling.** Adding 5-fold out-of-fold lexeme target encoding (`3,763` Duolingo lexemes, not portable to arbitrary user flashcards) pushes `LightGBM` from `0.32633` to `0.32184` log loss and within-day AUROC from `0.5475` to `0.5951` (Capture@10 `35.21%`). Similarly, decoupling HLR's half-life and time terms (`log(t/h) + log(h) + log1p(delta)`) lifts lexeme-bearing HLR to `0.5809` within-day AUROC even though its log loss (`0.32956`) still trails `v3`.

---

## 1. Data Provenance & Leakage Controls

All experiments read `german_events.csv.gz` strictly read-only and verify:

- **Archive SHA-256** against [`hlr-comparison/provenance.json`](../hlr-comparison/provenance.json):
  `5feccf804398e6881fed97d7138a01494aa0733b2f7187add306781285cff5cf` (`45,448,576` bytes).
- **Exact chronological split SHA-256s** against [`hlr-comparison/data/expected_splits.json`](../hlr-comparison/data/expected_splits.json):
  - `train`: `1,162,072` rows (`2013-02-28 18:28 UTC` to `2013-03-10 10:55 UTC`, `12,406` learners, `3,763` lexemes)
  - `validation`: `145,264` rows (`2013-03-10 10:56 UTC` to `2013-03-11 14:14 UTC`, `3,121` learners, `2,671` lexemes)
  - `test`: `145,261` rows (`3,327` learners)
- **Leak-free two-stage post-calibration:** Every post-calibrated baseline (`v1_interval_postcal`, `hlr_orig_platt`, `hlr_orig_isotonic`, `hlr_orig_recal_logth`, `hlr_nolex_platt`, `hlr_nolex_isotonic`) is fitted on the chronological first `1,016,808` rows of `train` (`train_fit`) and calibrated on the chronological last `145,264` rows of `train` (`train_cal`), keeping both `validation` and `test` completely untouched during calibration fitting.
- **No dataset archives committed:** `.gz` files are never committed; fast unit tests validate the evaluation pipeline on synthetic data in GitHub Actions CI.

---

## 2. Offline Queue & Ranking Evaluation

### 2.1 Queue Definitions & Exact Tie-Handling

Each Duolingo record logs a learner's recall fraction `p_recall = session_correct / session_seen` for one lexeme in a lesson. We define the primary binary forgetting event as `forgot = 1(p_recall < 1.0)` (prevalence `15.65%` on test) and include sensitivity checks on total misses (`p_recall == 0.0`, `7.43%`) and single-attempt reviews (`session_seen == 1`, strictly binary `{0, 1}`).

We evaluate risk-ranking policies (higher score = queued earlier) across three complementary views:

1. **Daily Unique-Word Queue (`daily_unique_queue`):** Groups by `(user_id, utc_day)` keeping only the **first** encounter of each `lexeme_id` that day (`102,857` test rows across `3,604` user-days with `>= 2` cards; `3,037` mixed user-days; `2,401` constrained user-days with `n > 10`, of which `2,218` contain at least one forgotten word). This mirrors Wortzeit's browser queue, which deduplicates cards per day (`seenToday`) and enforces a default `10`-card daily cap.
2. **Simultaneous Lesson Queue (`exact_session_queue`):** Groups by exact `(user_id, timestamp)` (`145,261` test rows across `11,173` lessons with `>= 2` cards; `8,177` mixed; `4,551` constrained with `n > 10`; `3,776` with forgetting events). Every lesson has `100%` unique lexemes and zero within-group timestamp drift.
3. **Pooled Global Ranking:** Evaluates global `AUROC` and `PR-AUC` across all `145,261` test rows.

Because simple heuristics (`elapsed_time`, `hist_err_raw`) produce frequent score ties within a session or day, raw row-order sorting introduces arbitrary bias. All within-group metrics use **exact analytical expectation under uniform random tie-breaking** for `AUROC` (midrank Mann-Whitney U), `Precision@k`, `Recall@k`, `NDCG@k`, and micro `Capture@k` (fraction of all forgotten words caught within the top-`k` budget on constrained queues `n > k`), plus deterministic averaged random tie-breaking for within-group `PR-AUC`. All 95% confidence intervals use **2,000-replicate user-cluster bootstrap** (resampling learners with replacement).

![Forgetting capture curve vs daily queue limit and top-10 daily comparison on test](results/queue_capture_curve.png)

### 2.2 Held-Out Test Queue Results (Daily Unique Queue & Exact Session)

#### Daily Unique-Word Queue (`test`, constrained top-10: `2,401` user-days with `n > 10`, `2,218` with forgetting events)

| Policy | Browser portable | Within-day AUROC (95% CI) | PR-AUC | Prec@10 | Recall@10 | NDCG@10 | Capture@10 (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Elapsed time (`delta`, due-order) | Yes | 0.4887 `[0.4823, 0.4954]` | 0.3428 | 16.56% | 35.37% | 0.2671 | 25.19% `[23.94%, 26.58%]` |
| Random order | Yes | 0.5000 `[0.5000, 0.5000]` | 0.3493 | 17.50% | 37.03% | 0.2844 | 26.62% `[25.53%, 27.86%]` |
| HLR original (Platt calibrated) | No | 0.5464 `[0.5384, 0.5545]` | 0.3840 | 19.52% | 40.68% | 0.3240 | 29.69% `[28.32%, 31.21%]` |
| Historical error rate (smoothed) | Yes | 0.5366 `[0.5286, 0.5444]` | 0.3800 | 20.01% | 42.54% | 0.3396 | 30.43% `[29.15%, 31.88%]` |
| Historical error rate (raw) | Yes | 0.5379 `[0.5309, 0.5450]` | 0.3860 | 20.40% | 42.03% | 0.3421 | 31.03% `[29.68%, 32.46%]` |
| `v1_logistic` (previous, 31p) | Yes | 0.5446 `[0.5366, 0.5529]` | 0.3858 | 20.84% | 43.37% | 0.3502 | 31.70% `[30.39%, 33.23%]` |
| `mono_interactions_v3` (112p) | Yes | 0.5470 `[0.5395, 0.5552]` | 0.3882 | 20.81% | 43.03% | 0.3519 | 31.65% `[30.29%, 33.16%]` |
| **`pwl_interactions_v3` (selected, 116p)** | **Yes** | **0.5467** `[0.5390, 0.5549]` | **0.3883** | **20.74%** | **42.99%** | **0.3515** | **31.55%** `[30.17%, 33.08%]` |
| `HistGradientBoosting` (browser) | No | 0.5492 `[0.5415, 0.5571]` | 0.3891 | 21.03% | 43.73% | 0.3550 | 31.99% `[30.63%, 33.54%]` |
| `LightGBM` (`max_bin=1023`, browser) | No | 0.5475 `[0.5396, 0.5555]` | 0.3888 | 21.11% | 43.65% | 0.3552 | 32.11% `[30.76%, 33.62%]` |
| HLR original (`log(t/h)` recal, 3.7k lex) | No | 0.5809 `[0.5727, 0.5891]` | 0.4092 | 22.02% | 44.79% | 0.3671 | 33.49% `[32.06%, 35.05%]` |
| `LightGBM` (+ OOF lexeme ceiling) | No | 0.5951 `[0.5871, 0.6034]` | 0.4196 | 23.15% | 47.78% | 0.3940 | 35.21% `[33.76%, 36.84%]` |

#### Paired User-Cluster Bootstrap Differences for `pwl_interactions_v3` (`test`, `k = 10`)

| Comparison (`v3 minus baseline`) | Daily ΔAUROC (95% CI) | Daily ΔNDCG@10 (95% CI) | Daily ΔCapture@10 (95% CI) | Session ΔAUROC (95% CI) | Session ΔCapture@10 (95% CI) |
|---|---:|---:|---:|---:|---:|
| vs. Elapsed time (`delta`) | **+0.0580** `[+0.0477, +0.0684]` | **+0.0844** `[+0.0737, +0.0954]` | **+6.36 pp** `[+5.57, +7.17]` | **+0.0608** `[+0.0531, +0.0687]` | **+5.52 pp** `[+4.49, +6.44]` |
| vs. Random order | **+0.0467** `[+0.0390, +0.0549]` | **+0.0670** `[+0.0592, +0.0757]` | **+4.93 pp** `[+4.32, +5.61]` | **+0.0568** `[+0.0502, +0.0631]` | **+6.39 pp** `[+5.62, +7.22]` |
| vs. Historical error (raw) | **+0.0088** `[+0.0034, +0.0145]` | **+0.0094** `[+0.0039, +0.0148]` | **+0.52 pp** `[+0.06, +0.97]` | **+0.0104** `[+0.0057, +0.0149]` | **+1.82 pp** `[+1.22, +2.46]` |
| vs. Historical error (smoothed) | **+0.0101** `[+0.0047, +0.0155]` | **+0.0118** `[+0.0060, +0.0179]` | **+1.12 pp** `[+0.64, +1.64]` | **+0.0089** `[+0.0045, +0.0132]` | **+0.71 pp** `[+0.04, +1.35]` |
| vs. Calibrated HLR (Platt) | +0.0003 `[-0.0093, +0.0102]` | **+0.0275** `[+0.0176, +0.0382]` | **+1.86 pp** `[+1.07, +2.70]` | +0.0053 `[-0.0029, +0.0131]` | **+3.25 pp** `[+2.28, +4.14]` |
| vs. `v1_logistic` | +0.0021 `[-0.0009, +0.0049]` | +0.0013 `[-0.0025, +0.0048]` | -0.15 pp `[-0.48, +0.19]` | +0.0004 `[-0.0023, +0.0029]` | -0.15 pp `[-0.60, +0.29]` |
| vs. `LightGBM` (browser) | -0.0008 `[-0.0043, +0.0026]` | -0.0037 `[-0.0078, +0.0005]` | -0.56 pp `[-0.92, -0.21]` | -0.0016 `[-0.0044, +0.0012]` | -0.18 pp `[-0.56, +0.22]` |

Key takeaways from the paired bootstrap comparisons:

- Both `v1` and `v3` deliver **statistically significant, practically meaningful ranking gains** over elapsed-time due-order (`+5.5` to `+6.4 pp` Capture@10), random order (`+4.9` to `+6.4 pp`), calibrated HLR Platt (`+1.9` to `+3.3 pp`), and both raw and smoothed historical error rates (`+0.5` to `+1.8 pp`, with `95% CIs` strictly above `0`).
- Between `v1` and `v3`, within-day and within-session queue ranking is statistically tied on `Capture@10` (`-0.15 pp`, CI straddles zero) while `v3` edges ahead on within-day AUROC (`+0.0021`), PR-AUC (`+0.0025`), total-miss (`p_recall == 0.0`) daily Capture@10 (`26.43%` vs. `26.17%`), single-attempt (`session_seen == 1`) daily Capture@10 (`32.29%` vs. `31.68%`), and pooled AUROC (`0.6184` vs. `0.6135`).
- On simultaneous exact sessions (`3,776` constrained lessons with `n > 10`), `v3` catches **55.07%** of forgotten words in the top-10 vs. **48.68%** for random (`+6.39 pp`), **49.55%** for elapsed time (`+5.52 pp`), and **53.25%** for raw historical error (`+1.82 pp`), matching `LightGBM (browser)` (`55.26%`, difference `-0.18 pp`, CI `[-0.56, +0.22]`).

### 2.3 Queue Slices & Individual-Learner Distribution

| Daily Queue Slice (`test`) | Rows | Random Cap@10 | Elapsed Cap@10 | Hist. Err Cap@10 | `v1` Cap@10 | **`v3` Cap@10 (95% CI)** | `v3` AUROC (95% CI) | `LightGBM` Cap@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Long / due-like (`delta >= 1 day`) | 77,095 | 27.93% | 26.17% | 32.38% | 33.41% | **33.36%** `[31.93%, 34.96%]` | **0.5496** `[0.5403, 0.5587]` | 33.96% |
| Short intervals (`delta < 1 hour`) | 9,704 | 48.73% | 47.46% | 51.20% | 52.38% | **52.17%** `[47.87%, 56.82%]` | **0.5276** `[0.5035, 0.5521]` | 52.65% |
| Model-eligible (`history_seen >= 3`) | 80,503 | 31.19% | 29.65% | 35.64% | 36.52% | **36.51%** `[34.94%, 38.16%]` | **0.5485** `[0.5398, 0.5571]` | 36.70% |
| Low-experience (`history_seen <= 2`) | 22,354 | 46.78% | 44.96% | 48.78% | 50.26% | **49.80%** `[46.84%, 52.93%]` | **0.5447** `[0.5282, 0.5607]` | 51.17% |
| Single-attempt (`session_seen == 1`) | 61,754 | 27.35% | 25.46% | 30.40% | 31.68% | **32.29%** `[30.39%, 34.31%]` | **0.5472** `[0.5361, 0.5577]` | 32.21% |

- **Wortzeit's actual operating regime:** On `long_intervals_ge1d` (`delta >= 1 day`) and `model_eligible_seen_ge3` (`history_seen >= 3`), `v3` outperforms elapsed-time due-order by **`+7.19 pp`** and **`+6.86 pp`** Capture@10, respectively. On `single_attempt_session_eq1` (closest to flashcard grading), `v3` captures **`32.29%`** of missed cards vs. `31.68%` (`v1`), `30.40%` (historical error), and `25.46%` (elapsed time), even edging past `LightGBM (browser)` (`32.21%`).
- **Low-experience cards (`history_seen <= 2`):** Because history is sparse (only 0–2 errors possible), all linear models have smaller lifts over random (`+3.0` to `+3.5 pp`), validating Wortzeit's existing `assess()` guardrail that marks `history_seen < 3` as `limited_support` and interleaves them by fixed schedule.
- **Individual learner distribution (`test`, daily unique queue):** Across `2,703` learners with mixed daily queues, `v3` has a median per-user AUROC of **`0.5538`** (IQR `[0.4248, 0.6721]`), beating `random` for **59.8%** of learners (`35.3%` loss, `4.9%` tie), beating `elapsed_time` for **58.5%** (`37.0%` loss), and beating `hist_err_raw` for **48.6% vs. 41.1%** (`10.3%` ties). On `Capture@10` (`1,975` learners with constrained days), `v3` beats `random` for **61.0%** of learners (`37.4%` loss) and `elapsed_time` for **52.8% vs. 27.8%** (`19.4%` ties). Within exact sessions (`1,437` constrained learners), `v3` beats `random` on Capture@10 for **66.7%** of learners.

---

## 3. Diagnosing & Resolving the `< 1 min` Calibration Problem

### 3.1 Root-Cause Anatomy: Non-Monotonic Observational Retry Dip (`30–90 s`)

Inspecting fine-grained elapsed-time buckets on `train` and `validation` (before touching `test`) revealed why previous monotonic models (`v1` and earlier `segments` variants in `evaluation/improve.py`) could not fix the `< 1 min` bias:

| Interval | Train Obs. Recall | Val Obs. Recall | Test Obs. Recall | Test `v1` Bias (pp) | Test `v3 Mono` Bias (pp) | Test `v3 PWL` Bias (pp) | Test `LightGBM` Bias (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `<= 30 s` | 93.7% | 96.4% | 98.0% | -5.78 | -7.24 | -5.49 | -4.27 |
| **`30–60 s`** | **71.0%** | **76.6%** | **69.2%** | **+20.77** | **+19.18** | **+2.84** | **-0.05** |
| **`60–90 s`** | **75.9%** | **77.7%** | **78.5%** | **+12.48** | **+11.75** | **-3.13** | **-2.05** |
| `90–120 s` | 88.1% | 89.3% | 89.4% | +2.49 | +2.14 | -0.44 | -0.43 |
| `2–3 m` | 92.4% | 92.8% | 92.0% | -0.16 | -0.36 | +0.42 | +0.36 |
| `3–5 m` | 92.4% | 92.9% | 93.0% | -1.29 | -1.36 | -0.42 | -0.53 |
| `1–3 d` | 88.9% | 88.6% | 89.3% | -0.93 | -0.40 | -0.38 | -0.46 |
| `30–90 d` | 86.1% | 87.0% | 87.9% | -0.70 | -1.54 | -1.55 | -1.51 |
| `> 90 d` | 84.4% | 86.5% | 85.7% | +0.80 | -1.34 | -1.34 | -0.83 |

In Duolingo's observational traces, normal completed lessons take ~`2–5 min` (`2–5 m` recall peaks at `92–93%`). Events logged `30–90 s` after a previous exposure have roughly half the median lesson size (`5–9` words vs. `13+`), lower historical accuracy (`84.2%` vs. `90.5%`), and nearly double the rate of prior-session errors (`29.5%` vs. `15–16%` in `train`)—reflecting aborted/failed lesson retries rather than memory strengthening between `60 s` and `3 min`.

Any model constrained to be globally non-increasing for all `delta >= 0` is mathematically prevented from predicting `~72%` at `45 s` and `~92%` at `3 min` for similar histories. That is why **even globally monotonic `LightGBM` (`+13.43 pp`) and `HistGradientBoosting` (`+12.37 pp`) fail on `< 1 min`**, just like `v1` (`+14.05 pp`).

![Calibration reliability diagram, interval bias before vs after, and fine elapsed-time recall curve on test](results/calibration_comparison.png)

### 3.2 Compact Browser-Ready Solution (`pwl_interactions_v3`)

Guided strictly by `validation` ablations and `LightGBM`'s top pairwise split interactions (`log1p_delta × accuracy`, `POS × word_length`, `POS × accuracy`, `POS × history_seen`), we designed **`pwl_interactions_v3`**:

- **Piecewise-linear elapsed-time basis interacted with smoothed accuracy & error rate (`20` features):**
  - Flat below `30 s` (preventing noisy extrapolation near `delta = 0`),
  - Unconstrained across `30–180 s` (knots `30, 60, 90, 120, 180 s`) to model the observational short-interval retry regime,
  - **Strictly constrained non-positive (`<= 0`) for all `delta >= 180 s` (`3 min` to `∞`)** using convex weights `acc_sm` and `1 - acc_sm` (both `>= 0`), mathematically guaranteeing a monotonic forgetting curve across **100%** of realistic spaced-repetition intervals (including all Wortzeit `>= 1 day` due-card schedules).
- **Full-rank history and word-length splines (`22` features):** Non-collinear piecewise segments on `log1p(history_seen)`, `log1p(history_wrong)`, and `word_length`, plus `log1p(history_correct)`, raw/smoothed accuracy, `zero_wrong`, `log1p(wrong)^2`, and seen/wrong × accuracy interactions.
- **Compact major-POS interactions (`50` features) + POS one-hot (`23` features):** Interactions of the 10 most frequent German POS tags (`n, det, vblex, prn, adj, adv, pr, vbhaver, vbser, vbmod`) with `word_length`, short (`<= 3`) / long (`>= 7`) flags, smoothed accuracy, and `log1p(history_seen)`.
- **Total size:** **`116` scalar weights** (`L2 = 1e-4`, converged cleanly via L-BFGS-B), exported to **`9.7 KB`** in [`web/model-parameters.js`](../web/model-parameters.js), running in pure standard-library Python and zero-dependency vanilla JavaScript with **`4.44 × 10⁻¹⁶`** maximum prediction discrepancy across all `145,261` test rows.

---

## 4. Full Model Benchmark & Trade-Off Analysis

### 4.1 Held-Out Test Comparison (`145,261` rows; validation-locked selection)

| Model | Browser portable | Monotonicity | Params | Size (KB) | Val Log Loss ↓ | Test Log Loss ↓ | Test RMSE ↓ | Test ECE (pp) | Test `<1m` Bias | Test `<1m` LL ↓ | Test `>=1d` LL ↓ | Pooled AUROC ↑ |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train_mean` | Yes | constant | 1 | 0.03 | 0.33451 | 0.33528 | 0.27673 | 0.32 | +12.70 pp | 0.6103 | 0.36486 | 0.5000 |
| `hlr_nolex_raw` | Yes | global | 3 | 0.18 | 0.59652 | 0.59674 | 0.29882 | 9.46 | +23.48 pp | 2.1634 | 0.47869 | 0.5589 |
| `hlr_original_raw` | No | global | 3,766 | 220.9 | 0.59475 | 0.59509 | 0.29874 | 9.45 | +23.48 pp | 2.1634 | 0.47669 | 0.5623 |
| `hlr_nolex_platt` (cal.) | Yes | global | 5 | 0.34 | 0.33285 | 0.33361 | 0.27617 | 0.60 | +14.78 pp | 0.6430 | 0.36388 | 0.5591 |
| `hlr_orig_platt` (cal.) | No | global | 3,722 | 221.0 | 0.33271 | 0.33347 | 0.27612 | 0.65 | +14.86 pp | 0.6445 | 0.36370 | 0.5624 |
| `hlr_orig_isotonic` (cal.) | No | global | 3,774 | 222.2 | 0.33266 | 0.33344 | 0.27611 | 0.44 | +14.94 pp | 0.6461 | 0.36376 | 0.5621 |
| `hlr_orig_recal_logth` | No | free | 3,724 | 221.1 | 0.32842 | 0.32956 | 0.27471 | 0.40 | +14.96 pp | 0.6368 | 0.35896 | 0.6127 |
| `v1_logistic` (previous) | Yes | global | 31 | 2.62 | 0.32711 | 0.32815 | 0.27411 | 0.44 | +14.05 pp | 0.6167 | 0.35837 | 0.6135 |
| `mono_interactions_v3` | Yes | global | 112 | 10.87 | 0.32649 | 0.32761 | 0.27387 | 0.45 | +12.50 pp | 0.6061 | 0.35787 | 0.6166 |
| `v1_interval_postcal` | Yes | bucketed | 41 | 3.01 | 0.32640 | 0.32728 | 0.27377 | 0.49 | -3.01 pp | 0.5000 | 0.35838 | 0.6168 |
| `hgb_browser_mono` | No | global | 18,900 | 2,323.1 | 0.32623 | 0.32714 | 0.27372 | 0.45 | +12.37 pp | 0.6078 | 0.35750 | 0.6187 |
| `lgbm_browser_mono` | No | global | 9,954 | 1,074.5 | 0.32608 | 0.32709 | 0.27369 | 0.39 | +13.43 pp | 0.6036 | 0.35737 | 0.6191 |
| **`pwl_interactions_v3` (selected)** | **Yes** | **`>= 3 min`** | **116** | **11.40** | **0.32569** | **0.32679** | **0.27355** | **0.47** | **+0.73 pp** | **0.4940** | **0.35787** | **0.6184** |
| `hgb_browser_unconstrained` | No | free | 18,900 | 2,320.4 | 0.32566 | 0.32658 | 0.27349 | 0.40 | -1.82 pp | 0.5400 | 0.35752 | 0.6188 |
| `lgbm_browser_maxbin1023` | No | free | 9,450 | 1,018.9 | 0.32548 | 0.32633 | 0.27336 | 0.38 | -1.12 pp | 0.5014 | 0.35738 | 0.6202 |
| `lgbm_ceiling_oof_lexeme` | No | free | 11,827 | 1,052.6 | 0.32127 | 0.32184 | 0.27169 | 0.38 | -1.57 pp | 0.4985 | 0.35178 | 0.6455 |

![Model quality vs browser weight trade-off and slice-level within-day AUROC on test](results/model_tradeoff.png)

### 4.2 Why `pwl_interactions_v3` Was Selected for Production

1. **Clear, statistically significant improvement on validation and test:**
   - Validation log loss: `0.327107 -> 0.325695` (**`-0.001412`**, 95% user-cluster CI `[-0.001922, -0.000925]`, `14×` larger than the project's `0.0001` adoption threshold).
   - Held-out test log loss: `0.328146 -> 0.326785` (**`-0.001361`**, 95% CI `[-0.001829, -0.000899]` across `3,327` learners).
   - Held-out test `< 1 min` log loss: `0.616679 -> 0.494020` (**`-0.122659`**, 95% CI `[-0.220227, -0.043905]` across `105` learners); bias drops from **`+14.05 pp`** to **`+0.73 pp`**.
2. **Broad slice consistency with no meaningful regressions:** On test (`evaluation/results/test_slices.csv`), `pwl_interactions_v3` improves log loss over `v1` across `<1m` (`-0.1227`), `1m–1h` (`-0.00185`), `1h–1d` (`-0.00102`), `1–7d` (`-0.00064`), `7–30d` (`-0.00065`), `>90d` (`-0.00018`), all four `past_attempts` buckets (`1–2`, `3–5`, `6–20`, `21+`), both `seen_train` and `unseen_train` learners (`-0.00134` and `-0.00141`), and both `one` (`-0.00174`) and `multiple` (`-0.00075`) session-attempt slices. The only notable minor shift is `30–90d` (`+0.00058` log loss, `-1.55 pp` bias), mirrored identically by `LightGBM` (`+0.00067` log loss, `-1.51 pp` bias) because `train`'s `30–90d` mean recall (`86.1%`) was lower than `test`'s (`87.9%`).
3. **Optimal Pareto position for a zero-dependency client-side web app:** `pwl_interactions_v3` achieves **75%** of `LightGBM`'s log-loss improvement (`87%` of `HistGradientBoosting`'s) and matches `LightGBM` on within-day AUROC (`0.5467` vs. `0.5475`) and exact-session Capture@10 (`55.07%` vs. `55.26%`), while weighing **`9.7 KB`** in `web/model-parameters.js` (vs. `1,019–2,320 KB` + tree-runtime dependencies) and remaining transparent, inspectable, and strictly monotonic for all `delta >= 3 min`.
4. **Honest assessment of calibrated HLR:** Platt/isotonic post-calibration fixes HLR's catastrophic log-loss overconfidence (`0.5951 -> 0.3335`), making it beat `train_mean` (`0.3353`), but the rigid `2^(-t/h)` curve still underperforms logistic regression (`0.3281`) and `v3` (`0.3268`). Decoupling `log(t/h)` and `log(h)` improves lexeme-bearing HLR to `0.3296` log loss and `0.5809` within-day AUROC, confirming that HLR's ranking edge comes from its `3,724` Duolingo lexeme weights rather than its functional form.

---

## 5. Limitations & Transfer Boundaries

- **Offline ranking ≠ causal retention proof:** Offline queue evaluation shows that Wortzeit's risk score surfaces words learners actually missed in Duolingo logs far better than elapsed time or random ordering. It does **not** prove causal long-term retention gains in Wortzeit, because Duolingo's intervals were generated by Duolingo's own scheduler, and changing review order alters subsequent spacing intervals. Measuring true retention lift requires randomized/interleaved trials on Wortzeit's own learner logs.
- **Short-interval dip is observational:** The `30–180 s` non-monotonic dip reflects Duolingo retry confounding rather than human memory strengthening. In Wortzeit's browser app, due cards are scheduled at `>= 1 day` (`INTERVALS = [1, 3, 7, 14, 30]`) and intervals under `96 s` (`1st` percentile of train) are already gated as `limited_support` by `assess()`, so the browser queue operates exclusively in the strictly monotonic `>= 3 min` region.
- **Reused test split:** As noted in `evaluation/README.md`, `test` was previously scored during earlier iterations of Wortzeit. Although zero test data entered training, feature selection, or calibration here, completely independent confirmation would require a new learner cohort.

---

## 6. Reproducing the Research

With the read-only prepared dataset (`german_events.csv.gz`, verified automatically against `hlr-comparison/provenance.json`) and dependencies from `evaluation/requirements.txt`:

```powershell
# 1. Run the full locked train -> validation -> test benchmark & queue evaluation
python evaluation/research_benchmark.py --data "<path/to/german_events.csv.gz>" --update-model

# 2. Sync browser parameters and verify parity across all 145,261 test rows
python web/sync_model.py
python evaluation/verify.py --data "<path/to/german_events.csv.gz>"

# 3. Regenerate all figures
python evaluation/plot.py
python evaluation/plot_research.py

# 4. Run CI-safe verification suite (no 45 MB dataset required)
python demo.py
python web/sync_model.py --check
pytest -v
node --test tests/web.test.mjs
```

### Committed Artifacts

- Benchmark tables: [model_benchmark_validation.csv](results/model_benchmark_validation.csv) · [model_benchmark_test.csv](results/model_benchmark_test.csv) · [short_interval_profile.csv](results/short_interval_profile.csv)
- Offline queue results: [queue_validation.json](results/queue_validation.json) · [queue_test.json](results/queue_test.json) · [queue_capture_curve_test.csv](results/queue_capture_curve_test.csv) · [queue_slices_test.csv](results/queue_slices_test.csv) · [queue_user_summary_test.json](results/queue_user_summary_test.json)
- Model audit & parity: [research_summary.json](results/research_summary.json) · [selection.json](results/selection.json) · [comparison.json](results/comparison.json) · [verification.json](results/verification.json) · [test_slices.csv](results/test_slices.csv) · [test_calibration.csv](results/test_calibration.csv)
- Figures: [queue_capture_curve.png](results/queue_capture_curve.png) · [calibration_comparison.png](results/calibration_comparison.png) · [model_tradeoff.png](results/model_tradeoff.png)
