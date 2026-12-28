# Logistic Regression Audit & Model History

> **Update (`v3`):** Following offline queue/ranking evaluation, `< 1 min` short-interval calibration diagnostics, and benchmark comparisons against `LightGBM`, `HistGradientBoosting`, and Platt-calibrated `HLR`, a compact piecewise-linear logistic model (`pwl_interactions_v3`, `116` scalar parameters, `9.7 KB` in `web/model-parameters.js`) was selected strictly on `validation` and deployed in `model.json`. On the held-out test split, it reduced log loss from `0.328146` to **`0.326785`** and cut `< 1 min` calibration bias from `+14.05 pp` to **`+0.73 pp`** without regression on longer intervals. See the full report and figures in **[RESEARCH_REPORT.md](RESEARCH_REPORT.md)**.

The sections below document the earlier baseline (`v1`/`v2`) audit and the `assess()` coverage-check design.

## Test-set slice diagnostics

| Test slice | Rows | Mean predicted | Observed rate | Difference |
| --- | ---: | ---: | ---: | ---: |
| All sessions | 145,261 | 89.17% | 89.53% | -0.36 pp |
| Interval under 1 minute | 419 | 90.57% | 76.51% | +14.05 pp |
| Interval over 90 days | 4,737 | 86.47% | 85.67% | +0.80 pp |
| Single exercise in session | 90,223 | 89.27% | 88.12% | +1.15 pp |
| Multiple exercises in session | 55,038 | 89.01% | 91.85% | -2.84 pp |
| Lexeme unseen in train | 14 | 87.08% | 77.14% | +9.94 pp |

These differences describe observational groups rather than causal effects of review spacing or exercise count. The unseen-lexeme slice (`14` rows) is too small for a reliable adjustment. For learners unseen in training compared with seen learners, the direction of the metric gap flipped between validation and test, and both groups still include learners with prior review history on the word.

![Calibration and interval bias on the test split](results/calibration.png)

The calibration curve plots prediction bins containing at least 100 rows. Interval bias is computed across all rows in each interval bucket.

## Candidate formulas tested on validation

| Candidate | Validation log loss (lower is better) | Outcome |
| --- | ---: | --- |
| Original logistic regression (`v1`) | **0.327107** | Kept in `model.json` |
| Compact history counts (`compact`: successes + errors only) | 0.327192 | Evaluated |
| Interval-segmented slopes (`segments`) | 0.327195 | Evaluated |
| Separate curves for short (<= 5) vs. longer history (`history_segments`) | 0.327138 | Evaluated |

All candidates were trained on `1,162,072` training rows and compared on the chronological validation split (`145,264` rows) with a minimum gain threshold of `0.0001` log loss to replace the baseline. On the held-out test split (`145,261` rows), the retained model achieves **0.328146** log loss and **0.274114** RMSE. Because this test split was previously used in earlier project experiments, it serves here as a verification check on a pre-committed validation selection; an independent estimate would require fresh data. See [`results/selection.json`](results/selection.json).

## Applicability checks (`assess()`)

`WordRecallModel.assess()` accepts the same inputs as `predict()` and returns a predicted probability (when applicable), a coverage status, and human-readable reasons.

| Status | Behavior |
| --- | --- |
| `in_range` | Inputs fall within training coverage bounds; returns the probability estimate. |
| `limited_support` | Returns the estimate along with warning flags (e.g., rare interval, 1–2 past attempts, uncommon word length, or rare/unknown part of speech). |
| `outside_training` | Returns `None` for the probability (e.g., zero review history or an interval/history count outside the observed training range). |

Typical interval bounds correspond to the 1st–99th percentiles of the training split: `96` seconds (`0.00111` days) to `218.5` days, with an observed training maximum near `465` days. These bounds are marginal input-coverage heuristics rather than confidence intervals: rare feature combinations can still be less reliable under `in_range`, and word identity is not passed to `assess()`. For legacy parameter files without coverage metadata, `assess()` returns `unassessed`.

`predict()` continues to return a plain float for analysis and notebook experiments and runs on the Python standard library alone. See [`../predict.py`](../predict.py) and [`results/verification.json`](results/verification.json).

## Limits of transfer to Wortzeit flashcards

The underlying dataset comes from a short 2013 Duolingo collection window where each row summarizes a learner's attempts on one lexeme during a session. Exercise type, hint usage, and first-attempt-only outcomes are absent from the prepared columns. The single-exercise slice helps quantify part of this mismatch, while real transfer to personal flashcard decks in Wortzeit requires evaluating logged reviews from the app itself. Observational review logs also cannot directly identify causal optimal intervals. See the [Duolingo HLR repository](https://github.com/duolingo/halflife-regression) and [Settles & Meeder (ACL 2016)](https://doi.org/10.18653/v1/P16-1174).

## Reproducing the audit

From the repository root with Python 3.12+ and the dependencies listed in `evaluation/requirements.txt` (requires the local `hlr-comparison/data/german_events.csv.gz` dataset):

```sh
python evaluation/audit.py
python evaluation/improve.py --out .work/audit-rerun
python evaluation/verify.py
python evaluation/plot.py
```

`improve.py` writes fresh candidate artifacts to the specified output directory. `verify.py` and `plot.py` validate and chart the committed artifacts in `evaluation/results/` against the active `model.json`.

Related artifacts: [Weaknesses and decisions](PLAN.md) · [Test slice metrics](results/test_slices.csv) · [Calibration bins](results/test_calibration.csv)
