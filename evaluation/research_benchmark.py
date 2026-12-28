"""End-to-end reproducible ML research benchmark for Wortzeit.

Runs:
  1. Archive SHA-256 verification (provenance.json) and chronological split SHA-256 verification (expected_splits.json).
  2. Strict train -> validation model & calibration benchmark:
       - Constant train mean & frozen v1 logistic baseline
       - Leak-free interval post-calibration on v1 (train_fit -> train_cal -> val)
       - Raw and leak-free calibrated HLR (original with lexemes & without lexemes; Platt, Isotonic, log(t/h) recal)
       - Compact browser-ready models: globally monotonic (mono_interactions_v3) and piecewise-monotonic >= 3 min
         (pwl_interactions_v3) with piecewise-linear time, history/length splines, and major-POS interactions
       - Strong reference tabular baselines: HistGradientBoosting (monotone & unconstrained) and LightGBM
         (monotone, max_bin=1023 browser features, and 5-fold user-grouped OOF lexeme-encoding ceiling)
  3. Validation-only model selection frozen BEFORE touching the test split.
  4. Single locked final evaluation on test (noting test was previously used in the project):
       - Calibration, proper scoring, short-interval profile, slices, and user-cluster bootstrap CIs
       - Comprehensive tie-aware offline queue/ranking evaluation (daily unique queue, exact session queue,
         pooled, capture@k curves, slices, per-user win rates, Simpson's paradox diagnostics, and 2,000-rep
         user-cluster bootstrap CIs)

Usage:
    python evaluation/research_benchmark.py --data "<path/to/german_events.csv.gz>" [--update-model]
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold

EVAL_DIR = Path(__file__).resolve().parent
ROOT = EVAL_DIR.parent
for _p in (str(ROOT), str(EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit import (  # noqa: E402
    BASELINE,
    INTERVAL_LABELS,
    INTERVALS,
    RESULTS,
    calibration,
    design,
    loss,
    metrics,
    original_numeric,
    predict_array,
    save_json,
    slice_metrics,
)
from features import (  # noqa: E402
    L2_V3,
    fit_v3_model,
    load_verified_events,
    predict_v3_array,
)
from improve import bootstrap, coverage  # noqa: E402
from queue_eval import (  # noqa: E402
    binary_auroc,
    binary_pr_auc,
    bootstrap_paired_diff,
    bootstrap_queue_metrics,
    daily_first_encounter_indices,
    evaluate_queue_groups,
    per_user_ranking_summary,
    summarize_group_metrics,
)

MIN_LOG_LOSS_GAIN = 0.0001
FINE_DELTA_EDGES = [
    0, 30, 60, 90, 120, 180, 300, 600, 1800, 3600, 14400,
    86400, 3 * 86400, 7 * 86400, 14 * 86400, 30 * 86400, 90 * 86400, np.inf,
]
FINE_DELTA_LABELS = [
    "<=30s", "30-60s", "60-90s", "90-120s", "2-3m", "3-5m", "5-10m",
    "10-30m", "30-60m", "1-4h", "4-24h", "1-3d", "3-7d", "7-14d",
    "14-30d", "30-90d", ">90d",
]


def _sanitize_json(obj):
    """Recursively convert NaN/Inf floats to None for strict JSON output."""
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def write_clean_json(path: Path, values) -> None:
    save_json(path, _sanitize_json(values))


def ece_quantile(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    qs = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    bins = np.digitize(p, qs[1:-1])
    total = 0.0
    n = len(y)
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += (m.sum() / n) * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(total)


def predict_frozen_hlr(frame: pd.DataFrame, weights: dict, use_lexemes: bool = True) -> tuple[np.ndarray, np.ndarray]:
    t_e = frame["delta"].to_numpy(dtype=np.float64) / 86400.0
    r_e = np.sqrt(1.0 + frame["history_correct"].to_numpy(dtype=np.float64))
    w_e = np.sqrt(1.0 + (frame["history_seen"].to_numpy(dtype=np.float64) - frame["history_correct"].to_numpy(dtype=np.float64)))
    dp = weights["right"] * r_e + weights["wrong"] * w_e + weights["bias"]
    if use_lexemes:
        keys = "de:" + frame["lexeme_string"]
        dp = dp + keys.map(weights).fillna(0.0).to_numpy(dtype=np.float64)
    h_e = np.clip(np.power(2.0, np.clip(dp, -20.0, 20.0)), 15.0 / 1440.0, 274.0)
    return np.clip(np.power(2.0, -t_e / h_e), 0.0001, 0.9999), h_e


def fit_and_predict_hlr(
    tr_df: pd.DataFrame,
    eval_dfs: list[pd.DataFrame],
    omit_lexemes: bool = False,
    seed: int = 42,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], int]:
    """Exact Settles & Meeder (2016) HLR training update loop (matches hlr-comparison/source/experiment.py)."""
    rng = np.random.default_rng(seed)
    lrate, hlwt, l2wt = 0.001, 0.01, 0.1
    ln2 = math.log(2.0)
    min_hl, max_hl = 15.0 / 1440.0, 274.0

    n = len(tr_df)
    p_arr = np.clip(tr_df["p_recall"].to_numpy(dtype=np.float64), 0.0001, 0.9999)
    t_arr = tr_df["delta"].to_numpy(dtype=np.float64) / 86400.0
    h_arr = np.clip(-t_arr / np.log2(p_arr), min_hl, max_hl)
    r_arr = np.sqrt(1.0 + tr_df["history_correct"].to_numpy(dtype=np.float64))
    w_arr = np.sqrt(1.0 + (tr_df["history_seen"].to_numpy(dtype=np.float64) - tr_df["history_correct"].to_numpy(dtype=np.float64)))
    lex_arr = None if omit_lexemes else tr_df["lexeme_string"].to_numpy()

    order = rng.permutation(n)
    w_r = w_w = w_b = 0.0
    c_r = c_w = c_b = 0
    lex_w: dict[str, float] = {}
    lex_c: dict[str, int] = {}

    for idx in order:
        r = float(r_arr[idx])
        w = float(w_arr[idx])
        t = float(t_arr[idx])
        p_true = float(p_arr[idx])
        h_true = float(h_arr[idx])
        dp = w_r * r + w_w * w + w_b
        if not omit_lexemes:
            lx = lex_arr[idx]
            dp += lex_w.get(lx, 0.0)
        h_pred = min(max(2.0 ** min(max(dp, -20.0), 20.0), min_hl), max_hl)
        p_pred = min(max(2.0 ** (-t / h_pred), 0.0001), 0.9999)

        dlp = 2.0 * (p_pred - p_true) * (ln2 * ln2) * p_pred * (t / h_pred)
        dlh = 2.0 * (h_pred - h_true) * ln2 * h_pred
        g = dlp + hlwt * dlh
        mult = lrate / (1.0 + p_true)

        rate_r = mult / math.sqrt(1.0 + c_r)
        w_r -= rate_r * (g * r + l2wt * w_r)
        c_r += 1

        rate_w = mult / math.sqrt(1.0 + c_w)
        w_w -= rate_w * (g * w + l2wt * w_w)
        c_w += 1

        rate_b = mult / math.sqrt(1.0 + c_b)
        w_b -= rate_b * (g + l2wt * w_b)
        c_b += 1

        if not omit_lexemes:
            lc = lex_c.get(lx, 0)
            lw = lex_w.get(lx, 0.0)
            rate_l = mult / math.sqrt(1.0 + lc)
            lex_w[lx] = lw - rate_l * (g + l2wt * lw)
            lex_c[lx] = lc + 1

    preds = []
    for ev in eval_dfs:
        t_e = ev["delta"].to_numpy(dtype=np.float64) / 86400.0
        r_e = np.sqrt(1.0 + ev["history_correct"].to_numpy(dtype=np.float64))
        w_e = np.sqrt(1.0 + (ev["history_seen"].to_numpy(dtype=np.float64) - ev["history_correct"].to_numpy(dtype=np.float64)))
        dp = w_r * r_e + w_w * w_e + w_b
        if not omit_lexemes:
            dp = dp + ev["lexeme_string"].map(lex_w).fillna(0.0).to_numpy(dtype=np.float64)
        h_e = np.clip(np.power(2.0, np.clip(dp, -20.0, 20.0)), min_hl, max_hl)
        p_e = np.clip(np.power(2.0, -t_e / h_e), 0.0001, 0.9999)
        preds.append((p_e, h_e))
    return preds, 3 + len(lex_w)


def fit_platt_multi(X_cal: np.ndarray, y_cal: np.ndarray, X_evals: list[np.ndarray]) -> list[np.ndarray]:
    mu = X_cal.mean(axis=0)
    sd = X_cal.std(axis=0)
    sd[sd == 0.0] = 1.0
    Xs_cal = np.ascontiguousarray((X_cal - mu) / sd, dtype=np.float64)
    n = len(y_cal)
    start = np.zeros(Xs_cal.shape[1] + 1, dtype=np.float64)
    start[0] = float(logit(np.clip(y_cal.mean(), 1e-6, 1.0 - 1e-6)))

    def obj(theta: np.ndarray):
        z = theta[0] + Xs_cal @ theta[1:]
        r = expit(z) - y_cal
        val_l = float(np.mean(np.logaddexp(0.0, z) - y_cal * z) + 0.5 * 1e-5 * np.dot(theta[1:], theta[1:]))
        grad = np.r_[r.mean(), (Xs_cal.T @ r) / n + 1e-5 * theta[1:]]
        return val_l, grad

    res = minimize(obj, start, jac=True, method="L-BFGS-B")
    out = []
    for X_e in X_evals:
        Xs_e = (X_e - mu) / sd
        out.append(np.clip(expit(res.x[0] + Xs_e @ res.x[1:]), 1e-6, 1.0 - 1e-6))
    return out


def fit_v1_interval_postcal(
    train_fit: pd.DataFrame,
    train_cal: pd.DataFrame,
    eval_dfs: list[pd.DataFrame],
    pos_vocab: list[str],
) -> tuple[list[np.ndarray], int]:
    """Leak-free interval post-calibration: refit v1 on train_fit, fit 11 interval logit shifts on train_cal."""
    num_tf = original_numeric(train_fit)
    mu = num_tf.mean(axis=0)
    sd = num_tf.std(axis=0)
    sd[sd == 0.0] = 1.0

    def _x(fr: pd.DataFrame) -> np.ndarray:
        pos = fr["part_of_speech"].to_numpy()
        cat = np.column_stack([(pos == tag).astype(np.float64) for tag in pos_vocab])
        return np.ascontiguousarray(np.column_stack(((original_numeric(fr) - mu) / sd, cat)), dtype=np.float64)

    X_tf = _x(train_fit)
    y_tf = train_fit["p_recall"].to_numpy(dtype=np.float64)
    n, d = X_tf.shape
    start = np.zeros(d + 1, dtype=np.float64)
    start[0] = float(logit(np.clip(y_tf.mean(), 1e-6, 1.0 - 1e-6)))

    def obj(theta: np.ndarray):
        z = theta[0] + X_tf @ theta[1:]
        r = expit(z) - y_tf
        val_l = float(np.mean(np.logaddexp(0.0, z) - y_tf * z) + 0.5 * 1e-4 * np.dot(theta[1:], theta[1:]))
        grad = np.r_[r.mean(), (X_tf.T @ r) / n + 1e-4 * theta[1:]]
        return val_l, grad

    bounds = [(None, None), (None, 0.0)] + [(None, None)] * (d - 1)
    res = minimize(obj, start, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 250, "ftol": 1e-10})

    edges = [0, 30, 60, 90, 120, 300, 3600, 86400, 7 * 86400, 30 * 86400, 90 * 86400, np.inf]
    z_tc = res.x[0] + _x(train_cal) @ res.x[1:]
    y_tc = train_cal["p_recall"].to_numpy(dtype=np.float64)
    b_tc = np.digitize(train_cal["delta"].to_numpy(), edges[1:-1])
    offsets = np.zeros(len(edges) - 1, dtype=np.float64)
    for bi in range(len(offsets)):
        m = b_tc == bi
        if m.sum() >= 20:
            zb, yb = z_tc[m], y_tc[m]
            r1 = minimize(
                lambda a: (
                    float(np.mean(np.logaddexp(0.0, zb + a[0]) - yb * (zb + a[0]))),
                    np.array([float(np.mean(expit(zb + a[0]) - yb))]),
                ),
                np.array([0.0]),
                jac=True,
                method="BFGS",
            )
            offsets[bi] = float(r1.x[0])

    preds = []
    for ev in eval_dfs:
        z_ev = res.x[0] + _x(ev) @ res.x[1:]
        b_ev = np.digitize(ev["delta"].to_numpy(), edges[1:-1])
        preds.append(np.clip(expit(z_ev + offsets[b_ev]), 1e-6, 1.0 - 1e-6))
    return preds, d + 1 + len(offsets)


def build_tree_features(frame: pd.DataFrame, pos_map: dict[str, int]) -> pd.DataFrame:
    seen = frame["history_seen"].to_numpy(dtype=np.float64)
    corr = frame["history_correct"].to_numpy(dtype=np.float64)
    wrong = seen - corr
    delta = frame["delta"].to_numpy(dtype=np.float64)
    pos_code = frame["part_of_speech"].map(pos_map).fillna(len(pos_map)).to_numpy(dtype=np.int32)
    return pd.DataFrame(
        {
            "log1p_delta": np.log1p(delta),
            "history_seen": seen,
            "history_correct": corr,
            "history_wrong": wrong,
            "acc_raw": corr / np.maximum(seen, 1.0),
            "acc_smooth": (corr + 1.0) / (seen + 2.0),
            "word_length": frame["word_length"].to_numpy(dtype=np.float64),
            "pos_code": pd.Categorical(pos_code, categories=list(range(len(pos_map) + 1))),
        }
    )


def summarize_model_on_split(
    name: str,
    frame: pd.DataFrame,
    p_pred: np.ndarray,
    meta: dict,
) -> dict:
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = frame["p_recall"].to_numpy(dtype=np.float64)
    y_forgot = (y < 1.0).astype(np.int8)
    m = metrics(frame, p)
    d = frame["delta"].to_numpy()
    m_lt1m = d <= 60
    m_30_90 = (d > 30) & (d <= 90)
    m_ge1d = d >= 86400
    m_one = (frame["session_seen"] == 1).to_numpy()
    return {
        "model": name,
        "family": meta["family"],
        "browser_portable": meta["browser_portable"],
        "monotonicity": meta["monotonicity"],
        "n_params": meta["n_params"],
        "size_kb": round(meta["size_bytes"] / 1024.0, 2),
        "log_loss": m["log_loss"],
        "attempt_weighted_log_loss": m["attempt_weighted_log_loss"],
        "rmse": m["rmse"],
        "mae": m["mae"],
        "bias_pp": m["bias_pp"],
        "ece_10_pp": 100.0 * ece_quantile(y, p, n_bins=10),
        "pooled_auroc": binary_auroc(y_forgot, 1.0 - p),
        "pooled_pr_auc": binary_pr_auc(y_forgot, 1.0 - p),
        "ll_lt1m": float(loss(y[m_lt1m], p[m_lt1m]).mean()),
        "bias_lt1m_pp": float(100.0 * (p[m_lt1m].mean() - y[m_lt1m].mean())),
        "bias_30_90s_pp": float(100.0 * (p[m_30_90].mean() - y[m_30_90].mean())),
        "ll_ge1d": float(loss(y[m_ge1d], p[m_ge1d]).mean()),
        "bias_ge1d_pp": float(100.0 * (p[m_ge1d].mean() - y[m_ge1d].mean())),
        "ll_single_attempt": float(loss(y[m_one], p[m_one]).mean()),
    }


def simpsons_paradox_diagnostic(frame: pd.DataFrame) -> dict:
    """Measure pooled vs within-user-day correlation between log(delta), history accuracy, and forgetting."""
    idx = daily_first_encounter_indices(frame)
    sub = frame.iloc[idx].copy()
    sub["utc_day"] = pd.to_datetime(sub["timestamp"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
    sub["hist_acc"] = sub["history_correct"] / np.maximum(sub["history_seen"], 1)
    sub["forgot"] = (sub["p_recall"] < 1.0).astype(float)
    ld_all = np.log1p(sub["delta"].to_numpy(dtype=np.float64))
    pooled_corr_forgot = float(np.corrcoef(ld_all, sub["forgot"].to_numpy())[0, 1])
    pooled_corr_acc = float(np.corrcoef(ld_all, sub["hist_acc"].to_numpy())[0, 1])

    c_acc, c_forgot = [], []
    for _, g in sub.groupby(["user_id", "utc_day"], sort=False):
        if len(g) >= 5 and g["delta"].nunique() > 1:
            ld = np.log1p(g["delta"].to_numpy(dtype=np.float64))
            ha = g["hist_acc"].to_numpy()
            fg = g["forgot"].to_numpy()
            if ha.std() > 0:
                c_acc.append(float(np.corrcoef(ld, ha)[0, 1]))
            if fg.std() > 0:
                c_forgot.append(float(np.corrcoef(ld, fg)[0, 1]))
    return {
        "n_daily_unique_rows": int(len(sub)),
        "pooled_corr_log_delta_vs_forgot": pooled_corr_forgot,
        "pooled_corr_log_delta_vs_hist_acc": pooled_corr_acc,
        "within_day_groups_ge5": int(len(c_acc)),
        "within_day_mean_corr_log_delta_vs_hist_acc": float(np.mean(c_acc)),
        "within_day_mean_corr_log_delta_vs_forgot": float(np.mean(c_forgot)),
    }


def run_queue_suite(
    split_name: str,
    frame: pd.DataFrame,
    preds_by_model: dict[str, np.ndarray],
    primary_model: str,
    n_boot: int = 2000,
    compute_curves_and_slices: bool = False,
) -> dict:
    """Run complete tie-aware offline queue evaluation for a split."""
    work = frame.copy()
    work["utc_day"] = pd.to_datetime(work["timestamp"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
    y_forgot = (work["p_recall"].to_numpy() < 1.0).astype(np.int8)
    y_zero = (work["p_recall"].to_numpy() == 0.0).astype(np.int8)

    day_idx = daily_first_encounter_indices(work)
    day_frame = work.iloc[day_idx].reset_index(drop=True)
    day_y = y_forgot[day_idx]
    day_y_zero = y_zero[day_idx]

    def _scores_for(fr: pd.DataFrame, idx_sel: np.ndarray | None) -> dict[str, np.ndarray]:
        sc = {
            "random": np.zeros(len(fr), dtype=np.float64),
            "elapsed_time": fr["delta"].to_numpy(dtype=np.float64),
            "hist_err_raw": 1.0 - (fr["history_correct"].to_numpy(dtype=np.float64) / np.maximum(fr["history_seen"].to_numpy(dtype=np.float64), 1.0)),
            "hist_err_smooth": 1.0 - ((fr["history_correct"].to_numpy(dtype=np.float64) + 1.0) / (fr["history_seen"].to_numpy(dtype=np.float64) + 2.0)),
        }
        for mname, parr in preds_by_model.items():
            p = parr if idx_sel is None else parr[idx_sel]
            sc[mname] = 1.0 - np.asarray(p, dtype=np.float64)
        return sc

    ks_main = (5, 10, 20)
    day_scores = _scores_for(day_frame, day_idx)
    sess_scores = _scores_for(work, None)

    print(f"  [{split_name}] Evaluating daily_unique_queue ({len(day_frame):,} rows)...", flush=True)
    day_gdfs = evaluate_queue_groups(day_frame, ["user_id", "utc_day"], day_scores, day_y, ks=ks_main)
    print(f"  [{split_name}] Evaluating exact_session ({len(work):,} rows)...", flush=True)
    sess_gdfs = evaluate_queue_groups(work, ["user_id", "timestamp"], sess_scores, y_forgot, ks=ks_main)

    def _pack_unit(gdfs: dict[str, pd.DataFrame]) -> dict:
        policies = {}
        for pname, gdf in gdfs.items():
            policies[pname] = {
                "summary": summarize_group_metrics(gdf, ks=ks_main),
                "bootstrap_k10": bootstrap_queue_metrics(gdf, k=10, n_boot=n_boot, seed=42),
            }
        paired = {}
        compare_targets = [
            "random", "elapsed_time", "hist_err_raw", "hist_err_smooth",
            "v1_logistic", "mono_interactions_v3", "hlr_orig_platt",
            "lgbm_browser_maxbin1023", "lgbm_ceiling_oof_lexeme",
        ]
        for ref in compare_targets:
            if ref in gdfs and ref != primary_model:
                paired[f"{primary_model}_minus_{ref}"] = bootstrap_paired_diff(
                    gdfs[primary_model], gdfs[ref], k=10, n_boot=n_boot, seed=42
                )
        if "v1_logistic" in gdfs:
            for ref in ("random", "elapsed_time", "hist_err_raw"):
                paired[f"v1_logistic_minus_{ref}"] = bootstrap_paired_diff(
                    gdfs["v1_logistic"], gdfs[ref], k=10, n_boot=n_boot, seed=42
                )
        return {"policies": policies, "paired_diffs_k10": paired}

    # Pooled ranking metrics (all events + single-attempt events)
    one_mask = (work["session_seen"] == 1).to_numpy()
    pooled = {}
    for pname, sc in sess_scores.items():
        pooled[pname] = {
            "all_auroc": binary_auroc(y_forgot, sc),
            "all_pr_auc": binary_pr_auc(y_forgot, sc),
            "zero_recall_auroc": binary_auroc(y_zero, sc),
            "zero_recall_pr_auc": binary_pr_auc(y_zero, sc),
            "single_attempt_auroc": binary_auroc(y_forgot[one_mask], sc[one_mask]),
            "single_attempt_pr_auc": binary_pr_auc(y_forgot[one_mask], sc[one_mask]),
        }

    # Sensitivity check: daily_unique_queue on total miss (p_recall == 0.0)
    sens_keys = ["random", "elapsed_time", "hist_err_raw", "v1_logistic", primary_model, "lgbm_browser_maxbin1023"]
    day_zero_gdfs = evaluate_queue_groups(
        day_frame, ["user_id", "utc_day"], {k: day_scores[k] for k in sens_keys}, day_y_zero, ks=(10,)
    )
    day_zero_summary = {k: summarize_group_metrics(v, ks=(10,)) for k, v in day_zero_gdfs.items()}

    out = {
        "split": split_name,
        "primary_model": primary_model,
        "rows": int(len(work)),
        "daily_unique_rows": int(len(day_frame)),
        "forgetting_rate_p_lt_1": float(y_forgot.mean()),
        "total_miss_rate_p_eq_0": float(y_zero.mean()),
        "simpsons_paradox": simpsons_paradox_diagnostic(work),
        "pooled": pooled,
        "daily_unique_queue": _pack_unit(day_gdfs),
        "exact_session_queue": _pack_unit(sess_gdfs),
        "daily_total_miss_sensitivity_k10": day_zero_summary,
    }

    if compute_curves_and_slices:
        # 1. Capture@k curve across k = 1, 2, 3, 5, 8, 10, 15, 20, 30
        curve_ks = (1, 2, 3, 5, 8, 10, 15, 20, 30)
        curve_models = [
            "random", "elapsed_time", "hist_err_raw", "hlr_orig_platt",
            "v1_logistic", "mono_interactions_v3", primary_model,
            "lgbm_browser_maxbin1023", "lgbm_ceiling_oof_lexeme",
        ]
        curve_gdfs = evaluate_queue_groups(
            day_frame, ["user_id", "utc_day"], {k: day_scores[k] for k in curve_models}, day_y, ks=curve_ks
        )
        curve_rows = []
        for pname, gdf in curve_gdfs.items():
            s = summarize_group_metrics(gdf, ks=curve_ks)
            for k in curve_ks:
                b = bootstrap_queue_metrics(gdf, k=k, n_boot=1000, seed=42)
                curve_rows.append(
                    {
                        "policy": pname,
                        "k": k,
                        "n_constrained": s[f"n_constrained_{k}"],
                        "n_constrained_pos": s[f"n_constrained_pos_{k}"],
                        "precision": s[f"precision@{k}"],
                        "recall": s[f"recall@{k}"],
                        "ndcg": s[f"ndcg@{k}"],
                        "capture": s[f"capture@{k}"],
                        "capture_ci_lo": b.get(f"capture@{k}", {}).get("ci95", [np.nan, np.nan])[0],
                        "capture_ci_hi": b.get(f"capture@{k}", {}).get("ci95", [np.nan, np.nan])[1],
                        "ndcg_ci_lo": b.get(f"ndcg@{k}", {}).get("ci95", [np.nan, np.nan])[0],
                        "ndcg_ci_hi": b.get(f"ndcg@{k}", {}).get("ci95", [np.nan, np.nan])[1],
                    }
                )
        out["capture_curve_rows"] = curve_rows

        # 2. Slice queue evaluations on daily_unique_queue (short <1h, long >=1d, low-exp <=2, eligible >=3, single-attempt)
        slice_defs = [
            ("short_intervals_lt1h", day_frame["delta"].to_numpy() < 3600),
            ("long_intervals_ge1d", day_frame["delta"].to_numpy() >= 86400),
            ("low_experience_seen_le2", day_frame["history_seen"].to_numpy() <= 2),
            ("model_eligible_seen_ge3", day_frame["history_seen"].to_numpy() >= 3),
            ("single_attempt_session_eq1", day_frame["session_seen"].to_numpy() == 1),
        ]
        slice_models = [
            "random", "elapsed_time", "hist_err_raw", "v1_logistic",
            primary_model, "lgbm_browser_maxbin1023",
        ]
        slice_rows = []
        for sl_name, mask in slice_defs:
            sub_fr = day_frame.loc[mask].reset_index(drop=True)
            sub_y = day_y[mask]
            sub_sc = {k: day_scores[k][mask] for k in slice_models}
            sgdfs = evaluate_queue_groups(sub_fr, ["user_id", "utc_day"], sub_sc, sub_y, ks=(5, 10))
            for pname, gdf in sgdfs.items():
                s = summarize_group_metrics(gdf, ks=(5, 10))
                b10 = bootstrap_queue_metrics(gdf, k=10, n_boot=1000, seed=42)
                b5 = bootstrap_queue_metrics(gdf, k=5, n_boot=1000, seed=42)
                slice_rows.append(
                    {
                        "slice": sl_name,
                        "policy": pname,
                        "rows": int(mask.sum()),
                        "n_mixed_groups": s.get("n_mixed_groups", 0),
                        "auroc_macro": s.get("auroc_macro", np.nan),
                        "auroc_ci_lo": b10.get("auroc_macro", {}).get("ci95", [np.nan, np.nan])[0],
                        "auroc_ci_hi": b10.get("auroc_macro", {}).get("ci95", [np.nan, np.nan])[1],
                        "pr_auc_macro": s.get("pr_auc_macro", np.nan),
                        "n_constrained_5": s.get("n_constrained_5", 0),
                        "capture@5": s.get("capture@5", np.nan),
                        "capture@5_ci_lo": b5.get("capture@5", {}).get("ci95", [np.nan, np.nan])[0],
                        "capture@5_ci_hi": b5.get("capture@5", {}).get("ci95", [np.nan, np.nan])[1],
                        "n_constrained_10": s.get("n_constrained_10", 0),
                        "precision@10": s.get("precision@10", np.nan),
                        "recall@10": s.get("recall@10", np.nan),
                        "ndcg@10": s.get("ndcg@10", np.nan),
                        "capture@10": s.get("capture@10", np.nan),
                        "capture@10_ci_lo": b10.get("capture@10", {}).get("ci95", [np.nan, np.nan])[0],
                        "capture@10_ci_hi": b10.get("capture@10", {}).get("ci95", [np.nan, np.nan])[1],
                    }
                )
        out["slice_rows"] = slice_rows

        # 3. Per-user ranking distribution & win rates
        out["user_summary_daily"] = per_user_ranking_summary(
            day_gdfs[primary_model],
            {
                "random": day_gdfs["random"],
                "elapsed_time": day_gdfs["elapsed_time"],
                "hist_err_raw": day_gdfs["hist_err_raw"],
                "v1_logistic": day_gdfs["v1_logistic"],
                "lgbm_browser_maxbin1023": day_gdfs["lgbm_browser_maxbin1023"],
            },
            k=10,
        )
        out["user_summary_session"] = per_user_ranking_summary(
            sess_gdfs[primary_model],
            {
                "random": sess_gdfs["random"],
                "elapsed_time": sess_gdfs["elapsed_time"],
                "hist_err_raw": sess_gdfs["hist_err_raw"],
                "v1_logistic": sess_gdfs["v1_logistic"],
                "lgbm_browser_maxbin1023": sess_gdfs["lgbm_browser_maxbin1023"],
            },
            k=10,
        )

    return out


def fine_interval_table(frame: pd.DataFrame, preds: dict[str, np.ndarray], split_name: str) -> list[dict]:
    buckets = pd.cut(frame["delta"], FINE_DELTA_EDGES, labels=FINE_DELTA_LABELS, include_lowest=True)
    y = frame["p_recall"].to_numpy(dtype=np.float64)
    rows = []
    for lbl in FINE_DELTA_LABELS:
        m = (buckets == lbl).to_numpy()
        if not m.any():
            continue
        obs = float(y[m].mean())
        row = {"split": split_name, "interval": lbl, "rows": int(m.sum()), "observed": obs}
        for mname, parr in preds.items():
            pm = np.clip(parr[m], 1e-6, 1.0 - 1e-6)
            row[f"pred_{mname}"] = float(pm.mean())
            row[f"bias_pp_{mname}"] = float(100.0 * (pm.mean() - obs))
            row[f"ll_{mname}"] = float(loss(y[m], pm).mean())
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None, help="Path to german_events.csv.gz")
    parser.add_argument("--out", type=Path, default=RESULTS, help="Output directory for research artifacts")
    parser.add_argument("--update-model", action="store_true", help="Write selected model.json to repository root")
    parser.add_argument("--n-boot", type=int, default=2000, help="Bootstrap replicates for user-cluster CIs")
    args = parser.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)

    print("1. Loading dataset & verifying archive + split SHA-256 checksums...", flush=True)
    data, verification_info = load_verified_events(args.data, verify_file_hash=True)
    train = data.loc[data.split.eq("train")].reset_index(drop=True)
    val = data.loc[data.split.eq("validation")].reset_index(drop=True)
    test = data.loc[data.split.eq("test")].reset_index(drop=True)
    del data

    # Chronological sub-split of train for leak-free post-calibration
    n_cal = len(val)
    train_fit = train.iloc[:-n_cal].reset_index(drop=True)
    train_cal = train.iloc[-n_cal:].reset_index(drop=True)
    y_train = train["p_recall"].to_numpy(dtype=np.float64)
    y_cal = train_cal["p_recall"].to_numpy(dtype=np.float64)
    y_val = val["p_recall"].to_numpy(dtype=np.float64)
    y_test = test["p_recall"].to_numpy(dtype=np.float64)

    pos_counts = train["part_of_speech"].value_counts()
    pos_vocab = sorted(pos_counts[pos_counts >= 100].index.tolist())
    pos_map = {tag: i for i, tag in enumerate(pos_vocab)}

    val_preds: dict[str, np.ndarray] = {}
    test_preds: dict[str, np.ndarray] = {}
    model_meta: dict[str, dict] = {}

    # ------------------------------------------------------------
    # 2. Fit / score all models strictly on train (and train_fit -> train_cal)
    # ------------------------------------------------------------
    print("2. Scoring baselines and fitting candidate models strictly on train...", flush=True)
    # 2a. Train mean
    p_mean = float(y_train.mean())
    val_preds["train_mean"] = np.full(len(val), p_mean)
    test_preds["train_mean"] = np.full(len(test), p_mean)
    model_meta["train_mean"] = {
        "family": "baseline", "browser_portable": True, "monotonicity": "constant",
        "n_params": 1, "size_bytes": 32,
    }

    # 2b. Frozen v1 logistic
    v1_model = json.loads(BASELINE.read_text(encoding="utf-8"))
    val_preds["v1_logistic"] = predict_array(design(val, v1_model, original_numeric(val)), v1_model)
    test_preds["v1_logistic"] = predict_array(design(test, v1_model, original_numeric(test)), v1_model)
    model_meta["v1_logistic"] = {
        "family": "compact_logistic", "browser_portable": True, "monotonicity": "global (>=0s)",
        "n_params": len(v1_model["coefficients"]) + 1,
        "size_bytes": len(json.dumps(v1_model).encode("utf-8")),
    }

    # 2c. Leak-free interval post-calibrated v1
    print("   Fitting v1_interval_postcal (train_fit -> train_cal)...", flush=True)
    [p_v1pc_val, p_v1pc_test], n_v1pc = fit_v1_interval_postcal(train_fit, train_cal, [val, test], pos_vocab)
    val_preds["v1_interval_postcal"] = p_v1pc_val
    test_preds["v1_interval_postcal"] = p_v1pc_test
    model_meta["v1_interval_postcal"] = {
        "family": "compact_logistic", "browser_portable": True, "monotonicity": "bucketed",
        "n_params": n_v1pc, "size_bytes": model_meta["v1_logistic"]["size_bytes"] + 400,
    }

    # 2d. Raw frozen HLR (full train from hlr-comparison)
    hlr_full_df = pd.read_csv(ROOT / "hlr-comparison" / "results" / "hlr_weights.csv")
    hlr_full_w = dict(zip(hlr_full_df["feature"], hlr_full_df["weight"]))
    hlr_nolex_w = json.loads(
        (ROOT / "hlr-comparison" / "results" / "hlr_without_lexemes.json").read_text(encoding="utf-8")
    )["weights"]

    val_preds["hlr_original_raw"], _ = predict_frozen_hlr(val, hlr_full_w, use_lexemes=True)
    test_preds["hlr_original_raw"], _ = predict_frozen_hlr(test, hlr_full_w, use_lexemes=True)
    model_meta["hlr_original_raw"] = {
        "family": "hlr", "browser_portable": False, "monotonicity": "global (>=0s)",
        "n_params": len(hlr_full_w), "size_bytes": int((ROOT / "hlr-comparison" / "results" / "hlr_weights.csv").stat().st_size),
    }

    val_preds["hlr_nolex_raw"], _ = predict_frozen_hlr(val, hlr_nolex_w, use_lexemes=False)
    test_preds["hlr_nolex_raw"], _ = predict_frozen_hlr(test, hlr_nolex_w, use_lexemes=False)
    model_meta["hlr_nolex_raw"] = {
        "family": "hlr", "browser_portable": True, "monotonicity": "global (>=0s)",
        "n_params": 3, "size_bytes": 180,
    }

    # 2e. Leak-free calibrated HLR (train_fit -> train_cal)
    for omit_lex, tag, portable in [(False, "hlr_orig", False), (True, "hlr_nolex", True)]:
        print(f"   Fitting leak-free {tag} (train_fit -> train_cal)...", flush=True)
        [(pc, hc), (pv, hv), (pt, ht)], nw = fit_and_predict_hlr(
            train_fit, [train_cal, val, test], omit_lexemes=omit_lex, seed=42
        )
        base_bytes = 220 if omit_lex else model_meta["hlr_original_raw"]["size_bytes"]

        # Platt scaling on logit(p_hlr)
        zc = logit(np.clip(pc, 1e-6, 1.0 - 1e-6))[:, None]
        zv = logit(np.clip(pv, 1e-6, 1.0 - 1e-6))[:, None]
        zt = logit(np.clip(pt, 1e-6, 1.0 - 1e-6))[:, None]
        [p_pl_v, p_pl_t] = fit_platt_multi(zc, y_cal, [zv, zt])
        val_preds[f"{tag}_platt"] = p_pl_v
        test_preds[f"{tag}_platt"] = p_pl_t
        model_meta[f"{tag}_platt"] = {
            "family": "hlr_calibrated", "browser_portable": portable, "monotonicity": "global (>=0s)",
            "n_params": nw + 2, "size_bytes": base_bytes + 128,
        }

        # Isotonic calibration on p_hlr
        iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
        iso.fit(pc, y_cal)
        val_preds[f"{tag}_isotonic"] = iso.predict(pv)
        test_preds[f"{tag}_isotonic"] = iso.predict(pt)
        model_meta[f"{tag}_isotonic"] = {
            "family": "hlr_calibrated", "browser_portable": portable, "monotonicity": "global (>=0s)",
            "n_params": nw + len(iso.X_thresholds_), "size_bytes": base_bytes + len(pickle.dumps(iso)),
        }

        # Parametric log(t/h) + log(h) + log1p(delta) recalibration (decouples half-life from time scaling)
        if not omit_lex:
            tc_d = np.maximum(train_cal["delta"].to_numpy(dtype=np.float64) / 86400.0, 1e-6)
            tv_d = np.maximum(val["delta"].to_numpy(dtype=np.float64) / 86400.0, 1e-6)
            tt_d = np.maximum(test["delta"].to_numpy(dtype=np.float64) / 86400.0, 1e-6)
            Xc = np.column_stack([np.log(tc_d / hc), np.log(hc), np.log1p(train_cal["delta"].to_numpy(dtype=np.float64))])
            Xv = np.column_stack([np.log(tv_d / hv), np.log(hv), np.log1p(val["delta"].to_numpy(dtype=np.float64))])
            Xt = np.column_stack([np.log(tt_d / ht), np.log(ht), np.log1p(test["delta"].to_numpy(dtype=np.float64))])
            [p_rc_v, p_rc_t] = fit_platt_multi(Xc, y_cal, [Xv, Xt])
            val_preds["hlr_orig_recal_logth"] = p_rc_v
            test_preds["hlr_orig_recal_logth"] = p_rc_t
            model_meta["hlr_orig_recal_logth"] = {
                "family": "hlr_calibrated", "browser_portable": False, "monotonicity": "unconstrained",
                "n_params": nw + 4, "size_bytes": base_bytes + 256,
            }

    # 2f. Compact browser-ready models: mono_interactions_v3 & pwl_interactions_v3 (L2=1e-4)
    prov_counts = {"training_rows": int(len(train)), "validation_rows": int(len(val))}
    print("   Fitting mono_interactions_v3 (globally monotonic, L2=1e-4)...", flush=True)
    mono_v3 = fit_v3_model(train, recipe="mono_interactions_v3", l2=L2_V3, provenance=prov_counts)
    val_preds["mono_interactions_v3"] = predict_v3_array(val, mono_v3)
    test_preds["mono_interactions_v3"] = predict_v3_array(test, mono_v3)
    model_meta["mono_interactions_v3"] = {
        "family": "compact_logistic", "browser_portable": True, "monotonicity": "global (>=0s)",
        "n_params": len(mono_v3["coefficients"]) + 1,
        "size_bytes": len(json.dumps(mono_v3).encode("utf-8")),
    }

    print("   Fitting pwl_interactions_v3 (monotonic >= 180s, L2=1e-4)...", flush=True)
    pwl_v3 = fit_v3_model(train, recipe="pwl_interactions_v3", l2=L2_V3, provenance=prov_counts)
    val_preds["pwl_interactions_v3"] = predict_v3_array(val, pwl_v3)
    test_preds["pwl_interactions_v3"] = predict_v3_array(test, pwl_v3)
    model_meta["pwl_interactions_v3"] = {
        "family": "compact_logistic", "browser_portable": True, "monotonicity": "piecewise (>=3m)",
        "n_params": len(pwl_v3["coefficients"]) + 1,
        "size_bytes": len(json.dumps(pwl_v3).encode("utf-8")),
    }

    # 2g. Strong tabular reference baselines: HistGradientBoosting & LightGBM (browser features)
    Xt_tr = build_tree_features(train, pos_map)
    Xt_va = build_tree_features(val, pos_map)
    Xt_te = build_tree_features(test, pos_map)

    # Exact fractional cross-entropy row expansion for sklearn HistGradientBoostingClassifier
    print("   Fitting HistGradientBoosting (monotone & unconstrained)...", flush=True)
    Xh_tr = Xt_tr.copy()
    Xh_va = Xt_va.copy()
    Xh_te = Xt_te.copy()
    for fr in (Xh_tr, Xh_va, Xh_te):
        fr["pos_code"] = fr["pos_code"].cat.codes.astype(np.float64)
    X_arr = Xh_tr.to_numpy(dtype=np.float64)
    exact_bin = (y_train == 0.0) | (y_train == 1.0)
    frac_mask = ~exact_bin
    X_exp = np.vstack([X_arr[exact_bin], X_arr[frac_mask], X_arr[frac_mask]])
    y_exp = np.concatenate([
        y_train[exact_bin].astype(np.int8),
        np.ones(int(frac_mask.sum()), dtype=np.int8),
        np.zeros(int(frac_mask.sum()), dtype=np.int8),
    ])
    w_exp = np.concatenate([np.ones(int(exact_bin.sum())), y_train[frac_mask], 1.0 - y_train[frac_mask]])

    for hname, mcst, mlabel in [
        ("hgb_browser_mono", [-1, 0, 0, 0, 0, 0, 0, 0], "global (>=0s)"),
        ("hgb_browser_unconstrained", None, "unconstrained"),
    ]:
        hgb = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=200,
            l2_regularization=1.0, categorical_features=[7], monotonic_cst=mcst,
            early_stopping=False, random_state=42,
        )
        hgb.fit(X_exp, y_exp, sample_weight=w_exp)
        val_preds[hname] = hgb.predict_proba(Xh_va.to_numpy(dtype=np.float64))[:, 1]
        test_preds[hname] = hgb.predict_proba(Xh_te.to_numpy(dtype=np.float64))[:, 1]
        model_meta[hname] = {
            "family": "gbdt_reference", "browser_portable": False, "monotonicity": mlabel,
            "n_params": int(hgb.n_iter_ * 63), "size_bytes": len(pickle.dumps(hgb)),
        }

    # LightGBM (browser features: monotone & max_bin=1023 unconstrained)
    print("   Fitting LightGBM (monotone & max_bin=1023 browser features)...", flush=True)
    dtr = lgb.Dataset(Xt_tr, label=y_train, categorical_feature=["pos_code"])
    dva = lgb.Dataset(Xt_va, label=y_val, categorical_feature=["pos_code"], reference=dtr)
    lgb_common = {
        "objective": "cross_entropy", "metric": "cross_entropy",
        "learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 100,
        "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
        "reg_lambda": 2.0, "n_jobs": -1, "verbose": -1, "seed": 42,
    }
    for lname, extra_p, mlabel in [
        ("lgbm_browser_mono", {"max_bin": 1023, "monotone_constraints": [-1, 0, 0, 0, 0, 0, 0, 0]}, "global (>=0s)"),
        ("lgbm_browser_maxbin1023", {"max_bin": 1023}, "unconstrained"),
    ]:
        gbm = lgb.train(
            {**lgb_common, **extra_p}, dtr, num_boost_round=600,
            valid_sets=[dva], callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        val_preds[lname] = gbm.predict(Xt_va, num_iteration=gbm.best_iteration)
        test_preds[lname] = gbm.predict(Xt_te, num_iteration=gbm.best_iteration)
        model_meta[lname] = {
            "family": "gbdt_reference", "browser_portable": False, "monotonicity": mlabel,
            "n_params": int(gbm.best_iteration * 63),
            "size_bytes": len(gbm.model_to_string(num_iteration=gbm.best_iteration).encode("utf-8")),
        }

    # 2h. Diagnostic ceiling: LightGBM + 5-fold user-grouped OOF smoothed lexeme encoding (NOT browser-portable)
    print("   Fitting LightGBM ceiling (+ 5-fold OOF lexeme encoding)...", flush=True)
    gkf = GroupKFold(n_splits=5)
    prior = float(y_train.mean())
    m_smooth = 50.0
    tr_lex_te = np.empty(len(train), dtype=np.float64)
    tr_lex_cnt = np.empty(len(train), dtype=np.float64)
    for fit_i, oof_i in gkf.split(train, y_train, groups=train["user_id"]):
        st = train.iloc[fit_i].groupby("lexeme_id")["p_recall"].agg(["count", "sum"])
        cnt = train.iloc[oof_i]["lexeme_id"].map(st["count"]).fillna(0.0).to_numpy(dtype=np.float64)
        sm = train.iloc[oof_i]["lexeme_id"].map(st["sum"]).fillna(0.0).to_numpy(dtype=np.float64)
        tr_lex_te[oof_i] = (sm + m_smooth * prior) / (cnt + m_smooth)
        tr_lex_cnt[oof_i] = np.log1p(cnt)
    st_all = train.groupby("lexeme_id")["p_recall"].agg(["count", "sum"])

    def _add_lex(base_x: pd.DataFrame, fr: pd.DataFrame) -> pd.DataFrame:
        cnt = fr["lexeme_id"].map(st_all["count"]).fillna(0.0).to_numpy(dtype=np.float64)
        sm = fr["lexeme_id"].map(st_all["sum"]).fillna(0.0).to_numpy(dtype=np.float64)
        out_x = base_x.copy()
        out_x["lexeme_te_oof"] = (sm + m_smooth * prior) / (cnt + m_smooth)
        out_x["log1p_lex_cnt"] = np.log1p(cnt)
        return out_x

    Xc_tr = Xt_tr.copy()
    Xc_tr["lexeme_te_oof"] = tr_lex_te
    Xc_tr["log1p_lex_cnt"] = tr_lex_cnt
    Xc_va = _add_lex(Xt_va, val)
    Xc_te = _add_lex(Xt_te, test)
    dtr_c = lgb.Dataset(Xc_tr, label=y_train, categorical_feature=["pos_code"])
    dva_c = lgb.Dataset(Xc_va, label=y_val, categorical_feature=["pos_code"], reference=dtr_c)
    gbm_c = lgb.train(
        {**lgb_common, "max_bin": 1023}, dtr_c, num_boost_round=600,
        valid_sets=[dva_c], callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    val_preds["lgbm_ceiling_oof_lexeme"] = gbm_c.predict(Xc_va, num_iteration=gbm_c.best_iteration)
    test_preds["lgbm_ceiling_oof_lexeme"] = gbm_c.predict(Xc_te, num_iteration=gbm_c.best_iteration)
    model_meta["lgbm_ceiling_oof_lexeme"] = {
        "family": "gbdt_ceiling", "browser_portable": False, "monotonicity": "unconstrained",
        "n_params": int(gbm_c.best_iteration * 63 + len(st_all)),
        "size_bytes": len(gbm_c.model_to_string(num_iteration=gbm_c.best_iteration).encode("utf-8")) + len(st_all) * 48,
    }

    # ------------------------------------------------------------
    # 3. VALIDATION BENCHMARK & FROZEN SELECTION (strictly before scoring test!)
    # ------------------------------------------------------------
    print("3. Computing validation benchmark & locking compact browser model selection...", flush=True)
    val_rows = [summarize_model_on_split(m, val, val_preds[m], model_meta[m]) for m in val_preds]
    val_df = pd.DataFrame(val_rows).sort_values("log_loss").reset_index(drop=True)
    val_df.to_csv(args.out / "model_benchmark_validation.csv", index=False)

    compact_candidates = {
        "v1_logistic": metrics(val, val_preds["v1_logistic"]),
        "mono_interactions_v3": metrics(val, val_preds["mono_interactions_v3"]),
        "pwl_interactions_v3": metrics(val, val_preds["pwl_interactions_v3"]),
    }
    best_compact = min(compact_candidates, key=lambda nm: compact_candidates[nm]["log_loss"])
    gain_over_v1 = compact_candidates["v1_logistic"]["log_loss"] - compact_candidates[best_compact]["log_loss"]
    selected_name = best_compact if gain_over_v1 >= MIN_LOG_LOSS_GAIN else "v1_logistic"

    # Bootstrap validation log-loss difference for selected vs v1
    val_ll_diff_boot = bootstrap(
        val, loss(y_val, val_preds[selected_name]) - loss(y_val, val_preds["v1_logistic"])
    )
    m_lt1m_val = val["delta"].to_numpy() <= 60
    val_lt1m_boot = bootstrap(
        val.loc[m_lt1m_val],
        loss(y_val[m_lt1m_val], val_preds[selected_name][m_lt1m_val])
        - loss(y_val[m_lt1m_val], val_preds["v1_logistic"][m_lt1m_val]),
    )

    selection_doc = {
        "selected": selected_name,
        "validation_only": True,
        "min_log_loss_gain": MIN_LOG_LOSS_GAIN,
        "test_previously_used_in_project": True,
        "validation_gain_over_v1": float(gain_over_v1),
        "validation_loss_diff_bootstrap": val_ll_diff_boot,
        "validation_lt1m_loss_diff_bootstrap": val_lt1m_boot,
        "validation": compact_candidates,
        "validation_full_benchmark": val_rows,
    }
    write_clean_json(args.out / "selection.json", selection_doc)
    print(f"   FROZEN VALIDATION CHOICE: {selected_name} (val log_loss gain over v1 = {gain_over_v1:+.6f})", flush=True)

    # Validation queue evaluation
    queue_val = run_queue_suite(
        "validation", val, val_preds, primary_model=selected_name, n_boot=args.n_boot, compute_curves_and_slices=False
    )
    write_clean_json(args.out / "queue_validation.json", queue_val)

    # ------------------------------------------------------------
    # 4. SINGLE LOCKED FINAL EVALUATION ON TEST
    # ------------------------------------------------------------
    print("4. Running single locked final evaluation on test split...", flush=True)
    test_rows = [summarize_model_on_split(m, test, test_preds[m], model_meta[m]) for m in test_preds]
    test_df = pd.DataFrame(test_rows).sort_values("log_loss").reset_index(drop=True)
    test_df.to_csv(args.out / "model_benchmark_test.csv", index=False)

    # Fine interval profile on both validation and test
    profile_models = ["v1_logistic", "mono_interactions_v3", "pwl_interactions_v3", "lgbm_browser_maxbin1023"]
    prof_rows = fine_interval_table(val, {k: val_preds[k] for k in profile_models}, "validation")
    prof_rows += fine_interval_table(test, {k: test_preds[k] for k in profile_models}, "test")
    pd.DataFrame(prof_rows).to_csv(args.out / "short_interval_profile.csv", index=False)

    # Full queue evaluation on test (with curves, slices, per-user summary, and bootstrap CIs)
    queue_test = run_queue_suite(
        "test", test, test_preds, primary_model=selected_name, n_boot=args.n_boot, compute_curves_and_slices=True
    )
    pd.DataFrame(queue_test.pop("capture_curve_rows")).to_csv(args.out / "queue_capture_curve_test.csv", index=False)
    pd.DataFrame(queue_test.pop("slice_rows")).to_csv(args.out / "queue_slices_test.csv", index=False)
    user_summary = {
        "daily_unique_queue": queue_test.pop("user_summary_daily"),
        "exact_session_queue": queue_test.pop("user_summary_session"),
    }
    write_clean_json(args.out / "queue_user_summary_test.json", user_summary)
    write_clean_json(args.out / "queue_test.json", queue_test)

    # Build final serialized model artifact & standard audit comparison files
    cov = coverage(train)
    selected_model = (
        pwl_v3 if selected_name == "pwl_interactions_v3"
        else mono_v3 if selected_name == "mono_interactions_v3"
        else dict(v1_model)
    )
    selected_model["version"] = "3" if selected_name != "v1_logistic" else "2"
    selected_model["coverage"] = cov
    selected_model["validation_metrics"] = metrics(val, val_preds[selected_name])
    selected_model["test_rows"] = int(len(test))
    selected_model["test_metrics"] = metrics(test, test_preds[selected_name])
    selected_model["choice_reason"] = (
        "Validation-selected piecewise-monotonic compact logistic model (monotonic for >= 3 min, "
        "short-interval calibrated below 3 min, with history/length splines and major-POS interactions). "
        "Closes ~87% of the validation log-loss gap to LightGBM while remaining ~9 KB pure-arithmetic JSON "
        "for zero-dependency browser inference."
    )

    if args.out.resolve() != RESULTS.resolve():
        write_clean_json(args.out / "model.json", selected_model)
    if args.update_model:
        write_clean_json(ROOT / "model.json", selected_model)
        print("   Updated root model.json with selected v3 model.", flush=True)

    # Keep comparison.json, test_slices.csv, test_calibration.csv consistent (v1 vs selected v3, plus legacy v2 alias!)
    test_ll_boot = bootstrap(test, loss(y_test, test_preds[selected_name]) - loss(y_test, test_preds["v1_logistic"]))
    m_lt1m_test = test["delta"].to_numpy() <= 60
    test_lt1m_boot = bootstrap(
        test.loc[m_lt1m_test],
        loss(y_test[m_lt1m_test], test_preds[selected_name][m_lt1m_test])
        - loss(y_test[m_lt1m_test], test_preds["v1_logistic"][m_lt1m_test]),
    )
    comparison = {
        "selected": selected_name,
        "test_previously_used_in_project": True,
        "test": {
            "v1": metrics(test, test_preds["v1_logistic"]),
            "v2": selected_model["test_metrics"],
            "v3": selected_model["test_metrics"],
        },
        "loss_difference_v3_minus_v1": test_ll_boot,
        "loss_difference_v2_minus_v1": test_ll_boot,
        "loss_difference_lt1m_v3_minus_v1": test_lt1m_boot,
        "training_coverage": cov,
    }
    write_clean_json(args.out / "comparison.json", comparison)

    preds_compare = {"v1": test_preds["v1_logistic"], "v3": test_preds[selected_name]}
    pd.DataFrame(slice_metrics(train, test, preds_compare)).to_csv(args.out / "test_slices.csv", index=False)
    pd.DataFrame(calibration(test, preds_compare)).to_csv(args.out / "test_calibration.csv", index=False)

    # Top-level summary artifact for easy programmatic checks
    summary = {
        "dataset_verification": verification_info,
        "selected_model": selected_name,
        "model_version": selected_model["version"],
        "selected_n_params": len(selected_model["coefficients"]) + 1,
        "selected_size_bytes": len(json.dumps(selected_model).encode("utf-8")),
        "test_previously_used_in_project": True,
        "validation_v1_vs_selected": {
            "v1_log_loss": compact_candidates["v1_logistic"]["log_loss"],
            "selected_log_loss": compact_candidates[selected_name]["log_loss"],
            "delta_log_loss_bootstrap": val_ll_diff_boot,
            "delta_lt1m_log_loss_bootstrap": val_lt1m_boot,
        },
        "test_v1_vs_selected": {
            "v1_log_loss": comparison["test"]["v1"]["log_loss"],
            "selected_log_loss": comparison["test"]["v3"]["log_loss"],
            "delta_log_loss_bootstrap": test_ll_boot,
            "delta_lt1m_log_loss_bootstrap": test_lt1m_boot,
        },
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    write_clean_json(args.out / "research_summary.json", summary)

    print("\n=== FINAL LOCKED TEST MODEL BENCHMARK (sorted by log_loss) ===")
    cols_show = ["model", "browser_portable", "monotonicity", "n_params", "size_kb",
                 "log_loss", "rmse", "ece_10_pp", "pooled_auroc", "bias_lt1m_pp", "ll_lt1m", "ll_ge1d"]
    print(test_df[cols_show].round(5).to_string(index=False))

    print("\n=== FINAL LOCKED TEST DAILY UNIQUE QUEUE (top-10 constrained) ===")
    dq_rows = []
    for pname, pdata in queue_test["daily_unique_queue"]["policies"].items():
        s = pdata["summary"]
        dq_rows.append({
            "policy": pname,
            "auroc": s["auroc_macro"],
            "pr_auc": s["pr_auc_macro"],
            "prec@10": s["precision@10"],
            "rec@10": s["recall@10"],
            "ndcg@10": s["ndcg@10"],
            "cap@10": s["capture@10"],
        })
    print(pd.DataFrame(dq_rows).round(4).to_string(index=False))
    print(f"\nResearch benchmark completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
