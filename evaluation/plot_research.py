"""Generate publication-quality English research figures from committed evaluation/results artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
INTERVAL_LABELS = ["<1m", "1m–1h", "1h–1d", "1–7d", "7–30d", "30–90d", ">90d"]

# Colorblind-safe Okabe-Ito inspired palette
PALETTE = {
    "random": "#8c8c8c",
    "elapsed_time": "#cc79a7",
    "hist_err_raw": "#e69f00",
    "hlr_orig_platt": "#56b4e9",
    "v1_logistic": "#315b9b",
    "mono_interactions_v3": "#009e73",
    "pwl_interactions_v3": "#c83e1f",
    "hgb_browser_unconstrained": "#6a51a3",
    "lgbm_browser_maxbin1023": "#1b7837",
    "lgbm_ceiling_oof_lexeme": "#222222",
}


def _style():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": False,
        }
    )


def plot_queue_capture(out_dir: Path = RESULTS) -> None:
    curve = pd.read_csv(out_dir / "queue_capture_curve_test.csv")
    qtest = json.loads((out_dir / "queue_test.json").read_text(encoding="utf-8"))
    daily = qtest["daily_unique_queue"]["policies"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), layout="constrained")

    # Panel A: Forgetting capture@k curve vs daily card budget
    plot_specs = [
        ("lgbm_ceiling_oof_lexeme", "LightGBM (+ lexeme ceiling)", ":", 1.8, None),
        ("lgbm_browser_maxbin1023", "LightGBM (browser features)", "-.", 2.0, "s"),
        ("pwl_interactions_v3", "v3 Compact PWL (selected)", "-", 2.5, "o"),
        ("v1_logistic", "v1 Logistic (previous)", "--", 1.9, "^"),
        ("hist_err_raw", "Historical error rate", "-", 1.6, "D"),
        ("random", "Random order", ":", 1.5, None),
        ("elapsed_time", "Elapsed time (due-order)", "--", 1.7, "v"),
    ]
    for pol, lbl, ls, lw, mk in plot_specs:
        sub = curve.loc[curve.policy.eq(pol)].sort_values("k")
        if sub.empty:
            continue
        col = PALETTE[pol]
        ax1.plot(
            sub["k"],
            100.0 * sub["capture"],
            linestyle=ls,
            linewidth=lw,
            marker=mk,
            markersize=4.5,
            color=col,
            label=lbl,
        )
        if pol in ("pwl_interactions_v3", "elapsed_time", "random"):
            ax1.fill_between(
                sub["k"],
                100.0 * sub["capture_ci_lo"],
                100.0 * sub["capture_ci_hi"],
                color=col,
                alpha=0.12,
                linewidth=0,
            )

    ax1.axvline(10, color="#444444", linestyle=":", linewidth=1.2)
    ax1.text(10.5, 11.0, "Wortzeit default\ndaily cap (k = 10)", fontsize=8.8, color="#333333")
    ax1.set_xlabel("Daily review limit k (cards queued per user-day, constrained n > k)")
    ax1.set_ylabel("Forgotten words caught in top-k (%)")
    ax1.set_title("A. Forgetting Capture vs. Daily Queue Limit (Test)")
    ax1.set_xlim(1, 30)
    ax1.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax1.legend(loc="lower right", fontsize=8.5)

    # Panel B: Top-10 daily queue bar chart with 95% user-cluster bootstrap CIs
    bar_order = [
        ("elapsed_time", "Elapsed time\n(due-order)"),
        ("random", "Random\norder"),
        ("hlr_orig_platt", "HLR Platt\n(calibrated)"),
        ("hist_err_raw", "Historical\nerror rate"),
        ("v1_logistic", "v1 Logistic\n(31 params)"),
        ("pwl_interactions_v3", "v3 Compact\n(116 params)"),
        ("lgbm_browser_maxbin1023", "LightGBM\n(browser)"),
        ("lgbm_ceiling_oof_lexeme", "LightGBM\n(+ lexeme)"),
    ]
    y_pos = np.arange(len(bar_order))
    caps, err_lo, err_hi, cols, ylabs = [], [], [], [], []
    for pol, lbl in bar_order:
        b = daily[pol]["bootstrap_k10"]["capture@10"]
        mean_v = 100.0 * b["mean"]
        lo_v, hi_v = 100.0 * b["ci95"][0], 100.0 * b["ci95"][1]
        caps.append(mean_v)
        err_lo.append(max(0.0, mean_v - lo_v))
        err_hi.append(max(0.0, hi_v - mean_v))
        cols.append(PALETTE[pol])
        ylabs.append(lbl)

    bars = ax2.barh(
        y_pos,
        caps,
        xerr=[err_lo, err_hi],
        color=cols,
        alpha=0.9,
        height=0.64,
        error_kw={"ecolor": "#222222", "elinewidth": 1.2, "capsize": 3},
    )
    ax2.set_yticks(y_pos, ylabs, fontsize=8.8)
    ax2.set_xlabel("Forgotten words caught in top-10 daily queue (%, 95% user-cluster CI)")
    ax2.set_title("B. Daily Top-10 Capture Comparison (Test, n > 10)")
    ax2.set_xlim(18, max(caps) + 5.5)
    for bar, val, hi in zip(bars, caps, err_hi):
        ax2.text(val + hi + 0.45, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.8, fontweight="bold")

    fig.savefig(out_dir / "queue_capture_curve.png", dpi=180)
    plt.close(fig)


def plot_calibration_comparison(out_dir: Path = RESULTS) -> None:
    cal = pd.read_csv(out_dir / "test_calibration.csv")
    slices = pd.read_csv(out_dir / "test_slices.csv")
    prof = pd.read_csv(out_dir / "short_interval_profile.csv")
    prof_t = prof.loc[prof["split"].eq("test")].copy()

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 4.8), layout="constrained")

    # Panel A: Reliability diagram (v1 vs v3)
    ax1.plot([0.56, 1.0], [0.56, 1.0], "--", color="#666666", linewidth=1.2, label="Perfect calibration")
    for mkey, lbl, col, mk, ls in [
        ("v1", "v1 Logistic", PALETTE["v1_logistic"], "o", "-"),
        ("v3", "v3 Compact PWL", PALETTE["pwl_interactions_v3"], "s", "-"),
    ]:
        sub = cal.loc[cal.model.eq(mkey) & cal.rows.ge(100)].sort_values("from")
        ax1.plot(sub["predicted"], sub["observed"], marker=mk, linestyle=ls, linewidth=2.0, markersize=5.0, color=col, label=lbl)
    ax1.set_xlabel("Mean predicted recall")
    ax1.set_ylabel("Observed recall fraction")
    ax1.set_title("A. Held-Out Calibration (Test, bins ≥ 100 rows)")
    ax1.set_xlim(0.56, 0.99)
    ax1.set_ylim(0.56, 0.99)
    ax1.legend(loc="upper left", fontsize=9)

    # Panel B: Interval bias bar chart (v1 vs v3)
    x = np.arange(len(INTERVAL_LABELS))
    w = 0.36
    s_v1 = slices.loc[slices.model.eq("v1") & slices["slice"].eq("interval")].set_index("group").loc[INTERVAL_LABELS]
    s_v3 = slices.loc[slices.model.eq("v3") & slices["slice"].eq("interval")].set_index("group").loc[INTERVAL_LABELS]
    ax2.bar(x - w / 2, s_v1["bias_pp"], width=w, color=PALETTE["v1_logistic"], label="v1 Logistic")
    ax2.bar(x + w / 2, s_v3["bias_pp"], width=w, color=PALETTE["pwl_interactions_v3"], label="v3 Compact PWL")
    ax2.axhline(0.0, color="#333333", linewidth=1.0)
    ax2.set_xticks(x, INTERVAL_LABELS, rotation=28, ha="right", fontsize=8.8)
    ax2.set_ylabel("Predicted minus observed (pp)")
    ax2.set_ylim(-2.5, 15.6)
    ax2.set_title("B. Calibration Bias by Interval (Test)")
    ax2.legend(loc="upper right", fontsize=9)
    # Direct label on <1m bars
    b1_v1 = float(s_v1.loc["<1m", "bias_pp"])
    b1_v3 = float(s_v3.loc["<1m", "bias_pp"])
    ax2.text(0 - w / 2, b1_v1 + 0.4, f"{b1_v1:+.1f}", ha="center", va="bottom", fontsize=8.2, color=PALETTE["v1_logistic"], fontweight="bold")
    ax2.text(0 + w / 2, b1_v3 + (0.4 if b1_v3 >= 0 else -1.1), f"{b1_v3:+.1f}", ha="center", va="bottom", fontsize=8.2, color=PALETTE["pwl_interactions_v3"], fontweight="bold")

    # Panel C: Fine-grained short-to-long elapsed-time recall profile on test
    xi = np.arange(len(prof_t))
    # Shade <3 min observational retry regime (indices up to "2-3m")
    short_end = int(np.where(prof_t["interval"].to_numpy() == "2-3m")[0][0]) + 0.5 if "2-3m" in prof_t["interval"].values else 4.5
    ax3.axvspan(-0.5, short_end, color="#fce8d5", alpha=0.55, label="Short retry regime (<3m)")
    ax3.plot(xi, 100.0 * prof_t["observed"], "o-", color="#111111", linewidth=2.2, markersize=4.5, label="Observed (test)")
    ax3.plot(xi, 100.0 * prof_t["pred_v1_logistic"], "--", color=PALETTE["v1_logistic"], linewidth=1.7, label="v1 Logistic (mono)")
    ax3.plot(xi, 100.0 * prof_t["pred_mono_interactions_v3"], ":", color=PALETTE["mono_interactions_v3"], linewidth=1.8, label="v3 Mono (global)")
    ax3.plot(xi, 100.0 * prof_t["pred_pwl_interactions_v3"], "s-", color=PALETTE["pwl_interactions_v3"], linewidth=2.0, markersize=4.0, label="v3 Compact PWL")
    ax3.plot(xi, 100.0 * prof_t["pred_lgbm_browser_maxbin1023"], "-.", color=PALETTE["lgbm_browser_maxbin1023"], linewidth=1.6, label="LightGBM (browser)")
    ax3.set_xticks(xi[::2], prof_t["interval"].to_numpy()[::2], rotation=35, ha="right", fontsize=8.2)
    ax3.set_ylabel("Mean recall (%)")
    ax3.set_title("C. Fine Elapsed-Time Recall Curve (Test)")
    ax3.set_ylim(64, 100)
    ax3.legend(loc="lower right", fontsize=7.8, ncol=1)

    fig.savefig(out_dir / "calibration_comparison.png", dpi=180)
    plt.close(fig)


def plot_model_tradeoff_and_slices(out_dir: Path = RESULTS) -> None:
    bench = pd.read_csv(out_dir / "model_benchmark_test.csv")
    slices = pd.read_csv(out_dir / "queue_slices_test.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), layout="constrained")

    # Panel A: Quality (Test Log Loss) vs Model Weight (KB, log scale)
    show_models = [
        ("hlr_nolex_platt", "HLR no-lex (Platt)", (8, -4)),
        ("v1_logistic", "v1 Logistic", (8, 5)),
        ("mono_interactions_v3", "v3 Mono", (8, 5)),
        ("pwl_interactions_v3", "v3 Compact PWL", (8, -18)),
        ("hlr_orig_platt", "HLR orig (Platt)", (-100, -4)),
        ("hlr_orig_recal_logth", "HLR orig (recal)", (-98, -6)),
        ("lgbm_browser_mono", "LightGBM (mono)", (-108, 6)),
        ("hgb_browser_unconstrained", "HistGradBoost", (-80, 12)),
        ("lgbm_browser_maxbin1023", "LightGBM (browser)", (-115, -18)),
        ("lgbm_ceiling_oof_lexeme", "LightGBM (+ lexeme)", (-122, 4)),
    ]
    ax1.axvspan(0.1, 25.0, color="#e8f3eb", alpha=0.55, label="Browser-native zone (<25 KB)")
    bmap = bench.set_index("model")
    for mkey, lbl, offset in show_models:
        if mkey not in bmap.index:
            continue
        row = bmap.loc[mkey]
        col = PALETTE.get(mkey, "#555555")
        is_sel = mkey == "pwl_interactions_v3"
        p_tag = f" ({int(row['n_params'])}p)" if row["browser_portable"] and row["n_params"] > 10 else ""
        ax1.scatter(
            row["size_kb"],
            row["log_loss"],
            s=140 if is_sel else 70,
            marker="*" if is_sel else ("o" if row["browser_portable"] else "D"),
            color=col,
            edgecolors="#111111" if is_sel else "white",
            linewidths=1.0,
            zorder=5 if is_sel else 3,
        )
        ax1.annotate(
            f"{lbl}{p_tag}\n({row['log_loss']:.4f})",
            xy=(row["size_kb"], row["log_loss"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold" if is_sel else "normal",
            color=col if not is_sel else "#8f240b",
        )
    ax1.set_xscale("log")
    ax1.set_xlim(0.12, 6500)
    ax1.set_ylim(0.3210, 0.3350)
    ax1.set_xlabel("Serialized model weight (KB, log scale)")
    ax1.set_ylabel("Held-out test log loss (lower is better ↓)")
    ax1.set_title("A. Quality vs. Browser Weight Trade-Off (Test)")
    ax1.legend(loc="lower left", fontsize=8.5)

    # Panel B: Slice-level within-day AUROC across key learner/card slices on test
    slice_order = [
        ("long_intervals_ge1d", "Long intervals\n(≥ 1 day)"),
        ("short_intervals_lt1h", "Short intervals\n(< 1 hour)"),
        ("model_eligible_seen_ge3", "Model-eligible\n(seen ≥ 3)"),
        ("low_experience_seen_le2", "Low-experience\n(seen ≤ 2)"),
        ("single_attempt_session_eq1", "Single-attempt\n(session = 1)"),
    ]
    pols = [
        ("elapsed_time", "Elapsed time"),
        ("hist_err_raw", "Hist. error"),
        ("v1_logistic", "v1 Logistic"),
        ("pwl_interactions_v3", "v3 Compact"),
        ("lgbm_browser_maxbin1023", "LightGBM"),
    ]
    x = np.arange(len(slice_order))
    bw = 0.155
    ax2.axhline(0.50, color="#666666", linestyle=":", linewidth=1.2, label="Random (0.50)")
    for idx, (pol, plbl) in enumerate(pols):
        vals, elo, ehi = [], [], []
        for skey, _ in slice_order:
            r = slices.loc[slices["slice"].eq(skey) & slices["policy"].eq(pol)]
            v = float(r["auroc_macro"].iloc[0])
            lo = float(r["auroc_ci_lo"].iloc[0])
            hi = float(r["auroc_ci_hi"].iloc[0])
            vals.append(v)
            elo.append(max(0.0, v - lo))
            ehi.append(max(0.0, hi - v))
        offset = (idx - (len(pols) - 1) / 2.0) * bw
        ax2.bar(
            x + offset,
            vals,
            width=bw,
            yerr=[elo, ehi],
            color=PALETTE[pol],
            alpha=0.9,
            label=plbl,
            error_kw={"ecolor": "#333333", "elinewidth": 0.9, "capsize": 2},
        )
    ax2.set_xticks(x, [lbl for _, lbl in slice_order], fontsize=8.5)
    ax2.set_ylabel("Within-day macro AUROC (95% user-cluster CI)")
    ax2.set_ylim(0.45, 0.62)
    ax2.set_title("B. Within-Day Queue AUROC Across Slices (Test)")
    ax2.legend(loc="upper right", fontsize=8.0, ncol=2)

    fig.savefig(out_dir / "model_tradeoff.png", dpi=180)
    plt.close(fig)


def main():
    _style()
    plot_queue_capture(RESULTS)
    plot_calibration_comparison(RESULTS)
    plot_model_tradeoff_and_slices(RESULTS)
    print("Generated queue_capture_curve.png, calibration_comparison.png, and model_tradeoff.png")


if __name__ == "__main__":
    main()
