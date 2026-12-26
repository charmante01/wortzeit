"""Plot the held-out calibration and interval bias for the audit."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit import INTERVAL_LABELS, RESULTS


def main():
    bins = pd.read_csv(RESULTS / "test_calibration.csv")
    slices = pd.read_csv(RESULTS / "test_slices.csv")
    figure, (ax, intervals) = plt.subplots(1, 2, figsize=(11.5, 4.5), layout="constrained")
    ax.plot([.65, 1], [.65, 1], "--", color=".5", label="Идеальная калибровка")
    before = bins.loc[bins.model.eq("v1")].drop(columns="model").reset_index(drop=True)
    after_name = "v3" if bins.model.eq("v3").any() else "v2"
    after = bins.loc[bins.model.eq(after_name)].drop(columns="model").reset_index(drop=True)
    unchanged = before.equals(after)
    colors = {"v1": "#315b9b"} if unchanged else {"v1": "#315b9b", after_name: "#b24c24"}
    styles = {"v1": ("o", "-"), after_name: ("s", "--")}
    labels = {"v1": "v1 Logistic", after_name: f"{after_name} Compact PWL"}
    for i, model in enumerate(colors):
        marker, style = styles[model]
        b = bins.loc[bins.model.eq(model) & bins.rows.ge(100)].sort_values("from")
        label = "Логистическая регрессия" if unchanged else labels[model]
        ax.plot(b.predicted, b.observed, linestyle=style, marker=marker, color=colors[model], label=label)
        rows = slices.loc[slices.model.eq(model) & slices["slice"].eq("interval")].set_index("group")
        x = np.arange(len(INTERVAL_LABELS))
        offset, width = (0, .55) if unchanged else ((i-.5)*.35, .35)
        intervals.bar(x + offset, rows.loc[INTERVAL_LABELS, "bias_pp"], width,
                      color=colors[model], label=label)
    ax.set(xlabel="Средний прогноз", ylabel="Наблюдаемая доля", title="Калибровка на тесте")
    ax.legend(frameon=False, fontsize=9)
    intervals.axhline(0, color=".35", linewidth=.9)
    intervals.set(ylabel="Прогноз минус наблюдение, п.п.", title="Смещение по интервалам")
    intervals.set_xticks(np.arange(len(INTERVAL_LABELS)), ["<1 мин", "1 мин–1 ч", "1 ч–1 д",
                        "1–7 д", "7–30 д", "30–90 д", ">90 д"], rotation=30, ha="right")
    intervals.legend(frameon=False, fontsize=9)
    figure.savefig(RESULTS / "calibration.png", dpi=160)


if __name__ == "__main__":
    main()
