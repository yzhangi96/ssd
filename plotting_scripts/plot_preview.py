"""Generate the runtime and Type I error preview for Figure 1."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import pandas as pd

from plot_coefficient_heterogeneity_type_i import H_COLUMN, ROW_LABELS, displayed_summary
from plot_scaling import LEFT_METHODS
from plotting_helpers import FIGURES_DIR, RESULTS_DIR


def plot(summary, output):
    timing = pd.read_csv(RESULTS_DIR / "scaling" / "p_trials.csv")
    fig, (runtime, rejection) = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    endpoints = {}
    for method, style in LEFT_METHODS.items():
        stats = timing.loc[timing["solver"].eq(method)].groupby("predictors")["seconds"].agg(
            ["mean", "min", "max"]
        )
        runtime.errorbar(
            stats.index, stats["mean"],
            yerr=[stats["mean"] - stats["min"], stats["max"] - stats["mean"]],
            **style, markersize=4, capsize=2,
        )
        endpoints[method] = stats["mean"].iloc[-1]
    ssd_seconds = endpoints["SSD (Adelie)"]
    speedup = endpoints["Generic FISTA"] / ssd_seconds
    runtime.set(xscale="log", yscale="log", xlabel=r"Number of predictors $p$",
                ylabel="3-fold CV time (seconds, log scale)",
                title="Fast fitting and tuning (50 trials)")
    runtime.set_xticks(stats.index)
    runtime.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
    runtime.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
    runtime.legend(loc="upper left", fontsize=8, frameon=False)
    runtime.text(0.95, 0.51, f"SSD: {ssd_seconds:.2f} s\n{speedup:.1f}× faster than FISTA",
                 transform=runtime.transAxes, ha="right", color="#009E73", fontsize=8,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.9))

    rates = displayed_summary(summary).groupby(["row_role", H_COLUMN])["rejection_rate"].mean()
    for (role, label), marker, linestyle in zip(ROW_LABELS.items(), ("o", "s"), ("-", "--")):
        curve = rates.loc[role]
        rejection.plot(curve.index, curve, label=label, color="#009E73",
                       marker=marker, markersize=4, linestyle=linestyle,
                       markerfacecolor="white" if role == "fixed_zero" else "#009E73")
    rejection.axhline(0.10, linestyle="--", color="#777777", linewidth=1)
    rejection.set(xlabel=r"Coefficient heterogeneity $h$", ylabel="Observed null rejection rate",
                  title="Near nominal Type I error (1,000 trials)", ylim=(0, 0.20),
                  xticks=[0, 0.25, 0.5, 0.75, 0.875])
    rejection.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    rejection.yaxis.set_major_formatter(PercentFormatter(1))
    rejection.legend(loc="upper left", fontsize=8, frameon=False)
    for axis in (runtime, rejection):
        axis.grid(color="#E7E7E7", linewidth=0.6)
        axis.set_axisbelow(True)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    summaries = sorted((RESULTS_DIR / "type_i_heterogeneity").glob("*_summary_1000.csv"))
    plot(pd.concat([pd.read_csv(path) for path in summaries], ignore_index=True),
         FIGURES_DIR / "ssd_framework_preview.png")
