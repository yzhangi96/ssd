#!/usr/bin/env python3
"""Plot Type-I error against coefficient heterogeneity for all rho_X values."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


COLORS = {
    0.0: "#555555",
    0.1: "#4C9BE8",
    0.3: "#2A9D78",
    0.5: "#D97706",
    0.7: "#C44E52",
}
MARKERS = {
    0.0: "o",
    0.1: "s",
    0.3: "^",
    0.5: "D",
    0.7: "P",
}
ROW_LABELS = {
    "shared_component_null": "Nonzero common effect",
    "fixed_zero": "Zero effect",
}
H_COLUMN = "coefficient_heterogeneity"


def displayed_summary(summary: pd.DataFrame) -> pd.DataFrame:
    # The shared target also vanishes at h=1. Show the same grid for both rows.
    return summary.loc[summary[H_COLUMN].lt(1)]


def style_axis(axis) -> None:
    axis.grid(axis="y", color="#D9D9D9", linewidth=0.8, alpha=0.7)
    axis.tick_params(axis="both", labelsize=12)
    for spine in axis.spines.values():
        spine.set_color("#B8B8B8")


def plot(summary: pd.DataFrame, output: Path, expected_reps: int = 1000) -> None:
    summary = displayed_summary(summary)
    h_values = sorted(summary[H_COLUMN].unique())
    x = np.asarray(h_values, dtype=float)
    rhos = sorted(COLORS)
    y_max = max(0.20, 0.025 * np.ceil(float(summary["rejection_rate"].max()) / 0.025))
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 9.2), sharex=True, sharey=True)

    for axis, row_role in zip(axes, ROW_LABELS, strict=True):
        role = summary[summary["row_role"].eq(row_role)]
        for rho in rhos:
            group = role[role["rho_x"].eq(rho)].sort_values(H_COLUMN)
            rates = group["rejection_rate"].to_numpy(float)
            axis.plot(
                group[H_COLUMN],
                rates,
                color=COLORS[rho],
                marker=MARKERS[rho],
                markersize=5.5,
                linewidth=1.7,
                label=rf"$\rho_X={rho:g}$",
                zorder=3,
            )
        axis.axhline(0.10, color="#777777", linestyle=(0, (4, 4)), linewidth=1.5)
        axis.set_title(ROW_LABELS[row_role], loc="left", fontsize=16)
        axis.set_xticks(x, [f"{value:g}" for value in h_values])
        axis.set_xlim(x[0] - 0.035, x[-1] + 0.035)
        axis.set_ylim(0, y_max)
        style_axis(axis)
        axis.text(
            1.01,
            0.10,
            r"$\alpha = 10\%$",
            transform=axis.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=12,
            color="#666666",
            clip_on=False,
        )

    for axis in axes:
        axis.set_ylabel("Observed null rejection rate", fontsize=14)
    axes[1].set_xlabel(
        r"Coefficient heterogeneity $h$: $\Theta(h)=\sqrt{1-h}B+\sqrt{h}S$",
        fontsize=13,
    )
    handles = [
        Line2D(
            [0],
            [0],
            color=COLORS[rho],
            marker=MARKERS[rho],
            linewidth=2.0,
            label=rf"$\rho_X={rho:g}$",
        )
        for rho in rhos
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
        fontsize=12,
    )
    fig.text(
        0.5,
        0.985,
        "Type 1 error over coefficient heterogeneity",
        ha="center",
        va="top",
        fontsize=22,
    )
    fig.text(
        0.5,
        0.942,
        r"$n_{\mathrm{tune}}=500$, $n_{\mathrm{infer}}=500$, $p=800$, "
        rf"$D=5$; {expected_reps:,} MC trials per setting",
        ha="center",
        va="top",
        fontsize=11,
        color="#555555",
    )
    fig.subplots_adjust(top=0.875, bottom=0.13, left=0.09, right=0.90, hspace=0.28)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-reps", type=int, default=1000)
    args = parser.parse_args()
    plot(
        pd.concat([pd.read_csv(path) for path in args.summary], ignore_index=True),
        args.output,
        expected_reps=args.expected_reps,
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
