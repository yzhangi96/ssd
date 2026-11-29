#!/usr/bin/env python3
"""Create the combined relative-test-MSE boxplot."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

from plotting_helpers import (
    EMPIRICAL_PLOT_TRIALS,
    FIGURES_DIR,
    METHOD_COLORS,
    METHOD_LABELS,
    METHOD_ORDER,
    load_combined,
    visible_axis_limits,
)


def main() -> None:
    plot_scores, means, dataset_order, dataset_labels = load_combined()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summary = means.copy()
    summary["method_label"] = summary["method"].map(METHOD_LABELS)
    summary["mean_relative_mse_ratio"] = summary["mean_relative_mse_percent"] / 100.0
    summary["dataset_order"] = summary["dataset_key"].map(
        {dataset: index + 1 for index, dataset in enumerate(dataset_order)}
    )
    summary.sort_values(["dataset_order", "method"], inplace=True)
    summary_path = FIGURES_DIR / "combined_relative_mse_summary_200trials.csv"
    summary.to_csv(summary_path, index=False)

    group_gap = 1.35
    group_centers = np.arange(len(dataset_order), dtype=float) * group_gap
    box_width = 0.18
    offsets = (np.arange(len(METHOD_ORDER)) - (len(METHOD_ORDER) - 1) / 2.0) * (
        box_width * 1.35
    )
    fig, ax = plt.subplots(figsize=(13.8, 9.2))

    all_values = []
    for method_index, method in enumerate(METHOD_ORDER):
        values_by_dataset = []
        positions = []
        for dataset_index, dataset in enumerate(dataset_order):
            values = plot_scores.loc[
                plot_scores["dataset_key"].eq(dataset)
                & plot_scores["method"].eq(method),
                "relative_mse_percent_to_pooled_lasso",
            ].dropna()
            array = values.to_numpy(float)
            values_by_dataset.append(array)
            all_values.append(array)
            positions.append(group_centers[dataset_index] + offsets[method_index])

        boxes = ax.boxplot(
            values_by_dataset,
            positions=positions,
            orientation="horizontal",
            widths=box_width,
            patch_artist=True,
            manage_ticks=False,
            showfliers=False,
            medianprops={"color": "black", "linewidth": 1.0},
            whiskerprops={"color": "#555555", "linewidth": 0.9},
            capprops={"color": "#555555", "linewidth": 0.9},
        )
        for box in boxes["boxes"]:
            box.set(
                facecolor=METHOD_COLORS[method],
                edgecolor="#333333",
                linewidth=0.85,
                alpha=0.90,
            )

    ax.axvline(100.0, color="#777777", linestyle="--", linewidth=1.0, zorder=0)
    ax.set_title(
        f"Relative test MSE vs pooled (Avg {EMPIRICAL_PLOT_TRIALS} trials)",
        loc="left",
        fontsize=21,
        pad=28,
    )
    ax.set_xlabel("% of Pooled Lasso test MSE", fontsize=14, labelpad=10)
    ax.set_ylabel("Dataset", fontsize=13, labelpad=12)
    ax.set_yticks(group_centers)
    ax.set_yticklabels([dataset_labels[key] for key in dataset_order], fontsize=13)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _position: f"{value:.0f}%"))
    ax.set_xlim(*visible_axis_limits(all_values))
    ax.set_ylim(group_centers[-1] + 0.62, group_centers[0] - 0.62)
    ax.grid(axis="x", color="#d9d9d9", linewidth=1.0, alpha=0.78)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)
    ax.tick_params(axis="x", labelsize=14, width=1.1, length=6)
    ax.tick_params(axis="y", labelsize=13, width=1.1, length=6)

    handles = [Patch(facecolor="none", edgecolor="none", label="Method")] + [
        Patch(
            facecolor=METHOD_COLORS[method],
            edgecolor="#333333",
            label=METHOD_LABELS[method],
            alpha=0.90,
        )
        for method in METHOD_ORDER
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=len(handles),
        frameon=False,
        fontsize=10,
        handlelength=1.4,
    )

    fig.tight_layout(rect=[0.0, 0.08, 1.0, 1.0])
    output = FIGURES_DIR / "combined_relative_mse_boxplot_200trials"
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Wrote {output.with_suffix('.png')}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
