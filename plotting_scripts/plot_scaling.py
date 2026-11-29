"""Plot the scaling comparisons as a single PNG."""
from __future__ import annotations

import csv
from collections import defaultdict
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(os.environ.get("SSD_RESULTS_DIR", REPO_ROOT / "results"))
FIGURES_DIR = Path(os.environ.get("SSD_FIGURES_DIR", REPO_ROOT / "figures"))
RESULTS = RESULTS_DIR / "scaling"
OUTPUT = FIGURES_DIR / "scaling.png"

PANELS = (
    {
        "key": "p", "column": "predictors", "values": [500, 1000, 2000, 5000],
        "label": "Number of predictors $p$", "fixed": "$n=100,\\ D=10$",
        "xscale": "log", "bounds": (400, 6000),
    },
    {
        "key": "d", "column": "responses", "values": [10, 20, 50, 100],
        "label": "Number of responses $D$", "fixed": "$n=100,\\ p=500$",
        "xscale": "linear", "bounds": (5, 105),
    },
    {
        "key": "n", "column": "samples", "values": [100, 200, 500, 1000],
        "label": "Number of observations $n$", "fixed": "$p=500,\\ D=10$",
        "xscale": "log", "bounds": (80, 1200),
    },
)

LEFT_METHODS = {
    "SSD (Adelie)": dict(label="SSD (Adelie)", color="#009E73", marker="^",
                         linestyle="-", linewidth=1.8),
    "Generic FISTA": dict(label="FISTA", color="#E69F00", marker="o",
                          linestyle="--", linewidth=1.0),
    "CVXPY--Clarabel": dict(label="CVXPY–Clarabel", color="#7C8790", marker="s",
                            linestyle="--", linewidth=1.0),
}

RIGHT_METHODS = {
    "SSD (Adelie)": dict(label="SSD (Adelie)", color="#009E73", marker="^",
                         linestyle="-", linewidth=1.8),
    "Dirty": dict(label="Dirty", color="#F29E8E", marker="o",
                  linestyle="--", linewidth=1.0),
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def left_rows() -> dict[str, list[dict[str, str]]]:
    return {
        panel["key"]: read_rows(RESULTS / f"{panel['key']}_trials.csv")
        for panel in PANELS
    }


def right_rows() -> dict[str, list[dict[str, str]]]:
    rows = read_rows(RESULTS / "scaling_ssd_dirty_5lambda_trials.csv")
    return {
        panel["key"]: [row for row in rows if row["dimension"] == panel["key"]]
        for panel in PANELS
    }


def log_limits(rows_by_panel, methods):
    values = [
        float(row["seconds"])
        for rows in rows_by_panel.values()
        for row in rows
        if row["solver"] in methods
    ]
    values = np.asarray(values, dtype=float)
    low, high = np.log10([values.min(), values.max()])
    padding = max(0.09 * (high - low), 0.08)
    return 10 ** (low - padding), 10 ** (high + padding)


def axes_for(subfigure):
    grid = subfigure.add_gridspec(
        2, 4, height_ratios=(1, 1), left=0.10, right=0.98, top=0.90,
        bottom=0.13, hspace=0.42, wspace=0.55,
    )
    first = subfigure.add_subplot(grid[0, 0:2])
    second = subfigure.add_subplot(grid[0, 2:4], sharey=first)
    third = subfigure.add_subplot(grid[1, 1:3], sharey=first)
    return first, second, third


def draw_block(subfigure, rows_by_panel, methods, comparison):
    axes = axes_for(subfigure)
    y_limits = log_limits(rows_by_panel, methods)
    subfigure.patch.set_facecolor("white")
    subfigure.patch.set_edgecolor("none")
    subfigure.add_artist(Rectangle(
        (0.006, 0.008), 0.988, 0.984, transform=subfigure.transSubfigure,
        fill=False, edgecolor="#A9A9A9", linewidth=0.9, clip_on=False,
    ))

    for panel_index, (axis, panel) in enumerate(zip(axes, PANELS)):
        grouped = defaultdict(list)
        for row in rows_by_panel[panel["key"]]:
            x = (int(row[panel["column"]]) if "dimension" not in row
                 else int(row["dimension_value"]))
            grouped[x, row["solver"]].append(float(row["seconds"]))

        endpoints = {}
        for method, style in methods.items():
            means, lower, upper = [], [], []
            for value in panel["values"]:
                observed = np.asarray(grouped[value, method], dtype=float)
                if len(observed) != 50:
                    raise RuntimeError(
                        f"Expected 50 rows for {panel['key']}={value}, {method}; "
                        f"found {len(observed)}"
                    )
                mean = float(observed.mean())
                means.append(mean)
                lower.append(mean - float(observed.min()))
                upper.append(float(observed.max()) - mean)
            endpoints[method] = means[-1]
            axis.errorbar(
                panel["values"], means, yerr=np.asarray([lower, upper]),
                color=style["color"], marker=style["marker"],
                linestyle=style["linestyle"], linewidth=style["linewidth"],
                markersize=4.6, capsize=2.2, elinewidth=0.65,
                label=style["label"],
            )

        speedup = endpoints[comparison] / endpoints["SSD (Adelie)"]
        axis.text(
            0.04, 0.95,
            f"SSD: {endpoints['SSD (Adelie)']:.2f} s\n"
            f"{speedup:.1f}× faster than {methods[comparison]['label']}",
            transform=axis.transAxes, ha="left", va="top", fontsize=8.4,
            fontweight="bold", color="#009E73",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.91, pad=1.2),
        )
        axis.set_xscale(panel["xscale"])
        axis.set_xlim(*panel["bounds"])
        axis.set_xticks(panel["values"])
        axis.set_xticklabels([str(value) for value in panel["values"]])
        if panel["xscale"] == "log":
            axis.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
        axis.set_yscale("log")
        axis.set_ylim(*y_limits)
        axis.yaxis.set_major_locator(LogLocator(base=10))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axis.grid(True, which="major", color="#E7E7E7", linewidth=0.5)
        axis.tick_params(labelsize=8.8, width=0.65)
        axis.set_xlabel(panel["label"], fontsize=9.5, labelpad=7)
        axis.text(
            0.5, -0.27, panel["fixed"], transform=axis.transAxes,
            ha="center", va="top", fontsize=8.6, color="#666666",
        )
        if panel_index:
            axis.tick_params(labelleft=False)

    handles, labels = axes[0].get_legend_handles_labels()
    subfigure.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.54, 0.975),
        ncol=len(methods), frameon=False, fontsize=9.2, handlelength=2.0,
        columnspacing=0.9,
    )
    subfigure.supylabel(
        "3-fold CV time (sec, log scale; Avg 50 trials)", x=0.015, fontsize=10.0,
    )


def plot(output=OUTPUT):
    """Regenerate the final two-block scaling figure."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    style = {
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.linewidth": 0.65,
    }
    with plt.rc_context(style):
        figure = plt.figure(figsize=(14.2, 5.9), facecolor="white")
        left, right = figure.subfigures(1, 2, wspace=0.035)
        draw_block(left, left_rows(), LEFT_METHODS, comparison="Generic FISTA")
        draw_block(right, right_rows(), RIGHT_METHODS, comparison="Dirty")
        figure.savefig(output, dpi=220, bbox_inches="tight", pad_inches=0.08)
        plt.close(figure)
    print(output)


if __name__ == "__main__":
    plot()
