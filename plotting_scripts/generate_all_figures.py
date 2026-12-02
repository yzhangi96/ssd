#!/usr/bin/env python3
"""Generate all figures from the saved result tables."""

import pandas as pd

from plotting_helpers import FIGURES_DIR, RESULTS_DIR
from plot_combined_relative_mse import main as plot_combined
from plot_coefficient_heterogeneity_type_i import (
    plot as plot_coefficient_heterogeneity_type_i,
)
from plot_scaling import plot as plot_scaling
from plot_power import plot as plot_power
from plot_preview import plot as plot_preview


def main() -> None:
    plot_combined()
    plot_scaling()
    plot_power()
    summaries = sorted((RESULTS_DIR / "type_i_heterogeneity").glob("*_summary_1000.csv"))
    summary = pd.concat([pd.read_csv(path) for path in summaries], ignore_index=True)
    plot_coefficient_heterogeneity_type_i(
        summary,
        FIGURES_DIR / "type_i_coefficient_heterogeneity.png",
        expected_reps=1000,
    )
    plot_preview(summary, FIGURES_DIR / "ssd_framework_preview.png")


if __name__ == "__main__":
    main()
