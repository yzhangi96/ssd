from pathlib import Path
import os

import numpy as np
import pandas as pd
from matplotlib.cbook import boxplot_stats


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(os.environ.get("SSD_RESULTS_DIR", REPO_ROOT / "results"))
FIGURES_DIR = Path(os.environ.get("SSD_FIGURES_DIR", REPO_ROOT / "figures"))
EMPIRICAL_PLOT_TRIALS = 200

DATASETS = [
    {
        "key": "pma_breast",
        "label": "PMA breast\n(n=89, p=2149, d=20)",
    },
    {
        "key": "electricity",
        "label": "Electricity\n(n=3500, p=50 PCA, d=321)",
    },
    {
        "key": "mixomics_nutrimouse",
        "label": "mixOmics nutrimouse\n(n=40, p=120, d=21)",
    },
    {
        "key": "tobacco_nir",
        "label": "Tobacco NIR\n(n=347, p=1557, d=13)",
    },
]

METHOD_ORDER = ["ssd", "dirty", "separate_lassos", "group_lasso"]
METHOD_LABELS = {
    "ssd": "SSD",
    "dirty": "Dirty",
    "separate_lassos": "Separate",
    "group_lasso": "Group",
    "pooled_lasso": "Pooled",
}
METHOD_COLORS = {
    "ssd": "#F6D55C",
    "dirty": "#F29E8E",
    "separate_lassos": "#9DB7E1",
    "group_lasso": "#8ED6C1",
    "pooled_lasso": "#9DD9E8",
}



def read_dataset(key: str) -> pd.DataFrame:
    scores = pd.read_csv(RESULTS_DIR / key / "relative_scores.csv")
    scores["method"] = scores["model"]
    return scores


def load_combined() -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, str]]:
    plot_frames = []
    mean_frames = []
    labels = {}

    for spec in DATASETS:
        scores = read_dataset(spec["key"])
        scores = scores.loc[
            scores["trial"].between(0, EMPIRICAL_PLOT_TRIALS, inclusive="left")
            & scores["method"].isin(METHOD_ORDER)
        ].copy()
        scores["dataset_key"] = spec["key"]
        scores["dataset_label"] = spec["label"]
        labels[spec["key"]] = spec["label"]
        plot_frames.append(scores)

        means = (
            scores.groupby(
                ["dataset_key", "dataset_label", "method"], as_index=False
            )
            .agg(
                mean_relative_mse_percent=(
                    "relative_mse_percent_to_pooled_lasso",
                    "mean",
                ),
                n_trials=("trial", "nunique"),
                mean_fit_time_sec=("fit_time_sec", "mean"),
            )
        )
        mean_frames.append(means)

    plot_scores = pd.concat(plot_frames, ignore_index=True)
    means = pd.concat(mean_frames, ignore_index=True)
    pivot = means.pivot(
        index="dataset_key", columns="method", values="mean_relative_mse_percent"
    )
    ranked_order = (
        pivot.assign(
            group_minus_separate=pivot["group_lasso"] - pivot["separate_lassos"],
            group_mean=pivot["group_lasso"],
        )
        .sort_values(["group_minus_separate", "group_mean"])
        .index.tolist()
    )
    order = ["pma_breast", *[key for key in ranked_order if key != "pma_breast"]]
    return plot_scores, means, order, labels


def visible_axis_limits(
    data_by_box: list[np.ndarray], include: tuple[float, ...] = (100.0,)
) -> tuple[float, float]:
    values = list(include)
    for vals in data_by_box:
        stats = boxplot_stats(vals, whis=1.5)[0]
        values.extend(
            [stats["whislo"], stats["q1"], stats["med"], stats["q3"], stats["whishi"]]
        )
    lo = float(np.nanmin(values))
    hi = float(np.nanmax(values))
    pad = max(5.0, (hi - lo) * 0.10)
    return max(0.0, lo - pad), hi + pad


def duration_label(seconds: float) -> str:
    if seconds >= 60:
        return f"{seconds / 60.0:.1f} m"
    return f"{seconds:.1f} s"


def finite_int_mean(series: pd.Series) -> int:
    return int(round(float(series.mean())))


def method_detail(scores: pd.DataFrame, model: str) -> str:
    subset = scores[scores["method"].eq(model)]
    if model == "ssd":
        n_lambda = finite_int_mean(subset["n_lambdas_per_path"])
        n_c = finite_int_mean(subset["n_c_values"])
        c_min = subset["c_grid_min"].dropna().iloc[0]
        c_max = subset["c_grid_max"].dropna().iloc[0]
        label = f"{n_c} c values\n{c_min:g} to {c_max:g}"
        return f"{label}\n{n_lambda}$\\lambda$ path"
    if model == "dirty":
        n_b = finite_int_mean(subset["n_lambda_b_values"])
        n_s = finite_int_mean(subset["n_lambda_s_values"])
        return rf"${n_b}\lambda_B \times {n_s}\lambda_S$"
    if model == "separate_lassos":
        n_lambda = finite_int_mean(subset["n_lambdas_per_path"])
        n_paths = finite_int_mean(subset["n_lambda_paths"])
        return f"{n_paths} models\n{n_lambda}$\\lambda$ path"
    n_lambda = finite_int_mean(subset["n_lambdas_per_path"])
    return f"{n_lambda}$\\lambda$ path"
