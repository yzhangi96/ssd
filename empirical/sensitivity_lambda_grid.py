"""Dirty 3×3 versus 4×4 grid comparison."""

import argparse
import hashlib
import json
from pathlib import Path
from random import Random
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_prep.data_electricity import load_electricity, prepare_electricity_split
from methods.baseline_functions import BASELINES
from methods.helper_functions import load_dataset, predict_multiresponse


TRIAL_POOL = range(200)
INITIAL_SAMPLING_SEED = 20261127
ADDITIONAL_SAMPLING_SEED = 20261128

# These seed streams generated the original 200 trials in the empirical results.
TRIAL_SEED_BASES = {
    "electricity": 1,
    "mixomics_nutrimouse": 203,
    "pma_breast": 1,
    "tobacco_nir": 1,
}
DIRTY_CV_SEED_OFFSET = 1

INITIAL_TRIAL_IDS = tuple(sorted(Random(INITIAL_SAMPLING_SEED).sample(TRIAL_POOL, 30)))
REMAINING_TRIAL_IDS = [trial for trial in TRIAL_POOL if trial not in INITIAL_TRIAL_IDS]
ADDITIONAL_TRIAL_IDS = tuple(
    sorted(Random(ADDITIONAL_SAMPLING_SEED).sample(REMAINING_TRIAL_IDS, 70))
)
TRIAL_IDS = tuple(sorted((*INITIAL_TRIAL_IDS, *ADDITIONAL_TRIAL_IDS)))

LAMBDA_ADDITION = "geometric midpoint of the two smallest levels on each axis"


def fit_dataset(dataset, data_dir, results_dir, output, trials):
    scores = pd.read_csv(results_dir / dataset / "relative_scores.csv")
    baseline = scores.loc[scores.model.eq("dirty")].set_index("trial", verify_integrity=True)
    seeds = np.random.default_rng(TRIAL_SEED_BASES[dataset]).integers(
        0, np.iinfo(np.int32).max, len(TRIAL_POOL), dtype=np.int64
    )
    if dataset == "electricity":
        series = load_electricity(data_dir / dataset)
    else:
        subdir = {"pma_breast": "pma_breast", "mixomics_nutrimouse": "external/nonhf",
                  "tobacco_nir": "omics_spectra"}[dataset]
        data = load_dataset({"dataset": dataset, "data_subdirectory": subdir}, data_dir)
        x, y = data["X"], data["Y"]

    output.mkdir(parents=True, exist_ok=True)
    for trial in trials:
        seed = int(seeds[trial])
        cv_seed = seed + DIRTY_CV_SEED_OFFSET
        row = baseline.loc[trial]
        if dataset == "electricity":
            split = prepare_electricity_split(series, trial)
            train, test = split["train_idx"], split["test_idx"]
            xt, xv = split["X_train"], split["X_test"]
            yt, yv = split["Y_train_model"], split["Y_test_model"]
            y_scaler = split["y_scaler"]
        else:
            indices = np.random.default_rng(seed).permutation(len(y))
            n_test = int(np.ceil(0.15 * len(y)))
            test, train = indices[:n_test], indices[n_test:]
            imputer = SimpleImputer(strategy="median")
            x_scaler, y_scaler = StandardScaler(), StandardScaler()
            xt = x_scaler.fit_transform(imputer.fit_transform(x[train]))
            xv = x_scaler.transform(imputer.transform(x[test]))
            yt, yv = y_scaler.fit_transform(y[train]), y_scaler.transform(y[test])
        signature = hashlib.sha256(
            train.astype(np.int64).tobytes() + test.astype(np.int64).tobytes()
        ).hexdigest()
        if (signature, cv_seed) != (row.split_signature, row.cv_seed):
            raise ValueError(f"Archived split or CV seed differs for {dataset} trial {trial}")
        cross = np.abs(xt.T @ yt)
        grids = []
        for peak in (cross.sum(axis=1).max(), cross.max()):
            peak = float(peak) or 1.0
            axis = np.geomspace(peak, peak * 0.01, 3)
            grids.append([*axis, np.sqrt(axis[1] * axis[2])])
        fit = BASELINES(xt, yt, method="dirty", loss="squared", intercept=False).cv_fit(
            lambda_b_grid=grids[0], lambda_s_grid=grids[1], n_folds=3,
            random_state=cv_seed, n_jobs=1, max_iter=2000, tol=1e-5,
        )
        prediction = predict_multiresponse(fit, xv, loss="squared")
        mse = np.mean((y_scaler.inverse_transform(yv) -
                       y_scaler.inverse_transform(prediction)) ** 2)
        result = {"dataset": dataset, "trial": trial, "mse_3x3": float(row.mse),
                  "mse_4x4": float(mse)}
        path = output / f"{dataset}_{trial:03d}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, allow_nan=False) + "\n")
        temporary.replace(path)


def summarize(output, results_dir):
    pairs, rankings = [], []
    for dataset in TRIAL_SEED_BASES:
        original = pd.read_csv(results_dir / dataset / "relative_scores.csv")
        wide = original.pivot(index="trial", columns="model", values="mse").loc[list(TRIAL_IDS)]
        rerun = pd.DataFrame([
            json.loads((output / f"{dataset}_{trial:03d}.json").read_text())
            for trial in TRIAL_IDS
        ]).set_index("trial", verify_integrity=True)
        updated = wide.assign(dirty=rerun.mse_4x4)
        rerun["mse_change_percent"] = 100 * (updated.dirty / wide.dirty - 1)
        rerun["dirty_rank_3x3"] = wide.rank(axis=1).dirty
        rerun["dirty_rank_4x4"] = updated.rank(axis=1).dirty
        pairs.append(rerun.reset_index())
        for grid, frame in (("3x3", wide), ("4x4", updated)):
            relative = frame.div(frame.pooled_lasso, axis=0).mean() * 100
            rank = relative.rank(method="min")
            rankings.extend(
                {"dataset": dataset, "grid": grid, "model": model,
                 "mean_relative_mse_percent": value, "rank": rank[model]}
                for model, value in relative.items()
            )
    paired = pd.concat(pairs, ignore_index=True)
    summary = paired.groupby("dataset").agg(
        trials=("trial", "size"),
        mean_mse_3x3=("mse_3x3", "mean"),
        mean_mse_4x4=("mse_4x4", "mean"),
        mean_paired_change_percent=("mse_change_percent", "mean"),
        median_paired_change_percent=("mse_change_percent", "median"),
        trials_improved=("mse_change_percent", lambda values: (values < 0).sum()),
    )
    summary["change_in_mean_mse_percent"] = 100 * (summary.mean_mse_4x4 / summary.mean_mse_3x3 - 1)
    paired.to_csv(output / "paired_trials.csv", index=False)
    summary.to_csv(output / "summary.csv")
    pd.DataFrame(rankings).sort_values(["dataset", "grid", "rank"]).to_csv(
        output / "rankings.csv", index=False
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dataset", choices=TRIAL_SEED_BASES)
    mode.add_argument("--summarize", action="store_true")
    parser.add_argument("--trial", type=int, choices=TRIAL_IDS)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/sensitivity_lambda_grid")
    args = parser.parse_args()
    if args.dataset:
        trials = TRIAL_IDS if args.trial is None else (args.trial,)
        fit_dataset(args.dataset, args.data_dir, args.results_dir, args.output, trials)
        return
    if args.summarize:
        summarize(args.output, args.results_dir)
        return
    print(json.dumps({
        "initial_sampling_seed": INITIAL_SAMPLING_SEED,
        "additional_sampling_seed": ADDITIONAL_SAMPLING_SEED,
        "trial_seed_bases": TRIAL_SEED_BASES,
        "dirty_cv_seed_offset": DIRTY_CV_SEED_OFFSET,
        "initial_trial_ids": INITIAL_TRIAL_IDS,
        "additional_trial_ids": ADDITIONAL_TRIAL_IDS,
        "trial_ids": TRIAL_IDS,
        "lambda_addition": LAMBDA_ADDITION,
    }, indent=2))


if __name__ == "__main__":
    main()
