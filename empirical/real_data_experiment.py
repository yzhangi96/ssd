#!/usr/bin/env python3
"""Run real data experiments."""
from __future__ import annotations

import argparse
from functools import partial
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CANONICAL_SOURCE_DIR = Path(
    os.environ.get("SSD_CANONICAL_SOURCE_DIR", "/Users/ivyzhang/PycharmProjects/ssd")
).resolve()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(CANONICAL_SOURCE_DIR))

# Configure numerical libraries before importing them.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from data_prep.data_electricity import N_COMPONENTS, N_TEST, N_TRAIN, load_electricity, prepare_electricity_split
from empirical.runexperiment import RunExperiment
from methods.helper_functions import (
    atomic_csv,
    load_dataset,
    ssd_c_grid,
)
from ssd_functions import cv_fit_ssd


N_TRIALS = 200
MODELS = ("dirty", "pooled_lasso", "group_lasso", "separate_lassos", "ssd")
DATASETS = {
    "electricity": {
        "seed": 1,
        "responses": 321,
        "data_subdirectory": "electricity",
        "rolling_split": {"n_train": N_TRAIN, "n_test": N_TEST, "pca_components": N_COMPONENTS},
        "group_settings": {"lmda_path_size": 100, "min_ratio": 0.1, "n_threads": 1},
    },
    "pma_breast": {
        "seed": 1,
        "responses": 20,
        "data_subdirectory": "pma_breast",
    },
    "mixomics_nutrimouse": {
        "seed": 203,
        "responses": 21,
        "data_subdirectory": "external/nonhf",
    },
    "tobacco_nir": {
        "seed": 1,
        "responses": 13,
        "data_subdirectory": "omics_spectra",
        "ssd_settings": {"ssd_tol": 1e-9, "ssd_max_iters": 1_000_000},
    },
}
MODEL_SEED_OFFSETS = {
    "dirty": 1,
    "pooled_lasso": 2,
    "group_lasso": 3,
    "separate_lassos": 4,
    "ssd": 5,
}
SETTINGS = {
    "n_folds": 3, "test_size": 0.15, "ssd_n_jobs": 1,
    "dirty_grid_b": 3, "dirty_grid_s": 3, "lambda_ratio_min": 0.01,
    "dirty_max_iter": 2000, "dirty_tol": 1e-5, "n_alphas": 100,
    "alpha_ratio_min": 0.001, "lasso_max_iter": 10000, "lasso_tol": 1e-4,
    "adelie_lmda_path_size": 100,
    "ssd_min_ratio": 1e-5, "ssd_tol": 1e-7,
    "ssd_max_iters": 100000, "ssd_n_threads": 1,
}


def verify_runtime():
    expected_source = (CANONICAL_SOURCE_DIR / "ssd_functions.py").resolve()
    if Path(inspect.getfile(cv_fit_ssd)).resolve() != expected_source:
        raise RuntimeError("SSD is not using the canonical cv_fit_ssd implementation")


def ssd_source_commit():
    git = shutil.which("git")
    if git is None:
        return None
    revision = subprocess.run(
        [git, "-C", str(CANONICAL_SOURCE_DIR), "log", "-1", "--format=%H",
         "--", "ssd_functions.py", "helper_functions.py"],
        capture_output=True, text=True,
    )
    return revision.stdout.strip() or None


def split_signature(train_idx, test_idx):
    digest = hashlib.sha256()
    digest.update(np.asarray(train_idx, dtype=np.int64).tobytes())
    digest.update(np.asarray(test_idx, dtype=np.int64).tobytes())
    return digest.hexdigest()


def run_one_model_trial(experiment, model_name, trial_idx, seed, model_offset, rolling_split=None):
    if rolling_split is None:
        indices = np.random.default_rng(seed).permutation(len(experiment.Y))
        n_test = int(np.ceil(len(indices) * experiment.test_size))
        train_idx, test_idx = indices[n_test:], indices[:n_test]
        split = experiment._prepare_split(train_idx, test_idx)
    else:
        split = rolling_split(trial_idx)
        train_idx, test_idx = split["train_idx"], split["test_idx"]

    cv_seed = seed + model_offset
    started = time.time()
    fit = experiment._fit_model(
        model_name,
        split["X_train"],
        split["Y_train_model"],
        cv_seed,
    )
    row = experiment._score_model(
        model_name=model_name,
        fit=fit,
        X_test=split["X_test"],
        Y_test=split["Y_test"],
        Y_test_model=split["Y_test_model"],
        y_scaler=split["y_scaler"],
        trial_idx=trial_idx,
        seed=seed,
        fit_time_sec=time.time() - started,
        n_train=len(train_idx),
        n_test=len(test_idx),
    )
    if rolling_split is not None:
        row["origin"] = int(test_idx[0])
        row["p_raw"] = experiment.X.shape[1]
        row["p_model"] = split["X_train"].shape[1]
        row["d"] = experiment.Y.shape[1]
    return {"trial": trial_idx, "model": model_name, "cv_seed": cv_seed,
            "seed_offset": model_offset,
            "split_signature": split_signature(train_idx, test_idx),
            "scores": pd.DataFrame([row])}


def trial_plan(trial_ids, models=MODELS):
    return [
        (trial, model, MODEL_SEED_OFFSETS[model])
        for trial in trial_ids
        for model in models
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(DATASETS), required=True)
    parser.add_argument("--trials", type=int, default=N_TRIALS, help="First N trial IDs from the original seed sequence.")
    parser.add_argument("--trial-start", type=int, default=0)
    parser.add_argument("--trial-stop", type=int)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--concurrent-models",
        action="store_true",
        help="Run all five single-threaded models together and wait after each trial.",
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--input-npz", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="Download and preprocess without fitting.")
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()
    trial_stop = args.trial_stop if args.trial_stop is not None else args.trials
    if not 1 <= args.trials <= N_TRIALS or args.jobs < 1:
        parser.error(f"trials must be 1--{N_TRIALS} and jobs must be positive")
    if not 0 <= args.trial_start < trial_stop <= args.trials:
        parser.error("trial range must satisfy 0 <= start < stop <= trials")
    models = tuple(dict.fromkeys(args.models))
    if args.concurrent_models and (models != MODELS or args.jobs != len(MODELS)):
        parser.error("--concurrent-models requires all five models and --jobs 5")
    config = {"dataset": args.dataset, **DATASETS[args.dataset]}
    if "rolling_split" in config and args.input_npz is not None:
        parser.error("Electricity needs the original hourly series in --data-dir, not --input-npz")
    settings = {**SETTINGS, **config.get("ssd_settings", {})}
    c_grid = ssd_c_grid(config["responses"])
    settings["ssd_c_grid"] = c_grid.tolist()
    plan = trial_plan(range(args.trial_start, trial_stop), models)
    output = (args.output or ROOT / "runs/empirical" / args.dataset).resolve()
    if output.is_relative_to(ROOT / "results"):
        parser.error("write new fits outside results/")
    if args.dry_run:
        print(json.dumps({"config": config, "settings": settings, "fits": len(plan),
                          "models": models,
                          "trial_ids": [args.trial_start, trial_stop - 1],
                          "output": str(output)}, indent=2))
        return

    verify_runtime()
    rolling_split = None
    input_seeds = None
    if "rolling_split" in config:
        series = load_electricity(args.data_dir.resolve() / config["data_subdirectory"], args.force_download)
        X, Y = series[:-1], series[1:]
        rolling_split = partial(prepare_electricity_split, series)
    elif args.input_npz is None:
        data = load_dataset(config, args.data_dir.resolve(), args.force_download)
        X, Y = data["X"], data["Y"]
    else:
        with np.load(args.input_npz) as archive:
            X = archive["X"].copy()
            Y = archive["Y"].copy()
            input_seeds = archive["seeds"].copy() if "seeds" in archive else None
    if not np.isfinite(Y).all():
        raise ValueError(f"{args.dataset} contains nonfinite responses")
    dimensions = {"n": X.shape[0], "p": X.shape[1], "d": Y.shape[1]}
    if rolling_split is not None:
        dimensions = {"n": N_TRAIN + N_TEST, "p": N_COMPONENTS, "d": Y.shape[1]}
    print(f"{args.dataset}: {dimensions}", flush=True)
    if args.prepare_only:
        return
    output.mkdir(parents=True, exist_ok=True)
    scores_path = output / "scores.csv"
    scores = pd.read_csv(scores_path) if scores_path.exists() else pd.DataFrame()
    if args.overwrite and not scores.empty:
        replace = (
            scores.trial.between(args.trial_start, trial_stop - 1)
            & scores.model.isin(models)
        )
        scores = scores.loc[~replace].copy()
        atomic_csv(scores, scores_path)
    completed = set(zip(scores.trial, scores.model)) if not scores.empty else set()
    lasso_cv_kwargs = {
        "n_folds": settings["n_folds"],
        "n_alphas": settings["n_alphas"],
        "alpha_ratio_min": settings["alpha_ratio_min"],
        "max_iter": settings["lasso_max_iter"],
        "tol": settings["lasso_tol"],
    }
    experiment = RunExperiment(
        X,
        Y,
        test_size=settings["test_size"],
        c_grid=c_grid,
        dirty_cv_kwargs={
            "n_folds": settings["n_folds"],
            "n_lambda_b": settings["dirty_grid_b"],
            "n_lambda_s": settings["dirty_grid_s"],
            "lambda_ratio_min": settings["lambda_ratio_min"],
            "max_iter": settings["dirty_max_iter"],
            "tol": settings["dirty_tol"],
        },
        pooled_cv_kwargs=lasso_cv_kwargs,
        group_cv_kwargs={"n_folds": settings["n_folds"], **config.get("group_settings", {})},
        separate_cv_kwargs=lasso_cv_kwargs,
        ssd_cv_kwargs={
            "n_folds": settings["n_folds"],
            "n_jobs": settings["ssd_n_jobs"],
            "parallel_backend": "threading",
            "lmda_path_size": settings["adelie_lmda_path_size"],
            "min_ratio": settings["ssd_min_ratio"],
            "tol": settings["ssd_tol"],
            "max_iters": settings["ssd_max_iters"],
            "n_threads": settings["ssd_n_threads"],
        },
    )
    seeds = np.random.default_rng(config["seed"]).integers(
        0, np.iinfo(np.int32).max, size=N_TRIALS, dtype=np.int64
    )
    if input_seeds is not None and not np.array_equal(input_seeds, seeds):
        raise RuntimeError("Input trial seeds do not match the configured seed sequence")
    source_commit = ssd_source_commit() if "ssd" in models else None

    def save_result(result):
        nonlocal scores
        row = result["scores"]
        row.insert(0, "dataset", args.dataset)
        row["cv_seed"] = result["cv_seed"]
        row["seed_offset"] = result["seed_offset"]
        row["split_signature"] = result["split_signature"]
        if result["model"] == "ssd":
            row["c_grid_size"] = len(c_grid)
            row["c_grid_min"] = float(c_grid[0])
            row["c_grid_max"] = float(c_grid[-1])
            row["lambda_min_ratio"] = settings["ssd_min_ratio"]
            row["tol"] = settings["ssd_tol"]
            row["max_iters"] = settings["ssd_max_iters"]
            row["ssd_source"] = str(CANONICAL_SOURCE_DIR / "ssd_functions.py")
            row["ssd_git_commit"] = source_commit
            row["adelie_version"] = importlib.metadata.version("adelie")
        scores = pd.concat([scores, row], ignore_index=True)
        atomic_csv(scores.sort_values(["trial", "model"]), scores_path)
        print(f"Completed trial {result['trial']}: {result['model']}", flush=True)

    pending = [item for item in plan if item[:2] not in completed]
    if args.concurrent_models:
        with Parallel(n_jobs=args.jobs, backend="loky") as parallel:
            for trial in range(args.trial_start, trial_stop):
                trial_items = [item for item in pending if item[0] == trial]
                if not trial_items:
                    continue
                if len(trial_items) != len(MODELS):
                    raise RuntimeError(
                        f"Trial {trial} is partially complete; use a fresh output "
                        "or overwrite the whole trial"
                    )
                results = parallel(
                    delayed(run_one_model_trial)(
                        experiment,
                        model,
                        trial,
                        int(seeds[trial]),
                        offset,
                        rolling_split,
                    )
                    for _, model, offset in trial_items
                )
                for result in results:
                    save_result(result)
    else:
        tasks = (
            delayed(run_one_model_trial)(
                experiment,
                model,
                trial,
                int(seeds[trial]),
                offset,
                rolling_split,
            )
            for trial, model, offset in pending
        )
        for result in Parallel(
            n_jobs=args.jobs,
            backend="loky",
            return_as="generator_unordered",
        )(tasks):
            save_result(result)
    # An existing longer run can also be summarized using a shorter prefix.
    selected = scores[
        scores.trial.between(args.trial_start, trial_stop - 1)
        & scores.model.isin(models)
    ].copy()
    if len(selected) != len(plan) or selected.duplicated(["trial", "model"]).any():
        raise RuntimeError("Missing or duplicate trial/model rows")
    if not np.isfinite(selected.mse).all():
        raise RuntimeError("Nonfinite MSE")
    if models != MODELS or args.trial_start != 0 or trial_stop != args.trials:
        print(
            f"Saved trials {args.trial_start}--{trial_stop - 1} "
            f"for {', '.join(models)} to {output}"
        )
        return
    pooled = selected.loc[selected.model.eq("pooled_lasso"), ["trial", "mse"]].rename(columns={"mse": "pooled_mse"})
    relative = selected.merge(pooled, on="trial", validate="many_to_one")
    if (relative.pooled_mse == 0).any():
        raise RuntimeError("Cannot compute relative MSE with zero pooled MSE")
    relative["relative_mse_percent_to_pooled_lasso"] = 100 * relative.mse / relative.pooled_mse
    atomic_csv(relative.sort_values(["trial", "model"]), output / "relative_scores.csv")
    print(f"Saved {args.trials} trials to {output}")


if __name__ == "__main__":
    main()
