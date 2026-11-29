"""Run the paired SSD-versus-Dirty scaling benchmark."""
from __future__ import annotations

import os

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[variable] = "1"

import argparse
import csv
import hashlib
import importlib.metadata
import inspect
import json
import platform
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
CANONICAL_SOURCE_DIR = Path(
    os.environ.get(
        "SSD_CANONICAL_SOURCE_DIR",
        "/Users/ivyzhang/PycharmProjects/ssd",
    )
).resolve()
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(CANONICAL_SOURCE_DIR))

import adelie
from methods.baseline_functions import BASELINES
from scaling import data_simulation
from ssd_functions import fit_ssd


VALUES = {
    "d": [10, 20, 50, 100],
    "p": [500, 1000, 2000, 5000],
    "n": [100, 200, 500, 1000],
}
BASE_DIMENSIONS = {"n": 100, "p": 500, "d": 10}
C_GRID = np.geomspace(0.35, 2.85, 3)
STRENGTHS = np.geomspace(1.0, 1e-5, 100)
N_FOLDS = 3
N_REPETITIONS = 50
SSD_TOL = 1e-7
SSD_MAX_ITERS = 100_000
DIRTY_TOL = 1e-7
DIRTY_MAX_ITER = 2_000
METHODS = ("SSD (Adelie)", "Dirty")
UNIQUE_SETTINGS = (
    ("d", 10),
    ("d", 20),
    ("d", 50),
    ("d", 100),
    ("p", 1000),
    ("p", 2000),
    ("p", 5000),
    ("n", 200),
    ("n", 500),
    ("n", 1000),
)
FIELDS = (
    "dimension",
    "dimension_value",
    "predictors",
    "responses",
    "samples",
    "repetition",
    "trial_seed",
    "solver",
    "seconds",
    "folds",
    "c_values",
    "lambdas_per_c",
    "candidates_per_fold",
    "candidate_fold_evaluations",
    "validation_evaluations",
    "mean_validation_loss",
    "best_validation_loss",
    "converged_fits",
    "nonconverged_fits",
    "total_dirty_iterations",
    "method_order",
    "cpu_model",
    "fold_signature",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def atomic_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def verify_runtime() -> None:
    expected_source = (CANONICAL_SOURCE_DIR / "ssd_functions.py").resolve()
    if Path(inspect.getfile(fit_ssd)).resolve() != expected_source:
        raise RuntimeError("SSD was not imported from the staged canonical source")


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


def dimensions_for(key: str, value: int) -> dict[str, int]:
    dimensions = dict(BASE_DIMENSIONS)
    dimensions[key] = int(value)
    return dimensions


def trial_seed(dimensions: dict[str, int], repetition: int) -> int:
    return (
        20260928
        + 1_000_000 * dimensions["d"]
        + 10_000 * dimensions["p"]
        + int(repetition)
    )


def fold_signature(folds) -> str:
    digest = hashlib.sha256()
    for training, validation in folds:
        digest.update(np.asarray(training, dtype=np.int64).tobytes())
        digest.update(np.asarray(validation, dtype=np.int64).tobytes())
    return digest.hexdigest()


def validation_loss(x, y, beta) -> float:
    residual = y - x @ beta
    return float(np.mean(residual * residual))


def ssd_path(x, y, c: float) -> np.ndarray:
    score = x.T @ y / x.shape[0]
    shared_max = float(np.max(np.linalg.norm(score, axis=1)))
    specific_max = float(np.max(np.abs(score)))
    base = max(shared_max, specific_max / float(c), np.finfo(float).tiny)
    return STRENGTHS * base / y.shape[1]


def dirty_path(x, y, c: float) -> np.ndarray:
    score = x.T @ y
    shared_max = float(np.max(np.sum(np.abs(score), axis=1)))
    specific_max = float(np.max(np.abs(score)))
    base = max(shared_max, specific_max / float(c), np.finfo(float).tiny)
    return STRENGTHS * base


def time_ssd(x, y, folds) -> dict:
    losses = []
    start = time.perf_counter()
    for training, validation in folds:
        x_train, y_train = x[training], y[training]
        x_valid, y_valid = x[validation], y[validation]
        for c in C_GRID:
            path = ssd_path(x_train, y_train, float(c))
            fitted = fit_ssd(
                x_train,
                y_train,
                c=float(c),
                lmda=path,
                loss="squared",
                intercept=False,
                outcome_intercepts=False,
                matrix_format="dense",
                return_path=True,
                progress_bar=False,
                n_threads=1,
                max_iters=SSD_MAX_ITERS,
                tol=SSD_TOL,
            )
            estimates = np.asarray(fitted["betas_total_path"], dtype=float)
            expected_shape = (len(STRENGTHS), y.shape[1], x.shape[1])
            if estimates.shape != expected_shape:
                raise RuntimeError(
                    f"Incomplete SSD path: {estimates.shape}, expected {expected_shape}"
                )
            for estimate in estimates:
                loss = validation_loss(x_valid, y_valid, estimate.T)
                if not np.isfinite(loss):
                    raise RuntimeError("Nonfinite SSD validation loss")
                losses.append(loss)
    elapsed = time.perf_counter() - start
    return {
        "seconds": elapsed,
        "validation_evaluations": len(losses),
        "mean_validation_loss": float(np.mean(losses)),
        "best_validation_loss": float(np.min(losses)),
        "converged_fits": len(losses),
        "nonconverged_fits": 0,
        "total_dirty_iterations": 0,
    }


def time_dirty(x, y, folds) -> dict:
    losses = []
    converged = 0
    iterations = 0
    start = time.perf_counter()
    for training, validation in folds:
        x_train, y_train = x[training], y[training]
        x_valid, y_valid = x[validation], y[validation]
        model = BASELINES(
            x_train,
            y_train,
            method="dirty",
            loss="squared",
            intercept=False,
        )
        for c in C_GRID:
            block = None
            sparse = None
            intercepts = None
            for lambda_b in dirty_path(x_train, y_train, float(c)):
                fitted = model.fit(
                    lambda_b=float(lambda_b),
                    lambda_s=float(c * lambda_b),
                    B0=block,
                    S0=sparse,
                    intercepts0=intercepts,
                    tol=DIRTY_TOL,
                    max_iter=DIRTY_MAX_ITER,
                    postprocess=False,
                )
                block = np.asarray(fitted["B"], dtype=float).copy()
                sparse = np.asarray(fitted["S"], dtype=float).copy()
                intercepts = np.asarray(fitted["intercepts"], dtype=float).copy()
                iterations += int(fitted["n_iter"])
                converged += int(bool(fitted["converged"]))
                beta = np.asarray(fitted["betas_total"], dtype=float).T
                loss = validation_loss(x_valid, y_valid, beta)
                if not np.isfinite(loss):
                    raise RuntimeError("Nonfinite Dirty validation loss")
                losses.append(loss)
    elapsed = time.perf_counter() - start
    return {
        "seconds": elapsed,
        "validation_evaluations": len(losses),
        "mean_validation_loss": float(np.mean(losses)),
        "best_validation_loss": float(np.min(losses)),
        "converged_fits": converged,
        "nonconverged_fits": len(losses) - converged,
        "total_dirty_iterations": iterations,
    }


def all_tasks():
    return [
        (key, value, repetition)
        for key, value in UNIQUE_SETTINGS
        for repetition in range(N_REPETITIONS)
    ]


def run_task(key: str, value: int, repetition: int, output: Path):
    dimensions = dimensions_for(key, value)
    seed = trial_seed(dimensions, repetition)
    x, y, rng = data_simulation.make_dataset(
        seed, dimensions["p"], dimensions["n"], dimensions["d"]
    )
    folds = list(data_simulation.folds(dimensions["n"], N_FOLDS, rng))
    signature = fold_signature(folds)
    target = output / "tasks" / key / str(value) / f"rep_{repetition:02d}.json"
    saved = json.loads(target.read_text()) if target.exists() else {"rows": []}
    rows = list(saved.get("rows", []))
    completed = {row["solver"] for row in rows}
    order = METHODS if repetition % 2 == 0 else tuple(reversed(METHODS))
    processor = cpu_model()

    for method in order:
        if method in completed:
            continue
        print(
            json.dumps(
                {
                    "stage": "start",
                    "dimension": key,
                    "value": value,
                    "repetition": repetition,
                    "solver": method,
                }
            ),
            flush=True,
        )
        result = time_ssd(x, y, folds) if method == "SSD (Adelie)" else time_dirty(x, y, folds)
        if result["validation_evaluations"] != N_FOLDS * len(C_GRID) * len(STRENGTHS):
            raise RuntimeError(f"Incomplete validation coverage for {method}")
        row = {
            "dimension": key,
            "dimension_value": value,
            "predictors": dimensions["p"],
            "responses": dimensions["d"],
            "samples": dimensions["n"],
            "repetition": repetition,
            "trial_seed": seed,
            "solver": method,
            "seconds": result["seconds"],
            "folds": N_FOLDS,
            "c_values": len(C_GRID),
            "lambdas_per_c": len(STRENGTHS),
            "candidates_per_fold": len(C_GRID) * len(STRENGTHS),
            "candidate_fold_evaluations": N_FOLDS * len(C_GRID) * len(STRENGTHS),
            **result,
            "method_order": " -> ".join(order),
            "cpu_model": processor,
            "fold_signature": signature,
        }
        rows.append(row)
        atomic_json(
            target,
            {
                "configuration": {
                    "dimension": key,
                    "value": value,
                    "repetition": repetition,
                },
                "rows": rows,
            },
        )
        print(
            json.dumps(
                {
                    "stage": "done",
                    "solver": method,
                    "seconds": result["seconds"],
                    "nonconverged_fits": result["nonconverged_fits"],
                }
            ),
            flush=True,
        )

    if {row["solver"] for row in rows} != set(METHODS):
        raise RuntimeError("Task did not complete both methods")
    dirty = next(row for row in rows if row["solver"] == "Dirty")
    if int(dirty["nonconverged_fits"]):
        raise RuntimeError(
            f"Dirty did not converge for {key}={value}, repetition={repetition}: "
            f"{dirty['nonconverged_fits']} of "
            f"{N_FOLDS * len(C_GRID) * len(STRENGTHS)} fits"
        )
    return rows


def finalize(output: Path) -> None:
    rows = []
    for key, value, repetition in all_tasks():
        path = output / "tasks" / key / str(value) / f"rep_{repetition:02d}.json"
        payload = json.loads(path.read_text())
        rows.extend(payload["rows"])
    expected_rows = len(all_tasks()) * len(METHODS)
    if len(rows) != expected_rows:
        raise RuntimeError(f"Found {len(rows)} rows, expected {expected_rows}")
    keys = {
        (row["dimension"], row["dimension_value"], row["repetition"], row["solver"])
        for row in rows
    }
    if len(keys) != expected_rows:
        raise RuntimeError("Duplicate benchmark rows")
    for row in rows:
        if not np.isfinite(float(row["seconds"])) or float(row["seconds"]) <= 0:
            raise RuntimeError("Invalid benchmark runtime")
        expected_evaluations = N_FOLDS * len(C_GRID) * len(STRENGTHS)
        if int(row["candidate_fold_evaluations"]) != expected_evaluations:
            raise RuntimeError("Unexpected candidate-fold count")
        if row["solver"] == "Dirty" and int(row["nonconverged_fits"]):
            raise RuntimeError("Dirty benchmark contains nonconverged path fits")
    pairs = {}
    for row in rows:
        key = (row["dimension"], row["dimension_value"], row["repetition"])
        pairs.setdefault(key, []).append(row)
    for pair in pairs.values():
        if len(pair) != 2:
            raise RuntimeError("Incomplete paired task")
        if len({row["trial_seed"] for row in pair}) != 1:
            raise RuntimeError("Paired methods do not share a seed")
        if len({row["fold_signature"] for row in pair}) != 1:
            raise RuntimeError("Paired methods do not share folds")

    expanded_rows = list(rows)
    base_rows = {
        (row["repetition"], row["solver"]): row
        for row in rows
        if row["dimension"] == "d" and int(row["dimension_value"]) == 10
    }
    for key, value in (("p", 500), ("n", 100)):
        for repetition in range(N_REPETITIONS):
            for method in METHODS:
                clone = dict(base_rows[(repetition, method)])
                clone["dimension"] = key
                clone["dimension_value"] = value
                expanded_rows.append(clone)
    combined = (
        output / "completed"
        / f"scaling_ssd_dirty_{len(STRENGTHS)}lambda_trials.csv"
    )
    atomic_csv(combined, expanded_rows)
    run_info = {
        "canonical_ssd_source": str(CANONICAL_SOURCE_DIR / "ssd_functions.py"),
        "canonical_helper_source": str(CANONICAL_SOURCE_DIR / "helper_functions.py"),
        "source_git_commit": ssd_source_commit(),
        "benchmark_script_sha256": sha256(Path(__file__)),
        "adelie_version": adelie.__version__,
        "versions": {
            package: importlib.metadata.version(package)
            for package in ("numpy", "scipy", "pandas", "scikit-learn", "matplotlib")
        },
        "values": VALUES,
        "base_dimensions": BASE_DIMENSIONS,
        "repetitions": N_REPETITIONS,
        "folds": N_FOLDS,
        "c_grid": C_GRID.tolist(),
        "lambda_strengths": {
            "count": len(STRENGTHS),
            "maximum_fraction": float(STRENGTHS[0]),
            "minimum_fraction": float(STRENGTHS[-1]),
        },
        "candidates_per_fold": len(C_GRID) * len(STRENGTHS),
        "candidate_fold_evaluations": N_FOLDS * len(C_GRID) * len(STRENGTHS),
        "ssd": {"tol": SSD_TOL, "max_iters": SSD_MAX_ITERS, "n_threads": 1},
        "dirty": {"tol": DIRTY_TOL, "max_iter": DIRTY_MAX_ITER},
        "dirty_validation_scoring": "raw penalized B + S predictions",
        "dirty_support_refit_in_timing": False,
        "timed_region": "path construction, fitting, and validation; excludes data generation and full-data refit",
    }
    atomic_json(output / "completed" / "run_info.json", run_info)
    print(f"Saved {len(expanded_rows)} rows to {combined}", flush=True)


def main() -> None:
    global STRENGTHS
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("run", "finalize"))
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--n-lambdas", type=int, default=100)
    parser.add_argument("--lambda-max-fraction", type=float, default=1.0)
    parser.add_argument("--lambda-min-fraction", type=float, default=1e-5)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "runs/scaling_ssd_dirty_100lambda",
    )
    args = parser.parse_args()
    if args.n_lambdas < 2:
        parser.error("--n-lambdas must be at least 2")
    if not 0 < args.lambda_min_fraction < args.lambda_max_fraction:
        parser.error("lambda fractions must satisfy 0 < min < max")
    STRENGTHS = np.geomspace(
        args.lambda_max_fraction, args.lambda_min_fraction, args.n_lambdas
    )
    verify_runtime()
    try:
        if args.phase == "run":
            key, value, repetition = all_tasks()[args.index]
            run_task(key, value, repetition, args.output)
        else:
            finalize(args.output)
    except Exception as error:
        atomic_json(
            args.output / "failures" / f"{args.phase}_{args.index}.json",
            {"error": repr(error), "traceback": traceback.format_exc()},
        )
        raise


if __name__ == "__main__":
    main()
