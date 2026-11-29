#!/usr/bin/env python3
"""Run D, p, and n timing comparisons."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Timings are sequential, with one numerical-library thread per solver.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

VALUES = {"d": [10, 20, 50, 100], "p": [500, 1000, 2000, 5000], "n": [100, 200, 500, 1000]}
COLUMNS = {"d": "responses", "p": "predictors", "n": "samples"}
FIELDS = ["predictors", "responses", "samples", "repetition", "trial_seed",
          "solver", "seconds", "folds", "candidates"]


def atomic_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", choices=["d", "p", "n", "all"], default="all")
    parser.add_argument("--trials", type=int, default=50, help="First N trial IDs from the original 50.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.trials <= 50:
        parser.error("trials must be 1--50")
    keys = list(VALUES) if args.dimension == "all" else [args.dimension]
    grid = {key: VALUES[key] for key in keys}
    n, p, d = 100, 500, 10
    output = (args.output or ROOT / "runs" / "scaling").resolve()
    if output.is_relative_to(ROOT / "results"):
        parser.error("write new timings outside the archived results/ directory")
    if args.dry_run:
        print(json.dumps({"grid": grid, "trials": args.trials, "folds": 3,
                          "candidates_per_fold": 15, "solvers": 3,
                          "measurements": sum(map(len, grid.values())) * args.trials * 3,
                          "output": str(output)}, indent=2))
        return

    import numpy as np
    from scaling import data_simulation, solvers

    methods = [("SSD (Adelie)", solvers.time_ssd),
               ("Generic FISTA", solvers.time_generic_fista),
               ("CVXPY--Clarabel", solvers.time_clarabel)]
    output.mkdir(parents=True, exist_ok=True)
    for key in keys:
        result_path = output / f"{key}_trials.csv"
        with result_path.open(newline="") if result_path.exists() else open(os.devnull) as stream:
            rows = list(csv.DictReader(stream))
        for index, row in enumerate(rows):
            for field in ("predictors", "responses", "samples", "repetition", "trial_seed", "folds", "candidates"):
                row[field] = int(row[field])
            row["seconds"] = float(row["seconds"])
            rows[index] = {field: row[field] for field in FIELDS}
        expected = {(value, label, rep) for value in grid[key] for label, _ in methods for rep in range(50)}
        completed = {(row[COLUMNS[key]], row["solver"], row["repetition"]) for row in rows}
        if len(completed) != len(rows) or not completed <= expected:
            raise RuntimeError("Unexpected or duplicate saved timing rows")
        if any(not np.isfinite(row["seconds"]) or row["seconds"] <= 0 for row in rows):
            raise RuntimeError("Invalid saved timing rows")

        atomic_csv(result_path, rows)
        for rep in range(args.trials):
            for value in grid[key]:
                dimensions = {"n": n, "p": p, "d": d, key: value}
                seed = 20260928 + 1000000 * dimensions["d"] + 10000 * dimensions["p"] + rep
                x, y, rng = data_simulation.make_dataset(
                    seed, dimensions["p"], dimensions["n"], dimensions["d"]
                )
                fold_indices = list(data_simulation.folds(dimensions["n"], 3, rng))
                for label, function in methods:
                    if (value, label, rep) in completed:
                        continue
                    print(f"START {key}={value} trial={rep}: {label}", flush=True)
                    elapsed = function(x, y, fold_indices)
                    if not np.isfinite(elapsed) or elapsed <= 0:
                        raise RuntimeError("Invalid solver runtime")
                    rows.append(dict(predictors=dimensions["p"], responses=dimensions["d"],
                                     samples=dimensions["n"], repetition=rep, trial_seed=seed,
                                     solver=label, seconds=elapsed, folds=3, candidates=15))
                    completed.add((value, label, rep))
                    atomic_csv(result_path, rows)
                    print(f"DONE {elapsed:.3f} seconds", flush=True)
    print(f"Saved timing results to {output}")


if __name__ == "__main__":
    main()
