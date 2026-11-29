#!/usr/bin/env python3
"""Run the coefficient-heterogeneity Type I error experiment."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Set before importing numerical libraries, including in spawned workers.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

from methods.helper_functions import atomic_csv, ssd_c_grid
from simulation import data_simulation as data
from simulation import inference as driver


def run_one(task):
    cfg_dict, h_grid, c_grid, w_grid, seed_base, rho, rep, output = task
    cfg = data.Config(**cfg_dict)
    output = Path(output)
    shard = output / "shards" / f"rho{rho:g}_rep{rep:04d}.csv"
    if driver.valid_completed_shard(shard, rep, rho, h_grid):
        return str(shard)
    checkpoints = {}
    for h_index, h in enumerate(h_grid):
        seed = int(np.random.SeedSequence(
            [seed_base, int(round(h * 1_000_000)), rep]
        ).generate_state(1, dtype=np.uint32)[0])
        rng = np.random.default_rng(seed)
        theta, _ = data.make_theta(cfg, h, rng)
        x, y = data.make_dataset(theta, cfg.n_tune, rho, cfg.rho_eps, rng)
        checkpoints[h_index] = {
            "seed": seed, "h_index": h_index, "rho_x": rho, "rep": rep,
            **driver.tune_ssd(cfg, x, y, tuple(c_grid), seed),
        }
    atomic_csv(pd.DataFrame(checkpoints.values()), output / "tuning" / shard.name)
    records = driver.run_replicate((cfg, rep, rho, checkpoints, h_grid, w_grid))
    atomic_csv(pd.DataFrame(records), shard)
    return str(shard)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=1000, help="First N replicate IDs, starting at zero.")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--rhos", type=float, nargs="+", default=[0, 0.1, 0.3, 0.5, 0.7])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.trials < 1 or args.jobs < 1:
        parser.error("trials and jobs must be positive")
    if len(set(args.rhos)) != len(args.rhos) or set(args.rhos) - {0, 0.1, 0.3, 0.5, 0.7}:
        parser.error("rhos must be distinct values from 0, 0.1, 0.3, 0.5, 0.7")

    cfg = data.Config()
    h_grid = driver.DEFAULT_H
    c_grid = tuple(ssd_c_grid(cfg.d))
    w_grid = driver.LAMBDA_W_FRACTIONS
    output = (args.output or ROOT / "runs" / "type_i").resolve()
    if output.is_relative_to(ROOT / "results"):
        parser.error("write new runs outside the archived results/ directory")
    for name in ("shards", "tuning"):
        (output / name).mkdir(parents=True, exist_ok=True)
    tasks = [(asdict(cfg), h_grid, c_grid, w_grid, 20260928, rho, rep, str(output))
             for rho in args.rhos for rep in range(args.trials)]
    paths = []
    if args.jobs == 1:
        for task in tasks:
            paths.append(run_one(task))
            print(f"Completed {len(paths)}/{len(tasks)} replicate blocks", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for path in pool.map(run_one, tasks):
                paths.append(path)
                print(f"Completed {len(paths)}/{len(tasks)} replicate blocks", flush=True)
    trials = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    keys = ["rho_x", "h_index", "rep", "row_role"]
    expected = len(args.rhos) * len(h_grid) * 2 * args.trials
    if len(trials) != expected or trials.duplicated(keys).any():
        raise RuntimeError("Missing or duplicate simulation rows")
    summary = trials.groupby(
        ["rho_x", "coefficient_heterogeneity", "row_role"],
        as_index=False,
        sort=True,
    ).agg(rejection_rate=("reject", "mean"))
    atomic_csv(trials.sort_values(keys), output / "trials.csv")
    atomic_csv(summary, output / "summary.csv")
    print(f"Saved {len(trials)} score tests to {output}")


if __name__ == "__main__":
    main()
