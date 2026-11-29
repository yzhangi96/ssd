#!/usr/bin/env python3
"""Exact Dantzig paths with one reusable, hot-started HiGHS LP per fold.

The Dantzig problem is

    minimize ||beta||_1
    subject to ||cross_moment - gram @ beta||_inf <= lambda_w.

Writing beta = beta_plus - beta_minus and introducing a bounded residual q
gives the equivalent LP

    minimize 1' beta_plus + 1' beta_minus
    subject to gram @ beta_plus - gram @ beta_minus + q = cross_moment
               beta_plus, beta_minus >= 0
               -lambda_w <= q <= lambda_w.

"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable

import highspy
import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True)
class DantzigPathResult:
    coefficients: np.ndarray
    maximum_constraints: np.ndarray
    simplex_iterations: np.ndarray
    solve_seconds: np.ndarray


@dataclass(frozen=True)
class DantzigCVResult:
    selected_lambda_w: float
    selected_lambda_w_fraction: float
    lambda_w_max: float
    best_cv_loss: float
    fold_simplex_iterations: np.ndarray
    fold_solve_seconds: np.ndarray
    elapsed_seconds: float
    candidates: int
    folds: int
    backend: str


def require_ok(status: highspy.HighsStatus, operation: str) -> None:
    # kWarning is usable (for example, HiGHS reports it when it drops matrix
    # entries below ``small_matrix_value``).  Model-status and explicit
    # feasibility checks below remain mandatory after every solve.
    if status == highspy.HighsStatus.kError:
        raise RuntimeError(f"HiGHS {operation} failed with status {status}")


def positive_grid(
    values: Iterable[float], name: str, *, ascending: bool
) -> np.ndarray:
    grid = np.asarray(tuple(values), dtype=np.float64)
    if grid.ndim != 1 or len(grid) == 0:
        raise ValueError(f"{name} must be a nonempty one-dimensional grid")
    if not np.all(np.isfinite(grid)) or np.any(grid <= 0):
        raise ValueError(f"every {name} value must be positive and finite")
    differences = np.diff(grid)
    invalid_order = differences <= 0 if ascending else differences >= 0
    if np.any(invalid_order):
        direction = "ascending" if ascending else "descending"
        raise ValueError(f"{name} must be supplied in strictly {direction} order")
    return grid


def solve_dantzig_path(
    gram: np.ndarray | sp.spmatrix,
    cross_moment: np.ndarray,
    lambdas: Iterable[float],
    *,
    feasibility_tolerance: float = 1e-7,
) -> DantzigPathResult:
    """Solve an exact Dantzig path with one retained HiGHS simplex basis."""
    grid = positive_grid(lambdas, "lambdas", ascending=False)
    cross = np.asarray(cross_moment, dtype=np.float64).reshape(-1)
    dimension = len(cross)
    gram_csr = sp.csr_matrix(gram, dtype=np.float64)
    if gram_csr.shape != (dimension, dimension):
        raise ValueError(
            f"gram must have shape {(dimension, dimension)}, got {gram_csr.shape}"
        )
    if not np.all(np.isfinite(cross)) or not np.all(np.isfinite(gram_csr.data)):
        raise ValueError("gram and cross_moment must be finite")

    # Variables are [beta_plus, beta_minus, q].  The Dantzig tolerance is
    # represented only by q's column bounds, enabling vectorized path updates.
    identity = sp.eye(dimension, format="csr", dtype=np.float64)
    matrix = sp.hstack([gram_csr, -gram_csr, identity], format="csr")
    matrix.sort_indices()

    num_columns = 3 * dimension
    costs = np.concatenate(
        [
            np.ones(2 * dimension, dtype=np.float64),
            np.zeros(dimension, dtype=np.float64),
        ]
    )
    column_lower = np.concatenate(
        [
            np.zeros(2 * dimension, dtype=np.float64),
            np.full(dimension, -grid[0], dtype=np.float64),
        ]
    )
    column_upper = np.concatenate(
        [
            np.full(2 * dimension, highspy.kHighsInf, dtype=np.float64),
            np.full(dimension, grid[0], dtype=np.float64),
        ]
    )

    solver = highspy.Highs()
    require_ok(solver.setOptionValue("output_flag", False), "set output_flag")
    require_ok(solver.setOptionValue("solver", "simplex"), "select simplex")
    require_ok(solver.setOptionValue("parallel", "off"), "disable parallelism")
    require_ok(
        solver.setOptionValue("small_matrix_value", 1e-12),
        "set small matrix threshold",
    )
    require_ok(
        solver.setOptionValue("primal_feasibility_tolerance", 1e-8),
        "set primal feasibility tolerance",
    )
    require_ok(
        solver.setOptionValue("dual_feasibility_tolerance", 1e-8),
        "set dual feasibility tolerance",
    )

    empty_start = np.zeros(num_columns + 1, dtype=np.int32)
    empty_index = np.empty(0, dtype=np.int32)
    empty_value = np.empty(0, dtype=np.float64)
    require_ok(
        solver.addCols(
            num_columns,
            costs,
            column_lower,
            column_upper,
            0,
            empty_start,
            empty_index,
            empty_value,
        ),
        "add columns",
    )
    require_ok(
        solver.addRows(
            dimension,
            cross.copy(),
            cross.copy(),
            int(matrix.nnz),
            matrix.indptr.astype(np.int32, copy=False),
            matrix.indices.astype(np.int32, copy=False),
            matrix.data.astype(np.float64, copy=False),
        ),
        "add equality rows",
    )

    q_indices = np.arange(2 * dimension, 3 * dimension, dtype=np.int32)
    coefficients = np.empty((len(grid), dimension), dtype=np.float64)
    maximum_constraints = np.empty(len(grid), dtype=np.float64)
    simplex_iterations = np.empty(len(grid), dtype=np.int64)
    solve_seconds = np.empty(len(grid), dtype=np.float64)

    for grid_index, lambda_w in enumerate(grid):
        if grid_index:
            lower = np.full(dimension, -lambda_w, dtype=np.float64)
            upper = np.full(dimension, lambda_w, dtype=np.float64)
            require_ok(
                solver.changeColsBounds(dimension, q_indices, lower, upper),
                "change Dantzig bounds",
            )

        started = time.perf_counter()
        require_ok(solver.run(), "solve")
        solve_seconds[grid_index] = time.perf_counter() - started
        model_status = solver.getModelStatus()
        if model_status != highspy.HighsModelStatus.kOptimal:
            status_text = solver.modelStatusToString(model_status)
            raise RuntimeError(
                f"Dantzig path failed at lambda={lambda_w:.8g}: {status_text}"
            )

        solution = np.asarray(solver.getSolution().col_value, dtype=np.float64)
        beta = solution[:dimension] - solution[dimension : 2 * dimension]
        coefficients[grid_index] = beta
        maximum_constraint = float(np.max(np.abs(cross - gram_csr @ beta)))
        maximum_constraints[grid_index] = maximum_constraint
        if maximum_constraint > lambda_w + feasibility_tolerance:
            raise RuntimeError(
                "Dantzig path solution violates its constraint: "
                f"{maximum_constraint:.8g} > {lambda_w:.8g}"
            )

        info = solver.getInfo()
        simplex_iterations[grid_index] = int(info.simplex_iteration_count)

    return DantzigPathResult(
        coefficients=coefficients,
        maximum_constraints=maximum_constraints,
        simplex_iterations=simplex_iterations,
        solve_seconds=solve_seconds,
    )


def tune_nodewise_dantzig_cv(
    x: np.ndarray,
    row: int,
    fold_ids: np.ndarray,
    lambda_fractions_ascending: Iterable[float],
    *,
    feasibility_tolerance: float = 1e-7,
) -> DantzigCVResult:
    """Select lambda_w by held-out raw predictor-residual MSE."""
    design = np.asarray(x, dtype=np.float64)
    if design.ndim != 2:
        raise ValueError("x must be a matrix")
    n, p = design.shape
    if not 0 <= row < p:
        raise IndexError(f"row={row} is outside a design with p={p}")
    folds_vector = np.asarray(fold_ids)
    if folds_vector.shape != (n,):
        raise ValueError(f"fold_ids must have shape {(n,)}, got {folds_vector.shape}")
    folds = np.unique(folds_vector)
    if len(folds) < 2:
        raise ValueError("at least two CV folds are required")

    fractions = positive_grid(
        lambda_fractions_ascending, "lambda fractions", ascending=True
    )
    target = design[:, row]
    nuisance = np.delete(design, row, axis=1)
    lambda_max = float(np.max(np.abs(nuisance.T @ target / n)))
    if not np.isfinite(lambda_max) or lambda_max <= 0:
        raise ValueError("lambda_max must be positive and finite")
    lambdas = lambda_max * fractions

    fold_losses = np.empty((len(folds), len(fractions)), dtype=np.float64)
    fold_simplex_iterations = np.empty(
        (len(folds), len(fractions)), dtype=np.int64
    )
    fold_solve_seconds = np.empty((len(folds), len(fractions)), dtype=np.float64)
    started = time.perf_counter()

    for fold_position, fold in enumerate(folds):
        train = folds_vector != fold
        valid = ~train
        train_nuisance = nuisance[train]
        train_target = target[train]
        train_n = int(np.sum(train))
        gram = train_nuisance.T @ train_nuisance / train_n
        cross = train_nuisance.T @ train_target / train_n
        path = solve_dantzig_path(
            gram,
            cross,
            lambdas[::-1],
            feasibility_tolerance=feasibility_tolerance,
        )
        predictions_descending = nuisance[valid] @ path.coefficients.T
        residuals_descending = target[valid, None] - predictions_descending
        losses_descending = np.mean(residuals_descending**2, axis=0)
        fold_losses[fold_position] = losses_descending[::-1]
        fold_simplex_iterations[fold_position] = path.simplex_iterations[::-1]
        fold_solve_seconds[fold_position] = path.solve_seconds[::-1]

    mean_losses = np.mean(fold_losses, axis=0)
    minimum = float(np.min(mean_losses))
    tied = np.flatnonzero(
        np.isclose(mean_losses, minimum, rtol=1e-12, atol=1e-15)
    )
    # Match the previous tuner: among numerical ties, select the larger lambda.
    best = int(tied[-1])
    return DantzigCVResult(
        selected_lambda_w=float(lambdas[best]),
        selected_lambda_w_fraction=float(fractions[best]),
        lambda_w_max=lambda_max,
        best_cv_loss=minimum,
        fold_simplex_iterations=fold_simplex_iterations,
        fold_solve_seconds=fold_solve_seconds,
        elapsed_seconds=float(time.perf_counter() - started),
        candidates=len(fractions),
        folds=len(folds),
        backend=(
            f"exact Dantzig LP via highspy {highspy.Highs().version()}, "
            "retained simplex basis"
        ),
    )
