"""Adelie SSD plus the original FISTA and Clarabel comparisons."""
from __future__ import annotations
import time
import cvxpy as cp
import numpy as np
from methods.ssd_functions import SSD

STRENGTH_GRID = np.geomspace(0.7, 0.05, 5)
C_GRID = np.geomspace(0.35, 2.85, 3)
MAX_ITERATIONS = 180
TOLERANCE = 2e-5


def lipschitz_constant(x: np.ndarray) -> float:
    """Return ||X||_2^2 / n using a deterministic power iteration."""
    v = np.ones(x.shape[1]) / np.sqrt(x.shape[1])
    for _ in range(60):
        v_new = x.T @ (x @ v)
        norm = np.linalg.norm(v_new)
        v = v_new / norm
    return float(np.linalg.norm(x @ v) ** 2 / x.shape[0])



def prox_l1(value: np.ndarray, threshold: float) -> np.ndarray:
    return np.sign(value) * np.maximum(np.abs(value) - threshold, 0.0)



def prox_rows(value: np.ndarray, threshold: float) -> np.ndarray:
    norms = np.linalg.norm(value, axis=1)
    scales = np.maximum(1.0 - threshold / np.maximum(norms, 1e-30), 0.0)
    return value * scales[:, None]



def fit_hybrid(
    x: np.ndarray,
    y: np.ndarray,
    lambda_block: float,
    lambda_sparse: float,
) -> np.ndarray:
    """FISTA for loss(B + S) + lambda_block ||B||_1,2 + lambda_sparse ||S||_1."""
    step = 1.0 / (2.0 * lipschitz_constant(x))
    block = np.zeros((x.shape[1], y.shape[1]))
    sparse = np.zeros_like(block)
    block_extrapolated = block.copy()
    sparse_extrapolated = sparse.copy()
    momentum = 1.0

    for _ in range(MAX_ITERATIONS):
        combined = block_extrapolated + sparse_extrapolated
        gradient = x.T @ (x @ combined - y) / x.shape[0]
        block_updated = prox_rows(block_extrapolated - step * gradient, step * lambda_block)
        sparse_updated = prox_l1(sparse_extrapolated - step * gradient, step * lambda_sparse)
        change = np.sqrt(
            np.linalg.norm(block_updated - block) ** 2
            + np.linalg.norm(sparse_updated - sparse) ** 2
        )
        baseline = max(1.0, np.sqrt(np.linalg.norm(block) ** 2 + np.linalg.norm(sparse) ** 2))
        next_momentum = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * momentum * momentum))
        weight = (momentum - 1.0) / next_momentum
        block_extrapolated = block_updated + weight * (block_updated - block)
        sparse_extrapolated = sparse_updated + weight * (sparse_updated - sparse)
        block, sparse, momentum = block_updated, sparse_updated, next_momentum
        if change / baseline < TOLERANCE:
            break
    return block + sparse



def validation_loss(x: np.ndarray, y: np.ndarray, theta: np.ndarray) -> float:
    residual = y - x @ theta
    return float(np.mean(residual * residual))



def penalty_paths(x: np.ndarray, y: np.ndarray) -> list[tuple[float, np.ndarray]]:
    score = x.T @ y / x.shape[0]
    block_max = np.max(np.linalg.norm(score, axis=1))
    sparse_max = np.max(np.abs(score))
    return [
        (float(c), STRENGTH_GRID * max(block_max, sparse_max / c))
        for c in C_GRID
    ]



def penalty_grid(x: np.ndarray, y: np.ndarray) -> list[tuple[float, float]]:
    return [
        (float(lambda_block), float(c * lambda_block))
        for c, path in penalty_paths(x, y)
        for lambda_block in path
    ]



def time_generic_fista(
    x: np.ndarray,
    y: np.ndarray,
    fold_indices: list[tuple[np.ndarray, np.ndarray]],
) -> float:
    start = time.perf_counter()
    for training, validation in fold_indices:
        x_train, y_train = x[training], y[training]
        x_valid, y_valid = x[validation], y[validation]
        for lambda_block, lambda_sparse in penalty_grid(x_train, y_train):
            estimate = fit_hybrid(
                x_train, y_train, lambda_block, lambda_sparse
            )
            validation_loss(x_valid, y_valid, estimate)
    return time.perf_counter() - start



def time_clarabel(
    x: np.ndarray,
    y: np.ndarray,
    fold_indices: list[tuple[np.ndarray, np.ndarray]],
) -> float:
    start = time.perf_counter()
    for training, validation in fold_indices:
        x_train, y_train = x[training], y[training]
        x_valid, y_valid = x[validation], y[validation]
        block = cp.Variable((x.shape[1], y.shape[1]))
        sparse = cp.Variable((x.shape[1], y.shape[1]))
        lambda_block = cp.Parameter(nonneg=True)
        lambda_sparse = cp.Parameter(nonneg=True)
        objective = cp.Minimize(
            cp.sum_squares(y_train - x_train @ (block + sparse))
            / (2.0 * x_train.shape[0])
            + lambda_block * cp.sum(cp.norm(block, 2, axis=1))
            + lambda_sparse * cp.norm1(sparse)
        )
        problem = cp.Problem(objective)
        for block_value, sparse_value in penalty_grid(x_train, y_train):
            lambda_block.value = block_value
            lambda_sparse.value = sparse_value
            problem.solve(
                solver=cp.CLARABEL,
                warm_start=True,
                verbose=False,
                max_iter=200,
                tol_gap_abs=1e-5,
                tol_gap_rel=1e-5,
                tol_feas=1e-5,
            )
            if problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
                raise RuntimeError(f"Clarabel failed with status {problem.status}")
            validation_loss(x_valid, y_valid, block.value + sparse.value)
    return time.perf_counter() - start



def time_ssd(x, y, fold_indices):
    start = time.perf_counter()
    for training, validation in fold_indices:
        x_train, y_train = x[training], y[training]
        x_valid, y_valid = x[validation], y[validation]
        for c, lambda_path in penalty_paths(x_train, y_train):
            fitted = SSD(
                x_train, y_train, loss="squared", intercept=False,
                outcome_intercepts=False, matrix_format="dense",
            ).fit(
                c=c,
                lmda=lambda_path / y.shape[1],
                return_path=True,
                n_threads=1,
                max_iters=100000,
                tol=TOLERANCE,
            )
            estimates = fitted["betas_total_path"]
            if estimates.shape != (len(lambda_path), y.shape[1], x.shape[1]):
                raise RuntimeError("Incomplete SSD regularization path")
            for estimate in estimates:
                loss = validation_loss(x_valid, y_valid, estimate.T)
                if not np.isfinite(loss):
                    raise RuntimeError("Nonfinite SSD validation loss")
    return time.perf_counter() - start

