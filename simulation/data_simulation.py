"""Coefficient path and Gaussian data generation for the Type I study."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Config:
    n_tune: int = 500
    n_infer: int = 500
    p: int = 800
    d: int = 5
    rho_eps: float = 0.25
    alpha: float = 0.10
    cv_folds: int = 3
    solver_tol: float = 1e-8
    solver_max_iters: int = 100_000
    covariance_ridge: float = 1e-10


def helmert_contrast(d: int) -> np.ndarray:
    rows = []
    for k in range(1, d):
        row = np.zeros(d)
        row[:k] = 1.0 / math.sqrt(k * (k + 1.0))
        row[k] = -k / math.sqrt(k * (k + 1.0))
        rows.append(row)
    return np.vstack(rows)


def ar1_gaussian_design(
    n: int,
    p: int,
    rho_x: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate N(0, Sigma) rows with Sigma[j,k] = rho_x**abs(j-k)."""
    innovations = rng.normal(size=(n, p))
    design = np.empty_like(innovations)
    design[:, 0] = innovations[:, 0]
    innovation_scale = math.sqrt(1.0 - rho_x * rho_x)
    for column in range(1, p):
        design[:, column] = (
            rho_x * design[:, column - 1]
            + innovation_scale * innovations[:, column]
        )
    design -= design.mean(axis=0, keepdims=True)
    scale = np.sqrt(np.mean(design * design, axis=0, keepdims=True))
    return design / np.maximum(scale, 1e-12)


def make_dataset(
    theta: np.ndarray,
    n: int,
    rho_x: float,
    rho_eps: float,
    rng: np.random.Generator,
):
    x = ar1_gaussian_design(n, theta.shape[0], rho_x, rng)
    shared = rng.normal(size=(n, 1))
    independent = rng.normal(size=(n, theta.shape[1]))
    errors = math.sqrt(rho_eps) * shared + math.sqrt(1.0 - rho_eps) * independent
    y = x @ theta + errors
    y -= y.mean(axis=0, keepdims=True)
    return x, y


def coefficient_components(
    rng: np.random.Generator,
    p: int,
    d: int,
    support_size: int = 8,
    coefficient_size: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Shared B and S construction for the Type I and scaling experiments."""
    baseline = np.zeros((p, d))
    signs = rng.choice(np.array([-1.0, 1.0]), size=support_size)
    magnitudes = coefficient_size * rng.uniform(0.8, 1.2, support_size)
    baseline[:support_size] = (signs * magnitudes)[:, None]

    deviations = np.zeros_like(baseline)
    rows_per_pair = support_size // 2
    next_row = support_size
    for response in range(d):
        other = (response + 1) % d
        rows = np.arange(next_row, next_row + rows_per_pair)
        next_row += rows_per_pair
        signs = rng.choice(np.array([-1.0, 1.0]), size=rows_per_pair)
        magnitudes = coefficient_size * rng.uniform(0.8, 1.2, rows_per_pair)
        values = signs * magnitudes
        deviations[rows, response] = values
        deviations[rows, other] = -values

    deviations *= np.linalg.norm(baseline) / np.linalg.norm(deviations)
    return baseline, deviations, next_row


def make_theta(
    cfg: Config,
    heterogeneity: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    baseline, deviations, zero_row = coefficient_components(rng, cfg.p, cfg.d)
    if zero_row >= cfg.p:
        raise ValueError("p is too small for the coefficient supports plus a zero row")
    theta = (
        math.sqrt(1.0 - heterogeneity) * baseline
        + math.sqrt(heterogeneity) * deviations
    )
    centered = theta - theta.mean(axis=1, keepdims=True)
    realized = np.linalg.norm(centered) ** 2 / np.linalg.norm(theta) ** 2
    if not np.isclose(realized, heterogeneity, atol=1e-12, rtol=1e-12):
        raise RuntimeError("failed to realize the requested coefficient heterogeneity")
    return theta, zero_row
