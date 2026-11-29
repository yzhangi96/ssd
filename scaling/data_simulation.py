"""Simulate gaussian data and three-fold splits for scaling experiment."""
from __future__ import annotations
import numpy as np

from simulation.data_simulation import coefficient_components


SUPPORT_SIZE = 8
FEATURE_CORRELATION = 0.25
NOISE_SD = 1.0
COEFFICIENT_SIZE = 0.75



def correlated_design(rng: np.random.Generator, n: int, p: int, rho: float) -> np.ndarray:
    z = rng.normal(size=(n, p))
    x = np.empty_like(z)
    x[:, 0] = z[:, 0]
    innovation_scale = np.sqrt(1.0 - rho * rho)
    for j in range(1, p):
        x[:, j] = rho * x[:, j - 1] + innovation_scale * z[:, j]
    return x



def folds(n: int, n_folds: int, rng: np.random.Generator):
    indices = rng.permutation(n)
    pieces = np.array_split(indices, n_folds)
    for validation in pieces:
        training = np.setdiff1d(indices, validation, assume_unique=True)
        yield training, validation



def make_dataset(seed: int, p: int, n: int, n_responses: int):
    rng = np.random.default_rng(seed)
    baseline, deviations, _ = coefficient_components(
        rng, p, n_responses, SUPPORT_SIZE, COEFFICIENT_SIZE
    )
    theta = np.sqrt(0.5) * baseline + np.sqrt(0.5) * deviations
    x = correlated_design(rng, n, p, FEATURE_CORRELATION)
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    x = (x - center) / scale
    y = x @ theta + rng.normal(scale=NOISE_SD, size=(n, n_responses))
    return x, y, rng

