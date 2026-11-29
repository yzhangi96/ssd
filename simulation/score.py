"""Decorrelated score statistic and recorded fit diagnostics."""
from __future__ import annotations
import math
import numpy as np
from .data_simulation import Config


def chi_square_sf_even(statistic: float, degrees_of_freedom: int) -> float:
    if degrees_of_freedom <= 0 or degrees_of_freedom % 2:
        raise ValueError("degrees_of_freedom must be a positive even integer")
    half = max(float(statistic), 0.0) / 2.0
    term = 1.0
    series = term
    for k in range(1, degrees_of_freedom // 2):
        term *= half / k
        series += term
    return math.exp(-half) * series


def score_statistic(
    cfg: Config,
    instrument: np.ndarray,
    residual: np.ndarray,
):
    n = len(instrument)
    psi = instrument[:, None] * residual
    mean_score = psi.mean(axis=0)
    psi_centered = psi - mean_score
    covariance = psi_centered.T @ psi_centered / n
    inverse = np.linalg.pinv(
        covariance + cfg.covariance_ridge * np.eye(covariance.shape[0]),
        rcond=1e-10,
    )
    scaled_score = math.sqrt(n) * mean_score
    statistic = float(scaled_score @ inverse @ scaled_score)
    pvalue = chi_square_sf_even(statistic, cfg.d - 1)
    return {
        "statistic": statistic,
        "pvalue": pvalue,
        "reject": int(pvalue <= cfg.alpha),
        "score_norm": float(np.linalg.norm(scaled_score)),
        "covariance_min_eigenvalue": float(np.linalg.eigvalsh(covariance).min()),
    }
