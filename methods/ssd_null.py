"""Exact homogeneous-total-row null fitting with SSD."""
import adelie as ad
import numpy as np

from .ssd_functions import SSD


def build_constraints(p, d, row, contrast):
    constraints = [None] * (p + p * d)
    constraints[row] = ad.constraint.linear(
        np.asfortranarray(contrast),
        lower=np.zeros(d - 1),
        upper=np.zeros(d - 1),
        copy=True,
    )
    for task in range(d):
        constraints[p + row * d + task] = ad.constraint.box(
            lower=np.zeros(1), upper=np.zeros(1)
        )
    return constraints


def fit_null_ssd(
    x,
    y,
    row,
    c,
    lmda,
    contrast,
    *,
    tol=1e-9,
    newton_tol=1e-12,
    max_iters=200_000,
    screen_rule="pivot",
    check_kkt=False,
):
    """Fit the exact total-row null using loss/(2*n*D) lambda units."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    p, d = x.shape[1], y.shape[1]
    contrast = np.asarray(contrast, dtype=float)
    lambdas = np.asarray(lmda, dtype=float).reshape(-1)
    weight = min(1.0, float(c) * np.sqrt(d))
    scaled_x = x.copy()
    scaled_x[:, row] /= weight
    result = SSD(
        scaled_x,
        y,
        loss="squared",
        intercept=False,
        outcome_intercepts=False,
        matrix_format="dense",
    ).fit(
        float(c),
        lambdas,
        constraints=build_constraints(p, d, row, contrast),
        tol=tol,
        newton_tol=newton_tol,
        max_iters=max_iters,
        n_threads=1,
        screen_rule=screen_rule,
    )
    for name in ("betas_shared", "betas_specific", "betas_total"):
        result[name] = result[name].copy()
        result[name][:, row] /= weight
    estimate = result["betas_total"]
    if not np.isfinite(estimate).all() or np.max(
        np.abs(estimate[:, row] @ contrast.T)
    ) > 1e-6:
        raise RuntimeError("Nonfinite estimate or target-row null constraint violation.")
    if check_kkt and result["empty_beta_path"]:
        gradient = x.T @ y / (len(x) * d)
        nuisance_gradient = np.delete(gradient, row, axis=0)
        kkt = max(
            np.linalg.norm(nuisance_gradient, axis=1).max(),
            np.abs(nuisance_gradient).max() / c,
            abs(gradient[row].sum()) / (np.sqrt(d) * weight),
        )
        if kkt > lambdas[-1] + 1e-8:
            raise RuntimeError("Empty SSD path fails the zero-solution KKT check.")
    result["null_fit"] = {"target_group_weight": weight}
    return result
