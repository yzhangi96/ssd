"""Adelie tuning and HiGHS projection for homogeneity testing."""
from __future__ import annotations
import math
from pathlib import Path
import time
import numpy as np
import pandas as pd
from . import data_simulation, score
from . import highspy_dantzig_path as highspy_path
from methods.ssd_functions import SSD
from methods.ssd_null import fit_null_ssd

DANTZIG_FEASIBILITY_TOLERANCE = 1e-6
KEYS = ["rho_x", "h_index", "rep", "row_role"]
ROW_ROLES = ("shared_component_null", "fixed_zero")
DEFAULT_H = tuple(level / 8.0 for level in range(9))
LAMBDA_W_FRACTIONS = tuple(float(x) for x in np.geomspace(0.1, 1.0, 50))


def tune_ssd(
    cfg: data_simulation.Config,
    x: np.ndarray,
    y: np.ndarray,
    c_grid: tuple[float, ...],
    cv_seed: int,
) -> dict[str, float | int]:
    fit = SSD(
        x,
        y,
        loss="squared",
        intercept=False,
        outcome_intercepts=False,
    ).cv_fit(
        c_grid=np.asarray(c_grid, dtype=np.float64),
        seed=int(cv_seed),
        n_folds=cfg.cv_folds,
        n_jobs=1,
        n_threads=1,
        lmda_path_size=100,
        min_ratio=0.1,  # Lambda path used in the archived Type I run.
    )
    cv_results = fit["cv_results"]
    failed = cv_results.loc[~cv_results["status"].eq("ok")]
    if not failed.empty:
        raise RuntimeError(
            "Adelie CV reported failures: "
            + "; ".join(failed["error"].astype(str))
        )
    for _, curve in cv_results.iterrows():
        lambdas, losses = np.asarray(curve.lambda_path), np.asarray(curve.avg_cv_losses)
        if (len(losses) != len(lambdas) or not np.isfinite(lambdas).all()
                or not np.isfinite(losses).all()):
            raise RuntimeError("SSD CV returned an incomplete or nonfinite path")

    best_c = float(fit["best_c"])
    best_adelie_lambda = float(fit["best_lambda"])
    # The constrained wrapper accepts penalties under loss/(2n), while
    # Adelie's expanded loss is normalized by n*D. The wrapper divides by D.
    lambda_b = cfg.d * best_adelie_lambda
    lambda_s = best_c * lambda_b
    rate = math.sqrt((cfg.d + 2.0 * math.log(cfg.p)) / cfg.n_infer)
    equivalent_scale = lambda_b / rate
    return {
        "selected_c": best_c,
        "selected_adelie_lambda": best_adelie_lambda,
        "lambda_b": lambda_b,
        "lambda_s": lambda_s,
        "equivalent_scale": equivalent_scale,
        "best_cv_loss": float(fit["best_cv_loss"]),
        "n_cv_candidates": int(fit["n_cv_candidates"]),
        "n_c_values": int(fit["n_c_values"]),
        "n_lambda_paths": int(fit["n_lambda_paths"]),
        "n_lambdas_per_path": float(fit["n_lambdas_per_path"]),
        "n_cv_folds": int(fit["n_cv_folds"]),
        "cv_tune_seconds": float(fit["cv_tune_time_sec"]),
        "cv_full_refit_seconds": float(fit["full_retrain_time_sec"]),
    }


TUNING_FIELDS = (
    "selected_c",
    "selected_adelie_lambda",
    "lambda_b",
    "lambda_s",
    "equivalent_scale",
    "best_cv_loss",
    "n_cv_candidates",
    "n_c_values",
    "n_lambda_paths",
    "n_lambdas_per_path",
    "n_cv_folds",
    "cv_tune_seconds",
    "cv_full_refit_seconds",
)


def lambda_w_fields(result: highspy_path.DantzigCVResult) -> dict[str, object]:
    return {
        "selected_lambda_w": result.selected_lambda_w,
        "selected_lambda_w_fraction": result.selected_lambda_w_fraction,
        "lambda_w_max": result.lambda_w_max,
        "lambda_w_best_cv_loss": result.best_cv_loss,
        "lambda_w_cv_seconds": result.elapsed_seconds,
        "lambda_w_cv_candidates": result.candidates,
        "lambda_w_cv_folds": result.folds,
        "lambda_w_cv_backend": result.backend
        + ", held-out raw predictor-residual MSE",
        "lambda_w_cv_statuses": "all_optimal",
        "lambda_w_cv_total_simplex_iterations": int(
            result.fold_simplex_iterations.sum()
        ),
        "lambda_w_cv_total_solve_seconds": float(result.fold_solve_seconds.sum()),
    }


def fit_null_constrained_score_with_highspy_lambda_w(
    cfg,
    x: np.ndarray,
    y: np.ndarray,
    row: int,
    lambda_b: float,
    lambda_s: float,
    lambda_w: float,
):
    """Adelie nuisance fit plus the same exact Dantzig LP in highspy."""
    contrast = data_simulation.helmert_contrast(cfg.d)
    fit_started = time.perf_counter()
    fit = fit_null_ssd(
        x,
        y,
        row,
        lambda_s / lambda_b,
        [lambda_b / y.shape[1]],
        contrast,
        tol=cfg.solver_tol,
        max_iters=cfg.solver_max_iters,
    )
    shared, specific, theta_null = (
        fit[name].T
        for name in ("betas_shared", "betas_specific", "betas_total")
    )
    fit_diagnostics = {
        "nuisance_elapsed_seconds": time.perf_counter() - fit_started,
        "target_group_weight": fit["null_fit"]["target_group_weight"],
        "nuisance_target_shared_contrast": float(np.linalg.norm(contrast @ shared[row])),
        "nuisance_target_specific_norm": float(np.linalg.norm(specific[row])),
        "nuisance_target_total_contrast": float(np.linalg.norm(contrast @ theta_null[row])),
    }
    response_residual = y @ contrast.T - x @ (theta_null @ contrast.T)

    target = x[:, row]
    nuisance = np.delete(x, row, axis=1)
    cross = nuisance.T @ target / len(x)
    started = time.perf_counter()
    if np.max(np.abs(cross)) <= lambda_w:
        coefficients = np.zeros(x.shape[1] - 1, dtype=np.float64)
        maximum_constraint = float(np.max(np.abs(cross)))
        status = "zero_feasible"
    else:
        gram = nuisance.T @ nuisance / len(x)
        path = highspy_path.solve_dantzig_path(
            gram,
            cross,
            [lambda_w],
            feasibility_tolerance=DANTZIG_FEASIBILITY_TOLERANCE,
        )
        coefficients = path.coefficients[0]
        maximum_constraint = float(path.maximum_constraints[0])
        status = "highspy_optimal"
    instrument = target - nuisance @ coefficients
    projection = {
        "projection_elapsed_seconds": time.perf_counter() - started,
        "projection_status": status,
        "lambda_w": float(lambda_w),
        "projection_l1_norm": float(np.linalg.norm(coefficients, ord=1)),
        "projection_nonzero_coefficients": int(np.sum(np.abs(coefficients) > 1e-8)),
        "projection_maximum_constraint": maximum_constraint,
        "projection_constraint_slack": float(lambda_w - maximum_constraint),
    }
    result = score.score_statistic(cfg, instrument, response_residual)
    return result, fit_diagnostics, projection


def run_replicate(task) -> list[dict[str, object]]:
    cfg, rep, rho_x, checkpoint_by_h, h_grid, lambda_w_fractions = task
    records: list[dict[str, object]] = []

    for h_index, heterogeneity in enumerate(h_grid):
        checkpoint = checkpoint_by_h[h_index]
        seed = int(checkpoint["seed"])

        rng = np.random.default_rng(seed)
        theta, zero_row = data_simulation.make_theta(cfg, heterogeneity, rng)
        x_tune, _ = data_simulation.make_dataset(
            theta, cfg.n_tune, rho_x, cfg.rho_eps, rng
        )
        fold_ids = np.arange(cfg.n_tune) % cfg.cv_folds
        rng.shuffle(fold_ids)

        row_specs = (
            ("shared_component_null", 0),
            ("fixed_zero", zero_row),
        )
        lambda_w_by_role = {
            row_role: highspy_path.tune_nodewise_dantzig_cv(
                x_tune,
                row,
                fold_ids,
                lambda_w_fractions,
                feasibility_tolerance=DANTZIG_FEASIBILITY_TOLERANCE,
            )
            for row_role, row in row_specs
        }

        # Dantzig CV consumes no RNG, preserving the inference sample paired
        # with the completed Adelie checkpoint.
        x, y = data_simulation.make_dataset(
            theta, cfg.n_infer, rho_x, cfg.rho_eps, rng
        )
        empirical_correlation = float(
            np.mean(np.sum(x[:, :-1] * x[:, 1:], axis=0) / cfg.n_infer)
        )
        tuning = {field: checkpoint[field] for field in TUNING_FIELDS}

        for row_role, row in row_specs:
            lambda_w_result = lambda_w_by_role[row_role]
            result, fit_diagnostics, projection = fit_null_constrained_score_with_highspy_lambda_w(
                cfg,
                x,
                y,
                row,
                float(tuning["lambda_b"]),
                float(tuning["lambda_s"]),
                lambda_w_result.selected_lambda_w,
            )
            records.append(
                {
                    "method": "null_constrained_score_exact_target_penalty_grid7",
                    "rho_x": rho_x,
                    "coefficient_heterogeneity": heterogeneity,
                    "h_index": h_index,
                    "rep": rep,
                    "seed": seed,
                    "row_role": row_role,
                    "row": row,
                    "true_target_row_norm": float(np.linalg.norm(theta[row])),
                    "empirical_adjacent_correlation": empirical_correlation,
                    "lambda_w_tuning_mode": "independent",
                    "lambda_w_independent_of_ssd": True,
                    "ssd_cv_reused_from_checkpoint": True,
                    **tuning,
                    **lambda_w_fields(lambda_w_result),
                    **result,
                    **fit_diagnostics,
                    **projection,
                }
            )

    return records


def valid_completed_shard(path: Path, rep: int, rho_x: float, h_grid) -> bool:
    try:
        frame = pd.read_csv(path)
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return False
    if not set(KEYS).issubset(frame.columns):
        return False
    return (
        len(frame) == 2 * len(h_grid)
        and not frame.duplicated(KEYS).any()
        and set(frame["rep"]) == {rep}
        and set(frame["rho_x"]) == {rho_x}
        and set(frame["h_index"]) == set(range(len(h_grid)))
        and set(frame["row_role"]) == set(ROW_ROLES)
    )
