from pathlib import Path

from joblib import Parallel, delayed
from sklearn.model_selection import KFold

import numpy as np
import pandas as pd
import scipy.sparse as sp
import adelie as ad

from data_prep.data_mixomics import load_mixomics_nutrimouse
from data_prep.data_pma_breast import load_pma_breast
from data_prep.data_tobacco import load_tobacco_nir


def ssd_c_grid(d):
    """Seven paper ratios spanning and extending the separate/group boundaries."""
    if d < 2:
        raise ValueError("the SSD c grid requires at least two responses")
    boundary = 1.0 / np.sqrt(d)
    return np.r_[0.9 * boundary, np.geomspace(boundary, 1.0, 5), 1.1]


def atomic_csv(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def score_predictions(Y_true, Y_pred, loss="squared"):
    Y_true = ensure_2d_response(Y_true)
    Y_pred = ensure_2d_response(Y_pred)

    if loss == "squared":
        err = Y_true - Y_pred
        mask = np.isfinite(err)
        if not np.any(mask):
            return {
                "main_score": np.nan,
                "mse": np.nan,
                "rmse": np.nan,
                "mae": np.nan,
            }

        sq = err[mask] ** 2
        abs_err = np.abs(err[mask])
        mse = float(np.mean(sq))
        return {
            "main_score": mse,
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "mae": float(np.mean(abs_err)),
        }

    if loss == "logistic":
        logloss = binary_logloss(Y_true, Y_pred)
        err = float(np.mean(Y_true != (Y_pred >= 0.5)))
        return {
            "main_score": logloss,
            "logloss": logloss,
            "classification_error": err,
            "accuracy": 1.0 - err,
        }


    raise ValueError("loss must be one of {'squared', 'logistic'}.")

def selected_params(model, fit):
    def scalar_or_nan(value):
        arr = np.asarray(value, dtype=float).ravel()
        if arr.size == 1:
            return float(arr[0])
        return np.nan

    alpha_summary = {}
    if model == "dirty":
        out = {
            "lambda_b_best": fit.get("lambda_b_best", np.nan),
            "lambda_s_best": fit.get("lambda_s_best", np.nan),
            "best_cv_score": fit.get("best_cv_score", np.nan),
        }

    elif model == "ssd":
        out = {
            "best_c": fit.get("best_c", np.nan),
            "best_lambda": fit.get("best_lambda", np.nan),
            "best_lam_shared": fit.get("best_lam_shared", np.nan),
            "best_lam_specific": fit.get("best_lam_specific", np.nan),
            "best_cv_loss": fit.get("best_cv_loss", np.nan),
        }

    elif model in {"group_lasso", "pooled_lasso", "separate_lassos"}:
        best_alpha = fit.get("best_alpha", fit.get("alpha", np.nan))
        best_lambda = fit.get("best_lambda", fit.get("lambda", np.nan))
        out = {
            "best_alpha": scalar_or_nan(best_alpha),
            "best_lambda": scalar_or_nan(best_lambda),
            "best_cv_loss": fit.get("best_cv_loss", fit.get("best_cv_score", np.nan)),
        }

        if np.asarray(best_alpha).size > 1:
            alpha_arr = np.asarray(best_alpha, dtype=float).ravel()
            alpha_summary.update(
                {
                    "best_alpha_mean": float(np.mean(alpha_arr)),
                    "best_alpha_min": float(np.min(alpha_arr)),
                    "best_alpha_max": float(np.max(alpha_arr)),
                }
            )

    else:
        raise ValueError(f"unknown model: {model}")

    out.update({
        key: fit.get(key, np.nan)
        for key in (
            "n_cv_candidates", "n_lambda_paths", "n_lambdas_per_path",
            "n_cv_folds", "n_c_values", "n_lambda_b_values", "n_lambda_s_values",
        )
    })
    out.update(alpha_summary)
    return out

#### Helper functions for all ####
def sigmoid(x):

    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x, dtype=np.float64)

    pos = x >= 0
    neg = ~pos

    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))

    exp_x = np.exp(x[neg])
    out[neg] = exp_x / (1.0 + exp_x)

    return out


def soft_threshold(x, lam):
    x = np.asarray(x, dtype=np.float64)
    lam = np.asarray(lam, dtype=np.float64)

    return np.sign(x) * np.maximum(np.abs(x) - lam, 0.0)


def binary_logloss(y_true, y_prob, eps=1e-12):
    """
    Binary cross-entropy / logistic log loss.

    Parameters
    ----------
    y_true : array-like
        Binary responses in {0, 1}.

    y_prob : array-like
        Predicted probabilities.

    eps : float, default=1e-12
        Clipping value for numerical stability.

    Returns
    -------
    loss : float
        Mean binary log loss.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    y_prob = np.clip(y_prob, eps, 1.0 - eps)

    return float(
        -np.mean(
            y_true * np.log(y_prob)
            + (1.0 - y_true) * np.log(1.0 - y_prob)
        )
    )


def constant_intercepts_for_loss(Y, loss="squared", eps=1e-6):
    if loss not in {"squared", "logistic"}:
        raise ValueError("loss must be either squared or logistic")
    Y = ensure_2d_response(Y)

    if loss == "logistic":
        probs = np.clip(np.nanmean(Y, axis=0), eps, 1.0 - eps)
        return np.log(probs / (1.0 - probs))

    means = np.nanmean(Y, axis=0)
    means[~np.isfinite(means)] = 0.0
    return means


def predict_multiresponse(
    fit,
    X,
    loss=None,
    type="response",
):
    """
    Predict from a fitted SSD model.

    Parameters
    ----------
    fit : dict
        Output from SSD.fit() or SSD.cv_fit(). Must contain
        fit["betas_total"] and fit["intercepts"].

    X : array-like of shape (n, p)
        New design matrix.

    loss : {"squared", "logistic"}, optional
        Loss/model type.

    type : {"response", "linear"}, default="response"
        If "linear", returns the linear predictor.
        If "response", returns fitted means/probabilities.

    Returns
    -------
    pred : ndarray of shape (n, d)
        Predictions. For loss="squared", these are continuous fitted values.
        For loss="logistic", these are probabilities when type="response".
    """
    X = np.asarray(X, dtype=np.float64)

    Beta = np.asarray(fit["betas_total"], dtype=np.float64)
    intercepts = np.asarray(fit.get("intercepts", 0.0), dtype=np.float64).ravel()

    # fit["betas_total"] is stored as D x p, so prediction uses Beta.T.
    eta = X @ Beta.T

    if intercepts.size == 1:
        eta = eta + float(intercepts[0])
    elif intercepts.size == eta.shape[1]:
        eta = eta + intercepts.reshape(1, -1)
    elif intercepts.size != 0:
        raise ValueError(
            "intercepts must be scalar or have length equal to the number of responses."
        )

    if type == "linear":
        return eta

    if loss == "squared":
        return eta

    if loss == "logistic":
        return sigmoid(eta)


    raise ValueError("loss must be one of {'squared', 'logistic'}.")


#### Helper functions for ssd ####


def x_density(X):
    """
    Return the fraction of nonzero entries in X.
    """
    if sp.issparse(X):
        return X.nnz / (X.shape[0] * X.shape[1])

    X = np.asarray(X)
    return np.count_nonzero(X) / X.size


def make_adelie_base_matrix(
    X,
    sparse_density_threshold=0.05,
    matrix_format="auto",
):
    """
    Build an Adelie matrix from X.
    """
    if matrix_format not in {"auto", "sparse", "dense"}:
        raise ValueError("matrix_format must be one of {'auto', 'sparse', 'dense'}.")

    used_sparse = (
        x_density(X) <= sparse_density_threshold
        if matrix_format == "auto"
        else matrix_format == "sparse"
    )

    if used_sparse:
        if sp.issparse(X):
            X_csc = X.tocsc().astype(np.float64, copy=False)
        else:
            X_csc = sp.csc_matrix(np.asarray(X, dtype=np.float64))
        X_base = ad.matrix.sparse(X_csc)
    else:
        X_dense = X.toarray() if sp.issparse(X) else np.asarray(X)
        X_base = ad.matrix.dense(
            np.asfortranarray(X_dense, dtype=np.float64)
        )

    return X_base, used_sparse


def make_glm(Y, loss):
    """
    Build the Adelie GLM object.

    Parameters
    ----------
    Y : ndarray of shape (n, d)
        Response matrix.

    loss : {'squared', 'logistic'}
        Loss function.

    """
    Y = np.asarray(Y, dtype=np.float64)

    y_vec = np.ascontiguousarray(Y.reshape(-1, order="C"), dtype=np.float64)

    if loss == "squared":
        return ad.glm.gaussian(y_vec)

    if loss == "logistic":
        return ad.glm.binomial(y_vec)


    raise ValueError("loss must be one of {'squared', 'logistic'}.")


def joint_beta_to_blocks(beta, p, d, offset=0):
    """
    Convert joint SSD coefficient vector into B and S blocks.
    """
    beta = np.asarray(beta, dtype=np.float64).ravel()
    beta = beta[int(offset):]

    b = beta[: p * d]
    s = beta[p * d :]

    B = b.reshape((p, d), order="C")
    S = s.reshape((p, d), order="C")

    return B, S


def outcome_intercept_matrix(n, d):
    """Construct one intercept column per outcome in row-major response order."""
    intercepts = sp.kron(
        sp.csc_matrix(np.ones((n, 1), dtype=np.float64)),
        sp.eye(d, format="csc", dtype=np.float64),
        format="csc",
    )
    return ad.matrix.sparse(intercepts)


def build_joint_problem(
    X,
    Y,
    n,
    p,
    d,
    loss="squared",
    outcome_intercepts=False,
    matrix_format="auto",
):
    X_base, used_sparse = make_adelie_base_matrix(
        X,
        matrix_format=matrix_format,
    )


    X_kron = ad.matrix.kronecker_eye(X_base, d)
    matrices = [X_kron, X_kron]
    coefficient_offset = d if outcome_intercepts else 0
    group_blocks = [
        coefficient_offset + np.arange(0, p * d, d, dtype=np.int32),
        coefficient_offset + np.arange(p * d, 2 * p * d, dtype=np.int32),
    ]
    if outcome_intercepts:
        matrices.insert(0, outcome_intercept_matrix(n, d))
        group_blocks.insert(0, np.arange(d, dtype=np.int32))

    Z_joint = ad.matrix.concatenate(matrices, axis=1)
    groups = np.concatenate(group_blocks).astype(np.int32)

    return {
        "Z_joint": Z_joint,
        "glm": make_glm(Y, loss=loss),
        "groups": groups,
        "used_sparse": used_sparse,
        "outcome_intercepts": outcome_intercepts,
    }

def joint_penalty_vector(p, d, c, outcome_intercepts=False):
    pen_shared = np.ones(p, dtype=np.float64)
    pen_specific = np.full(p * d, float(c), dtype=np.float64)

    if outcome_intercepts:
        pen_intercepts = np.zeros(d, dtype=np.float64)
        return np.concatenate([pen_intercepts, pen_shared, pen_specific])

    return np.concatenate([pen_shared, pen_specific])


def load_dataset(config, data_root, force_download=False):
    """Load a dataset."""
    directory = Path(data_root) / config["data_subdirectory"]
    name = config["dataset"]
    loaders = {
        "mixomics_nutrimouse": load_mixomics_nutrimouse,
        "pma_breast": load_pma_breast,
        "tobacco_nir": load_tobacco_nir,
    }
    return loaders[name](directory, force_download=force_download)


# Baseline input preparation, tuning, and objective helpers.

def ensure_2d_response(Y):
    Y = np.asarray(Y, dtype=np.float64)

    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)

    return Y


def normalize_alpha_vector(alpha, d):
    alpha_arr = np.asarray(alpha, dtype=np.float64).ravel()

    if alpha_arr.size == 1:
        alpha_arr = np.full(d, float(alpha_arr[0]), dtype=np.float64)
    elif alpha_arr.size != d:
        raise ValueError("alpha must be scalar or have length equal to D.")

    if np.any(alpha_arr < 0):
        raise ValueError("alpha values must be nonnegative.")

    return alpha_arr


def alpha_output(alpha_vec):
    if np.allclose(alpha_vec, alpha_vec[0]):
        return float(alpha_vec[0])

    return alpha_vec.copy()


def make_lasso_cv_kwargs(alpha_grid, n_alphas):
    if alpha_grid is None:
        return {"alphas": None, "n_alphas": int(n_alphas)}

    alpha_grid = np.asarray(alpha_grid, dtype=np.float64).ravel()

    if alpha_grid.size == 0:
        raise ValueError("alpha_grid must contain at least one value.")

    if np.any(alpha_grid < 0):
        raise ValueError("alpha_grid values must be nonnegative.")

    return {"alphas": np.sort(alpha_grid)[::-1]}


def logistic_cv_cs(alpha_grid, n_alphas):
    if alpha_grid is None:
        return np.logspace(-4, 4, int(n_alphas), dtype=np.float64)

    alpha_grid = np.asarray(alpha_grid, dtype=np.float64).ravel()
    if alpha_grid.size == 0:
        raise ValueError("alpha_grid must contain at least one value.")
    if np.any(alpha_grid <= 0):
        raise ValueError("logistic alpha_grid values must be positive.")

    return np.sort(1.0 / alpha_grid)


def logistic_cv_results(model):
    """Extract candidate losses and the selected penalty from logistic CV."""
    fold_losses = -np.asarray(model.scores_[model.classes_[1]], dtype=np.float64)
    rows = []
    for c_idx, c_value in enumerate(np.asarray(model.Cs_, dtype=np.float64)):
        rows.append(
            {
                "C": float(c_value),
                "alpha": float(alpha_from_c(c_value)),
                **cv_score_summary(fold_losses[:, c_idx].tolist()),
            }
        )

    best_idx = int(np.argmin(np.abs(model.Cs_ - model.C_[0])))
    best_alpha = float(alpha_from_c(model.C_[0]))
    best_loss = float(np.mean(fold_losses[:, best_idx]))
    return best_alpha, best_loss, rows


def alpha_from_c(c):
    c = np.asarray(c, dtype=np.float64)
    return 1.0 / np.maximum(c, np.finfo(np.float64).tiny)


def logit_probability(prob, eps=1e-6):
    prob = np.clip(np.asarray(prob, dtype=np.float64), eps, 1.0 - eps)
    return np.log(prob / (1.0 - prob))


def logistic_constant_fit(y, p, fit_intercept=True):
    y = np.asarray(y, dtype=np.float64).ravel()
    mean_y = float(np.mean(y)) if y.size else 0.5
    intercept = float(logit_probability(mean_y)) if fit_intercept else 0.0

    return {
        "coef": np.zeros(p, dtype=np.float64),
        "intercept": intercept,
        "dual_gap": np.nan,
        "n_iter": 0,
        "model": None,
        "constant_response": True,
    }


def logistic_model_kwargs(kwargs, cv=False):
    out = dict(kwargs)
    penalty = out.pop("penalty", None)
    if penalty not in {None, "l1", "l2", "elasticnet"}:
        raise ValueError("logistic penalty must be one of None, 'l1', 'l2', or 'elasticnet'.")

    ratio_key, ratio_default = (
        ("l1_ratios", (1.0,)) if cv else ("l1_ratio", 1.0)
    )
    out["penalty"] = penalty or ("elasticnet" if ratio_key in out else "l1")
    if out["penalty"] == "elasticnet":
        out.setdefault(ratio_key, ratio_default)
    out.setdefault("solver", "saga")
    out.setdefault("max_iter", 10000)
    out.setdefault("tol", 1e-4)
    out.setdefault("class_weight", None)
    return out


def pooled_fold_indices(idx, n, d):
    idx = np.asarray(idx, dtype=np.int64)
    return np.concatenate([idx + k * n for k in range(d)])


def build_group_lasso_problem(
    X,
    Y,
    p,
    d,
    loss="squared",
    outcome_intercepts=False,
):
    """
    Build an Adelie group-lasso problem from normalized data and dimensions.

    The coefficient matrix Beta has one group per original feature, grouping
    that feature's coefficients across all responses.
    """
    X_base, used_sparse = make_adelie_base_matrix(X)

    X_kron = ad.matrix.kronecker_eye(X_base, d)

    if outcome_intercepts:
        Z_intercept = outcome_intercept_matrix(X.shape[0], d)
        X_group = ad.matrix.concatenate([Z_intercept, X_kron], axis=1)
        groups = np.concatenate(
            [
                np.arange(0, d, dtype=np.int32),
                d + np.arange(0, p * d, d, dtype=np.int32),
            ]
        ).astype(np.int32)
        penalty = np.concatenate(
            [
                np.zeros(d, dtype=np.float64),
                np.ones(p, dtype=np.float64),
            ]
        )
    else:
        X_group = X_kron
        groups = np.arange(0, p * d, d, dtype=np.int32)
        penalty = np.ones(p, dtype=np.float64)

    return {
        "X_group": X_group,
        "glm": make_glm(Y, loss=loss),
        "groups": groups,
        "penalty": penalty,
        "used_sparse": used_sparse,
        "outcome_intercepts": bool(outcome_intercepts),
    }


def fallback_group_lasso_lambda_path(
    X,
    Y,
    n,
    alpha=1.0,
    n_lambdas=50,
    lambda_ratio_min=1e-3,
):
    n = max(int(n), 1)

    grad = np.asarray(X.T @ Y, dtype=np.float64) / n
    lmda_max = float(np.max(np.linalg.norm(grad, axis=1)))
    alpha = max(float(alpha), np.finfo(float).eps)

    if not np.isfinite(lmda_max) or lmda_max <= 0:
        lmda_max = 1.0

    lmda_max /= alpha
    n_lambdas = max(int(n_lambdas), 1)
    lambda_ratio_min = float(lambda_ratio_min)

    if n_lambdas == 1:
        return np.array([lmda_max], dtype=np.float64)

    if not np.isfinite(lambda_ratio_min) or lambda_ratio_min <= 0:
        lambda_ratio_min = 1e-3

    return np.geomspace(
        lmda_max,
        lmda_max * lambda_ratio_min,
        num=n_lambdas,
        dtype=np.float64,
    )


def manual_cv_group_lasso(
    baseline_class,
    X,
    Y,
    lmda_path,
    loss="squared",
    seed=1,
    intercept=False,
    outcome_intercepts=False,
    n_folds=5,
    alpha=1.0,
    **grpnet_kwargs,
):
    """Evaluate a lambda path using a separate baseline instance per fold."""
    lmda_path = np.asarray(lmda_path, dtype=np.float64).ravel()
    cv = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fit_kwargs = dict(grpnet_kwargs)
    fit_kwargs.pop("lmda_path", None)

    losses = []
    for train_idx, valid_idx in cv.split(np.arange(Y.shape[0])):
        fold_losses = []
        X_train = X[train_idx]
        Y_train = Y[train_idx]
        X_valid = X[valid_idx]
        Y_valid = Y[valid_idx]

        model = baseline_class(
            X_train, Y_train, method="gl", loss=loss, intercept=intercept
        )
        for lmda in lmda_path:
            try:
                fit = model.fit(
                    lmda=float(lmda),
                    outcome_intercepts=outcome_intercepts,
                    alpha=alpha,
                    **fit_kwargs,
                )
                pred = predict_multiresponse(
                    fit,
                    X_valid,
                    loss=loss,
                )
                score = score_predictions(
                    Y_valid,
                    pred,
                    loss=loss,
                )["main_score"]
            except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError):
                score = np.nan

            fold_losses.append(float(score) if np.isfinite(score) else np.nan)

        losses.append(fold_losses)

    losses = np.asarray(losses, dtype=np.float64)
    valid = np.isfinite(losses)
    counts = np.sum(valid, axis=0)
    sums = np.where(valid, losses, 0.0).sum(axis=0)
    avg_losses = np.divide(
        sums,
        counts,
        out=np.full(lmda_path.shape, np.inf, dtype=np.float64),
        where=counts > 0,
    )

    if not np.any(np.isfinite(avg_losses)):
        raise RuntimeError("manual group lasso CV failed for every lambda.")

    best_idx = int(np.lexsort((-lmda_path, avg_losses))[0])

    return {
        "lmdas": lmda_path,
        "losses": losses,
        "avg_losses": avg_losses,
        "best_idx": best_idx,
    }


def prox_linf_row_paper(alpha: np.ndarray, lam: float) -> np.ndarray:
    """
    Row update used in Appendix D / Algorithm 3 of Dirty Model.

    Solves:

        argmin_b  0.5 * ||b - alpha||_2^2 + lam * ||b||_inf

    via the sorted closed-form rule in the paper.

    Parameters
    ----------
    alpha : ndarray of shape (d,)
        Unpenalized row update.

    lam : float
        Regularization parameter for the rowwise infinity norm penalty.

    Returns
    -------
    out : ndarray of shape (d,)
        Proximal update.
    """
    alpha = np.asarray(alpha, dtype=float)

    if np.sum(np.abs(alpha)) <= lam:
        return np.zeros_like(alpha)

    order = np.argsort(-np.abs(alpha))
    abs_sorted = np.abs(alpha[order])
    csum = np.cumsum(abs_sorted)

    vals = (csum - lam) / np.arange(1, len(alpha) + 1)
    m_star = int(np.argmax(vals)) + 1
    tau = vals[m_star - 1]

    out = alpha.copy()
    active = order[:m_star]
    out[active] = np.sign(alpha[active]) * tau

    return out


def dirty_model_objective(
    X,
    Y,
    B,
    S,
    lambda_b,
    lambda_s,
    loss="squared",
    intercepts=None,
):
    """
    Compute the dirty model objective 

    Parameters
    ----------
    X : ndarray of shape (n, p)
        Shared design matrix.

    Y : ndarray of shape (n, d)
        Multiresponse outcome matrix.

        If loss="squared", entries may be continuous.
        If loss="logistic", entries should be binary in {0, 1}.

    B : ndarray of shape (p, d)
        Shared row-sparse coefficient matrix.

    S : ndarray of shape (p, d)
        Response-specific sparse coefficient matrix.

    lambda_b : float
        Regularization parameter for the rowwise infinity norm penalty on B.

    lambda_s : float
        Regularization parameter for the entrywise l1 penalty on S.

    loss : {"squared", "logistic"}, default="squared"
        Loss function.

    Returns
    -------
    obj : float
        Objective value.
    """
    Eta = X @ (B + S)
    if intercepts is not None:
        Eta = Eta + np.asarray(intercepts, dtype=float).reshape(1, -1)

    if loss == "squared":
        R = Y - Eta
        data_loss = 0.5 * np.sum(R ** 2)

    elif loss == "logistic":
        data_loss = float(np.sum(np.logaddexp(0.0, Eta) - Y * Eta))

    else:
        raise ValueError("loss must be either 'squared' or 'logistic'.")

    pen_b = lambda_b * np.sum(np.max(np.abs(B), axis=1))
    pen_s = lambda_s * np.sum(np.abs(S))

    return data_loss + pen_b + pen_s


def pooled_lasso_data(X, Y, d):
    """Stack responses and design in the same column order."""
    X_pool = sp.vstack([X] * d, format="csc") if sp.issparse(X) else np.vstack([X] * d)
    y_pool = np.ascontiguousarray(Y.reshape(-1, order="F"), dtype=np.float64)
    return X_pool, y_pool


def cv_score_summary(fold_scores):
    """Summarize candidate losses without changing the saved CV table schema."""
    return {
        "mean_score": float(np.mean(fold_scores)),
        "std_score": float(np.std(fold_scores, ddof=0)),
        "se_score": float(np.std(fold_scores, ddof=1) / np.sqrt(len(fold_scores)))
        if len(fold_scores) > 1 else 0.0,
        "fold_scores": fold_scores,
    }


def map_responses(worker, n_responses, n_jobs):
    """Run independent response workers in order, serially or with joblib."""
    if n_jobs == 1:
        return [worker(k) for k in range(n_responses)]
    return Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(worker)(k) for k in range(n_responses)
    )
