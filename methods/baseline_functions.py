"""Baseline model fitting and cross-validation APIs."""

import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import adelie as ad

from joblib import Parallel, delayed
from sklearn.linear_model import Lasso, LassoCV, LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import KFold, StratifiedKFold

from .helper_functions import (
    sigmoid,
    soft_threshold,
    binary_logloss,
    constant_intercepts_for_loss,
    predict_multiresponse,
    score_predictions,
    ensure_2d_response,
    normalize_alpha_vector,
    alpha_output,
    make_lasso_cv_kwargs,
    logistic_cv_cs,
    logistic_cv_results,
    alpha_from_c,
    logit_probability,
    logistic_constant_fit,
    logistic_model_kwargs,
    pooled_fold_indices,
    pooled_lasso_data,
    cv_score_summary,
    map_responses,
    build_group_lasso_problem,
    fallback_group_lasso_lambda_path,
    manual_cv_group_lasso,
    prox_linf_row_paper,
    dirty_model_objective,
)

class BASELINES:
    """Fit a selected baseline with squared or logistic loss.

    Parameters
    ----------
    X : array-like or sparse matrix of shape (n, p)
        Training design, normalized once to float64 when dense; sparse input is preserved.
    Y : array-like of shape (n, d) or (n,)
        Training responses, normalized once to a two-dimensional float64 array.
    method : {"sl", "pl", "gl", "dirty"}
        Separate lassos, pooled lasso, group lasso, or dirty model.
    loss : {"squared", "logistic"}
        Loss used for fitting, cross-validation, and refitting.
    intercept : bool, default=False
        Whether to fit an intercept. Group lasso also supports the separate
        ``outcome_intercepts`` option for response-specific intercepts.

    ``fit`` and ``cv_fit`` accept model-specific tuning options and return
    result dictionaries. 
    """

    def __init__(self, X, Y, method, loss, intercept=False):
        if method not in ("sl", "pl", "gl", "dirty"):
            raise ValueError(
                f"method must be sl, pl, gl, or dirty; got {method!r}."
            )
        if loss not in ("squared", "logistic"):
            raise ValueError("loss must be 'squared' or 'logistic'.")
        if not isinstance(intercept, (bool, np.bool_)):
            raise ValueError("intercept must be a boolean.")
        self.intercept = bool(intercept)
        self.X = X if sp.issparse(X) else np.asarray(X, dtype=np.float64)
        self.Y = ensure_2d_response(Y)
        self.n, self.p = self.X.shape
        self.d = self.Y.shape[1]
        self.method = method
        self.loss = loss

    def fit(self, **kwargs):
        """Fit the configured baseline at the supplied regularization settings."""
        if {"X", "Y", "loss", "method", "intercept", "fit_intercept"}.intersection(kwargs):
            raise TypeError("Set X, Y, method, loss, and intercept when constructing BASELINES.")
        fitter = getattr(self, "_fit_" + self.method)
        return fitter(**kwargs)

    def cv_fit(self, **kwargs):
        """Choose regularization by cross-validation and refit the baseline."""
        if {"X", "Y", "loss", "method", "intercept", "fit_intercept"}.intersection(kwargs):
            raise TypeError("Set X, Y, method, loss, and intercept when constructing BASELINES.")
        fitter = getattr(self, "_cv_fit_" + self.method)
        return fitter(**kwargs)

    def _fit_sl(
        self,
        alpha=1.0,
        n_jobs=1,
        **lasso_kwargs,
    ):
        """
        Fit one Lasso per response column.

        Parameters
        ----------
        alpha : float, default=1.0
            Regularization strength passed to sklearn.linear_model.Lasso.

        n_jobs : int, default=1
            Number of parallel jobs across response columns.

        **lasso_kwargs
            Additional keyword arguments passed to sklearn.linear_model.Lasso.
        """
        alpha_vec = normalize_alpha_vector(alpha, self.d)

        logistic_kwargs = logistic_model_kwargs(lasso_kwargs) if self.loss == "logistic" else None

        def fit_one_response(k):

            if self.loss == "logistic":
                y_k = self.Y[:, k].astype(int)
                if np.unique(y_k).size < 2:
                    return logistic_constant_fit(y_k, self.p, fit_intercept=self.intercept)

                model = LogisticRegression(
                    C=float(1.0 / max(alpha_vec[k], np.finfo(np.float64).tiny)),
                    fit_intercept=self.intercept,
                    **logistic_kwargs,
                )
                model.fit(self.X, y_k)

                return {
                    "coef": np.asarray(model.coef_, dtype=np.float64).reshape(1, -1)[0],
                    "intercept": float(model.intercept_[0]) if self.intercept else 0.0,
                    "dual_gap": np.nan,
                    "n_iter": int(np.asarray(model.n_iter_).ravel()[0]),
                    "model": model,
                    "constant_response": False,
                }

            model = Lasso(
                alpha=float(alpha_vec[k]),
                fit_intercept=self.intercept,
                **lasso_kwargs,
            )
            model.fit(self.X, self.Y[:, k])

            return {
                "coef": np.asarray(model.coef_, dtype=np.float64).ravel(),
                "intercept": float(model.intercept_) if self.intercept else 0.0,
                "dual_gap": float(
                    np.asarray(model.dual_gap_, dtype=np.float64).ravel()[0]
                ),
                "n_iter": int(np.asarray(model.n_iter_).ravel()[0]),
                "model": model,
            }

        fits = map_responses(
            fit_one_response, self.d, n_jobs
        )

        Beta = np.vstack([fit["coef"] for fit in fits]).T
        intercepts = np.array([fit["intercept"] for fit in fits], dtype=np.float64)

        return {
            "Beta": Beta,
            "B": np.zeros((self.p, self.d), dtype=np.float64),
            "S": Beta,
            "betas_total": Beta.T,
            "betas_shared": np.zeros((self.d, self.p), dtype=np.float64),
            "betas_specific": Beta.T,
            "intercepts": intercepts,
            "alpha": alpha_output(alpha_vec),
            "alphas": alpha_vec.copy(),
            "lambda": alpha_output(alpha_vec),
            "lmda": alpha_output(alpha_vec),
            "loss": self.loss,
            "dual_gaps": np.array([fit["dual_gap"] for fit in fits], dtype=np.float64),
            "n_iters": np.array([fit["n_iter"] for fit in fits], dtype=np.int64),
            "fit_res": [fit["model"] for fit in fits],
            "models": [fit["model"] for fit in fits],
        }

    def _cv_fit_sl(
        self,
        alpha_grid=None,
        n_folds=3,
        shuffle=True,
        random_state=42,
        n_alphas=100,
        alpha_ratio_min=1e-3,
        n_jobs=1,
        **lasso_kwargs,
    ):
        """
        Cross-validated wrapper for self._fit_sl().

        Each response column gets its own CV-selected alpha and final Lasso fit.
        """
        cv_start = time.time()
        lasso_kwargs.setdefault("max_iter", 10000)
        lasso_kwargs.setdefault("tol", 1e-4)

        if self.loss == "logistic":
            Cs = logistic_cv_cs(alpha_grid, n_alphas)
            logistic_kwargs = logistic_model_kwargs(lasso_kwargs, cv=True)
            logistic_kwargs.setdefault("random_state", random_state)

            def cv_one_response_logistic(k):
                y_k = self.Y[:, k].astype(int)
                classes, counts = np.unique(y_k, return_counts=True)

                if classes.size < 2 or np.min(counts) < 2:
                    prob = float(np.mean(y_k)) if y_k.size else 0.5
                    score = binary_logloss(y_k, np.full_like(y_k, prob, dtype=float))
                    return None, 1.0, score, [], 0, 0

                n_splits = min(int(n_folds), int(np.min(counts)))
                cv = StratifiedKFold(
                    n_splits=n_splits,
                    shuffle=shuffle,
                    random_state=random_state if shuffle else None,
                )
                model = LogisticRegressionCV(
                    Cs=Cs,
                    scoring="neg_log_loss",
                    fit_intercept=self.intercept,
                    cv=cv,
                    n_jobs=1,
                    refit=True,
                    **logistic_kwargs,
                )
                model.fit(self.X, y_k)

                best_alpha, best_loss, candidate_rows = logistic_cv_results(model)
                rows = [{"response": k, **row} for row in candidate_rows]
                return model, best_alpha, best_loss, rows, len(model.Cs_), n_splits

            response_out = map_responses(
                cv_one_response_logistic, self.d, n_jobs
            )

            models = [out[0] for out in response_out]
            best_alphas = np.array([out[1] for out in response_out], dtype=np.float64)
            best_cv_losses = np.array([out[2] for out in response_out], dtype=np.float64)
            all_rows = [row for out in response_out for row in out[3]]
            candidate_counts = np.array([out[4] for out in response_out], dtype=np.float64)
            fold_counts = np.array([out[5] for out in response_out if out[5] > 0], dtype=np.float64)

            cv_results = (
                pd.DataFrame(all_rows)
                .sort_values(
                    ["response", "mean_score", "std_score", "alpha"],
                    ascending=[True, True, True, False],
                )
                .reset_index(drop=True)
                if all_rows
                else pd.DataFrame(
                    columns=[
                        "response",
                        "C",
                        "alpha",
                        "mean_score",
                        "std_score",
                        "se_score",
                        "fold_scores",
                    ]
                )
            )

            cv_tune_time_sec = time.time() - cv_start

            refit_start = time.time()
            refit = self._fit_sl(
                alpha=np.where(np.isfinite(best_alphas), best_alphas, 1.0),
                n_jobs=n_jobs,
                **lasso_kwargs,
            )
            full_retrain_time_sec = time.time() - refit_start

            out = dict(refit)
            out.update(
                {
                    "best_alpha": alpha_output(best_alphas),
                    "best_alphas": best_alphas,
                    "best_lambda": alpha_output(best_alphas),
                    "best_lambdas": best_alphas,
                    "best_cv_loss": float(np.mean(best_cv_losses)),
                    "best_cv_losses": best_cv_losses,
                    "best_cv_score": float(np.mean(best_cv_losses)),
                    "cv_results": cv_results,
                    "n_cv_candidates": int(np.sum(candidate_counts)),
                    "n_lambda_paths": int(self.d),
                    "n_lambdas_per_path": float(np.mean(candidate_counts)),
                    "n_cv_folds": float(np.mean(fold_counts)) if fold_counts.size else 0.0,
                    "cv_fit_res": models,
                    "cv_tune_time_sec": cv_tune_time_sec,
                    "full_retrain_time_sec": full_retrain_time_sec,
                    "total_fit_time_sec": cv_tune_time_sec + full_retrain_time_sec,
                }
            )

            return out

        lasso_cv_kwargs = make_lasso_cv_kwargs(alpha_grid, n_alphas)
        cv = KFold(
            n_splits=n_folds,
            shuffle=shuffle,
            random_state=random_state if shuffle else None,
        )

        def cv_one_response(k):
            model = LassoCV(
                eps=float(alpha_ratio_min),
                **lasso_cv_kwargs,
                fit_intercept=self.intercept,
                cv=cv,
                n_jobs=1,
                random_state=random_state,
                **lasso_kwargs,
            )
            model.fit(self.X, self.Y[:, k])
            mse_path = np.asarray(model.mse_path_, dtype=np.float64)

            rows = []

            for alpha_idx, alpha in enumerate(np.asarray(model.alphas_, dtype=np.float64)):
                fold_scores = mse_path[alpha_idx, :].tolist()
                rows.append(
                    {
                        "response": k,
                        "alpha": float(alpha),
                        **cv_score_summary(fold_scores),
                    }
                )

            best_idx = int(np.argmin(np.abs(model.alphas_ - model.alpha_)))
            best = rows[best_idx]

            return model, best, rows

        response_out = map_responses(
            cv_one_response, self.d, n_jobs
        )

        models = [out[0] for out in response_out]
        best_rows = [out[1] for out in response_out]
        all_rows = [row for out in response_out for row in out[2]]

        best_alphas = np.array(
            [float(model.alpha_) for model in models],
            dtype=np.float64,
        )
        best_cv_losses = np.array(
            [row["mean_score"] for row in best_rows],
            dtype=np.float64,
        )

        cv_results = (
            pd.DataFrame(all_rows)
            .sort_values(
                ["response", "mean_score", "std_score", "alpha"],
                ascending=[True, True, True, False],
            )
            .reset_index(drop=True)
        )

        cv_tune_time_sec = time.time() - cv_start

        refit_start = time.time()
        refit = self._fit_sl(
            alpha=best_alphas,
            n_jobs=n_jobs,
            **lasso_kwargs,
        )
        full_retrain_time_sec = time.time() - refit_start

        out = dict(refit)
        out.update(
            {
                "best_alpha": alpha_output(best_alphas),
                "best_alphas": best_alphas,
                "best_lambda": alpha_output(best_alphas),
                "best_lambdas": best_alphas,
                "best_cv_loss": float(np.mean(best_cv_losses)),
                "best_cv_losses": best_cv_losses,
                "best_cv_score": float(np.mean(best_cv_losses)),
                "alpha_grids": [
                    np.asarray(model.alphas_, dtype=np.float64).copy() for model in models
                ],
                "cv_results": cv_results,
                "n_cv_candidates": int(sum(len(model.alphas_) for model in models)),
                "n_lambda_paths": int(self.d),
                "n_lambdas_per_path": float(np.mean([len(model.alphas_) for model in models])),
                "n_cv_folds": int(n_folds),
                "cv_fit_res": models,
                "cv_tune_time_sec": cv_tune_time_sec,
                "full_retrain_time_sec": full_retrain_time_sec,
                "total_fit_time_sec": cv_tune_time_sec + full_retrain_time_sec,
            }
        )

        return out

    def _fit_pl(
        self,
        alpha=1.0,
        **lasso_kwargs,
    ):
        """
        Fit one pooled Lasso after stacking all response columns.

        The pooled response is vec(Y) with each response column stacked in turn,
        and the pooled design is X stacked D times. This estimates one coefficient
        vector shared by all responses.
        """
        X_pool, y_pool = pooled_lasso_data(self.X, self.Y, self.d)

        if self.loss == "logistic":
            logistic_kwargs = logistic_model_kwargs(lasso_kwargs)
            if np.unique(y_pool.astype(int)).size < 2:
                fit = logistic_constant_fit(y_pool, self.p, fit_intercept=self.intercept)
                coef = fit["coef"]
                intercept_value = fit["intercept"]
                model = None
                n_iter = 0
            else:
                model = LogisticRegression(
                    C=float(1.0 / max(float(alpha), np.finfo(np.float64).tiny)),
                    fit_intercept=self.intercept,
                    **logistic_kwargs,
                )
                model.fit(X_pool, y_pool.astype(int))
                coef = np.asarray(model.coef_, dtype=np.float64).reshape(1, -1)[0]
                intercept_value = float(model.intercept_[0]) if self.intercept else 0.0
                n_iter = int(np.asarray(model.n_iter_).ravel()[0])

            dual_gap = np.nan
        else:
            model = Lasso(
                alpha=float(alpha),
                fit_intercept=self.intercept,
                **lasso_kwargs,
            )
            model.fit(X_pool, y_pool)
            coef = np.asarray(model.coef_, dtype=np.float64).ravel()
            intercept_value = float(model.intercept_) if self.intercept else 0.0
            dual_gap = float(np.asarray(model.dual_gap_, dtype=np.float64).ravel()[0])
            n_iter = int(np.asarray(model.n_iter_).ravel()[0])

        Beta = np.tile(coef.reshape(-1, 1), (1, self.d))
        intercepts = np.full(self.d, intercept_value, dtype=np.float64)

        return {
            "Beta": Beta,
            "B": Beta,
            "S": np.zeros((self.p, self.d), dtype=np.float64),
            "betas_total": Beta.T,
            "betas_shared": Beta.T,
            "betas_specific": np.zeros((self.d, self.p), dtype=np.float64),
            "intercepts": intercepts,
            "alpha": float(alpha),
            "lambda": float(alpha),
            "lmda": float(alpha),
            "loss": self.loss,
            "dual_gap": dual_gap,
            "n_iter": n_iter,
            "fit_res": model,
            "model": model,
        }

    def _cv_fit_pl(
        self,
        alpha_grid=None,
        n_folds=3,
        shuffle=True,
        random_state=42,
        n_alphas=100,
        alpha_ratio_min=1e-3,
        n_jobs=None,
        **lasso_kwargs,
    ):
        """
        Cross-validated wrapper for self._fit_pl().

        Folds are made over the original n samples, then all D responses within
        each held-out sample are scored together.
        """
        cv_start = time.time()
        lasso_kwargs.setdefault("max_iter", 10000)
        lasso_kwargs.setdefault("tol", 1e-4)

        kf = KFold(
            n_splits=n_folds,
            shuffle=shuffle,
            random_state=random_state if shuffle else None,
        )
        pooled_splits = [
            (
                pooled_fold_indices(tr_idx, self.n, self.d),
                pooled_fold_indices(va_idx, self.n, self.d),
            )
            for tr_idx, va_idx in kf.split(np.arange(self.n))
        ]

        X_pool, y_pool = pooled_lasso_data(self.X, self.Y, self.d)

        if self.loss == "logistic":
            Cs = logistic_cv_cs(alpha_grid, n_alphas)
            logistic_kwargs = logistic_model_kwargs(lasso_kwargs, cv=True)
            logistic_kwargs.setdefault("random_state", random_state)

            if np.unique(y_pool.astype(int)).size < 2:
                prob = float(np.mean(y_pool)) if y_pool.size else 0.5
                best_alpha = 1.0
                best_cv_loss = binary_logloss(
                    y_pool,
                    np.full_like(y_pool, prob, dtype=float),
                )
                cv_results = pd.DataFrame(
                    columns=[
                        "C",
                        "alpha",
                        "mean_score",
                        "std_score",
                        "se_score",
                        "fold_scores",
                    ]
                )
                n_candidates = 0
                model = None
            else:
                model = LogisticRegressionCV(
                    Cs=Cs,
                    scoring="neg_log_loss",
                    fit_intercept=self.intercept,
                    cv=pooled_splits,
                    n_jobs=n_jobs,
                    refit=True,
                    **logistic_kwargs,
                )
                model.fit(X_pool, y_pool.astype(int))

                best_alpha, best_cv_loss, rows = logistic_cv_results(model)

                cv_results = (
                    pd.DataFrame(rows)
                    .sort_values(
                        ["mean_score", "std_score", "alpha"],
                        ascending=[True, True, False],
                    )
                    .reset_index(drop=True)
                )
                n_candidates = int(len(model.Cs_))

            alpha_values = alpha_from_c(Cs)
        else:
            lasso_cv_kwargs = make_lasso_cv_kwargs(alpha_grid, n_alphas)

            model = LassoCV(
                eps=float(alpha_ratio_min),
                **lasso_cv_kwargs,
                fit_intercept=self.intercept,
                cv=pooled_splits,
                n_jobs=n_jobs,
                random_state=random_state,
                **lasso_kwargs,
            )
            model.fit(X_pool, y_pool)

            rows = []
            mse_path = np.asarray(model.mse_path_, dtype=np.float64)

            for alpha_idx, alpha in enumerate(np.asarray(model.alphas_, dtype=np.float64)):
                fold_scores = mse_path[alpha_idx, :].tolist()
                rows.append(
                    {
                        "alpha": float(alpha),
                        **cv_score_summary(fold_scores),
                    }
                )

            cv_results = (
                pd.DataFrame(rows)
                .sort_values(
                    ["mean_score", "std_score", "alpha"],
                    ascending=[True, True, False],
                )
                .reset_index(drop=True)
            )

            best_idx = int(np.argmin(np.abs(model.alphas_ - model.alpha_)))
            best_alpha = float(model.alpha_)
            best_cv_loss = float(np.mean(mse_path[best_idx, :]))
            alpha_values = np.asarray(model.alphas_, dtype=np.float64).copy()
            n_candidates = int(len(model.alphas_))
        cv_tune_time_sec = time.time() - cv_start

        refit_start = time.time()
        refit = self._fit_pl(
            alpha=best_alpha,
            **lasso_kwargs,
        )
        full_retrain_time_sec = time.time() - refit_start

        out = dict(refit)
        out.update(
            {
                "best_alpha": best_alpha,
                "best_lambda": best_alpha,
                "best_cv_loss": best_cv_loss,
                "best_cv_score": best_cv_loss,
                "alpha_grid": alpha_values,
                "cv_results": cv_results,
                "n_cv_candidates": n_candidates,
                "n_lambda_paths": 1,
                "n_lambdas_per_path": n_candidates,
                "n_cv_folds": int(n_folds),
                "cv_fit_res": model,
                "cv_tune_time_sec": cv_tune_time_sec,
                "full_retrain_time_sec": full_retrain_time_sec,
                "total_fit_time_sec": cv_tune_time_sec + full_retrain_time_sec,
            }
        )

        return out

    def _fit_gl(
        self,
        lmda,
        outcome_intercepts=False,
        alpha=1.0,
        **grpnet_kwargs,
    ):
        """
        Fit a multiresponse group lasso baseline using Adelie.

        The fitted objective uses one group per covariate, with that covariate's
        coefficients across all responses in the same group.
        """
        prob = build_group_lasso_problem(
            self.X,
            self.Y,
            p=self.p,
            d=self.d,
            loss=self.loss,
            outcome_intercepts=outcome_intercepts,
        )

        solver_kwargs = dict(grpnet_kwargs)
        solver_kwargs.pop("lmda_path", None)

        solver_intercept = bool(self.intercept and not outcome_intercepts)
        coefficient_offset = self.d if outcome_intercepts else 0

        state = ad.solver.grpnet(
            X=prob["X_group"],
            glm=prob["glm"],
            groups=prob["groups"],
            penalty=prob["penalty"],
            lmda_path=np.array([float(lmda)], dtype=np.float64),
            alpha=alpha,
            intercept=solver_intercept,
            progress_bar=False,
            early_exit=False,
            **solver_kwargs,
        )

        beta_path = np.asarray(state.betas.toarray(), dtype=np.float64)
        empty_beta_path = beta_path.size == 0
        if empty_beta_path:
            beta = np.zeros(coefficient_offset + self.p * self.d, dtype=np.float64)
        else:
            beta = beta_path[-1].ravel() if beta_path.ndim == 2 else beta_path.ravel()

        if empty_beta_path and (outcome_intercepts or solver_intercept):
            intercepts = constant_intercepts_for_loss(
                self.Y,
                loss=self.loss,
            )
        elif outcome_intercepts:
            intercepts = beta[:self.d].copy()
        elif solver_intercept:
            intercepts = np.asarray(state.intercepts, dtype=np.float64).ravel()
        else:
            intercepts = np.zeros(self.d, dtype=np.float64)
        beta = beta[coefficient_offset:]
        Beta = beta.reshape((self.p, self.d), order="C")

        return {
            "Beta": Beta,
            "betas_total": Beta.T,
            "betas_shared": Beta.T,
            "betas_specific": np.zeros((self.d, self.p), dtype=np.float64),
            "intercepts": intercepts,
            "lambda": float(lmda),
            "lmda": float(lmda),
            "loss": self.loss,
            "used_sparse": prob["used_sparse"],
            "empty_beta_path": bool(empty_beta_path),
            "fit_res": state,
        }

    def _cv_fit_gl(
        self,
        seed=1,
        outcome_intercepts=False,
        n_folds=3,
        alpha=1.0,
        fallback_n_lambdas=100,
        fallback_lambda_ratio_min=1e-3,
        **grpnet_kwargs,
    ):
        """
        Cross-validated multiresponse group lasso baseline using Adelie.
        """

        cv_start = time.time()

        solver_intercept = bool(self.intercept and not outcome_intercepts)

        cv_kwargs = dict(grpnet_kwargs)
        user_lmda_path = cv_kwargs.pop("lmda_path", None)
        manual_cv = None

        if user_lmda_path is not None:
            manual_cv = manual_cv_group_lasso(
                type(self),
                self.X,
                self.Y,
                lmda_path=user_lmda_path,
                loss=self.loss,
                seed=seed,
                intercept=self.intercept,
                outcome_intercepts=outcome_intercepts,
                n_folds=n_folds,
                alpha=alpha,
                **cv_kwargs,
            )
        else:
            prob = build_group_lasso_problem(
                self.X,
                self.Y,
                p=self.p,
                d=self.d,
                loss=self.loss,
                outcome_intercepts=outcome_intercepts,
            )

            try:
                cv_fit = ad.cv.cv_grpnet(
                    X=prob["X_group"],
                    glm=prob["glm"],
                    n_folds=n_folds,
                    seed=seed,
                    intercept=solver_intercept,
                    groups=prob["groups"],
                    penalty=prob["penalty"],
                    alpha=alpha,
                    progress_bar=False,
                    early_exit=False,
                    **cv_kwargs,
                )
            except RuntimeError as exc:
                if "lmdas must be non-empty" not in str(exc):
                    raise

                lmda_path = fallback_group_lasso_lambda_path(
                    self.X,
                    self.Y,
                    n=self.n,
                    alpha=alpha,
                    n_lambdas=fallback_n_lambdas,
                    lambda_ratio_min=fallback_lambda_ratio_min,
                )
                manual_cv = manual_cv_group_lasso(
                    type(self),
                    self.X,
                    self.Y,
                    lmda_path=lmda_path,
                    loss=self.loss,
                    seed=seed,
                    intercept=self.intercept,
                    outcome_intercepts=outcome_intercepts,
                    n_folds=n_folds,
                    alpha=alpha,
                    **cv_kwargs,
                )

        if manual_cv is None:
            lmdas = np.asarray(cv_fit.lmdas, dtype=np.float64)
            losses = np.asarray(cv_fit.losses, dtype=np.float64)
            avg_losses = np.asarray(cv_fit.avg_losses, dtype=np.float64)
            best_idx = int(cv_fit.best_idx)
        else:
            lmdas = manual_cv["lmdas"]
            losses = manual_cv["losses"]
            avg_losses = manual_cv["avg_losses"]
            best_idx = int(manual_cv["best_idx"])

        if len(lmdas) == 0:
            raise RuntimeError("group lasso CV produced an empty lambda path.")

        best_lmda = float(lmdas[best_idx])
        best_score = float(avg_losses[best_idx])

        cv_tune_time_sec = time.time() - cv_start

        refit_start = time.time()
        best_fit = self._fit_gl(
            lmda=best_lmda,
            outcome_intercepts=outcome_intercepts,
            alpha=alpha,
            **cv_kwargs,
        )
        full_retrain_time_sec = time.time() - refit_start

        cv_results = pd.DataFrame(
            {
                "lambda": lmdas,
                "mean_score": avg_losses,
            }
        )
        cv_results["std_score"] = np.nanstd(losses, axis=0, ddof=0)
        counts = np.sum(np.isfinite(losses), axis=0)
        fold_std = np.nanstd(losses, axis=0, ddof=1)
        cv_results["se_score"] = np.divide(
            fold_std,
            np.sqrt(counts),
            out=np.zeros_like(fold_std, dtype=np.float64),
            where=counts > 1,
        )
        cv_results = cv_results.sort_values(
            ["mean_score", "lambda"],
            ascending=[True, False],
        ).reset_index(drop=True)

        out = dict(best_fit)
        out.update(
            {
                "best_lambda": best_lmda,
                "lambda_best": best_lmda,
                "best_cv_loss": best_score,
                "best_cv_score": best_score,
                "best_idx": best_idx,
                "lambda_path": lmdas.copy(),
                "avg_cv_losses": avg_losses.copy(),
                "fold_cv_losses": losses.copy(),
                "cv_results": cv_results,
                "n_cv_candidates": int(len(lmdas)),
                "n_lambda_paths": 1,
                "n_lambdas_per_path": int(len(lmdas)),
                "n_cv_folds": int(n_folds),
                "cv_tune_time_sec": cv_tune_time_sec,
                "full_retrain_time_sec": full_retrain_time_sec,
                "total_fit_time_sec": cv_tune_time_sec + full_retrain_time_sec,
            }
        )

        return out

    def _fit_dirty(
        self,
        lambda_b,
        lambda_s,
        B0=None,
        S0=None,
        intercepts0=None,
        tol=1e-5,
        max_iter=500,
        step_size=None,
        postprocess=True,
    ):
        """
        Fit the dirty model for multiresponse regression or binary classification.

        Parameters
        ----------
        lambda_b : float
            Regularization parameter for the shared component B.
            Penalizes the rowwise infinity norm of B.

        lambda_s : float
            Regularization parameter for the response-specific component S.
            Penalizes the entrywise l1 norm of S.

        B0 : array-like of shape (p, d), optional
            Initial value for B. If None, initialized to zeros.

        S0 : array-like of shape (p, d), optional
            Initial value for S. If None, initialized to zeros.

        tol : float, default=1e-5
            Convergence tolerance based on relative objective decrease.

        max_iter : int, default=500
            Maximum number of iterations.

        step_size : float, optional
            Proximal-gradient step size used only when loss="logistic".
            If None, a conservative step size is chosen automatically.

        postprocess : bool, default=True
            If True, apply Algorithm 1's final decomposition step after the
            coordinate-descent solution has converged.

        Returns
        -------
        result : dict
            Dictionary containing:

            B : ndarray of shape (p, d)
                Estimated shared row-sparse coefficient matrix.

            S : ndarray of shape (p, d)
                Estimated response-specific sparse coefficient matrix.

            Beta : ndarray of shape (p, d)
                Total estimated coefficient matrix, equal to B + S.

            intercepts : ndarray of shape (d,)
                Zero intercepts. Intercepts are not estimated in this function.

            objective_history : list of float
                Objective values across iterations.

            n_iter : int
                Number of completed iterations.

            converged : bool
                Whether the relative objective change fell below tol.

            loss : {"squared", "logistic"}
                Loss function used.

            lambda_b : float
                Regularization parameter used for B.

            lambda_s : float
                Regularization parameter used for S.
        """

        B = np.zeros((self.p, self.d), dtype=float) if B0 is None else np.asarray(B0, dtype=float).copy()
        S = np.zeros((self.p, self.d), dtype=float) if S0 is None else np.asarray(S0, dtype=float).copy()

        obj_history = []
        if intercepts0 is not None:
            intercepts = np.asarray(intercepts0, dtype=float).ravel().copy()
        elif self.intercept:
            if self.loss == "logistic":
                intercepts = logit_probability(np.mean(self.Y, axis=0))
            else:
                intercepts = np.mean(self.Y, axis=0)
        else:
            intercepts = np.zeros(self.d, dtype=float)

        prev_obj = dirty_model_objective(
            self.X,
            self.Y,
            B,
            S,
            lambda_b,
            lambda_s,
            loss=self.loss,
            intercepts=intercepts if self.intercept else None,
        )
        obj_history.append(prev_obj)
        converged = False

        if self.loss == "squared":
            col_norm_sq = np.sum(self.X * self.X, axis=0)

            for it in range(max_iter):
                Y_work = self.Y - intercepts.reshape(1, -1) if self.intercept else self.Y
                R = Y_work - self.X @ (B + S)

                for j in range(self.p):
                    djj = col_norm_sq[j]

                    if djj <= 0:
                        S[j, :] = 0.0
                        continue

                    old = S[j, :].copy()
                    alpha = old + (self.X[:, j] @ R) / djj
                    new = soft_threshold(alpha, lambda_s / djj)
                    delta = old - new
                    if np.any(delta):
                        R += self.X[:, [j]] @ delta.reshape(1, -1)
                    S[j, :] = new

                for j in range(self.p):
                    djj = col_norm_sq[j]

                    if djj <= 0:
                        B[j, :] = 0.0
                        continue

                    old = B[j, :].copy()
                    alpha = old + (self.X[:, j] @ R) / djj
                    new = prox_linf_row_paper(alpha, lambda_b / djj)
                    delta = old - new
                    if np.any(delta):
                        R += self.X[:, [j]] @ delta.reshape(1, -1)
                    B[j, :] = new

                if self.intercept:
                    intercepts = np.mean(self.Y - self.X @ (B + S), axis=0)

                obj = dirty_model_objective(
                    self.X,
                    self.Y,
                    B,
                    S,
                    lambda_b,
                    lambda_s,
                    loss=self.loss,
                    intercepts=intercepts if self.intercept else None,
                )
                obj_history.append(obj)

                rel_change = abs(prev_obj - obj) / max(1.0, abs(prev_obj))

                if rel_change < tol:
                    converged = True
                    break

                prev_obj = obj

        else:
            if step_size is None:
                lipschitz = 0.25 * (np.linalg.norm(self.X, ord=2) ** 2)
                if self.intercept:
                    lipschitz += 0.25 * self.n
                step_size = 1.0 / max(2.0 * lipschitz, 1e-12)

            for it in range(max_iter):
                Eta = self.X @ (B + S)
                if self.intercept:
                    Eta = Eta + intercepts.reshape(1, -1)
                P = sigmoid(Eta)
                G = self.X.T @ (P - self.Y)
                if self.intercept:
                    intercepts = intercepts - step_size * np.sum(P - self.Y, axis=0)

                S = soft_threshold(S - step_size * G, step_size * lambda_s)

                for j in range(self.p):
                    B[j, :] = prox_linf_row_paper(
                        B[j, :] - step_size * G[j, :],
                        step_size * lambda_b,
                    )

                obj = dirty_model_objective(
                    self.X,
                    self.Y,
                    B,
                    S,
                    lambda_b,
                    lambda_s,
                    loss=self.loss,
                    intercepts=intercepts if self.intercept else None,
                )
                obj_history.append(obj)

                rel_change = abs(prev_obj - obj) / max(1.0, abs(prev_obj))

                if rel_change < tol:
                    converged = True
                    break

                prev_obj = obj

        Beta = B + S
        if postprocess:
            active_rows = np.max(np.abs(B), axis=1) > 0
            B[active_rows, :] = Beta[active_rows, :]
            S[active_rows, :] = 0.0

        return {
            "B": B,
            "S": S,
            "Beta": Beta,
            "betas_total": Beta.T,
            "betas_shared": B.T,
            "betas_specific": S.T,
            "intercepts": intercepts,
            "objective_history": obj_history,
            "n_iter": len(obj_history) - 1,
            "converged": converged,
            "loss": self.loss,
        }

    def _cv_fit_dirty(
        self,
        lambda_b_grid=None,
        lambda_s_grid=None,
        n_folds=3,
        shuffle=True,
        random_state=42,
        n_lambda_b=2,
        n_lambda_s=2,
        lambda_ratio_min=1e-2,
        n_jobs=1,
        warm_starts=True,
        **fit_kwargs,
    ):
        """
        Cross-validated wrapper for self._fit_dirty().
        
        Parameters
        ----------
        lambda_b_grid : array-like, optional
            Candidate values for the shared-component regularization parameter.
            If None, a decreasing geometric grid is generated automatically.

        lambda_s_grid : array-like, optional
            Candidate values for the response-specific regularization parameter.
            If None, a decreasing geometric grid is generated automatically.

        n_folds : int, default=3
            Number of cross-validation folds.

        shuffle : bool, default=True
            Whether to shuffle samples before splitting into folds.

        random_state : int, default=42
            Random seed used by KFold when shuffle=True.

        n_lambda_b : int, default=2
            Number of automatically generated lambda_b values.

        n_lambda_s : int, default=2
            Number of automatically generated lambda_s values.

        lambda_ratio_min : float, default=1e-2
            Ratio between the smallest and largest automatically generated
            lambda value.

        n_jobs : int, default=1
            Number of parallel jobs across folds. Use -1 for all cores.

        warm_starts : bool, default=True
            If True, each fold reuses its previous B and S solution as the
            initialization for the next lambda pair.

        **fit_kwargs
            Additional keyword arguments passed to self._fit_dirty().

        Returns
        -------
        out : dict
            Dictionary containing the best fitted model, selected tuning
            parameters, cross-validation results, and coefficient matrices.
        """

        cv_start = time.time()
        fit_kwargs = dict(fit_kwargs)
        fit_kwargs.pop("postprocess", None)

        if self.loss == "squared":
            score_mat = self.X.T @ self.Y

        else:
            score_mat = self.X.T @ (self.Y - 0.5)

        if lambda_s_grid is None:
            lam_s_max = float(np.max(np.abs(score_mat)))

            if lam_s_max <= 0:
                lam_s_max = 1.0

            lambda_s_grid = np.geomspace(
                lam_s_max,
                lam_s_max * lambda_ratio_min,
                num=n_lambda_s,
            )

        if lambda_b_grid is None:
            lam_b_max = float(np.max(np.sum(np.abs(score_mat), axis=1)))

            if lam_b_max <= 0:
                lam_b_max = 1.0

            lambda_b_grid = np.geomspace(
                lam_b_max,
                lam_b_max * lambda_ratio_min,
                num=n_lambda_b,
            )

        lambda_b_grid = np.sort(np.asarray(lambda_b_grid, dtype=float))[::-1]
        lambda_s_grid = np.sort(np.asarray(lambda_s_grid, dtype=float))[::-1]

        grid_pairs = []
        for index, lambda_b in enumerate(lambda_b_grid):
            lambda_s_path = (
                lambda_s_grid if index % 2 == 0 else lambda_s_grid[::-1]
            )
            grid_pairs.extend(
                (float(lambda_b), float(lambda_s))
                for lambda_s in lambda_s_path
            )

        kf = KFold(
            n_splits=n_folds,
            shuffle=shuffle,
            random_state=random_state if shuffle else None,
        )
        splits = list(kf.split(self.X))

        def fit_and_score_one_fold(tr_idx, va_idx, lambda_b, lambda_s, B0, S0, I0):
            X_tr, X_va = self.X[tr_idx], self.X[va_idx]
            Y_tr, Y_va = self.Y[tr_idx], self.Y[va_idx]

            fit_res = type(self)(
                X_tr, Y_tr, method="dirty", loss=self.loss, intercept=self.intercept
            ).fit(
                lambda_b=lambda_b,
                lambda_s=lambda_s,
                B0=B0,
                S0=S0,
                intercepts0=I0,
                postprocess=False,
                **fit_kwargs,
            )
            if not fit_res["converged"]:
                raise RuntimeError(
                    "Dirty fit did not converge for "
                    f"lambda_b={lambda_b:g}, lambda_s={lambda_s:g} "
                    f"after {fit_res['n_iter']} iterations"
                )

            Yhat_va = predict_multiresponse(fit_res, X_va, loss=self.loss)
            score = score_predictions(Y_va, Yhat_va, loss=self.loss)["main_score"]

            return {
                "score": score,
                "B0": np.asarray(fit_res["B"], dtype=float).copy(),
                "S0": np.asarray(fit_res["S"], dtype=float).copy(),
                "I0": np.asarray(fit_res["intercepts"], dtype=float).copy(),
            }

        rows = []

        fold_states = [
            {"B0": None, "S0": None, "I0": None} for _ in range(n_folds)
        ]

        for lambda_b, lambda_s in grid_pairs:
            if n_jobs == 1:
                fold_out = []

                for fold_idx, (tr_idx, va_idx) in enumerate(splits):
                    B0 = fold_states[fold_idx]["B0"]
                    S0 = fold_states[fold_idx]["S0"]
                    I0 = fold_states[fold_idx]["I0"]

                    res_fold = fit_and_score_one_fold(
                        tr_idx,
                        va_idx,
                        lambda_b,
                        lambda_s,
                        B0,
                        S0,
                        I0,
                    )

                    fold_out.append(res_fold)

            else:
                fold_out = Parallel(n_jobs=n_jobs, backend="loky")(
                    delayed(fit_and_score_one_fold)(
                        tr_idx,
                        va_idx,
                        lambda_b,
                        lambda_s,
                        fold_states[fold_idx]["B0"],
                        fold_states[fold_idx]["S0"],
                        fold_states[fold_idx]["I0"],
                    )
                    for fold_idx, (tr_idx, va_idx) in enumerate(splits)
                )

            fold_scores = [fold["score"] for fold in fold_out]

            if warm_starts:
                for fold_idx, fold in enumerate(fold_out):
                    fold_states[fold_idx]["B0"] = fold["B0"]
                    fold_states[fold_idx]["S0"] = fold["S0"]
                    fold_states[fold_idx]["I0"] = fold["I0"]

            mean_score = float(np.mean(fold_scores))
            std_score = float(np.std(fold_scores, ddof=0))

            rows.append(
                {
                    "lambda_b": float(lambda_b),
                    "lambda_s": float(lambda_s),
                    "mean_score": mean_score,
                    "std_score": std_score,
                    "fold_scores": fold_scores,
                }
            )

        cv_results = (
            pd.DataFrame(rows)
            .sort_values(
                ["mean_score", "std_score", "lambda_b", "lambda_s"],
                ascending=[True, True, False, False],
            )
            .reset_index(drop=True)
        )

        best_lambda_b = float(cv_results.loc[0, "lambda_b"])
        best_lambda_s = float(cv_results.loc[0, "lambda_s"])
        best_cv_score = float(cv_results.loc[0, "mean_score"])

        cv_tune_time_sec = time.time() - cv_start

        refit_start = time.time()
        best_fit = self._fit_dirty(
            lambda_b=best_lambda_b,
            lambda_s=best_lambda_s,
            postprocess=True,
            **fit_kwargs,
        )
        if not best_fit["converged"]:
            raise RuntimeError(
                "Final Dirty fit did not converge for "
                f"lambda_b={best_lambda_b:g}, lambda_s={best_lambda_s:g} "
                f"after {best_fit['n_iter']} iterations"
            )
        full_retrain_time_sec = time.time() - refit_start

        out = dict(best_fit)
        out.update(
            {
                "lambda_b_best": best_lambda_b,
                "lambda_s_best": best_lambda_s,
                "best_cv_score": best_cv_score,
                "cv_results": cv_results,
                "n_cv_candidates": int(len(grid_pairs)),
                "n_lambda_b_values": int(len(lambda_b_grid)),
                "n_lambda_s_values": int(len(lambda_s_grid)),
                "n_lambda_paths": np.nan,
                "n_lambdas_per_path": np.nan,
                "n_cv_folds": int(n_folds),
                "fit_res": best_fit,
                "cv_tune_time_sec": cv_tune_time_sec,
                "full_retrain_time_sec": full_retrain_time_sec,
                "total_fit_time_sec": cv_tune_time_sec + full_retrain_time_sec,
            }
        )

        return out
