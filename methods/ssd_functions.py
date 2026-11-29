import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import adelie as ad

from joblib import Parallel, delayed
from .helper_functions import (
    ensure_2d_response,
    build_joint_problem,
    constant_intercepts_for_loss,
    joint_beta_to_blocks,
    joint_penalty_vector,
)


class SSD:
    """Adelie-backed SSD.

    Normalize X/Y and cache their dimensions at construction. ``fit`` takes
    c and lmda; ``cv_fit`` takes c_grid and cross-validation settings.
    ``intercept`` fits a global intercept; ``outcome_intercepts`` fits separate
    unpenalized response intercepts. Both default to False.
    """

    def __init__(
        self, X, Y, loss="squared", intercept=False,
        outcome_intercepts=False, matrix_format="auto",
    ):
        if loss not in ("squared", "logistic"):
            raise ValueError("loss must be 'squared' or 'logistic'.")
        self.X = (X.astype(np.float64, copy=False) if sp.issparse(X)
                  else np.asarray(X, dtype=np.float64))
        self.Y = ensure_2d_response(Y)
        self.n, self.p = self.X.shape
        self.d = self.Y.shape[1]
        self.loss = loss
        self.intercept = bool(intercept)
        self.outcome_intercepts = bool(outcome_intercepts)
        self.matrix_format = matrix_format

    def fit(
        self,
        c,
        lmda,
        return_path=False,
        **grpnet_kwargs,
    ):
        """
        Fit SSD using the joint weighted-group-lasso formulation.

        Parameters
        ----------
        c : float
            Relative penalty weight for the specific component.

        lmda : float or array-like
            Group-lasso regularization parameter or decreasing regularization
            path. When a path is supplied, Adelie warm-starts successive fits.

        return_path : bool, default=False
            If True, include coefficients for the full regularization path under
            ``betas_*_path``. The usual ``betas_*`` entries always correspond to
            the final regularization value for backward compatibility.

        **grpnet_kwargs
            Additional keyword arguments passed to ad.solver.grpnet().
        """
        prob = build_joint_problem(
            self.X,
            self.Y,
            n=self.n, p=self.p, d=self.d,
            loss=self.loss,
            outcome_intercepts=self.outcome_intercepts,
            matrix_format=self.matrix_format,
        )

        penalty = joint_penalty_vector(
            self.p,
            self.d,
            c,
            outcome_intercepts=self.outcome_intercepts,
        )
        solver_intercept = bool(self.intercept and not self.outcome_intercepts)
        coefficient_offset = self.d if self.outcome_intercepts else 0

        lmda_path = np.asarray(lmda, dtype=np.float64).ravel()
        if lmda_path.size == 0:
            raise ValueError("lmda must contain at least one value.")

        grpnet_kwargs.setdefault("tol", 1e-7)
        grpnet_kwargs.setdefault("max_iters", 100000)
        grpnet_kwargs.setdefault("n_threads", 1)
        state = ad.solver.grpnet(
            X=prob["Z_joint"],
            glm=prob["glm"],
            groups=prob["groups"],
            penalty=penalty,
            lmda_path=lmda_path,
            alpha=1.0,
            intercept=solver_intercept,
            progress_bar=False,
            early_exit=False,
            **grpnet_kwargs,
        )

        beta_path = np.asarray(state.betas.toarray(), dtype=np.float64)
        empty_beta_path = beta_path.size == 0
        if empty_beta_path:
            beta_path = np.zeros(
                (
                    lmda_path.size,
                    coefficient_offset + 2 * self.p * self.d,
                ),
                dtype=np.float64,
            )
        elif beta_path.ndim == 1:
            beta_path = beta_path.reshape(1, -1)
        beta = beta_path[-1].ravel()

        if empty_beta_path and (self.outcome_intercepts or solver_intercept):
            intercepts = constant_intercepts_for_loss(
                self.Y,
                loss=self.loss,
            )
        elif self.outcome_intercepts:
            intercepts = beta[:self.d].copy()
        elif solver_intercept:
            intercepts = np.asarray(state.intercepts, dtype=np.float64).ravel()
        else:
            intercepts = np.zeros(self.d, dtype=np.float64)

        B, S = joint_beta_to_blocks(
            beta,
            self.p,
            self.d,
            offset=coefficient_offset,
        )
        Beta = B + S

        out = {
            "betas_shared": B.T,
            "betas_specific": S.T,
            "betas_total": Beta.T,
            "intercepts": intercepts,
            "used_sparse": prob["used_sparse"],
            "matrix_format": "sparse" if prob["used_sparse"] else "dense",
            "loss": self.loss,
            "empty_beta_path": bool(empty_beta_path),
        }

        if return_path:
            coefficient_path = beta_path[:, coefficient_offset:]
            shared_path = coefficient_path[:, : self.p * self.d].reshape((-1, self.p, self.d), order="C")
            specific_path = coefficient_path[:, self.p * self.d :].reshape((-1, self.p, self.d), order="C")
            out.update(
                {
                    "lambda_path": lmda_path.copy(),
                    "betas_shared_path": np.transpose(shared_path, (0, 2, 1)),
                    "betas_specific_path": np.transpose(specific_path, (0, 2, 1)),
                    "betas_total_path": np.transpose(
                        shared_path + specific_path,
                        (0, 2, 1),
                    ),
                }
            )

        return out

    def cv_fit(
        self,
        c_grid,
        seed=1,
        n_folds=3,
        n_jobs=1,
        parallel_backend="threading",
        **grpnet_kwargs,
    ):
        """
        Cross-validated wrapper for self.fit().

        For each c, this function runs Adelie cross-validation on the joint
        weighted-group-lasso formulation. It then refits SSD on the full data using
        the selected c and lambda.

        Parameters
        ----------
        c_grid : array-like of shape (m,)
            Candidate relative penalty weights for the specific component.

        seed : int, default=1
            Random seed used by Adelie cross-validation.

        n_folds : int, default=3
            Number of cross-validation folds.

        n_jobs : int, default=1
            Number of parallel jobs for the outer grid over c. The default keeps
            the previous serial behavior.

        parallel_backend : {'threading'}, default='threading'
            Joblib backend used when n_jobs != 1. Threading shares the expanded
            SSD design matrix across c values and avoids copying the large Adelie
            problem object between processes.

        **grpnet_kwargs
            Additional keyword arguments passed to Adelie cv_grpnet() and self.fit().
        """
        c_grid = np.asarray(c_grid, dtype=np.float64).ravel()
        grpnet_kwargs.setdefault("lmda_path_size", 100)
        grpnet_kwargs.setdefault("min_ratio", 1e-5)
        grpnet_kwargs.setdefault("tol", 1e-7)
        grpnet_kwargs.setdefault("max_iters", 100000)
        grpnet_kwargs.setdefault("n_threads", 1)

        prob = build_joint_problem(
            self.X,
            self.Y,
            n=self.n, p=self.p, d=self.d,
            loss=self.loss,
            outcome_intercepts=self.outcome_intercepts,
            matrix_format=self.matrix_format,
        )

        solver_intercept = bool(self.intercept and not self.outcome_intercepts)

        best_score = np.inf
        best_c = None
        best_lmda = None

        cv_start = time.time()

        n_jobs = int(n_jobs)
        if n_jobs != 1 and parallel_backend != "threading":
            raise ValueError("SSD.cv_fit parallel c-grid search currently supports threading only.")

        def cv_one_c(c):
            try:
                penalty = joint_penalty_vector(
                    self.p,
                    self.d,
                    c,
                    outcome_intercepts=self.outcome_intercepts,
                )
                cv_fit = ad.cv.cv_grpnet(
                    X=prob["Z_joint"],
                    glm=prob["glm"],
                    n_folds=n_folds,
                    seed=seed,
                    intercept=solver_intercept,
                    groups=prob["groups"],
                    penalty=penalty,
                    alpha=1.0,
                    progress_bar=False,
                    early_exit=False,
                    **grpnet_kwargs,
                )

                best_idx = int(cv_fit.best_idx)
                lmda = float(cv_fit.lmdas[best_idx])
                mean_score = float(cv_fit.avg_losses[best_idx])

                se_score = (
                    float(
                        np.std(cv_fit.losses[:, best_idx], ddof=1)
                        / np.sqrt(cv_fit.losses.shape[0])
                    )
                    if cv_fit.losses.shape[0] > 1
                    else 0.0
                )

                return {
                    "c": float(c),
                    "status": "ok",
                    "error": "",
                    "best_lambda": lmda,
                    "best_lam_shared": lmda,
                    "best_lam_specific": float(c) * lmda,
                    "best_cv_loss": mean_score,
                    "se_at_best_lambda": se_score,
                    "best_idx": best_idx,
                    "lambda_path": np.asarray(cv_fit.lmdas, dtype=np.float64).copy(),
                    "avg_cv_losses": np.asarray(cv_fit.avg_losses, dtype=np.float64).copy(),
                    "fold_cv_losses": np.asarray(cv_fit.losses, dtype=np.float64).copy(),
                }
            except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                return {
                    "c": float(c),
                    "status": "error",
                    "error": repr(exc),
                    "best_lambda": np.nan,
                    "best_lam_shared": np.nan,
                    "best_lam_specific": np.nan,
                    "best_cv_loss": np.inf,
                    "se_at_best_lambda": np.nan,
                    "best_idx": -1,
                    "lambda_path": np.array([], dtype=np.float64),
                    "avg_cv_losses": np.array([], dtype=np.float64),
                    "fold_cv_losses": np.array([], dtype=np.float64),
                }

        if n_jobs == 1:
            raw_results = [cv_one_c(float(c)) for c in c_grid]
        else:
            raw_results = Parallel(n_jobs=n_jobs, backend=parallel_backend)(
                delayed(cv_one_c)(float(c)) for c in c_grid
            )

        for result in raw_results:
            if result["best_cv_loss"] < best_score:
                best_score = result["best_cv_loss"]
                best_c = result["c"]
                best_lmda = result["best_lambda"]

        if best_c is None:
            raise RuntimeError("SSD cross-validation did not evaluate any c values.")

        cv_tune_time_sec = time.time() - cv_start

        refit_start = time.time()
        best_fit = self.fit(
            c=best_c,
            lmda=best_lmda,
            **grpnet_kwargs,
        )
        full_retrain_time_sec = time.time() - refit_start

        cv_results = (
            pd.DataFrame(raw_results)
            .sort_values(["best_cv_loss", "c"], ascending=[True, True])
            .reset_index(drop=True)
        )
        n_lambdas_by_c = [
            len(np.asarray(path, dtype=np.float64))
            for path in cv_results["lambda_path"]
        ]
        n_cv_candidates = int(np.sum(n_lambdas_by_c))

        out = dict(best_fit)
        out.update(
            {
                "best_c": float(best_c),
                "best_lambda": float(best_lmda),
                "best_lam_shared": float(best_lmda),
                "best_lam_specific": float(best_c) * float(best_lmda),
                "best_cv_loss": float(best_score),
                "loss": self.loss,
                "cv_results": cv_results,
                "n_cv_candidates": n_cv_candidates,
                "n_c_values": int(len(c_grid)),
                "n_lambda_paths": int(len(c_grid)),
                "n_lambdas_per_path": float(np.mean(n_lambdas_by_c)),
                "n_cv_folds": int(n_folds),
                "cv_tune_time_sec": cv_tune_time_sec,
                "full_retrain_time_sec": full_retrain_time_sec,
                "total_fit_time_sec": cv_tune_time_sec + full_retrain_time_sec,
            }
        )

        return out
