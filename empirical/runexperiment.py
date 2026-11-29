import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from methods.baseline_functions import BASELINES
from ssd_functions import cv_fit_ssd
from methods.helper_functions import (
    predict_multiresponse,
    score_predictions,
    selected_params,
)


class RunExperiment:
    def __init__(
        self,
        X,
        Y,
        test_size,
        c_grid,
        dirty_cv_kwargs,
        pooled_cv_kwargs,
        group_cv_kwargs,
        separate_cv_kwargs,
        ssd_cv_kwargs,
    ):
        self.X = np.asarray(X, dtype=float)
        self.Y = np.asarray(Y, dtype=float)
        if self.Y.ndim != 2:
            raise ValueError("Y must be a two-dimensional response matrix")
        self.test_size = test_size
        self.c_grid = np.asarray(c_grid, dtype=float)
        self.dirty_cv_kwargs = dict(dirty_cv_kwargs)
        self.pooled_cv_kwargs = dict(pooled_cv_kwargs)
        self.group_cv_kwargs = dict(group_cv_kwargs)
        self.separate_cv_kwargs = dict(separate_cv_kwargs)
        self.ssd_cv_kwargs = dict(ssd_cv_kwargs)

    def _prepare_split(self, train_idx, test_idx):
        X_train = self.X[train_idx]
        X_test = self.X[test_idx]
        Y_train = self.Y[train_idx]
        Y_test = self.Y[test_idx]

        imputer = SimpleImputer(strategy="median")
        X_train = imputer.fit_transform(X_train)
        X_test = imputer.transform(X_test)
        x_scaler = StandardScaler()
        X_train = x_scaler.fit_transform(X_train)
        X_test = x_scaler.transform(X_test)
        y_scaler = StandardScaler()
        Y_train_model = y_scaler.fit_transform(Y_train)
        Y_test_model = y_scaler.transform(Y_test)

        return {
            "X_train": X_train,
            "X_test": X_test,
            "Y_test": Y_test,
            "Y_train_model": Y_train_model,
            "Y_test_model": Y_test_model,
            "y_scaler": y_scaler,
        }

    def _fit_model(self, model_name, X_train, Y_train, seed):
        if model_name == "ssd":
            options = dict(self.ssd_cv_kwargs)
            options["seed"] = seed
            return cv_fit_ssd(
                X_train,
                Y_train,
                c_grid=self.c_grid,
                loss="squared",
                intercept=False,
                outcome_intercepts=False,
                progress_bar=False,
                **options,
            )

        baselines = {
            "dirty": ("dirty", self.dirty_cv_kwargs),
            "pooled_lasso": ("pl", self.pooled_cv_kwargs),
            "group_lasso": ("gl", self.group_cv_kwargs),
            "separate_lassos": ("sl", self.separate_cv_kwargs),
        }
        method, configured_options = baselines[model_name]
        options = dict(configured_options)
        if model_name == "group_lasso":
            options["seed"] = seed
        else:
            options["random_state"] = seed
            options["n_jobs"] = 1
        model = BASELINES(X_train, Y_train, method=method, loss="squared", intercept=False)
        return model.cv_fit(**options)

    def _coefficient_summary(self, fit):
        out = {}
        for label, key in (
            ("selected", "betas_total"),
            ("shared", "betas_shared"),
            ("specific", "betas_specific"),
        ):
            active = np.abs(np.asarray(fit[key], dtype=float)) > 1e-10
            out[f"n_{label}_coefficients"] = int(np.sum(active))
            out[f"n_{label}_features"] = int(np.sum(np.any(active, axis=0)))
        return out

    def _score_model(
        self,
        model_name,
        fit,
        X_test,
        Y_test,
        Y_test_model,
        y_scaler,
        trial_idx,
        seed,
        fit_time_sec,
        n_train,
        n_test,
    ):
        pred_model = predict_multiresponse(
            fit,
            X_test,
            loss="squared",
        )
        pred = y_scaler.inverse_transform(pred_model)
        scores = score_predictions(Y_test, pred, loss="squared")
        scaled_scores = score_predictions(Y_test_model, pred_model, loss="squared")
        scores.update({f"standardized_{key}": value for key, value in scaled_scores.items()})

        scores.update(selected_params(model_name, fit))
        scores.update(self._coefficient_summary(fit))
        scores.update(
            {
                "trial": trial_idx,
                "seed": seed,
                "model": model_name,
                "status": "ok",
                "fit_time_sec": fit_time_sec,
                "cv_tune_time_sec": fit.get("cv_tune_time_sec", np.nan),
                "full_retrain_time_sec": fit.get("full_retrain_time_sec", np.nan),
                "reported_total_fit_time_sec": fit.get("total_fit_time_sec", np.nan),
                "n_train": n_train,
                "n_test": n_test,
            }
        )

        return scores

