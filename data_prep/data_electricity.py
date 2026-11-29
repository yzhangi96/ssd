"""Load and prep Electricity data."""

from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .data_prep_helpers import download_file


URL = ("https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/"
       "master/electricity/electricity.txt.gz")
N_TRAIN, N_TEST, N_COMPONENTS = 3000, 500, 50


def load_electricity(data_dir, force_download=False):
    path = download_file(URL, Path(data_dir) / "electricity.txt.gz", force=force_download)
    return np.loadtxt(path, delimiter=",")


def train_test_split_points(n_timepoints):
    """Return where each trial's training window ends and test window begins."""
    original_splits = np.linspace(N_TRAIN, n_timepoints - 1 - N_TEST, num=100, dtype=np.int64)
    additional_splits = np.r_[
        (original_splits[:-1] + original_splits[1:]) // 2, original_splits[-1] - 1
    ]
    return np.concatenate((original_splits, additional_splits))


def prepare_electricity_split(series, trial):
    """Predict the next hour with PCA'ed covariates on the training window."""
    split_point = train_test_split_points(len(series))[trial]
    train = np.arange(split_point - N_TRAIN, split_point)
    test = np.arange(split_point, split_point + N_TEST)
    x, y = series[:-1], series[1:]
    x_scaler = StandardScaler()
    x_train = x_scaler.fit_transform(x[train])
    x_test = x_scaler.transform(x[test])
    pca = PCA(n_components=N_COMPONENTS, svd_solver="randomized", random_state=1)
    y_scaler = StandardScaler()
    return {
        "train_idx": train,
        "test_idx": test,
        "X_train": pca.fit_transform(x_train),
        "X_test": pca.transform(x_test),
        "Y_train_model": y_scaler.fit_transform(y[train]),
        "Y_test_model": y_scaler.transform(y[test]),
        "Y_test": y[test],
        "y_scaler": y_scaler,
    }
