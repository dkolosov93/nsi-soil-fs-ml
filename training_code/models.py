"""Regressors and their hyper-parameter search spaces."""
from __future__ import annotations

from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from training_code import config as C
from training_code.nn_models import TorchRegressor


def get_estimator(name: str, seed: int, n_jobs: int = 1, dl_overrides: dict | None = None):
    """Return (estimator, param_distributions); None as the second item means no inner tuning."""
    if name == "ridge":
        return Ridge(), {"alpha": loguniform(1e-3, 1e3)}
    if name == "knn":
        return KNeighborsRegressor(), {"n_neighbors": randint(3, 51),
                                       "weights": ["uniform", "distance"], "p": [1, 2]}
    if name == "svr":
        return SVR(kernel="rbf", cache_size=1000), {"C": loguniform(1e-1, 1e3),
                                                    "gamma": loguniform(1e-4, 1.0),
                                                    "epsilon": loguniform(1e-3, 0.5)}
    if name == "dt":
        return DecisionTreeRegressor(random_state=seed), {
            "max_depth": [3, 4, 5, 6, 8, 10, 12, 15, None], "min_samples_leaf": randint(1, 51),
            "min_samples_split": randint(2, 41), "max_features": [None, "sqrt", 0.5]}
    if name == "rf":
        return RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=n_jobs), {
            "max_features": [0.2, 0.33, 0.5, 0.75, 1.0], "min_samples_leaf": [1, 2, 3, 5, 10],
            "max_depth": [None, 10, 20, 30]}
    if name == "xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(tree_method="hist", random_state=seed, n_jobs=n_jobs, verbosity=0), {
            "n_estimators": randint(200, 1201), "learning_rate": loguniform(0.01, 0.3),
            "max_depth": randint(2, 9), "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.6, 0.4), "min_child_weight": loguniform(1, 20),
            "reg_lambda": loguniform(1e-3, 10), "reg_alpha": loguniform(1e-4, 1)}
    if name == "lgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(random_state=seed, n_jobs=n_jobs, verbose=-1), {
            "n_estimators": randint(200, 1201), "learning_rate": loguniform(0.01, 0.3),
            "num_leaves": randint(8, 128), "min_child_samples": randint(5, 60),
            "subsample": uniform(0.6, 0.4), "subsample_freq": [1],
            "colsample_bytree": uniform(0.6, 0.4), "reg_lambda": loguniform(1e-3, 10)}
    if name in C.DL_MODELS:
        kw = dict(C.DL)
        kw.update(dl_overrides or {})
        est = TorchRegressor(arch=name, hidden=64, dropout=kw["dropout"], lr=kw["lr"],
                             weight_decay=kw["weight_decay"], batch_size=kw["batch_size"],
                             max_epochs=kw["max_epochs"], patience=kw["patience"],
                             val_frac=kw["val_frac"], seed=seed,
                             n_threads=1 if n_jobs == 1 else None)
        space = None
        if C.DL_TUNE:
            space = {"lr": [3e-4, 1e-3, 3e-3], "dropout": [0.0, 0.1, 0.2, 0.3],
                     "hidden": [32, 64, 128], "weight_decay": [0.0, 1e-5, 1e-4]}
        return est, space
    raise ValueError(f"unknown model {name}")

