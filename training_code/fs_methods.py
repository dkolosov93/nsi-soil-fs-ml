"""Feature selection (rankings) and feature extraction (PCA, autoencoder).

Every method is fitted on the outer training fold only. Selectors return a full ranking of the
candidate features, so any budget k is simply the top k.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFE, mutual_info_regression
from sklearn.linear_model import lasso_path

from training_code import config as C

SELECTORS = {"none", "pcc", "mi", "relieff", "mrmr", "lasso", "rfe"}


def rank_pcc(X, y, **_):
    Xc = X - X.mean(0)
    yc = y - y.mean()
    r = (Xc * yc[:, None]).sum(0) / (np.sqrt((Xc ** 2).sum(0) * (yc ** 2).sum()) + 1e-12)
    s = np.abs(r)
    return np.argsort(-s, kind="stable"), s


def rank_mi(X, y, seed=0, **_):
    s = mutual_info_regression(X, y, n_neighbors=C.MI_NEIGHBOURS, random_state=seed)
    return np.argsort(-s, kind="stable"), s


def rrelieff_scores(X, y, n_neighbors=10, seed=0, chunk=512):
    """RReliefF (Robnik-Sikonja and Kononenko, 2003) for a continuous target.

    k nearest neighbours with equal weights; every training instance is used as a reference (m = n).
    """
    n, d = X.shape
    span = X.max(0) - X.min(0)
    Xr = (X - X.min(0)) / np.where(span > 0, span, 1.0)
    yr = (y - y.min()) / max(y.max() - y.min(), 1e-12)
    k = min(n_neighbors, n - 1)
    N_dC, N_dA, N_dCdA = 0.0, np.zeros(d), np.zeros(d)
    idx_all = np.arange(n)
    for s in range(0, n, chunk):
        I = idx_all[s:s + chunk]
        D = cdist(Xr[I], Xr, metric="cityblock")
        D[np.arange(len(I)), I] = np.inf
        nn_idx = np.argpartition(D, k, axis=1)[:, :k]            # (c, k)
        dC = np.abs(yr[I][:, None] - yr[nn_idx])                  # (c, k)
        dA = np.abs(Xr[I][:, None, :] - Xr[nn_idx])               # (c, k, d)
        w = 1.0 / k
        N_dC += w * dC.sum()
        N_dA += w * dA.sum(axis=(0, 1))
        N_dCdA += w * (dC[..., None] * dA).sum(axis=(0, 1))
    m = float(n)
    return N_dCdA / N_dC - (N_dA - N_dCdA) / (m - N_dC)


def rank_relieff(X, y, seed=0, **_):
    s = rrelieff_scores(X, y, n_neighbors=C.RELIEFF_NEIGHBOURS, seed=seed)
    return np.argsort(-s, kind="stable"), s


def rank_mrmr(X, y, seed=0, **_):
    """Greedy mRMR with the MID criterion (Peng et al., 2005).

    Relevance I(x_j; y) minus the mean redundancy I(x_j; x_s) over the features already picked,
    with MI from the Kraskov kNN estimator.
    """
    n, d = X.shape
    rel = mutual_info_regression(X, y, n_neighbors=C.MI_NEIGHBOURS, random_state=seed)
    rng = np.random.default_rng(seed)
    sub = rng.choice(n, min(n, C.MRMR_MAX_SAMPLES), replace=False)
    Xs = X[sub]
    R = np.zeros((d, d))
    for j in range(d):
        R[j] = mutual_info_regression(Xs, Xs[:, j], n_neighbors=C.MI_NEIGHBOURS, random_state=seed)
    R = 0.5 * (R + R.T)
    selected = [int(np.argmax(rel))]
    remaining = set(range(d)) - set(selected)
    score_at_pick = [rel[selected[0]]]
    while remaining:
        cand = np.array(sorted(remaining))
        crit = rel[cand] - R[np.ix_(cand, selected)].mean(axis=1)
        best = int(cand[np.argmax(crit)])
        selected.append(best)
        score_at_pick.append(float(crit.max()))
        remaining.discard(best)
    scores = np.empty(d)
    scores[selected] = score_at_pick                 # MID value at the time each feature was picked
    return np.array(selected), scores


def rank_lasso(X, y, **_):
    """Order in which coefficients enter the LASSO regularisation path (largest alpha first)."""
    yc = y - y.mean()
    a_max = np.max(np.abs(X.T @ yc)) / len(yc)       # smallest alpha with all coefficients zero
    grid = np.logspace(np.log10(a_max), np.log10(a_max * 1e-4), 200)
    alphas, coefs, _ = lasso_path(X, yc, alphas=grid)
    nz = np.abs(coefs) > 1e-10
    entry = np.where(nz.any(axis=1), nz.argmax(axis=1), coefs.shape[1])
    final = np.abs(coefs[:, -1])
    order = np.lexsort((-final, entry))
    scores = 1.0 - entry / coefs.shape[1]
    return order, scores


def rank_rfe(X, y, seed=0, n_jobs=1, **_):
    est = RandomForestRegressor(n_estimators=C.RFE_TREES, max_features=0.33, min_samples_leaf=2,
                                random_state=seed, n_jobs=n_jobs)
    rfe = RFE(est, n_features_to_select=1, step=1).fit(X, y)
    order = np.argsort(rfe.ranking_, kind="stable")
    return order, 1.0 / rfe.ranking_


RANKERS = {"pcc": rank_pcc, "mi": rank_mi, "relieff": rank_relieff, "mrmr": rank_mrmr,
           "lasso": rank_lasso, "rfe": rank_rfe}


def fit_selector(method: str, X: np.ndarray, y: np.ndarray, seed: int, n_jobs: int = 1) -> dict:
    d = X.shape[1]
    if method == "none":
        return {"ranking": np.arange(d), "scores": np.ones(d)}
    order, scores = RANKERS[method](X, y, seed=seed, n_jobs=n_jobs)
    return {"ranking": np.asarray(order, int), "scores": np.asarray(scores, float)}


def fit_pca(X: np.ndarray, kmax: int, seed: int):
    return PCA(n_components=min(kmax, X.shape[1]), random_state=seed).fit(X)


def fit_ae(X: np.ndarray, k: int, seed: int, n_threads=None):
    from training_code.nn_models import AutoencoderExtractor
    return AutoencoderExtractor(k=k, hidden=C.AE_HIDDEN, seed=seed, n_threads=n_threads).fit(X)
