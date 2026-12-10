"""Spatial-block and random cross-validation splits, regression metrics and FS stability."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold

Split = tuple[np.ndarray, np.ndarray]


def spatial_blocks(easting: np.ndarray, northing: np.ndarray, size_m: float) -> np.ndarray:
    """Integer id of the size_m x size_m grid cell containing each site."""
    bx = np.floor(np.asarray(easting, float) / size_m).astype(int)
    by = np.floor(np.asarray(northing, float) / size_m).astype(int)
    return bx * 10_000 + by


def groups_to_folds(groups: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Assign whole groups (blocks) to folds.

    Groups are shuffled, then each one goes to the fold that currently holds the fewest samples,
    which keeps fold sizes balanced and reproducible.
    """
    rng = np.random.default_rng(seed)
    uniq, counts = np.unique(groups, return_counts=True)
    order = rng.permutation(len(uniq))
    # largest groups first (ties stay shuffled) gives better balance
    order = order[np.argsort(-counts[order], kind="stable")]
    load = np.zeros(n_folds, dtype=int)
    g2f = {}
    for gi in order:
        f = int(np.argmin(load + rng.random(n_folds) * 1e-6))
        g2f[uniq[gi]] = f
        load[f] += counts[gi]
    return np.array([g2f[g] for g in groups], dtype=int)


def make_outer_folds(n: int, groups: np.ndarray | None, n_folds: int, seed: int,
                     scheme: str = "spatial") -> tuple[list[Split], np.ndarray]:
    """Return the list of (train_idx, test_idx) and the fold id of every sample."""
    if scheme == "spatial":
        fold_id = groups_to_folds(groups, n_folds, seed)
    elif scheme == "random":
        fold_id = np.empty(n, dtype=int)
        kf = KFold(n_folds, shuffle=True, random_state=seed)
        for f, (_, te) in enumerate(kf.split(np.zeros(n))):
            fold_id[te] = f
    else:
        raise ValueError(scheme)
    splits = [(np.where(fold_id != f)[0], np.where(fold_id == f)[0]) for f in range(n_folds)]
    return splits, fold_id


def make_inner_splits(groups_tr: np.ndarray | None, n_tr: int, n_inner: int, seed: int,
                      scheme: str = "spatial") -> list[Split]:
    """Inner CV splits (indices relative to the outer training set) for hyper-parameter tuning."""
    if scheme == "spatial":
        fid = groups_to_folds(groups_tr, n_inner, seed + 1)
        return [(np.where(fid != f)[0], np.where(fid == f)[0]) for f in range(n_inner)]
    return list(KFold(n_inner, shuffle=True, random_state=seed + 1).split(np.zeros(n_tr)))


def holdout_split(n: int, frac: float, seed: int, groups: np.ndarray | None = None):
    """Single train/validation split, used for early stopping of the neural networks."""
    rng = np.random.default_rng(seed)
    if groups is not None:
        uniq = np.unique(groups)
        rng.shuffle(uniq)
        n_val_groups = max(1, int(round(frac * len(uniq))))
        val = np.isin(groups, uniq[:n_val_groups])
    else:
        val = np.zeros(n, bool)
        val[rng.choice(n, max(1, int(round(frac * n))), replace=False)] = True
    return np.where(~val)[0], np.where(val)[0]


def ccc(y: np.ndarray, p: np.ndarray) -> float:
    """Lin's concordance correlation coefficient."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    my, mp = y.mean(), p.mean()
    vy, vp = y.var(), p.var()
    cov = np.mean((y - my) * (p - mp))
    den = vy + vp + (my - mp) ** 2
    return float(2 * cov / den) if den > 0 else float("nan")


def regression_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    sse = float(np.sum(e ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    rmse = float(np.sqrt(np.mean(e ** 2)))
    q75, q25 = np.percentile(y, [75, 25])
    r = float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 else float("nan")
    sd = float(np.std(y, ddof=1)) if len(y) > 1 else float("nan")
    return dict(R2=1 - sse / sst if sst > 0 else float("nan"), RMSE=rmse,
                MAE=float(np.mean(np.abs(e))), CCC=ccc(y, p),
                RPIQ=float((q75 - q25) / rmse) if rmse > 0 else float("nan"),
                RPD=sd / rmse if rmse > 0 else float("nan"),
                ME=float(np.mean(e)), r=r)


def nogueira_stability(sel_matrix: np.ndarray) -> float:
    """Feature-selection stability of Nogueira, Sechidis and Brown (JMLR 2018).

    sel_matrix is an (M runs x d features) 0/1 matrix of selected features.
    """
    Z = np.asarray(sel_matrix, float)
    M, d = Z.shape
    if M < 2:
        return float("nan")
    p = Z.mean(axis=0)
    s2 = M / (M - 1) * p * (1 - p)
    kbar = Z.sum(axis=1).mean()
    denom = (kbar / d) * (1 - kbar / d)
    return float(1 - s2.mean() / denom) if denom > 0 else float("nan")
