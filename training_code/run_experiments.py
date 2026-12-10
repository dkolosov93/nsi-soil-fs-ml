"""Run the NSI feature-selection x regression study, stage by stage.

  python -m training_code.run_experiments --stage all                 # full study
  python -m training_code.run_experiments --stage all --quick         # smoke test on a subset
  python -m training_code.run_experiments --stage exp1 --targets SOC  # one stage, one target

Stages
  prep     clean data, descriptive tables, inter-survey consistency, study-area map, CV folds
  exp1     FS x regressor grid at k = K_MAIN under nested spatial-block CV
  exp2     measurement-budget sweep over k with each target's best regressor
  exp3     best pipelines re-evaluated with random K-fold CV
  exp4     transfer to the NSI resampling (temporal and inter-laboratory)
  shap     SHAP analysis of the best pipeline of every target
  outputs  rebuild the LaTeX tables and figures from the saved results
Results are cached per fold, so an interrupted run resumes where it stopped (--overwrite redoes).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import time
import warnings
import zlib
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.model_selection import RandomizedSearchCV
from sklearn.preprocessing import StandardScaler

from training_code import config as C
from training_code import cv_utils as cvu
from training_code import data_prep as dp
from training_code import fs_methods as fsm
from training_code import models as mdl

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def out(*parts) -> Path:
    p = C.OUT_DIR.joinpath(*map(str, parts))
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def task_seed(*key) -> int:
    return (C.SEED + zlib.crc32("|".join(map(str, key)).encode())) % (2 ** 31 - 1)


def y_to_model(y, t):
    return np.log(y) if C.TARGETS[t]["log"] else np.asarray(y, float)


def y_from_model(yt, t):
    return np.exp(yt) if C.TARGETS[t]["log"] else np.asarray(yt, float)


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


_CTX = None


def ctx_path():
    return out("cache", "analysis.joblib")


def get_ctx():
    global _CTX
    if _CTX is None:
        _CTX = joblib.load(ctx_path())
    return _CTX


def splits_for(scheme: str, n_folds: int):
    ctx = get_ctx()
    key = (scheme, n_folds)
    if key not in ctx["splits"]:
        groups = ctx["blocks"] if scheme == "spatial" else None
        ctx["splits"][key] = cvu.make_outer_folds(len(ctx["X"]), groups, n_folds, C.SEED, scheme)
    return ctx["splits"][key]


def stage_prep(args):
    log("PREP: loading NSI files")
    p1 = dp.find_csv(args.nsi1, C.NSI1_PATTERN)
    p2 = dp.find_csv(args.nsi2, C.NSI2_PATTERN)
    df1, df2 = dp.load_nsi(p1), dp.load_nsi(p2)
    tab, feats, info = dp.build_analysis_table(df1, list(C.TARGETS))
    if args.subsample and args.subsample < len(tab):
        tab = tab.sample(n=args.subsample, random_state=C.SEED).reset_index(drop=True)
    X = dp.transform_features(tab[feats], feats)
    ys = {t: tab[C.TARGETS[t]["col"]].to_numpy(float) for t in C.TARGETS}
    blocks = cvu.spatial_blocks(tab["EAST_NSI"], tab["NORTH_NSI"], C.BLOCK_SIZE_M)
    ctx = dict(X=X, y=ys, feats=feats, blocks=blocks, nsi_id=tab["NSI_ID"].to_numpy(),
               east=tab["EAST_NSI"].to_numpy(float), north=tab["NORTH_NSI"].to_numpy(float),
               raw=tab[feats].to_numpy(float), splits={}, info={k: v for k, v in info.items()
                                                               if k != "missing_report"},
               nsi1=str(p1), nsi2=str(p2))
    joblib.dump(ctx, ctx_path())
    global _CTX
    _CTX = None
    get_ctx()
    (spl, fold_id) = splits_for(C.CV_SCHEME, args.n_outer)
    pd.DataFrame({"NSI_ID": ctx["nsi_id"], "block": blocks, "fold": fold_id}).to_csv(
        out("results", f"folds_{C.CV_SCHEME}.csv"), index=False)
    info["missing_report"].to_csv(out("results", "missingness_report.csv"), index=False)
    log(f"PREP: n_raw={info['n_raw']}  n_analysis={len(tab)}  predictors={len(feats)}  "
        f"blocks={len(np.unique(blocks))}  fold sizes={np.bincount(fold_id).tolist()}")

    # descriptive statistics (targets first)
    tcols = [C.TARGETS[t]["col"] for t in C.TARGETS]
    desc = dp.descriptive_stats(tab, tcols + [f for f in feats if f not in C.COORDS])
    desc.to_csv(out("results", "descriptive_stats.csv"), index=False)
    dp.latex_descriptive(desc, out("latex_tables", "tab_descriptive.tex"))
    cons = dp.inter_survey_consistency(df1, df2, tcols + list(C.AQUA_REGIA) + list(C.EDTA))
    cons.to_csv(out("results", "intersurvey_consistency.csv"), index=False)
    dp.latex_intersurvey(cons, out("latex_tables", "tab_intersurvey.tex"),
                         tcols + list(C.AQUA_REGIA))
    camp = dp.t2_campaign(df2).value_counts().rename_axis("campaign").reset_index(name="n")
    camp.to_csv(out("results", "nsi2_campaigns.csv"), index=False)
    dp.plot_study_area(tab, fold_id, out("figures", "fig_study_area.pdf"))
    dp.plot_target_distributions(tab, out("figures", "fig_target_hist.pdf"))
    json.dump(to_jsonable({k: v for k, v in info.items() if k != "missing_report"}),
              open(out("results", "dataset_info.json"), "w"), indent=2)


def fs_key(fs, t):
    return "ALL" if fs in ("none", "pca", "ae") else t


def fs_path(scheme, n_folds, fs, t, fold):
    return out("cache", "fs", f"{scheme}{n_folds}", fs, fs_key(fs, t), f"fold{fold}.joblib")


def fold_design_base(scheme, n_folds, fold):
    ctx = get_ctx()
    tr, te = splits_for(scheme, n_folds)[0][fold]
    sc = StandardScaler().fit(ctx["X"][tr])
    return tr, te, sc.transform(ctx["X"][tr]), sc.transform(ctx["X"][te])


def compute_fs(scheme, n_folds, fs, t, fold, ks, n_jobs_inner=1, overwrite=False):
    path = fs_path(scheme, n_folds, fs, t, fold)
    res = joblib.load(path) if (path.exists() and not overwrite) else None
    if fs == "none":
        return
    ks = sorted(set(int(k) for k in ks))
    if res is not None and fs != "ae":
        return
    if res is not None and fs == "ae" and all(k in res["codes"] for k in ks):
        return
    ctx = get_ctx()
    tr, te, Xtr, Xte = fold_design_base(scheme, n_folds, fold)
    seed = task_seed("fs", scheme, fs, fs_key(fs, t), fold)
    t0 = time.perf_counter()
    if fs in fsm.SELECTORS:
        yt = y_to_model(ctx["y"][t][tr], t)
        yz = (yt - yt.mean()) / yt.std()
        res = fsm.fit_selector(fs, Xtr, yz, seed, n_jobs=n_jobs_inner)
        res["time"] = time.perf_counter() - t0
    elif fs == "pca":
        pca = fsm.fit_pca(Xtr, Xtr.shape[1], seed)
        res = {"pca": pca, "time": time.perf_counter() - t0,
               "explained_variance_ratio": pca.explained_variance_ratio_}
    elif fs == "ae":
        res = res or {"codes": {}, "time": {}, "val_mse": {}}
        for k in ks:
            if k in res["codes"]:
                continue
            t1 = time.perf_counter()
            ae = fsm.fit_ae(Xtr, k, seed + k, n_threads=1 if n_jobs_inner == 1 else None)
            res["codes"][k] = (ae.transform(Xtr), ae.transform(Xte))
            res["time"][k] = time.perf_counter() - t1
            res["val_mse"][k] = float(ae.val_mse_)
    joblib.dump(res, path)


def design(scheme, n_folds, fs, t, fold, k):
    """Model inputs for one (FS, fold, k): Xtr, Xte, input names, selected indices, FS time."""
    ctx = get_ctx()
    tr, te, Xtr, Xte = fold_design_base(scheme, n_folds, fold)
    feats = ctx["feats"]
    if fs == "none":
        return tr, te, Xtr, Xte, list(feats), list(range(len(feats))), 0.0
    res = joblib.load(fs_path(scheme, n_folds, fs, t, fold))
    if fs in fsm.SELECTORS:
        sel = sorted(int(j) for j in res["ranking"][:k])      # keep atomic-number order (1D-CNN)
        return tr, te, Xtr[:, sel], Xte[:, sel], [feats[j] for j in sel], sel, float(res["time"])
    if fs == "pca":
        Ztr, Zte = res["pca"].transform(Xtr)[:, :k], res["pca"].transform(Xte)[:, :k]
        names, t_fs = [f"PC{i + 1}" for i in range(k)], float(res["time"])
    else:
        Ztr, Zte = res["codes"][k]
        names, t_fs = [f"AE{i + 1}" for i in range(k)], float(res["time"][k])
    sc = StandardScaler().fit(Ztr)
    return tr, te, sc.transform(Ztr), sc.transform(Zte), names, None, t_fs


def raw_path(exp, t, fs, model, k, fold):
    return out("raw", exp, t, f"{fs}__{model}__k{k}__fold{fold}.json")


def run_task(exp, scheme, n_folds, t, fs, model, k, fold, n_iter, params_fixed=None,
             n_jobs_inner=1, overwrite=False, dl_overrides=None):
    jpath = raw_path(exp, t, fs, model, k, fold)
    if jpath.exists() and not overwrite:
        return
    ctx = get_ctx()
    seed = task_seed(exp, t, fs, model, k, fold)
    tr, te, Xtr, Xte, names, sel, t_fs = design(scheme, n_folds, fs, t, fold, k)
    ytr, yte = ctx["y"][t][tr], ctx["y"][t][te]
    yt_tr = y_to_model(ytr, t)
    mu, sd = yt_tr.mean(), yt_tr.std()
    ztr = (yt_tr - mu) / sd
    est, space = mdl.get_estimator(model, seed, n_jobs_inner, dl_overrides)
    inner_score, best_params = float("nan"), {}
    t0 = time.perf_counter()
    if params_fixed:
        est.set_params(**params_fixed)
        est.fit(Xtr, ztr)
        best_params, t_refit = dict(params_fixed), time.perf_counter() - t0
    elif space is not None and n_iter > 0:
        groups_tr = ctx["blocks"][tr] if scheme == "spatial" else None
        inner = cvu.make_inner_splits(groups_tr, len(tr), C.N_INNER, seed, scheme)
        rs = RandomizedSearchCV(est, space, n_iter=n_iter, cv=inner, refit=True, n_jobs=1,
                                scoring="neg_mean_squared_error", random_state=seed % (2 ** 31))
        rs.fit(Xtr, ztr)
        est, best_params, inner_score = rs.best_estimator_, rs.best_params_, -rs.best_score_
        t_refit = float(rs.refit_time_)
    else:
        est.fit(Xtr, ztr)
        t_refit = time.perf_counter() - t0
    t_fit = time.perf_counter() - t0
    t1 = time.perf_counter()
    zhat = est.predict(Xte)
    t_pred = (time.perf_counter() - t1) / max(len(te), 1)
    yt_hat = zhat * sd + mu
    smear = 1.0
    if C.SMEARING and C.TARGETS[t]["log"]:
        smear = float(np.mean(np.exp(yt_tr - (est.predict(Xtr) * sd + mu))))
    yhat = y_from_model(yt_hat, t) * smear
    rec = dict(exp=exp, scheme=scheme, target=t, fs=fs, model=model, k=k, fold=fold,
               n_train=len(tr), n_test=len(te), n_inputs=int(Xtr.shape[1]), inputs=names,
               selected=[ctx["feats"][j] for j in sel] if sel is not None else None,
               best_params=best_params, inner_mse=inner_score, t_fs=t_fs, t_fit=t_fit,
               t_refit=t_refit, t_pred_per_sample=t_pred,
               n_epochs=int(getattr(est, "n_epochs_", 0)), seed=seed)
    rec.update({f"{m}": v for m, v in cvu.regression_metrics(yte, yhat).items()})
    rec.update({f"{m}_t": v for m, v in cvu.regression_metrics(y_to_model(yte, t), yt_hat).items()})
    jpath.write_text(json.dumps(to_jsonable(rec)))
    np.savez_compressed(jpath.with_suffix(".npz"), idx=te, y=yte, yhat=yhat)


def run_parallel(jobs, n_jobs, desc):
    jobs = list(jobs)
    log(f"{desc}: {len(jobs)} task(s) on {n_jobs} worker(s)")
    if not jobs:
        return
    if n_jobs == 1:
        for i, (f, a, kw) in enumerate(jobs):
            f(*a, **kw)
            if (i + 1) % 25 == 0:
                log(f"  {i + 1}/{len(jobs)}")
    else:
        Parallel(n_jobs=n_jobs, verbose=5)(delayed(f)(*a, **kw) for f, a, kw in jobs)


def collect(exp) -> pd.DataFrame:
    rows = [json.loads(p.read_text()) for p in sorted(out("raw", exp, "x").parent.glob("*/*.json"))]
    df = pd.DataFrame(rows)
    if len(df):
        df.to_csv(out("results", f"{exp}_folds.csv"), index=False)
    return df


def summarise(df: pd.DataFrame, exp: str) -> pd.DataFrame:
    if not len(df):
        return df
    metrics = ["R2", "RMSE", "MAE", "CCC", "RPIQ", "RPD", "ME", "R2_t", "RMSE_t", "CCC_t",
               "t_fit", "t_refit", "t_pred_per_sample", "t_fs", "n_inputs"]
    g = df.groupby(["target", "fs", "model", "k"])
    s = g[metrics].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s["n_folds"] = g.size()
    s = s.reset_index()
    pooled = []                                  # metrics on the pooled out-of-fold predictions
    for (t, fs, m, k), gg in g:
        ys, ps = [], []
        for _, r in gg.iterrows():
            z = np.load(raw_path(exp, t, fs, m, k, r["fold"]).with_suffix(".npz"))
            ys.append(z["y"])
            ps.append(z["yhat"])
        pm = cvu.regression_metrics(np.concatenate(ys), np.concatenate(ps))
        pooled.append(dict(target=t, fs=fs, model=m, k=k,
                           **{f"{a}_pooled": b for a, b in pm.items()}))
    s = s.merge(pd.DataFrame(pooled), on=["target", "fs", "model", "k"])
    s.to_csv(out("results", f"{exp}_summary.csv"), index=False)
    return s


def best_combos(summary: pd.DataFrame, top_n: int = 1) -> pd.DataFrame:
    s = summary.sort_values(["target", "R2_mean", "RMSE_mean"], ascending=[True, False, True])
    return s.groupby("target").head(top_n).reset_index(drop=True)


def consensus_params(folds: pd.DataFrame, t, fs, model, k) -> dict:
    """Median of numeric and mode of categorical best hyper-parameters across outer folds."""
    g = folds[(folds.target == t) & (folds.fs == fs) & (folds.model == model) & (folds.k == k)]
    plist = [p if isinstance(p, dict) else (ast.literal_eval(p) if isinstance(p, str) else {})
             for p in g["best_params"]]
    plist = [p for p in plist if p]
    if not plist:
        return {}
    out_p = {}
    for key in plist[0]:
        vals = [p.get(key) for p in plist]
        num = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if len(num) == len(vals):
            med = float(np.median(num))
            out_p[key] = int(round(med)) if all(isinstance(v, int) for v in num) else med
        else:
            out_p[key] = Counter(map(lambda v: json.dumps(v), vals)).most_common(1)[0][0]
            out_p[key] = json.loads(out_p[key])
    return out_p


def targets_of(args):
    return args.targets or list(C.TARGETS)


def stage_exp1(args):
    scheme, K = C.CV_SCHEME, args.n_outer
    tg, fss, mods = targets_of(args), args.fs or C.FS_METHODS, args.models or C.MODELS
    inner_jobs = -1 if args.n_jobs == 1 else 1
    # PCA and AE ignore the target, so they are fitted once per fold and shared by all targets
    fs_jobs = []
    for fs in fss:
        if fs == "none":
            continue
        for t in ([tg[0]] if fs in ("pca", "ae") else tg):
            for f in range(K):
                fs_jobs.append((compute_fs, (scheme, K, fs, t, f, [args.k_main]),
                                dict(n_jobs_inner=inner_jobs, overwrite=args.overwrite)))
    run_parallel(fs_jobs, args.n_jobs, "EXP1 feature selection")
    jobs = []
    for t in tg:
        for fs in fss:
            for m in mods:
                for f in range(K):
                    jobs.append((run_task, ("exp1", scheme, K, t, fs, m, args.k_main, f,
                                            args.n_iter.get(m, 10)),
                                 dict(n_jobs_inner=inner_jobs, overwrite=args.overwrite,
                                      dl_overrides=args.dl_overrides)))
    run_parallel(jobs, args.n_jobs, "EXP1 models")
    df = collect("exp1")
    s = summarise(df, "exp1")
    b = best_combos(s)
    b.to_csv(out("results", "exp1_best.csv"), index=False)
    log("EXP1 best per target:\n" + b[["target", "fs", "model", "R2_mean", "RMSE_mean", "CCC_mean"]]
        .to_string(index=False))


def stage_exp2(args):
    scheme, K = C.CV_SCHEME, args.n_outer
    folds1 = collect("exp1")
    best = pd.read_csv(out("results", "exp1_best.csv")).set_index("target")
    d = len(get_ctx()["feats"])
    ks = [k for k in args.k_sweep if k < d]
    fss = [f for f in (args.fs or C.FS_METHODS) if f != "none"]
    inner_jobs = -1 if args.n_jobs == 1 else 1
    fs_jobs, jobs = [], []
    for t in targets_of(args):
        if t not in best.index:
            continue
        model = args.sweep_model or best.loc[t, "model"]
        for fs in fss:
            for f in range(K):
                fs_jobs.append((compute_fs, (scheme, K, fs, t, f, ks),
                                dict(n_jobs_inner=inner_jobs, overwrite=False)))
            p = consensus_params(folds1, t, fs, model, args.k_main)
            for k in ks:
                for f in range(K):
                    jobs.append((run_task, ("exp2", scheme, K, t, fs, model, k, f, 0),
                                 dict(params_fixed=p or None, n_jobs_inner=inner_jobs,
                                      overwrite=args.overwrite, dl_overrides=args.dl_overrides)))
        # reference: all features, same model and consensus parameters
        p = consensus_params(folds1, t, "none", model, args.k_main)
        for f in range(K):
            jobs.append((run_task, ("exp2", scheme, K, t, "none", model, d, f, 0),
                         dict(params_fixed=p or None, n_jobs_inner=inner_jobs,
                              overwrite=args.overwrite, dl_overrides=args.dl_overrides)))
    # unsupervised FS jobs are shared by all targets, so drop the duplicates
    seen, uniq = set(), []
    for j in fs_jobs:
        key = (j[1][2], fs_key(j[1][2], j[1][3]), j[1][4])
        if key not in seen:
            seen.add(key)
            uniq.append(j)
    run_parallel(uniq, args.n_jobs, "EXP2 feature selection")
    run_parallel(jobs, args.n_jobs, "EXP2 models")
    summarise(collect("exp2"), "exp2")


def stage_exp3(args):
    K = args.n_outer
    s1 = pd.read_csv(out("results", "exp1_summary.csv"))
    top = best_combos(s1[s1.target.isin(targets_of(args))], args.top_n_exp3)
    inner_jobs = -1 if args.n_jobs == 1 else 1
    fs_jobs, jobs = [], []
    for _, r in top.iterrows():
        for f in range(K):
            fs_jobs.append((compute_fs, ("random", K, r.fs, r.target, f, [int(r.k)]),
                            dict(n_jobs_inner=inner_jobs)))
            jobs.append((run_task, ("exp3", "random", K, r.target, r.fs, r.model, int(r.k), f,
                                    args.n_iter.get(r.model, 10)),
                         dict(n_jobs_inner=inner_jobs, overwrite=args.overwrite,
                              dl_overrides=args.dl_overrides)))
    run_parallel(fs_jobs, args.n_jobs, "EXP3 feature selection (random folds)")
    run_parallel(jobs, args.n_jobs, "EXP3 models (random folds)")
    s3 = summarise(collect("exp3"), "exp3")
    if len(s3):
        m = top.merge(s3, on=["target", "fs", "model", "k"], suffixes=("_spatial", "_random"))
        m.to_csv(out("results", "exp3_comparison.csv"), index=False)


def final_fit(t, fs, model, k, feat_subset=None, n_iter=None, params=None, n_jobs_inner=-1,
              dl_overrides=None):
    """Fit scaler, FS and model on the complete baseline table (used by exp4 and shap)."""
    ctx = get_ctx()
    feats_all = ctx["feats"]
    cols = [feats_all.index(f) for f in (feat_subset or feats_all)]
    names = [feats_all[j] for j in cols]
    X = ctx["X"][:, cols]
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    yt = y_to_model(ctx["y"][t], t)
    mu, sd = yt.mean(), yt.std()
    z = (yt - mu) / sd
    seed = task_seed("final", t, fs, model, k)
    k = min(k, len(cols))
    if fs in fsm.SELECTORS:
        rk = fsm.fit_selector(fs, Xs, z, seed, n_jobs=n_jobs_inner)["ranking"]
        sel = sorted(int(j) for j in (rk[:k] if fs != "none" else rk))
        extractor = None
    elif fs == "pca":
        sel, extractor = list(range(len(cols))), fsm.fit_pca(Xs, k, seed)
    else:
        sel, extractor = list(range(len(cols))), fsm.fit_ae(Xs, k, seed)
    def to_inputs(Xs_):
        if extractor is None:
            return Xs_[:, sel]
        return extractor.transform(Xs_)[:, :k]
    Zin = to_inputs(Xs)
    zsc = StandardScaler().fit(Zin) if extractor is not None else None
    Zin = zsc.transform(Zin) if zsc is not None else Zin
    est, space = mdl.get_estimator(model, seed, n_jobs_inner, dl_overrides)
    if params:
        est.set_params(**params)
        est.fit(Zin, z)
    elif space is not None and (n_iter or 0) > 0:
        inner = cvu.make_inner_splits(ctx["blocks"], len(z), C.N_INNER, seed, "spatial")
        rs = RandomizedSearchCV(est, space, n_iter=n_iter, cv=inner, refit=True, n_jobs=1,
                                scoring="neg_mean_squared_error",
                                random_state=seed % (2 ** 31)).fit(Zin, z)
        est = rs.best_estimator_
    else:
        est.fit(Zin, z)

    def predict_from_raw(raw_matrix):      # raw (untransformed) values of `names`
        Xr = dp.transform_features(raw_matrix, names)
        Zi = to_inputs(sc.transform(Xr))
        Zi = zsc.transform(Zi) if zsc is not None else Zi
        return y_from_model(est.predict(Zi) * sd + mu, t)

    return dict(names=names, sel=sel, scaler=sc, extractor=extractor, zscaler=zsc, est=est,
                mu=mu, sd=sd, k=k, to_inputs=to_inputs, predict_from_raw=predict_from_raw)


def quantile_map(x_new: np.ndarray, x_ref: np.ndarray) -> np.ndarray:
    ok = ~np.isnan(x_new)
    res = np.full_like(x_new, np.nan, dtype=float)
    u = rankdata(x_new[ok]) / (ok.sum() + 1)
    res[ok] = np.quantile(x_ref[~np.isnan(x_ref)], u)
    return res


def stage_exp4(args):
    ctx = get_ctx()
    best = pd.read_csv(out("results", "exp1_best.csv")).set_index("target")
    df1 = dp.load_nsi(Path(ctx["nsi1"]))
    df2 = dp.load_nsi(Path(ctx["nsi2"]))
    df2["CAMPAIGN"] = dp.t2_campaign(df2)
    rows = []
    for t in targets_of(args):
        if t not in best.index:
            continue
        fs, model = best.loc[t, "fs"], best.loc[t, "model"]
        tcol = C.TARGETS[t]["col"]
        # 1996-97 is the only resampling campaign with the full aqua-regia suite
        d2 = df2[(df2["CAMPAIGN"] == C.EXP4_CAMPAIGN) & df2[tcol].notna()]
        # resurvey-compatible pool: inputs determined at >= 85 % of those sites
        pool = [f for f in ctx["feats"] if f in C.COORDS or
                (f in d2.columns and d2[f].notna().mean() >= 0.85)]
        log(f"EXP4 {t}: {fs}+{model} retrained on resurvey-compatible pool ({len(pool)} inputs)")
        fit = final_fit(t, fs, model, args.k_main, feat_subset=pool,
                        n_iter=args.n_iter.get(model, 10),
                        n_jobs_inner=-1 if args.n_jobs == 1 else 1,
                        dl_overrides=args.dl_overrides)
        if fit["extractor"] is not None:
            need = fit["names"]
        else:
            need = [fit["names"][j] for j in fit["sel"]]
        test = d2.dropna(subset=need).copy()
        if not len(test):
            continue
        raw = test[fit["names"]].to_numpy(float)
        if fit["extractor"] is None:      # only selected inputs matter; fill the rest with medians
            med = np.nanmedian(ctx["raw"][:, [ctx["feats"].index(f) for f in fit["names"]]], axis=0)
            raw = np.where(np.isnan(raw), med, raw)
        y = test[tcol].to_numpy(float)
        pred_raw = fit["predict_from_raw"](raw)
        # harmonised: quantile-map each resurvey input onto the baseline values of the same sites
        base = df1.set_index("NSI_ID").reindex(test["NSI_ID"])
        raw_h = raw.copy()
        for j, f in enumerate(fit["names"]):
            if f in C.COORDS or f not in base.columns:
                continue
            ref = base[f].to_numpy(float)
            if np.isfinite(ref).sum() >= 30:
                raw_h[:, j] = quantile_map(raw[:, j], ref)
        pred_h = fit["predict_from_raw"](raw_h)
        persist = base[tcol].to_numpy(float)
        ok_p = np.isfinite(persist)
        for name, p, msk in [("raw", pred_raw, np.ones(len(y), bool)),
                             ("harmonised", pred_h, np.ones(len(y), bool)),
                             ("persistence", persist, ok_p)]:
            met = cvu.regression_metrics(y[msk], p[msk])
            rows.append(dict(target=t, fs=fs, model=model, inputs=";".join(need), variant=name,
                             n=int(msk.sum()),
                             campaigns=";".join(sorted(test["CAMPAIGN"].unique())),
                             **met))
    res = pd.DataFrame(rows)
    res.to_csv(out("results", "exp4_temporal.csv"), index=False)
    if len(res):
        log("EXP4:\n" + res[["target", "variant", "n", "R2", "RMSE", "CCC"]].to_string(index=False))


def stage_shap(args):
    from eval_code import shap_analysis
    shap_analysis.run(args, final_fit, consensus_params, out, get_ctx, log, collect)


def stage_outputs(args):
    from eval_code import make_outputs
    make_outputs.build_all(out, log)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all",
                    choices=["prep", "exp1", "exp2", "exp3", "exp4", "shap", "outputs", "all"])
    ap.add_argument("--nsi1", help="path to NSItopsoil1*.csv (default: dataset/NSItopsoil1*.csv)")
    ap.add_argument("--nsi2", help="path to NSItopsoil2*.csv (default: dataset/NSItopsoil2*.csv)")
    ap.add_argument("--targets", nargs="+", choices=list(C.TARGETS))
    ap.add_argument("--fs", nargs="+", choices=C.FS_METHODS)
    ap.add_argument("--models", nargs="+", choices=C.MODELS + C.OPTIONAL_MODELS)
    ap.add_argument("--n-jobs", type=int, default=-1, help="parallel tasks (-1 = all cores)")
    ap.add_argument("--n-outer", type=int, default=C.N_OUTER)
    ap.add_argument("--k-main", type=int, default=C.K_MAIN)
    ap.add_argument("--sweep-model", choices=C.MODELS + C.OPTIONAL_MODELS,
                    help="force one regressor for the k-sweep (default: best per target)")
    ap.add_argument("--top-n-exp3", type=int, default=C.TOP_N_EXP3)
    ap.add_argument("--subsample", type=int, default=0,
                    help="use a random subset of sites (testing)")
    ap.add_argument("--overwrite", action="store_true", help="recompute cached results")
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: 1500 sites, 3 folds, tiny searches, 15 DL epochs, 2 targets")
    ap.add_argument("--out", help="output directory (default: outputs/ in the repository)")
    a = ap.parse_args(argv)
    a.n_iter = dict(C.N_ITER)
    a.k_sweep = list(C.K_SWEEP)
    a.dl_overrides = None
    overrides = {}
    if a.out:
        overrides["OUT_DIR"] = str(Path(a.out).resolve())
    if a.quick:
        a.subsample = a.subsample or 1500
        a.n_outer = 3
        a.n_iter = {k: 2 for k in a.n_iter}
        a.k_sweep = [2, 5, 8]
        a.top_n_exp3 = 1
        a.targets = a.targets or ["SOC", "P"]
        a.dl_overrides = dict(max_epochs=15, patience=5)
        overrides.update(N_INNER=2, SHAP_N_EXPLAIN_TREE=200, SHAP_N_EXPLAIN_AGNOSTIC=40,
                         SHAP_N_BACKGROUND=20)
        overrides.setdefault("OUT_DIR", str(C.ROOT / "outputs_quick"))
    # apply here and export for the worker processes, which re-import config
    for k_, v_ in overrides.items():
        setattr(C, k_, Path(v_) if k_.endswith("_DIR") else v_)
    os.environ["NSI_CONFIG_OVERRIDES"] = json.dumps(overrides)
    if a.n_jobs == 0:
        a.n_jobs = 1
    return a


def main(argv=None):
    args = parse_args(argv)
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_stages = ["prep", "exp1", "exp2", "exp3", "exp4", "shap", "outputs"]
    stages = all_stages if args.stage == "all" else [args.stage]
    if "prep" not in stages and not ctx_path().exists():
        stages = ["prep"] + stages
    t0 = time.time()
    for st in stages:
        log(f"===== stage {st} =====")
        globals()[f"stage_{st}"](args)
    if args.stage not in ("outputs", "all"):
        stage_outputs(args)
    log(f"done in {(time.time() - t0) / 60:.1f} min; outputs in {C.OUT_DIR}")


if __name__ == "__main__":
    main()
