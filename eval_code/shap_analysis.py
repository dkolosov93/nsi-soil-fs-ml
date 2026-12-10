"""SHAP explanations of the best FS + regressor pipeline of each target.

TreeSHAP for tree models and Linear SHAP for ridge on selected inputs, permutation SHAP otherwise
(PCA/AE pipelines are explained in terms of the measured inputs). Values are on the model scale.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from training_code import config as C
from training_code import data_prep as dp


def _display_values(raw: np.ndarray, names: list[str]) -> np.ndarray:
    disp = np.empty_like(raw, dtype=float)
    for j, n in enumerate(names):
        disp[:, j] = raw[:, j] / 1000 if n in C.COORDS else np.log10(raw[:, j])
    return disp


def explain_target(t, fit, model, ctx, rng):
    import shap
    est = fit["est"]
    Xs_all = fit["scaler"].transform(ctx["X"][:, [ctx["feats"].index(f) for f in fit["names"]]])
    raw_all = ctx["raw"][:, [ctx["feats"].index(f) for f in fit["names"]]]
    if fit["extractor"] is None:
        names = [fit["names"][j] for j in fit["sel"]]
        Xin, raw = Xs_all[:, fit["sel"]], raw_all[:, fit["sel"]]
        f = est.predict
    else:
        names, Xin, raw = list(fit["names"]), Xs_all, raw_all

        def f(Z):
            zi = fit["to_inputs"](Z)
            return est.predict(fit["zscaler"].transform(zi))
    n = len(Xin)
    agnostic = not (fit["extractor"] is None and (model in C.TREE_MODELS or model == "ridge"))
    n_exp = min(n, C.SHAP_N_EXPLAIN_AGNOSTIC if agnostic else C.SHAP_N_EXPLAIN_TREE)
    idx = np.sort(rng.choice(n, n_exp, replace=False))
    bg = rng.choice(n, min(n, C.SHAP_N_BACKGROUND), replace=False)
    if not agnostic and model in C.TREE_MODELS:
        ex = shap.TreeExplainer(est)
        sv = np.asarray(ex.shap_values(Xin[idx], check_additivity=False))
        base = float(np.ravel(ex.expected_value)[0])
        method = "TreeSHAP"
    elif not agnostic:
        ex = shap.LinearExplainer(est, Xin[bg])
        sv = np.asarray(ex.shap_values(Xin[idx]))
        base = float(np.ravel(ex.expected_value)[0])
        method = "LinearSHAP"
    else:
        masker = shap.maskers.Independent(Xin[bg], max_samples=len(bg))
        ex = shap.PermutationExplainer(f, masker)
        e = ex(Xin[idx], max_evals=max(2 * Xin.shape[1] + 1, 10 * Xin.shape[1]), silent=True)
        sv, base = np.asarray(e.values), float(np.mean(e.base_values))
        method = "PermutationSHAP"
    # back to the model scale of the target (ln units, or pH units for pH)
    sv = sv * fit["sd"]
    base = base * fit["sd"] + fit["mu"]
    return dict(values=sv, base=base, names=names, raw=raw[idx],
                display=_display_values(raw[idx], names), idx=idx, method=method)


def plot_beeswarm(res, t, path):
    import matplotlib.pyplot as plt
    import shap
    meta = C.TARGETS[t]
    ex = shap.Explanation(values=res["values"],
                          base_values=np.full(len(res["values"]), res["base"]),
                          data=res["display"],
                          feature_names=[dp.pretty_name(n) for n in res["names"]])
    n_show = min(15, len(res["names"]))
    plt.figure()
    try:
        shap.plots.beeswarm(ex, max_display=n_show, show=False, plot_size=(6.2, 4.6))
    except TypeError:                                   # older shap without plot_size
        shap.plots.beeswarm(ex, max_display=n_show, show=False)
    ax = plt.gca()
    scale = "ln " if meta["log"] else ""
    ax.set_xlabel(f"SHAP value (contribution to {scale}{meta['label']})", fontsize=9)
    ax.set_title(f"{meta['label']}: {res['pipeline']}", fontsize=10)
    plt.tight_layout()
    plt.savefig(path)
    plt.savefig(path.with_suffix(".png"), dpi=200)
    plt.close("all")


def plot_dependence(res, t, path, top=3):
    import matplotlib.pyplot as plt
    import shap
    meta = C.TARGETS[t]
    imp = np.abs(res["values"]).mean(0)
    order = np.argsort(-imp)[:top]
    fig, axes = plt.subplots(1, len(order), figsize=(3.6 * len(order), 3.2),
                             constrained_layout=True)
    axes = np.atleast_1d(axes)
    for a, j in zip(axes, order):
        inter = shap.utils.approximate_interactions(j, res["values"], res["display"])
        # colour by the strongest interacting input, else by another top input
        if len(inter) and inter[0] != j:
            c = inter[0]
        else:
            c = order[1] if order[0] == j and len(order) > 1 else order[0]
        x = res["raw"][:, j] / (1000 if res["names"][j] in C.COORDS else 1)
        sc = a.scatter(x, res["values"][:, j], c=res["display"][:, c], s=6, cmap="coolwarm",
                       linewidths=0)
        if res["names"][j] not in C.COORDS:
            a.set_xscale("log")
        a.axhline(0, color="0.5", lw=0.6)
        unit = dp.unit_of(res["names"][j])
        if res["names"][j] in C.COORDS:
            unit = unit.replace("m", "km")
        a.set_xlabel(f"{dp.pretty_name(res['names'][j])} ({unit})", fontsize=9)
        a.set_ylabel(f"SHAP ({'ln ' if meta['log'] else ''}{meta['label']})", fontsize=9)
        cb = fig.colorbar(sc, ax=a, pad=0.01)
        lab = dp.pretty_name(res["names"][c])
        cb.set_label(("" if res["names"][c] in C.COORDS else "log$_{10}$ ") + lab, fontsize=8)
        cb.ax.tick_params(labelsize=7)
        a.tick_params(labelsize=8)
    fig.suptitle(f"{meta['label']}: SHAP dependence of the top-{len(order)} inputs", fontsize=10)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def plot_heatmap(imps: dict, feats: list[str], path):
    import matplotlib.pyplot as plt
    ts = [t for t in C.TARGETS if t in imps]
    M = np.full((len(ts), len(feats)), np.nan)
    for i, t in enumerate(ts):
        s = imps[t]
        tot = s.sum()
        for f, v in s.items():
            if f in feats:
                M[i, feats.index(f)] = v / tot if tot > 0 else np.nan
    fig, ax = plt.subplots(figsize=(0.42 * len(feats) + 2, 0.55 * len(ts) + 1.6),
                           constrained_layout=True)
    im = ax.imshow(M, cmap="Greens", aspect="auto", vmin=0)
    ax.set_xticks(range(len(feats)))
    ax.set_xticklabels([dp.pretty_name(f) for f in feats], rotation=90, fontsize=8)
    ax.set_yticks(range(len(ts)))
    ax.set_yticklabels([C.TARGETS[t]["label"] for t in ts], fontsize=9)
    for i in range(len(ts)):
        for j in range(len(feats)):
            if np.isfinite(M[i, j]) and M[i, j] >= 0.05:
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6)
            elif not np.isfinite(M[i, j]):
                ax.text(j, i, "·", ha="center", va="center", fontsize=8, color="0.6")
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("share of total mean |SHAP|", fontsize=8)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def run(args, final_fit, consensus_params, out, get_ctx, log, collect):
    ctx = get_ctx()
    best = pd.read_csv(out("results", "exp1_best.csv")).set_index("target")
    folds1 = collect("exp1")
    rng = np.random.default_rng(C.SEED)
    imps, rows = {}, []
    for t in (args.targets or list(C.TARGETS)):
        if t not in best.index:
            continue
        fs, model, k = best.loc[t, "fs"], best.loc[t, "model"], int(best.loc[t, "k"])
        params = consensus_params(folds1, t, fs, model, k)
        log(f"SHAP {t}: refitting {fs}+{model} (k={k}) on all sites; params={params}")
        fit = final_fit(t, fs, model, k, params=params or None,
                        n_iter=0 if params else args.n_iter.get(model, 10),
                        n_jobs_inner=-1, dl_overrides=args.dl_overrides)
        res = explain_target(t, fit, model, ctx, rng)
        res["pipeline"] = f"{C.FS_LABELS[fs]} + {C.MODEL_LABELS[model]}"
        imp = (pd.Series(np.abs(res["values"]).mean(0), index=res["names"])
               .sort_values(ascending=False))
        imps[t] = imp
        imp.rename("mean_abs_shap").to_csv(out("results", f"shap_importance_{t}.csv"))
        np.savez_compressed(out("results", f"shap_values_{t}.npz"), values=res["values"],
                            base=res["base"], names=np.array(res["names"]), raw=res["raw"],
                            idx=res["idx"])
        rows.append(dict(target=t, fs=fs, model=model, k=k, method=res["method"],
                         n_explained=len(res["idx"]), top_features=";".join(imp.index[:5])))
        plot_beeswarm(res, t, out("figures", f"fig_shap_beeswarm_{t}.pdf"))
        plot_dependence(res, t, out("figures", f"fig_shap_dependence_{t}.pdf"),
                        C.SHAP_TOP_DEPENDENCE)
    if imps:
        plot_heatmap(imps, ctx["feats"], out("figures", "fig_shap_heatmap.pdf"))
        pd.DataFrame(rows).to_csv(out("results", "shap_summary.csv"), index=False)
        json.dump({t: imps[t].round(5).to_dict() for t in imps},
                  open(out("results", "shap_importance.json"), "w"), indent=2)
