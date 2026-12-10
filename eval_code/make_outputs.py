"""LaTeX tables and figures built from the result files in outputs/results.

  python -m eval_code.make_outputs                      # rebuild from outputs/
  python -m eval_code.make_outputs --placeholders DIR   # empty placeholder tables and figures
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

from training_code import config as C
from training_code import cv_utils as cvu
from training_code import data_prep as dp

PH = "--"                     # empty table cell
SELECTION_FS = ["pcc", "mi", "relieff", "mrmr", "lasso", "rfe"]


def dec(t: str, metric: str) -> int:
    if metric in ("R2", "CCC", "RPIQ", "r", "R2_t"):
        return 3 if metric in ("R2", "CCC") else 2
    return {"SOC": 2, "pH": 2, "P": 1, "K": 1, "Mg": 1}.get(t, 2)


def f(x, d=3):
    return PH if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def pm(m, s, d):
    if m is None or not np.isfinite(m):
        return PH
    return f"{m:.{d}f} $\\pm$ {s:.{d}f}" if np.isfinite(s) else f"{m:.{d}f}"


def unit_tex(t):
    u = C.TARGETS[t]["unit"]
    return {"%": r"\%", "mg/L": r"mg\,L$^{-1}$", "": ""}.get(u, u)


def target_tex(t):
    u = unit_tex(t)
    return C.TARGETS[t]["label"] + (f" ({u})" if u else "")


def col_label(c):
    return C.TARGETS[c]["label"] if c in C.TARGETS else c


def write(path: Path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def models_list(df=None):
    if df is not None and len(df):
        present = list(dict.fromkeys(df["model"]))
        return [m for m in C.MODELS + C.OPTIONAL_MODELS if m in present]
    return list(C.MODELS)


def fs_list(df=None):
    if df is not None and len(df):
        present = set(df["fs"])
        return [x for x in C.FS_METHODS if x in present]
    return list(C.FS_METHODS)


def tab_matrix(s: pd.DataFrame | None, t: str, metric: str, path: Path, n_feat: int):
    """FS (rows) x regressor (columns) matrix of the fold-mean metric for one target."""
    mods, fss = models_list(s), fs_list(s)
    higher = metric in ("R2", "CCC", "RPIQ")
    d = dec(t, metric)
    lines = [r"\begin{tabularx}{\fulllength}{l" + "C" * len(mods) + "}", r"\toprule",
             r"\textbf{FS method} & "
             + " & ".join(rf"\textbf{{{C.MODEL_LABELS[m]}}}" for m in mods) + r" \\",
             r"\midrule"]
    M = np.full((len(fss), len(mods)), np.nan)
    if s is not None and len(s):
        g = s[s.target == t].set_index(["fs", "model"])
        for i, fs in enumerate(fss):
            for j, m in enumerate(mods):
                if (fs, m) in g.index:
                    M[i, j] = g.loc[(fs, m), f"{metric}_mean"]
    best = None
    if np.isfinite(M).any():
        best = np.nanargmax(M) if higher else np.nanargmin(M)
    col_best = []
    for j in range(len(mods)):
        col = M[:, j]
        if np.isfinite(col).any():
            col_best.append(int(np.nanargmax(col) if higher else np.nanargmin(col)))
        else:
            col_best.append(None)
    for i, fs in enumerate(fss):
        lab = C.FS_LABELS[fs] if fs != "none" else f"None (all {n_feat})"
        cells = []
        for j in range(len(mods)):
            c = f(M[i, j], d)
            if best is not None and np.ravel_multi_index((i, j), M.shape) == best:
                c = rf"\textbf{{{c}}}"
            elif col_best[j] is not None and col_best[j] == i and np.isfinite(M[i, j]):
                c = rf"\underline{{{c}}}"
            cells.append(c)
        lines.append(f"{lab} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    write(path, lines)


def tab_best(b: pd.DataFrame | None, path: Path):
    lines = [r"\begin{tabularx}{\fulllength}{lllcCCCCCC}", r"\toprule",
             r"\textbf{Target} & \textbf{FS} & \textbf{Regressor} & \textbf{$k$} & "
             r"\textbf{R$^2$} & \textbf{RMSE} & \textbf{MAE} & \textbf{CCC} & \textbf{RPIQ} & "
             r"\textbf{R$^2_{\mathrm{m}}$} \\",
             r"\midrule"]
    for t in C.TARGETS:
        r = None
        if b is not None and len(b) and t in set(b.target):
            r = b[b.target == t].iloc[0]
        if r is None:
            lines.append(f"{target_tex(t)} & " + " & ".join([PH] * 9) + r" \\")
            continue
        if "n_inputs_mean" in r and np.isfinite(r.n_inputs_mean):
            n_in = int(round(r.n_inputs_mean))
        else:
            n_in = int(r.k)
        lines.append(f"{target_tex(t)} & {C.FS_LABELS[r.fs]} & {C.MODEL_LABELS[r.model]} & "
                     f"{n_in} & {pm(r.R2_mean, r.R2_std, 3)} & "
                     f"{pm(r.RMSE_mean, r.RMSE_std, dec(t, 'RMSE'))} & "
                     f"{pm(r.MAE_mean, r.MAE_std, dec(t, 'MAE'))} & "
                     f"{pm(r.CCC_mean, r.CCC_std, 3)} & "
                     f"{pm(r.RPIQ_mean, r.RPIQ_std, 2)} & {f(r.R2_t_mean, 3)} \\\\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    write(path, lines)


def rank_stats(s: pd.DataFrame, factor: str, other: str):
    """Average rank of each `factor` level (1 = highest mean R2) over the `other` levels."""
    from scipy.stats import friedmanchisquare, rankdata, studentized_range
    levels = fs_list(s) if factor == "fs" else models_list(s)
    res = {}
    blocks_all = []
    for t in C.TARGETS:
        st = s[s.target == t]
        if not len(st):
            continue
        P = (st.pivot_table(index=other, columns=factor, values="R2_mean")
             .reindex(columns=levels).dropna())
        if len(P) < 2:
            continue
        R = np.vstack([rankdata(-row) for row in P.to_numpy()])
        fr = friedmanchisquare(*P.to_numpy().T) if P.shape[1] >= 3 else (np.nan, np.nan)
        res[t] = dict(ranks=R.mean(0), N=len(P), stat=fr[0], p=fr[1])
        blocks_all.append(P.to_numpy())
    if blocks_all:
        A = np.vstack(blocks_all)
        R = np.vstack([rankdata(-row) for row in A])
        fr = friedmanchisquare(*A.T)
        res["Overall"] = dict(ranks=R.mean(0), N=len(A), stat=fr[0], p=fr[1])
    k = len(levels)
    q = studentized_range.ppf(0.95, k, 10_000) / np.sqrt(2)
    for v in res.values():
        v["CD"] = q * np.sqrt(k * (k + 1) / (6 * v["N"]))
    return levels, res


def tab_ranks(s: pd.DataFrame | None, factor: str, path: Path):
    other = "model" if factor == "fs" else "fs"
    cols = list(C.TARGETS) + ["Overall"]
    if s is not None and len(s):
        levels, res = rank_stats(s, factor, other)
    else:
        levels, res = (list(C.FS_METHODS) if factor == "fs" else list(C.MODELS)), {}
    if factor == "fs":
        head = r"\textbf{FS method} & \textbf{Family}"
    else:
        head = r"\textbf{Regressor} & \textbf{Type}"
    mtype = {"ridge": "Linear", "knn": "Instance-based", "svr": "Kernel", "dt": "Tree",
             "rf": "Ensemble (bagging)", "xgb": "Ensemble (boosting)",
             "lgbm": "Ensemble (boosting)", "mlp": "Shallow NN", "dnn": "Deep NN",
             "cnn1d": "Deep NN (convolutional)"}
    lines = [r"\begin{tabularx}{\fulllength}{ll" + "C" * len(cols) + "}", r"\toprule",
             head + " & " + " & ".join(rf"\textbf{{{col_label(c)}}}" for c in cols) + r" \\",
             r"\midrule"]
    for i, lv in enumerate(levels):
        lab = C.FS_LABELS[lv] if factor == "fs" else C.MODEL_LABELS[lv]
        fam = C.FS_FAMILY[lv] if factor == "fs" else mtype.get(lv, "")
        cells = []
        for c in cols:
            if c in res:
                rk = res[c]["ranks"]
                v = f(rk[i], 2)
                cells.append(rf"\textbf{{{v}}}" if np.isclose(rk[i], rk.min()) else v)
            else:
                cells.append(PH)
        lines.append(f"{lab} & {fam} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    fr = []
    cd = []
    for c in cols:
        if c in res:
            p = res[c]["p"]
            fr.append(PH if not np.isfinite(p) else ("$<$0.001" if p < 0.001 else f"{p:.3f}"))
            cd.append(f(res[c]["CD"], 2))
        else:
            fr.append(PH)
            cd.append(PH)
    lines.append(r"\multicolumn{2}{l}{Friedman test, $p$-value} & " + " & ".join(fr) + r" \\")
    lines.append(r"\multicolumn{2}{l}{Nemenyi CD ($\alpha=0.05$)} & " + " & ".join(cd) + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    write(path, lines)


def selection_matrix(folds: pd.DataFrame, t, fs, feats):
    g = folds[(folds.target == t) & (folds.fs == fs)]
    sets = []
    for fold, gg in g.groupby("fold"):
        sel = gg.iloc[0]["selected"]
        if isinstance(sel, str):
            sel = ast.literal_eval(sel)
        if sel:
            sets.append(sel)
    if not sets:
        return np.zeros((0, len(feats)))
    return np.array([[1 if x in s_ else 0 for x in feats] for s_ in sets])


def tab_stability(folds: pd.DataFrame | None, feats: list[str] | None, path: Path):
    cols = list(C.TARGETS) + ["Mean"]
    lines = [r"\begin{tabularx}{\textwidth}{l" + "C" * len(cols) + "}", r"\toprule",
             r"\textbf{FS method} & " + " & ".join(rf"\textbf{{{col_label(c)}}}" for c in cols)
             + r" \\", r"\midrule"]
    for fs in SELECTION_FS:
        vals = []
        for t in C.TARGETS:
            v = np.nan
            if folds is not None and len(folds) and feats:
                Z = selection_matrix(folds, t, fs, feats)
                if len(Z) >= 2:
                    v = cvu.nogueira_stability(Z)
            vals.append(v)
        mean = np.nanmean(vals) if np.isfinite(vals).any() else np.nan
        lines.append(f"{C.FS_LABELS[fs]} & " + " & ".join(f(v, 2) for v in vals + [mean]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    write(path, lines)


def tab_selected(folds, best, feats, path: Path):
    X = r">{\raggedright\arraybackslash}X"
    lines = [r"\begin{tabularx}{\fulllength}{l" + X + X + "}", r"\toprule",
             r"\textbf{Target} & "
             r"\textbf{Inputs retained by the FS method of the best pipeline "
             r"(folds selecting it)} & "
             r"\textbf{Consensus over the six selection methods (\% of fold-level selections)} \\",
             r"\midrule"]
    for t in C.TARGETS:
        c1, c2 = PH, PH
        if folds is not None and len(folds) and feats:
            if best is not None and t in set(best.target):
                fsb = best[best.target == t].iloc[0].fs
                if fsb in SELECTION_FS:
                    Z = selection_matrix(folds, t, fsb, feats)
                    if len(Z):
                        cnt = Z.sum(0)
                        order = np.argsort(-cnt, kind="stable")
                        c1 = f"{C.FS_LABELS[fsb]}: " + ", ".join(
                            f"{dp.pretty_name(feats[j], True)} ({int(cnt[j])}/{len(Z)})"
                            for j in order if cnt[j] > 0)
                elif fsb == "none":
                    c1 = f"No selection: all {len(feats)} measurements used"
                else:
                    c1 = (f"{C.FS_LABELS[fsb]}: all {len(feats)} measurements are required "
                          "(transformation, not selection)")
            Zs = [selection_matrix(folds, t, fs, feats) for fs in SELECTION_FS]
            Zs = [z for z in Zs if len(z)]
            if Zs:
                Z = np.vstack(Zs)
                freq = Z.mean(0) * 100
                order = np.argsort(-freq, kind="stable")[:C.K_MAIN]
                c2 = ", ".join(f"{dp.pretty_name(feats[j], True)} ({freq[j]:.0f})" for j in order)
        lines.append(f"{C.TARGETS[t]['label']} & {c1} & {c2} \\\\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    write(path, lines)


def tab_cost(folds: pd.DataFrame | None, path: Path):
    lines = [r"\begin{tabularx}{\textwidth}{lCCC}", r"\toprule",
             r"\textbf{Component} & \textbf{Tuning + fit per fold (s)} & "
             r"\textbf{Final refit (s)} & \textbf{Inference ($\mu$s/sample)} \\", r"\midrule",
             r"\multicolumn{4}{l}{\textit{Regressors ($k=" + str(C.K_MAIN)
             + r"$ inputs, averaged over FS methods and targets)}} \\"]
    for m in models_list(folds):
        if folds is not None and len(folds):
            g = folds[folds.model == m]
            cells = [f(g.t_fit.mean(), 2), f(g.t_refit.mean(), 2),
                     f(g.t_pred_per_sample.mean() * 1e6, 1)]
        else:
            cells = [PH] * 3
        lines.append(f"{C.MODEL_LABELS[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\midrule",
              r"\multicolumn{4}{l}{\textit{Feature selection / extraction "
              r"(fit on one outer training fold)}} \\"]
    for fs in [x for x in C.FS_METHODS if x != "none"]:
        if folds is not None and len(folds):
            # PCA and AE are fitted once per fold for all targets
            keys = ["fold"] if fs in ("pca", "ae") else ["target", "fold"]
            g = folds[folds.fs == fs].drop_duplicates(keys)
            cells = [f(g.t_fs.mean(), 2), "--", "--"]
        else:
            cells = [PH, "--", "--"]
        lines.append(f"{C.FS_LABELS[fs]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    write(path, lines)


def tab_hyper(folds, best, path: Path):
    X = r">{\raggedright\arraybackslash}X"
    lines = [r"\begin{tabularx}{\fulllength}{ll" + X + "}", r"\toprule",
             r"\textbf{Target} & \textbf{Pipeline} & "
             r"\textbf{Consensus hyper-parameters (median/mode over outer folds)} \\",
             r"\midrule"]
    from training_code import run_experiments as rex
    for t in C.TARGETS:
        if best is None or not len(best) or t not in set(best.target):
            lines.append(f"{C.TARGETS[t]['label']} & {PH} & {PH} \\\\")
            continue
        r = best[best.target == t].iloc[0]
        p = rex.consensus_params(folds, t, r.fs, r.model, r.k) if folds is not None else {}
        txt = "; ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
                        for k, v in p.items())
        txt = txt or "fixed architecture (Table~\\ref{tab:dl})"
        lines.append(f"{C.TARGETS[t]['label']} & {C.FS_LABELS[r.fs]} + {C.MODEL_LABELS[r.model]} & "
                     f"\\texttt{{{txt.replace('_', chr(92) + '_')}}} \\\\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    write(path, lines)


def tab_cvscheme(cmp: pd.DataFrame | None, path: Path):
    lines = [r"\begin{tabularx}{\fulllength}{llCCCCC}", r"\toprule",
             r"\textbf{Target} & \textbf{Pipeline (FS + regressor)} & \textbf{R$^2$ spatial} & "
             r"\textbf{R$^2$ random} & \textbf{$\Delta$R$^2$} & \textbf{RMSE spatial} & "
             r"\textbf{RMSE random} \\", r"\midrule"]
    for t in C.TARGETS:
        rows = cmp[cmp.target == t] if cmp is not None and len(cmp) else None
        n = C.TOP_N_EXP3
        for i in range(n):
            lab = target_tex(t) if i == 0 else ""
            if rows is not None and i < len(rows):
                r = rows.iloc[i]
                d = dec(t, "RMSE")
                lines.append(f"{lab} & {C.FS_LABELS[r.fs]} + {C.MODEL_LABELS[r.model]} & "
                             f"{f(r.R2_mean_spatial, 3)} & {f(r.R2_mean_random, 3)} & "
                             f"{f(r.R2_mean_random - r.R2_mean_spatial, 3)} & "
                             f"{f(r.RMSE_mean_spatial, d)} & "
                             f"{f(r.RMSE_mean_random, d)} \\\\")
            else:
                lines.append(f"{lab} & {PH} & {PH} & {PH} & {PH} & {PH} & {PH} \\\\")
        if t != list(C.TARGETS)[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    write(path, lines)


def tab_temporal(res: pd.DataFrame | None, path: Path):
    lines = [r"\begin{tabularx}{\fulllength}{llcCCCCCC}", r"\toprule",
             r"& & & \multicolumn{2}{c}{\textbf{As measured}} & "
             r"\multicolumn{2}{c}{\textbf{Harmonised}} & "
             r"\multicolumn{2}{c}{\textbf{Persistence}} \\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
             r"\textbf{Target} & \textbf{Pipeline} & \textbf{$n$} & "
             r"R$^2$ & RMSE & R$^2$ & RMSE & R$^2$ & RMSE \\",
             r"\midrule"]
    for t in C.TARGETS:
        g = res[res.target == t] if res is not None and len(res) else None
        if g is None or not len(g):
            lines.append(f"{target_tex(t)} & " + " & ".join([PH] * 8) + r" \\")
            continue
        d = dec(t, "RMSE")
        v = {r.variant: r for _, r in g.iterrows()}
        r0 = g.iloc[0]
        cells = []
        for var in ["raw", "harmonised", "persistence"]:
            cells += [f(v[var].R2, 3), f(v[var].RMSE, d)] if var in v else [PH, PH]
        lines.append(f"{target_tex(t)} & {C.FS_LABELS[r0.fs]} + {C.MODEL_LABELS[r0.model]} & "
                     f"{int(v['raw'].n) if 'raw' in v else PH} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    write(path, lines)


def _grid(n):
    import matplotlib.pyplot as plt
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.5 * nrow), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for a in axes[n:]:
        a.axis("off")
    return fig, axes


def fig_heatmap(s: pd.DataFrame, path: Path):
    import matplotlib.pyplot as plt
    ts = [t for t in C.TARGETS if t in set(s.target)]
    fig, axes = _grid(len(ts))
    mods, fss = models_list(s), fs_list(s)
    for a, t in zip(axes, ts):
        P = (s[s.target == t].pivot_table(index="fs", columns="model", values="R2_mean")
             .reindex(index=fss, columns=mods))
        v = P.to_numpy()
        vmax = np.nanmax(v)
        vmin = max(np.nanquantile(v, 0.05), vmax - 0.6)      # outliers saturate the colour scale
        im = a.imshow(v, cmap="viridis", aspect="auto", vmin=vmin, vmax=vmax)
        a.set_xticks(range(len(mods)))
        a.set_xticklabels([C.MODEL_LABELS[m] for m in mods], rotation=45, ha="right", fontsize=8)
        a.set_yticks(range(len(fss)))
        a.set_yticklabels([C.FS_LABELS[x] for x in fss], fontsize=8)
        vals = P.to_numpy()
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                if np.isfinite(vals[i, j]):
                    a.text(j, i, f"{vals[i, j]:.2f}", ha="center", va="center", fontsize=6,
                           color="white" if vals[i, j] < 0.5 * (vmin + vmax) else "black")
        a.set_title(f"{C.TARGETS[t]['label']} (mean R$^2$, spatial CV)", fontsize=9)
        fig.colorbar(im, ax=a, shrink=0.8)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def fig_obs_pred(best: pd.DataFrame, out, path: Path):
    import matplotlib.pyplot as plt
    ts = [t for t in C.TARGETS if t in set(best.target)]
    fig, axes = _grid(len(ts))
    for a, t in zip(axes, ts):
        r = best[best.target == t].iloc[0]
        ys, ps = [], []
        pattern = f"{r.fs}__{r.model}__k{int(r.k)}__fold*.npz"
        for npz in sorted(out("raw", "exp1", t, "x").parent.glob(pattern)):
            z = np.load(npz)
            ys.append(z["y"])
            ps.append(z["yhat"])
        if not ys:
            continue
        y, p = np.concatenate(ys), np.concatenate(ps)
        m = cvu.regression_metrics(y, p)
        a.scatter(y, p, s=3, alpha=0.35, color="#4C72B0", linewidths=0)
        lo, hi = np.nanmin([y.min(), p.min()]), np.nanmax([y.max(), p.max()])
        a.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        if C.TARGETS[t]["log"]:
            a.set_xscale("log")
            a.set_yscale("log")
        u = C.TARGETS[t]["unit"]
        a.set_xlabel(f"Observed {C.TARGETS[t]['label']}" + (f" ({u})" if u else ""), fontsize=9)
        a.set_ylabel("Predicted (out-of-fold)", fontsize=9)
        a.set_title(f"{C.FS_LABELS[r.fs]} + {C.MODEL_LABELS[r.model]}", fontsize=9)
        a.text(0.03, 0.97, f"R$^2$ = {m['R2']:.2f}\nRMSE = {m['RMSE']:.3g}\n"
               f"CCC = {m['CCC']:.2f}\nRPIQ = {m['RPIQ']:.2f}", transform=a.transAxes, va="top",
               fontsize=8, bbox=dict(fc="white", ec="0.8", lw=0.5))
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def fig_ksweep(s2: pd.DataFrame, path: Path):
    import matplotlib.pyplot as plt
    ts = [t for t in C.TARGETS if t in set(s2.target)]
    fig, axes = _grid(len(ts))
    styles = {"pcc": ("C0", "o"), "mi": ("C1", "s"), "relieff": ("C2", "^"), "mrmr": ("C3", "v"),
              "lasso": ("C4", "D"), "rfe": ("C5", "P"), "pca": ("C7", "x"), "ae": ("C8", "*")}
    for a, t in zip(axes, ts):
        st = s2[s2.target == t]
        ref = st[st.fs == "none"]
        model = st.model.iloc[0] if len(st) else ""
        for fs in [x for x in C.FS_METHODS if x != "none"]:
            g = st[st.fs == fs].sort_values("k")
            if not len(g):
                continue
            col, mk = styles.get(fs, ("k", "o"))
            ls = "--" if fs in ("pca", "ae") else "-"
            a.errorbar(g.k, g.R2_mean, yerr=g.R2_std / np.sqrt(g.n_folds), color=col, marker=mk,
                       ms=3.5, lw=1, ls=ls, capsize=1.5, label=C.FS_LABELS[fs])
        if len(ref):
            a.axhline(ref.R2_mean.iloc[0], color="k", lw=0.8, ls=":",
                      label=f"All {int(ref.k.iloc[0])} inputs")
        a.set_xlabel("Number of inputs $k$", fontsize=9)
        a.set_ylabel("Mean R$^2$ (spatial CV)", fontsize=9)
        a.set_title(f"{C.TARGETS[t]['label']} ({C.MODEL_LABELS.get(model, model)})", fontsize=9)
        a.tick_params(labelsize=8)
    h, l_ = axes[0].get_legend_handles_labels()
    if len(axes) > len(ts):                      # legend goes in the first empty panel
        axes[len(ts)].legend(h, l_, loc="center", fontsize=9, ncol=1, frameon=False)
    else:
        fig.legend(h, l_, loc="lower center", fontsize=8, ncol=5, frameon=False,
                   bbox_to_anchor=(0.5, -0.04))
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


PLACEHOLDER_FIGS = {
    "fig_heatmap_r2.pdf": "Experiment 1: FS x regressor mean R2 heatmaps (one panel per target)",
    "fig_obs_pred.pdf":
        "Experiment 1: observed vs out-of-fold predicted values, best pipeline per target",
    "fig_ksweep.pdf": "Experiment 2: mean R2 vs number of inputs k for every FS method",
    "fig_shap_heatmap.pdf": "SHAP: share of mean |SHAP| per input and target (best pipelines)",
}
for _t in C.TARGETS:
    _lab = C.TARGETS[_t]["label"]
    PLACEHOLDER_FIGS[f"fig_shap_beeswarm_{_t}.pdf"] = (
        f"SHAP beeswarm, best FS+ML pipeline for {_lab}")
    PLACEHOLDER_FIGS[f"fig_shap_dependence_{_t}.pdf"] = (
        f"SHAP dependence plots (top-3 inputs), {_lab}")


def placeholder_figure(path: Path, text: str, size=(8, 4.5)):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=size)
    ax = fig.add_axes([0.02, 0.04, 0.96, 0.92])
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linestyle("--")
        sp.set_color("0.6")
    ax.set_facecolor("#f4f4f4")
    ax.text(0.5, 0.58, "PLACEHOLDER", ha="center", va="center", fontsize=26, color="0.55",
            weight="bold")
    ax.text(0.5, 0.40, text, ha="center", va="center", fontsize=11, color="0.3", wrap=True)
    ax.text(0.5, 0.25, f"replace with outputs/figures/{path.name} produced by run_experiments.py",
            ha="center", va="center", fontsize=9, color="0.45", family="monospace")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def write_placeholders(table_dir: Path, fig_dir: Path, n_feat: int = 26, feats=None,
                       only_missing_figs: bool = False):
    for t in C.TARGETS:
        tab_matrix(None, t, "R2", table_dir / f"tab_r2_{t}.tex", n_feat)
        tab_matrix(None, t, "RMSE", table_dir / f"tab_rmse_{t}.tex", n_feat)
    tab_best(None, table_dir / "tab_best.tex")
    tab_ranks(None, "fs", table_dir / "tab_rank_fs.tex")
    tab_ranks(None, "model", table_dir / "tab_rank_ml.tex")
    tab_stability(None, None, table_dir / "tab_stability.tex")
    tab_selected(None, None, None, table_dir / "tab_selected.tex")
    tab_cost(None, table_dir / "tab_cost.tex")
    tab_hyper(None, None, table_dir / "tab_hyper_best.tex")
    tab_cvscheme(None, table_dir / "tab_cvscheme.tex")
    tab_temporal(None, table_dir / "tab_temporal.tex")
    for name, txt in PLACEHOLDER_FIGS.items():
        if only_missing_figs and (fig_dir / name).exists():
            continue
        placeholder_figure(fig_dir / name, txt)


def build_all(out, log=print):
    res_dir = out("results", "x").parent
    tdir, fdir = out("latex_tables", "x").parent, out("figures", "x").parent
    feats = None
    info_p = res_dir / "dataset_info.json"
    if info_p.exists():
        feats = json.load(open(info_p))["features"]
    n_feat = len(feats) if feats else 26
    s1p, f1p = res_dir / "exp1_summary.csv", res_dir / "exp1_folds.csv"
    # start from placeholders so every expected file exists; figures already written
    # (e.g. the SHAP plots of the shap stage) are kept
    write_placeholders(tdir, fdir, n_feat, feats, only_missing_figs=True)
    if s1p.exists():
        s1 = pd.read_csv(s1p)
        folds = pd.read_csv(f1p)
        best = pd.read_csv(res_dir / "exp1_best.csv")
        for t in C.TARGETS:
            tab_matrix(s1, t, "R2", tdir / f"tab_r2_{t}.tex", n_feat)
            tab_matrix(s1, t, "RMSE", tdir / f"tab_rmse_{t}.tex", n_feat)
        tab_best(best, tdir / "tab_best.tex")
        tab_ranks(s1, "fs", tdir / "tab_rank_fs.tex")
        tab_ranks(s1, "model", tdir / "tab_rank_ml.tex")
        tab_stability(folds, feats, tdir / "tab_stability.tex")
        tab_selected(folds, best, feats, tdir / "tab_selected.tex")
        tab_cost(folds, tdir / "tab_cost.tex")
        tab_hyper(folds, best, tdir / "tab_hyper_best.tex")
        fig_heatmap(s1, fdir / "fig_heatmap_r2.pdf")
        fig_obs_pred(best, out, fdir / "fig_obs_pred.pdf")
        log("outputs: Experiment 1 tables/figures written")
    if (res_dir / "exp2_summary.csv").exists():
        fig_ksweep(pd.read_csv(res_dir / "exp2_summary.csv"), fdir / "fig_ksweep.pdf")
        log("outputs: Experiment 2 figure written")
    if (res_dir / "exp3_comparison.csv").exists():
        tab_cvscheme(pd.read_csv(res_dir / "exp3_comparison.csv"), tdir / "tab_cvscheme.tex")
        log("outputs: Experiment 3 table written")
    if (res_dir / "exp4_temporal.csv").exists():
        tab_temporal(pd.read_csv(res_dir / "exp4_temporal.csv"), tdir / "tab_temporal.tex")
        log("outputs: Experiment 4 table written")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--placeholders",
                    help="directory in which to write placeholder tables/ and figures/")
    ap.add_argument("--out", help="results directory (default: outputs/ in the repository)")
    a = ap.parse_args()
    if a.placeholders:
        d = Path(a.placeholders)
        write_placeholders(d / "tables", d / "figures")
        return
    if a.out:
        C.OUT_DIR = Path(a.out).resolve()

    def _out(*parts):
        p = C.OUT_DIR.joinpath(*map(str, parts))
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    build_all(_out)


if __name__ == "__main__":
    main()
