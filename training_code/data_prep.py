"""Loading, cleaning and describing the NSI topsoil data.

In the LandIS files a value of 0 means "not determined", so zeros become NaN in every analytical
column. NSItopsoil2 holds three resampling campaigns (see inter_survey_consistency()).
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from training_code import config as C

ANALYTICAL_SUFFIXES = ("_ACID", "_EDTA", "_NITRATE", "_OLSEN")

PRETTY = {
    "EAST_NSI": "Easting", "NORTH_NSI": "Northing", "PH": "pH", "CARBON": "SOC",
    "P_OLSEN": "Olsen P", "K_NITRATE": "K (NH$_4$NO$_3$)", "MG_NITRATE": "Mg (NH$_4$NO$_3$)",
}


def pretty_name(col: str, latex: bool = False) -> str:
    """Human-readable feature name, e.g. AL_ACID -> Al (AR), CU_EDTA -> Cu (EDTA)."""
    if col in PRETTY:
        name = PRETTY[col]
        return name if latex else name.replace("$_4$", "4").replace("$_3$", "3").replace("$", "")
    if col.endswith("_ACID"):
        return col.split("_")[0].capitalize() + " (AR)"
    if col.endswith("_EDTA"):
        return col.split("_")[0].capitalize() + " (EDTA)"
    return col


def unit_of(col: str) -> str:
    if col.endswith("_ACID"):
        return "mg/kg"
    if col.endswith(("_EDTA", "_NITRATE", "_OLSEN")):
        return "mg/L"
    if col == "CARBON":
        return "%"
    if col in ("EAST_NSI", "NORTH_NSI"):
        return "m"
    return "-"


def find_csv(explicit: str | None, pattern: str) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    hits = sorted(glob.glob(str(C.DATA_DIR / pattern)))
    if not hits:
        raise FileNotFoundError(f"No file matching {pattern} in {C.DATA_DIR}. "
                                f"Copy the NSI csv files there or pass --nsi1/--nsi2.")
    return Path(hits[0])


def load_nsi(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    analytical = [c for c in df.columns if c.endswith(ANALYTICAL_SUFFIXES) or c in ("PH", "CARBON")]
    for c in analytical:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[df[c] <= 0, c] = np.nan
    df["SAMPLE_DATE"] = pd.to_datetime(df["SAMPLE_DAT"].astype(str).str.strip(),
                                       format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
    df["YEAR"] = df["SAMPLE_DATE"].dt.year
    return df


def t2_campaign(df2: pd.DataFrame) -> pd.Series:
    """Label the sampling campaign of each NSItopsoil2 record from its sample number."""
    s = df2["SAMPLE_NO"].astype(str).str.strip()
    lab = np.where(s.str.upper().str.startswith("NO SAMPLE"), "No sample",
          np.where(s.str.startswith("SSHQ"), "2002-03 (other land uses)",
          np.where(s.str.contains("/97"), "1996-97 (grassland)", "1994-95 (arable/ley)")))
    return pd.Series(lab, index=df2.index, name="CAMPAIGN")


def candidate_features(df1: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    """Apply the missingness rule to the predictor pool; return the kept columns and a report."""
    pool = list(C.AQUA_REGIA) + list(C.EDTA)
    if C.OTHER_TARGETS_AS_FEATURES:
        pool += [v["col"] for v in C.TARGETS.values()]
    # report on all analytical columns so the excluded ones are documented too
    allcols = [c for c in df1.columns if c.endswith(ANALYTICAL_SUFFIXES) or c in ("PH", "CARBON")]
    rep = pd.DataFrame({"column": allcols,
                        "missing_frac": [df1[c].isna().mean() for c in allcols]})
    rep["in_pool"] = rep["column"].isin(pool)
    rep["kept"] = rep["in_pool"] & (rep["missing_frac"] <= C.MAX_MISSING_FRAC)
    kept = [c for c in pool if c in set(rep.loc[rep["kept"], "column"])]
    if C.INCLUDE_COORDS:
        kept = kept + list(C.COORDS)
    return kept, rep


def build_analysis_table(df1: pd.DataFrame, targets: list[str] | None = None):
    """Complete-case table with all targets and kept predictors (same rows for every target)."""
    targets = targets or list(C.TARGETS)
    feats, rep = candidate_features(df1)
    tcols = [C.TARGETS[t]["col"] for t in targets]
    feats = [f for f in feats if f not in tcols]
    need = list(dict.fromkeys(feats + tcols))
    if C.IMPUTE_MISSING:
        ok = df1[tcols].notna().all(axis=1)
    else:
        ok = df1[need].notna().all(axis=1)
    tab = df1.loc[ok, ["NSI_ID", "YEAR", "LAB_ID"] + need].reset_index(drop=True)
    info = dict(n_raw=len(df1), n_analysis=len(tab), n_features=len(feats),
                features=feats, targets=tcols, missing_report=rep)
    return tab, feats, info


def transform_features(X: pd.DataFrame | np.ndarray, cols: list[str]) -> np.ndarray:
    """Natural log of the (right-skewed) concentrations; coordinates are left as they are."""
    X = np.asarray(X, dtype=float).copy()
    for j, c in enumerate(cols):
        if c not in C.COORDS:
            X[:, j] = np.log(X[:, j])
    return X


def descriptive_stats(tab: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        s = tab[c].astype(float)
        rows.append(dict(variable=c, name=pretty_name(c), unit=unit_of(c), n=int(s.notna().sum()),
                         mean=s.mean(), sd=s.std(), min=s.min(), q25=s.quantile(.25),
                         median=s.median(), q75=s.quantile(.75), max=s.max(),
                         cv=100 * s.std() / s.mean(), skew=s.skew()))
    return pd.DataFrame(rows)


def inter_survey_consistency(df1: pd.DataFrame, df2: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Paired-site comparison (same NSI_ID) of baseline vs resampled values per campaign.

    A median ratio far from 1 for elements that change little over ~15 years (e.g. Ca, Sr, Al)
    points to a change of analytical method rather than a real change in the soil.
    """
    d2 = df2.copy()
    d2["CAMPAIGN"] = t2_campaign(d2)
    m = df1.merge(d2, on="NSI_ID", suffixes=("_1", "_2"))
    rows = []
    for camp, g in m.groupby("CAMPAIGN"):
        if camp == "No sample":
            continue
        for c in cols:
            if f"{c}_1" not in g or f"{c}_2" not in g:
                continue
            a, b = g[f"{c}_1"], g[f"{c}_2"]
            ok = a.notna() & b.notna()
            if ok.sum() < 30:
                continue
            la, lb = np.log(a[ok]), np.log(b[ok])
            rows.append(dict(campaign=camp, variable=c, name=pretty_name(c), n=int(ok.sum()),
                             median_ratio=float(np.exp(np.median(lb - la))),
                             spearman=float(pd.Series(la.values).corr(pd.Series(lb.values),
                                                                      method="spearman"))))
    return pd.DataFrame(rows)


def fmt_num(x: float) -> str:
    if pd.isna(x):
        return "--"
    ax = abs(x)
    if ax >= 1000:
        return f"{x:,.0f}".replace(",", "\\,")
    if ax >= 100:
        return f"{x:.0f}"
    if ax >= 10:
        return f"{x:.1f}"
    return f"{x:.2f}"


def latex_descriptive(desc: pd.DataFrame, path: Path):
    lines = [r"\begin{tabularx}{\fulllength}{lcrrrrrrrr}", r"\toprule",
             r"\textbf{Variable} & \textbf{Unit} & \textbf{Mean} & \textbf{SD} & \textbf{Min} & "
             r"\textbf{Q1} & \textbf{Median} & \textbf{Q3} & \textbf{Max} & \textbf{Skew} \\",
             r"\midrule"]
    tcols = [v["col"] for v in C.TARGETS.values()]
    first_pred = True
    lines.append(r"\multicolumn{10}{l}{\textit{Targets}} \\")
    for _, r in desc.iterrows():
        if r["variable"] not in tcols and first_pred:
            lines.append(r"\midrule")
            lines.append(r"\multicolumn{10}{l}{\textit{Candidate predictors}} \\")
            first_pred = False
        unit = (r["unit"].replace("mg/kg", "mg\\,kg$^{-1}$").replace("mg/L", "mg\\,L$^{-1}$")
                .replace("%", "\\%"))
        unit = "--" if unit == "-" else unit
        lines.append(f"{pretty_name(r['variable'], latex=True)} & {unit} & {fmt_num(r['mean'])} & "
                     f"{fmt_num(r['sd'])} & {fmt_num(r['min'])} & {fmt_num(r['q25'])} & "
                     f"{fmt_num(r['median'])} & {fmt_num(r['q75'])} & {fmt_num(r['max'])} & "
                     f"{r['skew']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def latex_intersurvey(cons: pd.DataFrame, path: Path, variables: list[str]):
    camps = ["1994-95 (arable/ley)", "1996-97 (grassland)", "2002-03 (other land uses)"]
    short = {"1994-95 (arable/ley)": "1994--95", "1996-97 (grassland)": "1996--97",
             "2002-03 (other land uses)": "2002--03"}
    head = " & ".join([rf"\multicolumn{{3}}{{c}}{{\textbf{{{short[c]}}}}}" for c in camps])
    lines = [r"\begin{tabularx}{\fulllength}{l" + "rcc" * len(camps) + "}", r"\toprule",
             r"\textbf{Variable} & " + head + r" \\",
             " ".join([rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(camps))]),
             " & " + " & ".join([r"$n$ & Ratio & $\rho$"] * len(camps)) + r" \\", r"\midrule"]
    for v in variables:
        cells = []
        for cp in camps:
            r = cons[(cons.campaign == cp) & (cons.variable == v)]
            if len(r):
                r = r.iloc[0]
                cells += [f"{int(r.n)}", f"{r.median_ratio:.2f}", f"{r.spearman:.2f}"]
            else:
                cells += ["--", "--", "--"]
        lines.append(pretty_name(v, latex=True) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_study_area(tab: pd.DataFrame, fold_id: np.ndarray, path: Path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    fig, ax = plt.subplots(1, 2, figsize=(10, 6.2), constrained_layout=True)
    e, n = tab["EAST_NSI"] / 1000, tab["NORTH_NSI"] / 1000
    sc = ax[0].scatter(e, n, c=np.log10(tab["CARBON"]), s=4, cmap="viridis", linewidths=0)
    cb = fig.colorbar(sc, ax=ax[0], shrink=0.7)
    cb.set_label("log$_{10}$ SOC (%)")
    ax[0].set_title("(a) NSI baseline sites used (n = %d)" % len(tab), fontsize=10)
    k = int(fold_id.max()) + 1
    cmap = ListedColormap(plt.get_cmap("tab10").colors[:k])
    ax[1].scatter(e, n, c=fold_id, s=4, cmap=cmap, linewidths=0)
    bs = C.BLOCK_SIZE_M / 1000
    for x in np.arange(np.floor(e.min() / bs) * bs, e.max() + bs, bs):
        ax[1].axvline(x, color="0.85", lw=0.4, zorder=0)
    for y in np.arange(np.floor(n.min() / bs) * bs, n.max() + bs, bs):
        ax[1].axhline(y, color="0.85", lw=0.4, zorder=0)
    ax[1].set_title(f"(b) {int(bs)} km spatial blocks assigned to {k} CV folds", fontsize=10)
    for a in ax:
        a.set_aspect("equal")
        a.set_xlabel("Easting (km, BNG)")
        a.set_ylabel("Northing (km, BNG)")
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def plot_target_distributions(tab: pd.DataFrame, path: Path):
    import matplotlib.pyplot as plt
    ts = list(C.TARGETS)
    fig, axes = plt.subplots(2, len(ts), figsize=(2.6 * len(ts), 4.6), constrained_layout=True)
    for j, t in enumerate(ts):
        meta = C.TARGETS[t]
        y = tab[meta["col"]].astype(float)
        axes[0, j].hist(y, bins=50, color="#4C72B0")
        unit = f" ({meta['unit']})" if meta["unit"] else ""
        axes[0, j].set_title(f"{meta['label']}" + unit, fontsize=9)
        yt = np.log(y) if meta["log"] else y
        axes[1, j].hist(yt, bins=50, color="#55A868")
        axes[1, j].set_title(("ln " if meta["log"] else "") + meta["label"] + " (model scale)",
                             fontsize=9)
        for a in axes[:, j]:
            a.tick_params(labelsize=7)
    axes[0, 0].set_ylabel("Count")
    axes[1, 0].set_ylabel("Count")
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)
