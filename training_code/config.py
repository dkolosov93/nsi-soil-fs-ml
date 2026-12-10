"""Experimental settings for the NSI feature-selection x regression benchmark.

Most values can also be set from the command line (python -m training_code.run_experiments --help).
"""
import json as _json
import os as _os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "dataset"
NSI1_PATTERN = "NSItopsoil1*.csv"        # baseline survey (sampled 1978-1987, mostly 1979-1984)
NSI2_PATTERN = "NSItopsoil2*.csv"        # partial resampling (1994-2003)
OUT_DIR = ROOT / "outputs"

SEED = 42

# Routine agronomic soil tests used for nutrient and lime planning in England and Wales (RB209).
# log=True: modelled on the natural-log scale and back-transformed for evaluation.
TARGETS = {
    "SOC": dict(col="CARBON",     label="SOC",            unit="%",    log=True),
    "pH":  dict(col="PH",         label="pH",             unit="",     log=False),
    "P":   dict(col="P_OLSEN",    label="Olsen P",        unit="mg/L", log=True),
    "K":   dict(col="K_NITRATE",  label="Extractable K",  unit="mg/L", log=True),
    "Mg":  dict(col="MG_NITRATE", label="Extractable Mg", unit="mg/L", log=True),
}

# Aqua-regia ("pseudo-total") elements, ordered by atomic number. The order matters for the
# 1D-CNN, whose kernels then slide over chemically adjacent elements.
AQUA_REGIA = ["NA_ACID", "MG_ACID", "AL_ACID", "P_ACID", "K_ACID", "CA_ACID", "CR_ACID",
              "MN_ACID", "FE_ACID", "CO_ACID", "NI_ACID", "CU_ACID", "ZN_ACID", "SR_ACID",
              "CD_ACID", "BA_ACID", "PB_ACID"]
# 0.05 M EDTA-extractable trace elements, same order
EDTA = ["MN_EDTA", "CO_EDTA", "NI_EDTA", "CU_EDTA", "ZN_EDTA", "CD_EDTA", "PB_EDTA"]
# British National Grid, metres (the published NSI coordinates are offset by 1 km)
COORDS = ["EAST_NSI", "NORTH_NSI"]
INCLUDE_COORDS = True

# Columns measured on only part of the baseline survey (As, F, Hg, Mo, Se, V, Mo-EDTA) fail this
# rule and are dropped (zeros in the source files mean "not determined").
MAX_MISSING_FRAC = 0.10
# If True, the other agronomic targets join the predictor pool. Off by default: the whole
# routine-test panel is treated as unknown and inferred from geochemistry.
OTHER_TARGETS_AS_FEATURES = False
# False: complete-case analysis (rows with any missing predictor or target are dropped)
IMPUTE_MISSING = False

FS_METHODS = ["none", "pcc", "mi", "relieff", "mrmr", "lasso", "rfe", "pca", "ae"]
FS_LABELS = {"none": "None (all)", "pcc": "PCC", "mi": "MI", "relieff": "ReliefF",
             "mrmr": "mRMR", "lasso": "LASSO", "rfe": "RFE-RF", "pca": "PCA", "ae": "AE"}
FS_FAMILY = {"none": "Baseline", "pcc": "Filter", "mi": "Filter", "relieff": "Filter",
             "mrmr": "Filter", "lasso": "Embedded", "rfe": "Wrapper",
             "pca": "Extraction", "ae": "Extraction"}
K_MAIN = 10                                        # measurement budget, Experiment 1
K_SWEEP = [1, 2, 3, 4, 6, 8, 10, 12, 15, 20]       # Experiment 2
RELIEFF_NEIGHBOURS = 10
MI_NEIGHBOURS = 3
MRMR_MAX_SAMPLES = 3000        # subsample for the feature-feature MI (redundancy) matrix
RFE_TREES = 150
AE_HIDDEN = (64, 32)

MODELS = ["ridge", "knn", "svr", "dt", "rf", "xgb", "mlp", "dnn", "cnn1d"]
OPTIONAL_MODELS = ["lgbm"]     # only with --models ... lgbm
MODEL_LABELS = {"ridge": "Ridge", "knn": "kNN", "svr": "SVR", "dt": "DT", "rf": "RF",
                "xgb": "XGB", "lgbm": "LGBM", "mlp": "MLP", "dnn": "DNN", "cnn1d": "1D-CNN"}
TREE_MODELS = {"dt", "rf", "xgb", "lgbm"}
DL_MODELS = {"mlp", "dnn", "cnn1d"}
# Randomised-search iterations per model (inner CV); the networks use fixed architectures
N_ITER = {"ridge": 15, "knn": 20, "svr": 12, "dt": 25, "rf": 12, "xgb": 20, "lgbm": 20}
DL_TUNE = False                # True: small random search over lr, dropout and width
DL = dict(lr=1e-3, weight_decay=1e-5, batch_size=64, max_epochs=300, patience=25,
          val_frac=0.15, dropout=0.2)

CV_SCHEME = "spatial"          # "spatial" (block CV) or "random"
N_OUTER = 10
N_INNER = 3
BLOCK_SIZE_M = 50_000          # 50 km blocks, much larger than the 5 km NSI grid
TOP_N_EXP3 = 3                 # pipelines per target re-run under random CV (Experiment 3)
EXP4_CAMPAIGN = "1996-97 (grassland)"   # resampling campaign used as external test (Experiment 4)

SHAP_N_EXPLAIN_TREE = 2000
SHAP_N_EXPLAIN_AGNOSTIC = 500
SHAP_N_BACKGROUND = 100
SHAP_TOP_DEPENDENCE = 3

SMEARING = False               # Duan smearing on back-transformation (off: median predictions)

# run_experiments exports command-line overrides here so that parallel workers, which
# re-import this module, see the same settings. Keep this block last.
_ov = _os.environ.get("NSI_CONFIG_OVERRIDES")
if _ov:
    for _k, _v in _json.loads(_ov).items():
        globals()[_k] = Path(_v) if _k.endswith("_DIR") else _v
