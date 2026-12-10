# Feature selection and machine-learning regression for routine soil tests

Code for the article "Feature Selection and Machine-Learning Regression for Predicting Routine
Agronomic Soil Tests from Geochemical Measurements: A Benchmark on the National Soil Inventory
of England and Wales".

The code predicts five routine soil tests (SOC, pH, Olsen P, NH4NO3-extractable K and Mg) from
24 geochemical measurements (17 aqua-regia elements and 7 EDTA-extractable trace elements) plus
location. It compares 9 feature-selection or extraction options with 9 regressors under nested
spatial-block cross-validation, then explains the best pipeline of each target with SHAP.

| Feature selection / extraction (`--fs`) | Regressors (`--models`) |
|---|---|
| `none` all 26 inputs (baseline) | `ridge` ridge regression (linear baseline) |
| `pcc` Pearson-correlation filter | `knn` k-nearest neighbours |
| `mi` mutual-information filter | `svr` support vector regression (RBF) |
| `relieff` RReliefF filter | `dt` decision tree (CART) |
| `mrmr` minimum redundancy, maximum relevance | `rf` random forest |
| `lasso` LASSO regularisation path (embedded) | `xgb` XGBoost |
| `rfe` recursive feature elimination with RF (wrapper) | `mlp` shallow neural network |
| `pca` principal component analysis (extraction) | `dnn` deep fully connected network |
| `ae` autoencoder bottleneck (extraction) | `cnn1d` 1D convolutional network |
|  | `lgbm` LightGBM (optional, not in the default grid) |

## Install

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The CPU build of PyTorch is enough. A CUDA build is used automatically when a GPU is present.

## Data

The LandIS NSI topsoil data are not redistributed here. See [dataset/README.md](dataset/README.md)
for where to obtain them and where to put the two files.

## Run

All commands run from the repository root.

```bash
python -m training_code.run_experiments --stage all --quick   # smoke test, writes outputs_quick/
python -m training_code.run_experiments --stage all           # full study, writes outputs/
python -m training_code.run_experiments --help                # stages and options
```

The stages are `prep`, `exp1` (FS x regressor grid), `exp2` (measurement-budget sweep),
`exp3` (random vs spatial CV), `exp4` (transfer to the resampling), `shap` and `outputs`.
Each stage reuses the cached results of the earlier ones, and an interrupted run resumes from the
per-fold files in `outputs/raw/`. Use `--overwrite` after changing the predictors, targets or
CV design. All settings are in `training_code/config.py`.

To rebuild the tables and figures from saved results only:

```bash
python -m eval_code.make_outputs              # reads and writes outputs/
python -m eval_code.make_outputs --out DIR    # another results directory
```

## Layout

```
dataset/          data description (the CSV files go here)
training_code/
  config.py           all experimental settings
  data_prep.py        loading, cleaning, descriptive and inter-survey tables, maps
  cv_utils.py         spatial blocks, folds, metrics, selection stability
  fs_methods.py       feature selection and extraction methods
  models.py           regressors and hyper-parameter search spaces
  nn_models.py        PyTorch MLP, DNN, 1D-CNN and autoencoder
  run_experiments.py  stages, caching and parallel execution
eval_code/
  shap_analysis.py    SHAP explanations and plots
  make_outputs.py     LaTeX tables and figures
```

## Citation

Feature Selection and Machine-Learning Regression for Predicting Routine Agronomic Soil Tests from
Geochemical Measurements: A Benchmark on the National Soil Inventory of England and Wales.
AgriEngineering, under review.

## Licence

Apache License 2.0, see [LICENSE](LICENSE).
