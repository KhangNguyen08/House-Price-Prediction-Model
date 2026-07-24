# Housing Price Prediction 🏠

Solution for the Kaggle [House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/home-data-for-ml-course) competition, combining hand-tuned feature engineering, a data-driven target-encoding search, and a 5-model ensemble.

## 1. Data cleaning

- Fixed inconsistent category labels (e.g. `"Brk Cmn"` → `"BrkComm"` in `Exterior2nd`).
- Missing values filled contextually: `"None"` for categorical features where NA means "not present" (pool, alley, garage, basement, etc.), `0` for the matching numeric features.
- Ordinal quality/condition scales (`ExterQual`, `HeatingQC`, `BsmtExposure`, `GarageFinish`, ...) mapped to integers reflecting their real order, instead of being treated as unordered categories.

## 2. Feature engineering — from ~70 candidates down to 16

The first version of this project pulled in close to **70 candidate engineered features**, inspired by feature-engineering ideas from other public notebooks (age-related features, area aggregations, quality interactions, ratios, etc.). Testing every subset of 70 features exhaustively (C(70,1) + C(70,2) + ... + C(70,70)) is computationally infeasible, so the selection was done in stages:

1. **Fast manual pass on ~30 features.** These were adapted directly from a reference notebook. Since they were already reasonably well-motivated, they were filtered quickly by eye/quick CV runs rather than a full search.
2. **Combinatorial search on the remaining features.** For the rest of the pool, single features were first tested one at a time (C1) with a simple model, then in pairs and triples (C2, C3), tracking which features kept showing up in the best-performing combinations. This narrowed the pool down to roughly **20 features**.
3. **Grouped testing.** The ~20 remaining features were split into smaller groups of related features (e.g. bathroom/room ratios, neighborhood aggregates, "has X" amenity flags), and each group was trained/evaluated separately to see which groups actually helped.
4. **Final cut.** This left **12 features** that consistently helped, plus **4 extra features** added afterward based on domain reasoning (see below) — **16 new features in total**.

**Final 12 selected features:**
- `TotalBathrooms`, `BathPerRoom` — combined bathroom count and bathrooms-per-room ratio.
- `HasPool`, `HasGarage`, `HasBsmt`, `HasFireplace`, `Has2ndFloor`, `AmenityCount` — binary amenity flags plus a summed amenity score.
- `Neighborhood_MeanLotArea`, `NeighborhoodMedianGrLivArea`, `Neighborhood_Count` — neighborhood-level aggregates (mean lot size, median living area, number of houses in the neighborhood), computed on the training split only to avoid leakage.
- `TotalSF` — total finished square footage (basement + 1st floor + 2nd floor).

**4 additional features** (added later, after some earlier formulas were reconsidered):
- `OverallGrade` = `OverallQual × OverallCond`
- `GarageGrade` = `GarageQual × GarageCond`
- `IsNewHouse` = 1 if `YearBuilt == YrSold`
- `BsmtFinRatio` = `(BsmtFinSF1 + BsmtFinSF2) / TotalBsmtSF`

### What changed vs. the original reference ideas

A few formulas were revised from the version first adapted from the reference notebook:
- Bathroom count and per-room ratio were kept, but the ratio's denominator is guarded against 0 (`TotRmsAbvGrd.replace(0, np.nan)`) instead of a naive `+1`, to avoid silently compressing the ratio for small houses.
- Instead of separate age/age² features, effort was redirected into the amenity-flag group (`Has*` + `AmenityCount`) and neighborhood aggregates, which tested better in the grouped-search stage.
- `BsmtFinRatio` uses both finished basement areas (`BsmtFinSF1 + BsmtFinSF2`) over total basement area, with a 0-safe denominator and a `0` fallback for houses with no basement, rather than only `BsmtFinSF1`.

## 3. Categorical encoding strategy

Instead of a single blanket encoding (drop, or one-hot everything), categorical columns were split into three tiers:

1. **Ordinal features first.** Any column with a genuine order (quality/condition scales, `LotShape`, `Utilities`, `LandSlope`, `PavedDrive`) was manually mapped to integers (see `ordinal_mappings` in the notebook), since this preserves more information than treating them as unordered.
2. **M-Estimate (target) encoding for a shortlisted set of ~10 columns.** These were columns judged likely to carry strong, non-linear relationships with `SalePrice` (mostly higher-cardinality nominal columns like `Neighborhood`, `Exterior1st/2nd`, `Condition1/2`, `HouseStyle`, `MSSubClass`, `SaleType`, `RoofMatl`, `Functional`) — good target-encoding candidates because a plain ordinal/one-hot code can't capture that kind of relationship, while target encoding directly estimates it.
3. **Everything else as nominal (label-encoded).** The remaining low-cardinality categorical columns were passed through `sklearn`'s `OrdinalEncoder` (arbitrary integer codes), which is sufficient for the tree-based models used here.

**Choosing which of the ~10 shortlisted columns actually get M-Estimate encoding:** rather than assuming all 10 should be encoded, every subset size from 1 to 10 columns was tried (with a `CrossFoldEncoder` — 5-fold, out-of-fold M-Estimate encoding to avoid leakage — feeding a simple model), and RMSE was compared against a no-target-encoding baseline (RMSE ≈ 0.11491). The full experiment log is in `target_encoding_report.xlsx` (one sheet per subset size).

The best-performing subset was **6 columns**: `Condition1, Condition2, HouseStyle, MSSubClass, Exterior1st, Exterior2nd` (RMSE ≈ 0.11335, the largest improvement over baseline across all tested sizes). `Neighborhood`, `Functional`, `SaleType`, and `RoofMatl` — despite being reasonable candidates — did not make the final cut and are label-encoded instead.

## 4. Models & ensemble

| Model | Library |
|---|---|
| XGBoost | `xgboost.XGBRegressor` |
| LightGBM | `lightgbm.LGBMRegressor` |
| CatBoost | `catboost.CatBoostRegressor` |
| Extra Trees | `sklearn.ensemble.ExtraTreesRegressor` |
| Neural Network | `tensorflow.keras`, 2 hidden layers with BatchNorm + Dropout |

Hyperparameters for all 5 models were tuned with **Optuna**. Final predictions are a **weighted average** of all 5 models' outputs, with weights chosen by trying several candidate weight sets (`weight_variations` in the notebook).

## 5. Known limitation & next steps

The 5 models' predictions currently correlate around **95–98%** with each other, meaning the ensemble is not as diverse as it could be — most of the "ensemble gain" comes from averaging out noise rather than genuinely different perspectives on the data. Planned next step: train each model on a **different feature subset / independently engineered feature set** (rather than the same `final_X` for all 5), so the models make more decorrelated errors and the blended result improves further.

## Repo structure

```
.
├── housing-price-full-prediction.ipynb   # Main notebook: cleaning -> feature engineering -> encoding -> training -> submission
├── target_encoding_report.xlsx           # Full experiment log for the M-Estimate column-subset search (1-10 columns)
├── requirements.txt                      # Python dependencies
└── README.md
```

## Setup

```bash
git clone https://github.com/<username>/housing-price-prediction.git
cd housing-price-prediction
pip install -r requirements.txt
```

## Data

The notebook was written to run on Kaggle, reading from:
```
/kaggle/input/competitions/home-data-for-ml-course/train.csv
/kaggle/input/competitions/home-data-for-ml-course/test.csv
```

To run locally, download the data from the competition page and update the paths in the "Load Data" cell, e.g.:
```python
train_data = pd.read_csv("data/train.csv", index_col="Id")
test_data = pd.read_csv("data/test.csv", index_col="Id")
```

## Running the notebook

```bash
jupyter notebook housing-price-full-prediction.ipynb
```

Run all cells top to bottom. The final cell writes `submission.csv` for Kaggle submission.

## License

MIT
