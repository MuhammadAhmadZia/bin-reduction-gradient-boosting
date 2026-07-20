"""
04_run_cross_library_comparison.py
---------------------------------
Evaluate CatBoost, LightGBM, and XGBoost on the same dense features, the same
five folds, and with the same carbon tracking, within a single session so that
timing and emission figures are directly comparable.

Each library is run at its default bin setting and at 64 bins, so the effect of
bin reduction can be measured per library.

Inputs : dense_cache/{dataset}_dense.npz  (from 02_build_dense_features.py)
Outputs: results/tables/B4_all_libraries_all_runs.csv
         results/tables/B4_all_libraries_summary.csv
"""
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from codecarbon import EmissionsTracker

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
CACHE = os.path.join(ROOT, "dense_cache")
OUT_TBL = os.path.join(ROOT, "results", "tables")

DATASETS = ["Drugs.com", "WebMD"]
N_FOLDS = 5
SEED = 42
N_EST = 600
DEPTH = 6
LR = 0.05
L2 = 6.0


def make_models():
    """Model constructors. The boolean flags whether the model needs scaling."""
    return {
        "Ridge": (lambda: Ridge(alpha=1.0, random_state=SEED), True),
        "CatBoost": (lambda: CatBoostRegressor(
            iterations=N_EST, depth=DEPTH, learning_rate=LR, l2_leaf_reg=L2,
            random_seed=SEED, verbose=0), False),
        "CatBoost_64": (lambda: CatBoostRegressor(
            iterations=N_EST, depth=DEPTH, learning_rate=LR, l2_leaf_reg=L2,
            border_count=64, random_seed=SEED, verbose=0), False),
        "LightGBM": (lambda: lgb.LGBMRegressor(
            n_estimators=N_EST, max_depth=DEPTH, num_leaves=2 ** DEPTH - 1,
            learning_rate=LR, reg_lambda=L2, max_bin=255,
            random_state=SEED, n_jobs=-1, verbose=-1), False),
        "LightGBM_64": (lambda: lgb.LGBMRegressor(
            n_estimators=N_EST, max_depth=DEPTH, num_leaves=2 ** DEPTH - 1,
            learning_rate=LR, reg_lambda=L2, max_bin=64,
            random_state=SEED, n_jobs=-1, verbose=-1), False),
        "XGBoost": (lambda: xgb.XGBRegressor(
            n_estimators=N_EST, max_depth=DEPTH, learning_rate=LR, reg_lambda=L2,
            tree_method="hist", max_bin=256,
            random_state=SEED, n_jobs=-1, verbosity=0), False),
        "XGBoost_64": (lambda: xgb.XGBRegressor(
            n_estimators=N_EST, max_depth=DEPTH, learning_rate=LR, reg_lambda=L2,
            tree_method="hist", max_bin=64,
            random_state=SEED, n_jobs=-1, verbosity=0), False),
    }


def main():
    os.makedirs(OUT_TBL, exist_ok=True)
    rows = []

    for ds in DATASETS:
        path = os.path.join(CACHE, f"{ds}_dense.npz")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found. Run 02_build_dense_features.py first."
            )
        data = np.load(path, allow_pickle=True)
        X, y = data["X"], data["y"]
        print(f"\n{'=' * 60}\n{ds}: X={X.shape}\n{'=' * 60}")

        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        for model_name, (ctor, needs_scaling) in make_models().items():
            for fold, (tr, te) in enumerate(kf.split(X), 1):
                Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
                if needs_scaling:
                    scaler = StandardScaler().fit(Xtr)
                    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)

                tracker = EmissionsTracker(log_level="error", save_to_file=False)
                tracker.start()
                t0 = time.time()
                model = ctor()
                model.fit(Xtr, ytr)
                train_time = time.time() - t0
                emissions = tracker.stop() or 0.0

                ptr, pte = model.predict(Xtr), model.predict(Xte)
                train_r2, test_r2 = r2_score(ytr, ptr), r2_score(yte, pte)
                rows.append({
                    "dataset": ds,
                    "model": model_name,
                    "fold": fold,
                    "train_R2": train_r2,
                    "test_R2": test_r2,
                    "train_RMSE": mean_squared_error(ytr, ptr) ** 0.5,
                    "test_RMSE": mean_squared_error(yte, pte) ** 0.5,
                    "train_MAE": mean_absolute_error(ytr, ptr),
                    "test_MAE": mean_absolute_error(yte, pte),
                    "overfit_gap_R2": train_r2 - test_r2,
                    "train_time_sec": train_time,
                    "emissions_kgCO2": emissions,
                })
                print(f"  {model_name:14s} fold {fold}: test R2={test_r2:.4f}  "
                      f"time={train_time:6.1f}s  CO2={emissions:.2e}")

    df = pd.DataFrame(rows)
    runs_path = os.path.join(OUT_TBL, "B4_all_libraries_all_runs.csv")
    df.to_csv(runs_path, index=False)

    summary = (df.groupby(["dataset", "model"])
               .agg(test_R2_mean=("test_R2", "mean"),
                    test_R2_std=("test_R2", "std"),
                    test_RMSE_mean=("test_RMSE", "mean"),
                    test_MAE_mean=("test_MAE", "mean"),
                    overfit_gap_mean=("overfit_gap_R2", "mean"),
                    time_mean=("train_time_sec", "mean"),
                    time_std=("train_time_sec", "std"),
                    co2_mean=("emissions_kgCO2", "mean"))
               .round(6).reset_index())
    summary_path = os.path.join(OUT_TBL, "B4_all_libraries_summary.csv")
    summary.to_csv(summary_path, index=False)

    print(f"\n{'=' * 60}\nSUMMARY\n{'=' * 60}")
    print(summary.to_string(index=False))

    print(f"\n{'=' * 60}\nBIN REDUCTION (default -> 64), per library\n{'=' * 60}")
    for ds in DATASETS:
        print(f"\n{ds}:")
        for base, red in [("CatBoost", "CatBoost_64"),
                          ("LightGBM", "LightGBM_64"),
                          ("XGBoost", "XGBoost_64")]:
            b = summary[(summary.dataset == ds) & (summary.model == base)]
            r = summary[(summary.dataset == ds) & (summary.model == red)]
            if len(b) and len(r):
                b, r = b.iloc[0], r.iloc[0]
                d_time = 100 * (b.time_mean - r.time_mean) / b.time_mean
                d_co2 = 100 * (b.co2_mean - r.co2_mean) / b.co2_mean
                d_r2 = r.test_R2_mean - b.test_R2_mean
                print(f"  {base:9s}: time -{d_time:5.1f}%  CO2 -{d_co2:5.1f}%  "
                      f"dTestR2 {d_r2:+.4f}")

    print(f"\nSaved:\n  {runs_path}\n  {summary_path}")


if __name__ == "__main__":
    main()
