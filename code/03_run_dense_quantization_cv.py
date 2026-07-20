"""
run_dense_quantization_cv.py
----------------------------
Cross-validated bin-wise CatBoost quantization study on the cached dense
feature matrices (MiniLM embeddings + text stats + tabular). Because these
features are continuous and high-cardinality, the max_bin knob has a real,
measurable effect on the accuracy-energy trade-off.

Correctness / honesty properties:
  * StandardScaler fit on the train fold only (embeddings are precomputed
    deterministically, so no text leakage).
  * Train AND test metrics recorded every fold -> overfitting always visible.
  * CatBoost uses early stopping (internal validation split) + l2 regularization.
  * CodeCarbon wraps each fit.

Models per dataset:
    Ridge (dense baseline)
    CatBoost (default bins)
    CatBoost with max_bin in {64, 128, 255}

Folds: Drugs.com 5, Druglib.com 10, WebMD 5

Outputs (under RESULTS_DIR/06_tables and /07_figures): same as before.
"""
import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import ttest_rel, wilcoxon

from catboost import CatBoostRegressor, Pool
import codecarbon

warnings.filterwarnings("ignore")

BASE = os.environ.get("RESEARCH_DATA_DIR",
                      "/content/drive/MyDrive/MYResearchWork")
RESULTS = os.environ.get("RESEARCH_RESULTS_DIR", os.path.join(BASE, "results_v2"))
CACHE_DIR = os.path.join(BASE, "dense_cache")
TBL = os.path.join(RESULTS, "06_tables")
FIG = os.path.join(RESULTS, "07_figures")
os.makedirs(TBL, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

DATASETS = ["Drugs.com", "Druglib.com", "WebMD"]
KFOLDS = {"Drugs.com": 5, "Druglib.com": 10, "WebMD": 5}
BINS = [64, 128, 255]
MODELS = ["Ridge", "CatBoost"] + [f"QCatBoost_{b}" for b in BINS]
SEED = 42

CB_COMMON = dict(
    iterations=600,
    depth=6,
    learning_rate=0.05,
    l2_leaf_reg=6.0,
    random_seed=SEED,
    early_stopping_rounds=40,
    verbose=0,
)


def load_dense(ds):
    path = os.path.join(CACHE_DIR, f"{ds}_dense.npz")
    if not os.path.exists(path):
        return None, None
    d = np.load(path, allow_pickle=True)
    return d["X"], d["y"]


def build_model(name):
    if name == "Ridge":
        return Ridge(alpha=1.0, random_state=SEED)
    if name == "CatBoost":
        return CatBoostRegressor(**CB_COMMON)
    if name.startswith("QCatBoost_"):
        b = int(name.split("_")[1])
        return CatBoostRegressor(max_bin=b, **CB_COMMON)
    raise ValueError(name)


def fit_predict(name, Xtr, ytr, Xte):
    if name == "Ridge":
        mdl = build_model(name)
        mdl.fit(Xtr, ytr)
        return mdl.predict(Xtr), mdl.predict(Xte)
    Xtr2, Xval, ytr2, yval = train_test_split(
        Xtr, ytr, test_size=0.15, random_state=SEED)
    mdl = build_model(name)
    mdl.fit(Pool(Xtr2, ytr2), eval_set=Pool(Xval, yval))
    return mdl.predict(Xtr), mdl.predict(Xte)


def metrics(y, p):
    mse = mean_squared_error(y, p)
    return np.sqrt(mse), mean_absolute_error(y, p), r2_score(y, p)


def main():
    all_rows = []

    for ds in DATASETS:
        X, y = load_dense(ds)
        if X is None:
            print(f"[WARN] no cache for {ds}; run build_dense_features.py first.")
            continue
        k = KFOLDS[ds]
        print(f"\n========== {ds} ==========")
        print(f"  X={X.shape}  folds={k}")
        kf = KFold(n_splits=k, shuffle=True, random_state=SEED)

        for mname in MODELS:
            t_start = time.time()
            tr_r2 = te_r2 = np.nan
            for fold, (tr, te) in enumerate(kf.split(X), 1):
                Xtr, Xte = X[tr], X[te]
                ytr, yte = y[tr], y[te]

                # scale on train fold only
                scaler = StandardScaler()
                Xtr = scaler.fit_transform(Xtr)
                Xte = scaler.transform(Xte)

                tracker = codecarbon.EmissionsTracker(
                    project_name=f"{ds}_{mname}_f{fold}",
                    output_dir="/tmp", log_level="error", save_to_file=False)
                tracker.start()
                t0 = time.time()
                tr_pred, te_pred = fit_predict(mname, Xtr, ytr, Xte)
                ttime = time.time() - t0
                em = tracker.stop() or 0.0

                tr_rmse, tr_mae, tr_r2 = metrics(ytr, tr_pred)
                te_rmse, te_mae, te_r2 = metrics(yte, te_pred)
                all_rows.append({
                    "dataset": ds, "model": mname, "fold": fold,
                    "train_R2": tr_r2, "test_R2": te_r2,
                    "train_RMSE": tr_rmse, "test_RMSE": te_rmse,
                    "train_MAE": tr_mae, "test_MAE": te_mae,
                    "overfit_gap_R2": tr_r2 - te_r2,
                    "train_time_sec": ttime, "emissions_kgCO2": em,
                })
            print(f"  {mname}: {k} folds in {time.time()-t_start:.1f}s "
                  f"| last train R2={tr_r2:.3f} test R2={te_r2:.3f}")

    cv = pd.DataFrame(all_rows)
    cv.to_csv(os.path.join(TBL, "CV_all_runs.csv"), index=False)

    agg = (cv.groupby(["dataset", "model"])
             [["train_R2", "test_R2", "overfit_gap_R2",
               "test_RMSE", "test_MAE", "train_time_sec", "emissions_kgCO2"]]
             .agg(["mean", "std"]).round(6))
    agg.to_csv(os.path.join(TBL, "CV_summary_mean_std.csv"))
    print("\n===== CV summary (mean +/- std) =====")
    print(agg.to_string())

    (cv.groupby(["dataset", "model"])["overfit_gap_R2"]
       .agg(["mean", "std"]).round(4)
       .to_csv(os.path.join(TBL, "CV_overfitting_gap.csv")))

    sig = []
    for ds in cv.dataset.unique():
        base = (cv[(cv.dataset == ds) & (cv.model == "CatBoost")]
                .sort_values("fold")["test_R2"].values)
        for b in BINS:
            comp = (cv[(cv.dataset == ds) & (cv.model == f"QCatBoost_{b}")]
                    .sort_values("fold")["test_R2"].values)
            try:
                t, pt = ttest_rel(comp, base)
                w, pw = wilcoxon(comp, base, zero_method="zsplit")
            except ValueError:
                t = pt = w = pw = np.nan
            sig.append({
                "dataset": ds, "comparison": f"QCatBoost_{b} vs CatBoost",
                "mean_testR2_diff": float(np.mean(comp) - np.mean(base)),
                "t_stat": t, "t_pvalue": pt,
                "wilcoxon_stat": w, "wilcoxon_pvalue": pw,
            })
    pd.DataFrame(sig).to_csv(
        os.path.join(TBL, "CV_significance_tests.csv"), index=False)
    print("\n===== Significance tests (TEST R2) =====")
    print(pd.DataFrame(sig).round(4).to_string(index=False))

    # Figures
    mean_df = cv.groupby(["dataset", "model"]).mean(numeric_only=True).reset_index()
    order = ["Ridge", "CatBoost", "QCatBoost_64", "QCatBoost_128", "QCatBoost_255"]

    for ds in cv.dataset.unique():
        sub = mean_df[mean_df.dataset == ds].copy()
        sub["model"] = pd.Categorical(sub["model"], categories=order, ordered=True)
        sub = sub.sort_values("model")

        qsub = sub[sub.model.astype(str).str.startswith("QCatBoost_")].copy()
        qsub["bins"] = qsub.model.astype(str).str.split("_").str[1].astype(int)
        qsub = qsub.sort_values("bins")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(qsub["bins"], qsub["train_R2"], "o-", label="Train", color="#1565C0", lw=2)
        ax.plot(qsub["bins"], qsub["test_R2"], "o-", label="Test (CV)", color="#E65100", lw=2)
        ax.set_xlabel("Number of bins"); ax.set_ylabel("R\u00b2")
        ax.set_title(f"{ds} - Q-CatBoost train vs test R\u00b2")
        ax.legend(); ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG, f"Figure_{ds}_TrainTest_R2_vs_Bins.png"), dpi=200)
        plt.close()

        fig, ax = plt.subplots(figsize=(7, 4))
        sub.plot.bar(x="model", y="test_R2", ax=ax, color="#E65100", legend=False)
        ax.set_title(f"{ds} - test R\u00b2 (CV mean)"); ax.set_ylabel("Test R\u00b2"); ax.set_xlabel("")
        plt.xticks(rotation=20, ha="right"); plt.tight_layout()
        plt.savefig(os.path.join(FIG, f"Figure_{ds}_Comparative_TestR2.png"), dpi=200)
        plt.close()

        fig, ax1 = plt.subplots(figsize=(7, 4))
        x = np.arange(len(sub)); w = 0.35
        ax1.bar(x - w/2, sub["train_time_sec"], w, color="#2E7D32", label="Time (s)")
        ax1.set_ylabel("Training time (s)", color="#2E7D32")
        ax2 = ax1.twinx()
        ax2.bar(x + w/2, sub["emissions_kgCO2"], w, color="#8B4513", label="CO2 (kg)")
        ax2.set_ylabel("CO2 (kg)", color="#8B4513")
        ax1.set_xticks(x); ax1.set_xticklabels(sub["model"].astype(str), rotation=20, ha="right")
        ax1.set_title(f"{ds} - training time and CO2")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG, f"Figure_{ds}_Comparative_Time_Emissions.png"), dpi=200)
        plt.close()

    fig, ax = plt.subplots(figsize=(9, 4))
    pivot = mean_df.pivot(index="model", columns="dataset", values="test_R2").reindex(order)
    pivot.plot.bar(ax=ax, colormap="Set2")
    ax.set_title("Test R\u00b2 across datasets and models")
    ax.set_ylabel("Test R\u00b2"); ax.set_xlabel("")
    plt.xticks(rotation=20, ha="right")
    plt.legend(title="Dataset", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "Figure_3way_TestR2.png"), dpi=200)
    plt.close()

    print(f"\nDone -- {len(cv)} fold-runs.")
    print(f"Tables : {TBL}")
    print(f"Figures: {FIG}")


if __name__ == "__main__":
    main()
