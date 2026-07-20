"""
07_shap_analysis.py
-------------------
SHAP interpretability analysis for the Drugs.com CatBoost model.

Produces the feature-group importance ranking and dependence plots for the
strongest engineered features.

Inputs : dense_cache/Drugs.com_dense.npz
Outputs: results/figures/Figure_SHAP_Drugscom_feature_groups.png
         results/figures/Figure_SHAP_dependence_engineered.png
         results/tables/shap_feature_importance.csv
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
CACHE = os.path.join(ROOT, "dense_cache")
FIG = os.path.join(ROOT, "results", "figures")
TBL = os.path.join(ROOT, "results", "tables")

DATASET = "Drugs.com"
N_SAMPLE = 1500
SEED = 42
EMB_PREFIX = ("emb", "e_", "dim")


def main():
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TBL, exist_ok=True)

    data = np.load(os.path.join(CACHE, f"{DATASET}_dense.npz"), allow_pickle=True)
    X, y = data["X"], data["y"]
    feat_names = [str(f) for f in data["feat_names"]]
    print(f"X={X.shape}, {len(feat_names)} features")

    print("Fitting CatBoost (600 iterations, depth 6, lr 0.05, l2 6, seed 42)...")
    model = CatBoostRegressor(iterations=600, depth=6, learning_rate=0.05,
                              l2_leaf_reg=6.0, random_seed=SEED, verbose=0)
    model.fit(X, y)

    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X), size=N_SAMPLE, replace=False)
    X_sample = X[idx]

    print(f"Computing SHAP values on {N_SAMPLE} samples...")
    shap_values = shap.TreeExplainer(model).shap_values(X_sample)
    mean_abs = np.abs(shap_values).mean(axis=0)

    imp = pd.DataFrame({"feature": feat_names, "mean_abs_shap": mean_abs})
    is_emb = imp["feature"].str.lower().str.startswith(EMB_PREFIX)
    engineered = imp[~is_emb].sort_values("mean_abs_shap", ascending=False)
    emb_total = float(imp[is_emb]["mean_abs_shap"].sum())

    print("\nEngineered feature importance (mean |SHAP|):")
    print(engineered.to_string(index=False))
    print(f"\nEmbedding block total: {emb_total:.4f}")

    grouped = pd.concat([
        pd.DataFrame([{"feature": "review_text_embedding",
                       "mean_abs_shap": emb_total}]),
        engineered,
    ]).sort_values("mean_abs_shap", ascending=False)
    grouped.to_csv(os.path.join(TBL, "shap_feature_importance.csv"), index=False)

    # Feature-group importance bar chart
    plt.figure(figsize=(9, 5.5))
    plt.barh(grouped["feature"][::-1], grouped["mean_abs_shap"][::-1],
             color="#00695C")
    plt.xlabel("Mean |SHAP value|")
    plt.title(f"{DATASET} - SHAP feature-group importance (CatBoost)")
    plt.tight_layout()
    p1 = os.path.join(FIG, "Figure_SHAP_Drugscom_feature_groups.png")
    plt.savefig(p1, dpi=200, facecolor="white")
    plt.close()

    # Dependence plots for the four strongest engineered features
    top4 = engineered.head(4)["feature"].tolist()
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, feat in zip(axes.flatten(), top4):
        j = feat_names.index(feat)
        ax.scatter(X_sample[:, j], shap_values[:, j], s=12, alpha=0.5,
                   c=X_sample[:, j], cmap="viridis", edgecolors="none")
        ax.axhline(0, color="gray", lw=0.6, ls="--")
        score = engineered.loc[engineered.feature == feat, "mean_abs_shap"].values[0]
        ax.set_xlabel(feat)
        ax.set_ylabel("SHAP value (impact on rating)")
        ax.set_title(f"{feat}  (mean|SHAP| = {score:.3f})")
        ax.grid(True, alpha=0.3)
    plt.suptitle(f"SHAP dependence - top engineered features ({DATASET} CatBoost)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    p2 = os.path.join(FIG, "Figure_SHAP_dependence_engineered.png")
    plt.savefig(p2, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()

    print(f"\nSaved:\n  {p1}\n  {p2}")


if __name__ == "__main__":
    main()
