"""
05_compute_tost_equivalence.py
------------------------------
Two one-sided tests (TOST) for accuracy equivalence on per-fold test R2, at a
predefined margin of +-0.01 R2.

Two comparisons are produced:
  1. CatBoost bin-count study: each bin-reduced variant against standard CatBoost
  2. Cross-library: each library at 64 bins against the same library at default bins

Inputs : results/tables/CV_all_runs_2ds.csv        (from 03_...)
         results/tables/B4_all_libraries_all_runs.csv (from 04_...)
Outputs: results/tables/TOST_equivalence.csv
         results/tables/B4_TOST_cross_library.csv
"""
import os

import numpy as np
import pandas as pd
from statsmodels.stats.weightstats import ttost_paired

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
TBL = os.path.join(ROOT, "results", "tables")

MARGIN = 0.01
METRIC = "test_R2"
DATASETS = ["Drugs.com", "WebMD"]


def bootstrap_ci(diffs, n_boot=10000, seed=42, alpha=0.05):
    rng = np.random.default_rng(seed)
    samples = rng.choice(diffs, size=(n_boot, len(diffs)), replace=True)
    means = samples.mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def run_tost(df, pairs, out_name):
    rows = []
    for ds in DATASETS:
        sub = df[df["dataset"] == ds]
        for base, comp in pairs:
            b = sub[sub["model"] == base].sort_values("fold")[METRIC].to_numpy()
            c = sub[sub["model"] == comp].sort_values("fold")[METRIC].to_numpy()
            if len(b) == 0 or len(c) == 0:
                continue
            if len(b) != len(c):
                raise ValueError(f"Fold count mismatch for {ds}: {base} vs {comp}")
            diff = c - b
            p, _, _ = ttost_paired(c, b, low=-MARGIN, upp=MARGIN)
            lo, hi = bootstrap_ci(diff)
            rows.append({
                "dataset": ds,
                "comparison": f"{comp} vs {base}",
                "mean_delta_R2": round(float(diff.mean()), 5),
                "ci95_low": round(lo, 5),
                "ci95_high": round(hi, 5),
                "equivalence_margin": f"+/-{MARGIN}",
                "tost_pvalue": f"{p:.2e}",
                "equivalent": "Yes" if p < 0.05 else "No",
            })
    out = pd.DataFrame(rows)
    path = os.path.join(TBL, out_name)
    out.to_csv(path, index=False)
    print(out.to_string(index=False))
    print(f"Saved: {path}\n")
    return out


def main():
    # 1. CatBoost bin-count study
    cv_path = os.path.join(TBL, "CV_all_runs_2ds.csv")
    if os.path.exists(cv_path):
        print("=" * 70)
        print("CatBoost bin-count equivalence")
        print("=" * 70)
        cv = pd.read_csv(cv_path)
        pairs = [("CatBoost", m) for m in
                 ["QCatBoost_64", "QCatBoost_128", "QCatBoost_255"]]
        run_tost(cv, pairs, "TOST_equivalence.csv")
    else:
        print(f"Skipping CatBoost study: {cv_path} not found.\n")

    # 2. Cross-library
    b4_path = os.path.join(TBL, "B4_all_libraries_all_runs.csv")
    if os.path.exists(b4_path):
        print("=" * 70)
        print("Cross-library bin-reduction equivalence")
        print("=" * 70)
        b4 = pd.read_csv(b4_path)
        pairs = [("CatBoost", "CatBoost_64"),
                 ("LightGBM", "LightGBM_64"),
                 ("XGBoost", "XGBoost_64")]
        run_tost(b4, pairs, "B4_TOST_cross_library.csv")
    else:
        print(f"Skipping cross-library: {b4_path} not found.")


if __name__ == "__main__":
    main()
