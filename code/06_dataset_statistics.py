"""
06_dataset_statistics.py
------------------------
Descriptive statistics for both drug-review corpora, supporting the dataset
and preprocessing sections of the paper.

Inputs : results/data/drugscom_common.csv, results/data/webmd_common.csv
Outputs: printed report; results/tables/dataset_statistics.csv
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "results", "data")
TBL = os.path.join(ROOT, "results", "tables")

CORPORA = [("Drugs.com", "drugscom_common.csv", 10),
           ("WebMD", "webmd_common.csv", 5)]


def main():
    os.makedirs(TBL, exist_ok=True)
    summary = []

    for name, fname, scale_max in CORPORA:
        path = os.path.join(DATA, fname)
        if not os.path.exists(path):
            print(f"[skip] {name}: {path} not found")
            continue
        df = pd.read_csv(path)
        text = df["review_text"].fillna("").astype(str)
        chars, words = text.str.len(), text.str.split().str.len()
        rating = df["rating"]
        useful = df["useful_count"].astype(float)

        print("=" * 70)
        print(f"{name}   (declared scale 1-{scale_max})")
        print("=" * 70)
        print(f"Reviews              : {len(df):,}")
        print(f"Rating               : mean {rating.mean():.2f}, "
              f"median {rating.median()}, sd {rating.std():.2f}")
        print(f"Out-of-scale rows    : {((rating < 1) | (rating > scale_max)).sum()}")
        print(f"Empty reviews        : {(text.str.strip() == '').sum()}")
        print(f"Length (words)       : median {words.median():.0f}, "
              f"mean {words.mean():.0f}, p95 {words.quantile(0.95):.0f}")
        print(f"Length (chars)       : median {chars.median():.0f}, "
              f"mean {chars.mean():.0f}")
        print(f"Unique conditions    : {df['condition'].nunique()}")
        print(f"useful_count         : mean {useful.mean():.2f}, "
              f"max {useful.max():.0f}, nonzero {100 * (useful > 0).mean():.1f}%")
        print("Top 5 conditions:")
        for k, v in df["condition"].value_counts().head(5).items():
            print(f"    {str(k)[:42]:42s} {v:>6,} ({100 * v / len(df):.1f}%)")
        print()

        summary.append({
            "dataset": name,
            "reviews": len(df),
            "rating_scale": f"1-{scale_max}",
            "rating_mean": round(float(rating.mean()), 2),
            "empty_reviews": int((text.str.strip() == "").sum()),
            "median_words": int(words.median()),
            "median_chars": int(chars.median()),
            "unique_conditions": int(df["condition"].nunique()),
            "useful_count_nonzero_pct": round(100 * float((useful > 0).mean()), 1),
        })

    if summary:
        out = pd.DataFrame(summary)
        path = os.path.join(TBL, "dataset_statistics.csv")
        out.to_csv(path, index=False)
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
