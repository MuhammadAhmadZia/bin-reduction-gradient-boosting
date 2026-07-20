"""
prepare_drug_review_datasets.py
-------------------------------
Download and standardize three biomedical drug-review datasets into a
common schema for the quantization study:

    Drugs.com   (UCI 462)  -- rating 1-10,  ~215k reviews
    Druglib.com (UCI 461)  -- rating 1-10,  ~4k reviews
    WebMD       (Kaggle)   -- Satisfaction 1-5, ~362k reviews

Each dataset is reduced to a common long-form schema:

    review_text   : str   -- free-text patient review (TF-IDF source)
    condition     : str   -- medical condition (categorical)
    useful_count  : float -- engagement signal (0 where unavailable)
    rating        : float -- target, kept in NATIVE scale per dataset
    rating_scale  : str   -- "1-10" or "1-5" (for reporting only)

Datasets are capped to ROW_CAP rows (stratified-free random sample,
fixed seed) to bound runtime. TF-IDF is NOT fitted here -- that happens
inside cross-validation (train-fold only) to prevent leakage.

Inputs:  network downloads
Outputs (under BASE):
    drugscom_common.csv
    druglib_common.csv
    webmd_common.csv
"""
import os
import io
import zipfile
import urllib.request

import numpy as np
import pandas as pd

BASE = os.environ.get("RESEARCH_DATA_DIR",
                      "/content/drive/MyDrive/MYResearchWork")
ROW_CAP = int(os.environ.get("ROW_CAP", "50000"))
SEED = 42

os.makedirs(BASE, exist_ok=True)


def cap_rows(df: pd.DataFrame, n: int = ROW_CAP) -> pd.DataFrame:
    """Random-sample down to n rows if larger; fixed seed for reproducibility."""
    if len(df) > n:
        return df.sample(n=n, random_state=SEED).reset_index(drop=True)
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------
# 1. Drugs.com  (UCI 462)
# ----------------------------------------------------------------------
def prepare_drugscom():
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
           "00462/drugsCom_raw.zip")
    zip_path = "/tmp/drugsCom_raw.zip"
    print("[Drugs.com] downloading...")
    try:
        urllib.request.urlretrieve(url, zip_path)
    except Exception as e:
        print(f"  urllib failed ({e}); trying wget")
        os.system(f"wget -q '{url}' -O {zip_path}")

    with zipfile.ZipFile(zip_path) as z:
        z.extractall("/tmp/drugscom/")
    train = pd.read_csv("/tmp/drugscom/drugsComTrain_raw.tsv", sep="\t")
    test = pd.read_csv("/tmp/drugscom/drugsComTest_raw.tsv", sep="\t")
    df = pd.concat([train, test], ignore_index=True)

    out = pd.DataFrame({
        "review_text": df["review"].astype(str),
        "condition": df["condition"].fillna("Unknown").astype(str),
        "useful_count": pd.to_numeric(df["usefulCount"], errors="coerce").fillna(0.0),
        "rating": pd.to_numeric(df["rating"], errors="coerce"),
    })
    out["rating_scale"] = "1-10"
    out = out.dropna(subset=["rating"])
    out = cap_rows(out)
    path = os.path.join(BASE, "drugscom_common.csv")
    out.to_csv(path, index=False)
    print(f"[Drugs.com] saved {len(out):,} rows -> {path}")


# ----------------------------------------------------------------------
# 2. Druglib.com  (UCI 461)
# ----------------------------------------------------------------------
def prepare_druglib():
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
           "00461/drugLib_raw.zip")
    zip_path = "/tmp/drugLib_raw.zip"
    print("[Druglib.com] downloading...")
    try:
        urllib.request.urlretrieve(url, zip_path)
    except Exception as e:
        print(f"  urllib failed ({e}); trying wget")
        os.system(f"wget -q '{url}' -O {zip_path}")

    with zipfile.ZipFile(zip_path) as z:
        z.extractall("/tmp/druglib/")
    # Files: drugLibTrain_raw.tsv, drugLibTest_raw.tsv
    train = pd.read_csv("/tmp/druglib/drugLibTrain_raw.tsv", sep="\t")
    test = pd.read_csv("/tmp/druglib/drugLibTest_raw.tsv", sep="\t")
    df = pd.concat([train, test], ignore_index=True)

    # Druglib has benefitsReview, sideEffectsReview, commentsReview -> concat as text
    text_cols = [c for c in ("benefitsReview", "sideEffectsReview", "commentsReview")
                 if c in df.columns]
    review_text = df[text_cols].fillna("").astype(str).agg(" ".join, axis=1)

    out = pd.DataFrame({
        "review_text": review_text,
        "condition": df["condition"].fillna("Unknown").astype(str)
                     if "condition" in df.columns else "Unknown",
        "useful_count": 0.0,  # Druglib has no usefulCount field
        "rating": pd.to_numeric(df["rating"], errors="coerce"),
    })
    out["rating_scale"] = "1-10"
    out = out.dropna(subset=["rating"])
    out = cap_rows(out)
    path = os.path.join(BASE, "druglib_common.csv")
    out.to_csv(path, index=False)
    print(f"[Druglib.com] saved {len(out):,} rows -> {path}")


# ----------------------------------------------------------------------
# 3. WebMD  (Kaggle: rohanharode07/webmd-drug-reviews-dataset)
# ----------------------------------------------------------------------
def prepare_webmd():
    """
    WebMD is hosted on Kaggle and requires the Kaggle API (kaggle.json).
    If the API is unavailable, the function looks for a local copy at
    {BASE}/webmd.csv (download manually from
    https://www.kaggle.com/datasets/rohanharode07/webmd-drug-reviews-dataset).
    """
    local = os.path.join(BASE, "webmd.csv")
    if not os.path.exists(local):
        print("[WebMD] attempting Kaggle API download...")
        try:
            os.system("pip install --quiet kaggle")
            os.system(
                "kaggle datasets download -d rohanharode07/webmd-drug-reviews-dataset "
                f"-p /tmp/webmd --unzip"
            )
            # Find the csv that was unzipped
            for f in os.listdir("/tmp/webmd"):
                if f.lower().endswith(".csv"):
                    local = os.path.join("/tmp/webmd", f)
                    break
        except Exception as e:
            print(f"  Kaggle API failed ({e}).")

    if not os.path.exists(local):
        raise FileNotFoundError(
            "WebMD CSV not found. Download it manually from Kaggle "
            "(rohanharode07/webmd-drug-reviews-dataset) and place webmd.csv "
            f"in {BASE}, then re-run."
        )

    df = pd.read_csv(local)
    # Expected columns: Drug, Condition, Reviews, Side, Age, Sex,
    #                   Effectiveness, EaseofUse, Satisfaction
    rating_col = "Satisfaction" if "Satisfaction" in df.columns else "EaseofUse"

    out = pd.DataFrame({
        "review_text": df["Reviews"].fillna("").astype(str)
                       if "Reviews" in df.columns else "",
        "condition": df["Condition"].fillna("Unknown").astype(str)
                     if "Condition" in df.columns else "Unknown",
        "useful_count": 0.0,  # WebMD has no direct usefulCount
        "rating": pd.to_numeric(df[rating_col], errors="coerce"),
    })
    out["rating_scale"] = "1-5"
    out = out.dropna(subset=["rating"])
    out = out[out["review_text"].str.len() > 0]  # drop empty reviews
    out = cap_rows(out)
    path = os.path.join(BASE, "webmd_common.csv")
    out.to_csv(path, index=False)
    print(f"[WebMD] saved {len(out):,} rows -> {path}")


def main():
    prepare_drugscom()
    prepare_druglib()
    prepare_webmd()
    print("\nAll three drug-review datasets standardized to common schema.")
    print("Columns: review_text, condition, useful_count, rating, rating_scale")


if __name__ == "__main__":
    main()
