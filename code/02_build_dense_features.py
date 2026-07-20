"""
build_dense_features.py
-----------------------
One-time (cached) construction of dense continuous feature matrices for
the three drug-review datasets. These dense, high-cardinality features are
what makes bin-count quantization meaningful (unlike sparse TF-IDF).

Feature blocks per review:
  * MiniLM sentence embedding        -> 384 continuous dims
  * Engineered text statistics       -> 8 continuous dims
  * Tabular features                 -> 2 dims (useful_count, condition freq)
Total: ~394 dense continuous columns.

Embeddings are deterministic per text (no fitting), so computing them once
up front does NOT leak across CV folds. The StandardScaler in the CV script
is still fit on the train fold only.

Caching: each dataset's dense matrix + target is saved as a compressed .npz
so the expensive embedding step runs only once.

Config (env vars):
    RESEARCH_DATA_DIR   default Colab Drive path
    EMBED_MODEL         default 'all-MiniLM-L6-v2'

Outputs (under BASE/dense_cache/):
    {dataset}_dense.npz   with arrays: X (float32), y (float32), feat_names
"""
import os
import re
import numpy as np
import pandas as pd

BASE = os.environ.get("RESEARCH_DATA_DIR",
                      "/content/drive/MyDrive/MYResearchWork")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "all-MiniLM-L6-v2")
CACHE_DIR = os.path.join(BASE, "dense_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

DATASETS = {
    "Drugs.com":   os.path.join(BASE, "drugscom_common.csv"),
    "Druglib.com": os.path.join(BASE, "druglib_common.csv"),
    "WebMD":       os.path.join(BASE, "webmd_common.csv"),
}

_WORD_RE = re.compile(r"\b\w+\b")
_SENT_RE = re.compile(r"[.!?]+")


def text_stats(text: str) -> list:
    """Eight continuous text statistics."""
    t = text if isinstance(text, str) else ""
    n_chars = len(t)
    words = _WORD_RE.findall(t)
    n_words = len(words)
    n_sents = max(1, len(_SENT_RE.findall(t)))
    avg_word_len = np.mean([len(w) for w in words]) if words else 0.0
    n_excl = t.count("!")
    n_quest = t.count("?")
    upper_ratio = (sum(1 for c in t if c.isupper()) / n_chars) if n_chars else 0.0
    words_per_sent = n_words / n_sents
    return [n_chars, n_words, n_sents, avg_word_len,
            n_excl, n_quest, upper_ratio, words_per_sent]


STAT_NAMES = ["n_chars", "n_words", "n_sents", "avg_word_len",
              "n_excl", "n_quest", "upper_ratio", "words_per_sent"]


def add_sentiment(df, texts):
    """VADER compound sentiment as one more continuous feature, if available."""
    try:
        from nltk.sentiment import SentimentIntensityAnalyzer
        import nltk
        try:
            nltk.data.find("sentiment/vader_lexicon.zip")
        except LookupError:
            nltk.download("vader_lexicon", quiet=True)
        sia = SentimentIntensityAnalyzer()
        return np.array([sia.polarity_scores(t)["compound"] for t in texts],
                        dtype=np.float32).reshape(-1, 1), ["sentiment_compound"]
    except Exception as e:
        print(f"  [sentiment] skipped ({e})")
        return np.empty((len(texts), 0), dtype=np.float32), []


def build_for(ds_name, path):
    if not os.path.exists(path):
        print(f"[WARN] {ds_name} missing at {path}; skipping.")
        return
    cache_path = os.path.join(CACHE_DIR, f"{ds_name}_dense.npz")
    if os.path.exists(cache_path):
        print(f"[{ds_name}] cache exists -> {cache_path} (delete to rebuild)")
        return

    print(f"\n[{ds_name}] building dense features...")
    df = pd.read_csv(path)
    df["review_text"] = df["review_text"].fillna("").astype(str)
    texts = df["review_text"].tolist()
    y = df["rating"].to_numpy(dtype=np.float32)

    # 1. MiniLM embeddings
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL)
    print(f"  encoding {len(texts):,} reviews with {EMBED_MODEL}...")
    emb = model.encode(texts, batch_size=64, show_progress_bar=True,
                       convert_to_numpy=True).astype(np.float32)
    emb_names = [f"emb_{i}" for i in range(emb.shape[1])]

    # 2. Engineered text stats
    print("  computing text statistics...")
    stats = np.array([text_stats(t) for t in texts], dtype=np.float32)

    # 3. Sentiment
    sent, sent_names = add_sentiment(df, texts)

    # 4. Tabular: useful_count + condition frequency
    cond_freq = (df["condition"].map(df["condition"].value_counts(normalize=True))
                 .to_numpy(dtype=np.float32).reshape(-1, 1))
    useful = df["useful_count"].to_numpy(dtype=np.float32).reshape(-1, 1)

    X = np.hstack([emb, stats, sent, useful, cond_freq]).astype(np.float32)
    feat_names = emb_names + STAT_NAMES + sent_names + ["useful_count", "cond_freq"]

    np.savez_compressed(cache_path, X=X, y=y,
                        feat_names=np.array(feat_names, dtype=object))
    print(f"[{ds_name}] saved dense matrix X={X.shape} -> {cache_path}")


def main():
    for ds, path in DATASETS.items():
        build_for(ds, path)
    print("\nDense feature caching complete.")


if __name__ == "__main__":
    main()
