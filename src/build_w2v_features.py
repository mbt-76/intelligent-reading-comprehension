"""Compute mean-pooled GloVe embedding features for each verification row.

Saves per-split:
    data/processed/{split}_w2v.npy  — dense float32, shape (rows, 103)
        cols [0:100]   = option embedding (mean-pool over option tokens)
        col   100      = cos(option_emb, article_emb)
        col   101      = cos(option_emb, question_emb)
        col   102      = cos(option_emb, (article_emb + question_emb)/2)
"""
from __future__ import annotations
import time
from pathlib import Path

import gensim.downloader as api
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

EMB_DIM = 100
ARTICLE_TRUNCATE_TOKENS = 200  # cap per-article tokens for embedding (speed)


def _text_to_vec(tokens, wv, dim=EMB_DIM) -> np.ndarray:
    vecs = [wv[t] for t in tokens if t in wv.key_to_index]
    if not vecs:
        return np.zeros(dim, dtype=np.float32)
    return np.mean(vecs, axis=0).astype(np.float32)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def build_features(split_name: str, wv) -> np.ndarray:
    print(f"[{split_name}] loading verification CSV ...")
    df = pd.read_csv(
        DATA_PROCESSED / f"{split_name}_verification.csv",
        usecols=["id", "article_clean", "question_clean", "option_text_clean"],
    )
    n = len(df)

    # cache article embeddings keyed by id
    print(f"[{split_name}] embedding {df['id'].nunique():,} unique articles ...")
    t0 = time.perf_counter()
    art_emb_by_id: dict[str, np.ndarray] = {}
    for art_id, art_text in df.drop_duplicates("id")[["id", "article_clean"]].itertuples(index=False):
        toks = art_text.split()[:ARTICLE_TRUNCATE_TOKENS]
        art_emb_by_id[art_id] = _text_to_vec(toks, wv)
    print(f"[{split_name}]   article embeddings done in {time.perf_counter() - t0:.1f}s")

    print(f"[{split_name}] embedding {df['question_clean'].nunique():,} unique questions ...")
    t0 = time.perf_counter()
    q_emb_by_text: dict[str, np.ndarray] = {}
    for q_text in df["question_clean"].unique():
        if isinstance(q_text, str):
            q_emb_by_text[q_text] = _text_to_vec(q_text.split(), wv)
        else:
            q_emb_by_text[q_text] = np.zeros(EMB_DIM, dtype=np.float32)
    print(f"[{split_name}]   question embeddings done in {time.perf_counter() - t0:.1f}s")

    print(f"[{split_name}] computing per-row option embeddings + cosine features over {n:,} rows ...")
    feats = np.zeros((n, EMB_DIM + 3), dtype=np.float32)
    t0 = time.perf_counter()

    art_arr = df["id"].values
    q_arr = df["question_clean"].values
    opt_arr = df["option_text_clean"].values

    for i in range(n):
        opt_text = opt_arr[i] if isinstance(opt_arr[i], str) else ""
        opt_toks = opt_text.split()
        opt_emb = _text_to_vec(opt_toks, wv) if opt_toks else np.zeros(EMB_DIM, dtype=np.float32)
        art_emb = art_emb_by_id[art_arr[i]]
        q_emb = q_emb_by_text[q_arr[i]]
        avg_emb = (art_emb + q_emb) / 2.0

        feats[i, :EMB_DIM] = opt_emb
        feats[i, EMB_DIM]     = _cos(opt_emb, art_emb)
        feats[i, EMB_DIM + 1] = _cos(opt_emb, q_emb)
        feats[i, EMB_DIM + 2] = _cos(opt_emb, avg_emb)

        if (i + 1) % 50_000 == 0:
            print(f"[{split_name}]   row {i+1:,}/{n:,}  ({(time.perf_counter() - t0):.1f}s elapsed)")

    print(f"[{split_name}]   done in {time.perf_counter() - t0:.1f}s")
    out_path = DATA_PROCESSED / f"{split_name}_w2v.npy"
    np.save(out_path, feats)
    print(f"[{split_name}] saved {out_path}  shape={feats.shape}")

    # quick sanity: cosine with article should be higher for known-correct rows
    y = np.load(DATA_PROCESSED / f"{split_name}_y.npy")
    cos_art = feats[:, EMB_DIM]
    print(f"[{split_name}] cos(opt, art) mean | y=1: {cos_art[y == 1].mean():.4f}  | y=0: {cos_art[y == 0].mean():.4f}  "
          f"diff={cos_art[y == 1].mean() - cos_art[y == 0].mean():+.4f}")
    return feats


def main():
    print("loading glove-wiki-gigaword-100 ...")
    wv = api.load("glove-wiki-gigaword-100")
    print(f"loaded {len(wv.key_to_index):,} vectors of dim {wv.vector_size}")

    for split in ("train", "val", "test"):
        build_features(split, wv)


if __name__ == "__main__":
    main()
