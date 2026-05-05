"""
Train a question-quality ranker for Model A's generation task.

Positive examples: real RACE questions paired with their articles.
Negative examples: synthetically generated bad questions —
  (a) random article-sentence blanking (trivial / poorly formed)
  (b) questions shuffled to the wrong article (irrelevant)

Features (13-dim) per (question, answer, article):
  0  tfidf_cos_q_art        TF-IDF cosine(question, article)
  1  tfidf_cos_a_art        TF-IDF cosine(answer, article)
  2  w2v_cos_q_art          GloVe cosine(question, article)
  3  w2v_cos_a_art          GloVe cosine(answer, article)
  4  answer_in_article      1 if answer text appears in article
  5  answer_token_overlap   fraction of answer content tokens in article
  6  q_len                  question length (tokens)
  7  a_len                  answer length (tokens)
  8  has_wh                 1 if question starts with Wh-word
  9  has_blank              1 if question contains '_'
  10 content_overlap        |content(Q) ∩ content(art)| / |content(Q)|
  11 article_coverage       |content(Q) ∩ content(art)| / |content(art)|
  12 q_specificity          TF-IDF L2 norm of question (higher = more specific)

Saves:
  models/model_a/question_ranker.pkl
  report/question_ranker_metrics.csv
"""
from __future__ import annotations

import time
from pathlib import Path

import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_A = PROJECT_ROOT / "models" / "model_a" / "traditional"
REPORT_DIR = PROJECT_ROOT / "report"
MODELS_A.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
np.random.seed(SEED)

FEATURE_NAMES = [
    "tfidf_cos_q_art", "tfidf_cos_a_art",
    "w2v_cos_q_art", "w2v_cos_a_art",
    "answer_in_article", "answer_token_overlap",
    "q_len", "a_len",
    "has_wh", "has_blank",
    "content_overlap", "article_coverage",
    "q_specificity",
]


def main():
    DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

    print("Loading preprocessed qgen features from data/processed/ ...")
    X_train = np.load(DATA_PROCESSED / "train_qgen_X.npy")
    y_train = np.load(DATA_PROCESSED / "train_qgen_y.npy")
    X_val = np.load(DATA_PROCESSED / "val_qgen_X.npy")
    y_val = np.load(DATA_PROCESSED / "val_qgen_y.npy")
    print(f"X_train={X_train.shape}  positives={y_train.sum():,}  negatives={(y_train==0).sum():,}")
    print(f"X_val={X_val.shape}  positives={y_val.sum():,}  negatives={(y_val==0).sum():,}")

    # --- Train ranker ---
    print("\nTraining question quality RF ranker ...")
    t0 = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=15, n_jobs=-1, random_state=SEED,
    )
    rf.fit(X_train, y_train)
    print(f"  done in {time.perf_counter() - t0:.1f}s")

    train_pred = rf.predict(X_train)
    print(f"  train acc={accuracy_score(y_train, train_pred):.4f}  "
          f"f1={f1_score(y_train, train_pred):.4f}")

    # --- Validate ---
    val_pred = rf.predict(X_val)
    val_acc = accuracy_score(y_val, val_pred)
    val_f1 = f1_score(y_val, val_pred)
    print(f"  val acc={val_acc:.4f}  f1={val_f1:.4f}")
    print(classification_report(y_val, val_pred, target_names=["bad_q", "good_q"]))

    # Feature importances
    print("Feature importances:")
    for name, imp in sorted(zip(FEATURE_NAMES, rf.feature_importances_), key=lambda x: -x[1]):
        print(f"  {name:25s} {imp:.4f}")

    # --- Save ---
    out_path = MODELS_A / "question_ranker.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(rf, f)
    print(f"\nSaved ranker to {out_path}")

    metrics = pd.DataFrame([{
        "split": "train", "accuracy": round(accuracy_score(y_train, train_pred), 4),
        "f1": round(f1_score(y_train, train_pred), 4),
        "n_samples": len(y_train),
    }, {
        "split": "val", "accuracy": round(val_acc, 4),
        "f1": round(val_f1, 4),
        "n_samples": len(y_val),
    }])
    metrics_path = REPORT_DIR / "question_ranker_metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    print(f"Saved metrics to {metrics_path}")
    print(metrics.to_string(index=False))

    import json
    with open(MODELS_A / "question_ranker_features.json", "w") as f:
        json.dump({"feature_names": FEATURE_NAMES}, f, indent=2)


if __name__ == "__main__":
    main()
