"""Retrain Model A (LR/SVM/RF/Ensemble) with Word2Vec features added.

Compares against the baseline (article-dominated TF-IDF only) numbers from the
first Model_A.ipynb run. Saves new models with `_w2v` suffix and writes
report/model_a_w2v_metrics.csv.
"""
from __future__ import annotations
import json
import time
from pathlib import Path

import pickle
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import hstack as sp_hstack
from scipy.sparse import load_npz
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models" / "model_a" / "traditional"
REPORT_DIR = PROJECT_ROOT / "report"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


def load_split(name: str):
    X_tfidf = load_npz(DATA_PROCESSED / f"{name}_X_tfidf.npz").tocsr()
    X_hand = np.load(DATA_PROCESSED / f"{name}_handcrafted.npy")
    X_cos = np.load(DATA_PROCESSED / f"{name}_cosine.npy")
    X_w2v = np.load(DATA_PROCESSED / f"{name}_w2v.npy")
    y = np.load(DATA_PROCESSED / f"{name}_y.npy").astype(np.int8)
    verif = pd.read_csv(
        DATA_PROCESSED / f"{name}_verification.csv",
        usecols=["id", "question_clean", "is_correct"],
    )
    return X_tfidf, X_hand, X_cos, X_w2v, y, verif


def mcq_accuracy(verif: pd.DataFrame, prob: np.ndarray) -> float:
    df = pd.DataFrame({
        "id": verif["id"].values,
        "q": verif["question_clean"].values,
        "is_correct": verif["is_correct"].values,
        "p": prob,
    })
    idx = df.groupby(["id", "q"], sort=False)["p"].idxmax()
    return float(df.loc[idx, "is_correct"].mean())


def report(name: str, y, prob, verif):
    pred = (prob >= 0.5).astype(np.int8)
    acc = accuracy_score(y, pred)
    f1 = f1_score(y, pred, average="macro")
    mcq = mcq_accuracy(verif, prob)
    print(f"[{name}]  binary_acc={acc:.4f}  macro_f1={f1:.4f}  MCQ-Acc={mcq:.4f}")
    return {"model": name, "binary_acc": round(acc, 4), "macro_f1": round(f1, 4), "mcq_acc": round(mcq, 4)}


def main():
    print("Loading splits with Word2Vec features ...")
    X_tfidf_tr, X_hand_tr, X_cos_tr, X_w2v_tr, y_tr, verif_tr = load_split("train")
    X_tfidf_va, X_hand_va, X_cos_va, X_w2v_va, y_va, verif_va = load_split("val")
    X_tfidf_te, X_hand_te, X_cos_te, X_w2v_te, y_te, verif_te = load_split("test")

    print(f"train w2v shape={X_w2v_tr.shape}  val={X_w2v_va.shape}  test={X_w2v_te.shape}")

    # ----- LR: TF-IDF + W2V (sparse + dense via hstack) -----
    X_lr_tr = sp_hstack([X_tfidf_tr, sparse.csr_matrix(X_w2v_tr)], format="csr")
    X_lr_va = sp_hstack([X_tfidf_va, sparse.csr_matrix(X_w2v_va)], format="csr")
    X_lr_te = sp_hstack([X_tfidf_te, sparse.csr_matrix(X_w2v_te)], format="csr")
    print(f"LR features: {X_lr_tr.shape}")

    t0 = time.perf_counter()
    lr = LogisticRegression(max_iter=1000, C=1.0, n_jobs=-1, random_state=SEED)
    lr.fit(X_lr_tr, y_tr)
    print(f"LR trained in {time.perf_counter() - t0:.1f}s")
    p_lr_va = lr.predict_proba(X_lr_va)[:, 1]
    p_lr_te = lr.predict_proba(X_lr_te)[:, 1]
    with open(MODELS_DIR / "lr_w2v.pkl", "wb") as f:
        pickle.dump(lr, f)

    # ----- SVM: TF-IDF + cosine + W2V -----
    X_svm_tr = sp_hstack([X_tfidf_tr, sparse.csr_matrix(X_cos_tr), sparse.csr_matrix(X_w2v_tr)], format="csr")
    X_svm_va = sp_hstack([X_tfidf_va, sparse.csr_matrix(X_cos_va), sparse.csr_matrix(X_w2v_va)], format="csr")
    X_svm_te = sp_hstack([X_tfidf_te, sparse.csr_matrix(X_cos_te), sparse.csr_matrix(X_w2v_te)], format="csr")
    print(f"SVM features: {X_svm_tr.shape}")

    t0 = time.perf_counter()
    svm = CalibratedClassifierCV(LinearSVC(C=1.0, dual="auto", random_state=SEED), method="sigmoid", cv=3, n_jobs=-1)
    svm.fit(X_svm_tr, y_tr)
    print(f"SVM trained in {time.perf_counter() - t0:.1f}s")
    p_svm_va = svm.predict_proba(X_svm_va)[:, 1]
    p_svm_te = svm.predict_proba(X_svm_te)[:, 1]
    with open(MODELS_DIR / "svm_w2v.pkl", "wb") as f:
        pickle.dump(svm, f)

    # ----- RF: handcrafted + cosine + W2V (all dense) -----
    X_rf_tr = np.hstack([X_hand_tr, X_cos_tr, X_w2v_tr]).astype(np.float32)
    X_rf_va = np.hstack([X_hand_va, X_cos_va, X_w2v_va]).astype(np.float32)
    X_rf_te = np.hstack([X_hand_te, X_cos_te, X_w2v_te]).astype(np.float32)
    print(f"RF features: {X_rf_tr.shape}")

    t0 = time.perf_counter()
    rf = RandomForestClassifier(n_estimators=200, max_depth=20, n_jobs=-1, random_state=SEED)
    rf.fit(X_rf_tr, y_tr)
    print(f"RF trained in {time.perf_counter() - t0:.1f}s")
    p_rf_va = rf.predict_proba(X_rf_va)[:, 1]
    p_rf_te = rf.predict_proba(X_rf_te)[:, 1]
    with open(MODELS_DIR / "rf_w2v.pkl", "wb") as f:
        pickle.dump(rf, f)

    # Per-model val + test
    rows = []
    rows.append(report("LR+W2V (val)", y_va, p_lr_va, verif_va))
    rows.append(report("SVM+W2V (val)", y_va, p_svm_va, verif_va))
    rows.append(report("RF+W2V (val)", y_va, p_rf_va, verif_va))

    p_ens_va = (p_lr_va + p_svm_va + p_rf_va) / 3.0
    p_ens_te = (p_lr_te + p_svm_te + p_rf_te) / 3.0
    rows.append(report("Ensemble+W2V (val)", y_va, p_ens_va, verif_va))

    rows.append(report("LR+W2V (test)", y_te, p_lr_te, verif_te))
    rows.append(report("SVM+W2V (test)", y_te, p_svm_te, verif_te))
    rows.append(report("RF+W2V (test)", y_te, p_rf_te, verif_te))
    rows.append(report("Ensemble+W2V (test)", y_te, p_ens_te, verif_te))

    df = pd.DataFrame(rows)
    out = REPORT_DIR / "model_a_w2v_metrics.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved {out}")
    print(df.to_string(index=False))

    # Probability gap diagnostic
    print("\nProbability gaps on val (P(correct) | y=1 minus | y=0):")
    for name, p in [("LR+W2V", p_lr_va), ("SVM+W2V", p_svm_va), ("RF+W2V", p_rf_va), ("Ensemble+W2V", p_ens_va)]:
        gap = p[y_va == 1].mean() - p[y_va == 0].mean()
        print(f"  {name:18s}  range=[{p.min():.4f}, {p.max():.4f}]  gap={gap:+.4f}")


if __name__ == "__main__":
    main()
