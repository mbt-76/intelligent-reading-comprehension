"""Metric computation utilities for Model A and Model B evaluation.

Supports: Accuracy, F1, MCQ-Accuracy, BLEU, ROUGE, METEOR.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute binary classification metrics from probabilities."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def mcq_accuracy(verif_df: pd.DataFrame, prob: np.ndarray) -> float:
    """Per-question MCQ accuracy: pick argmax(prob) per (id, question) group."""
    df = pd.DataFrame({
        "id": verif_df["id"].values,
        "q": verif_df["question_clean"].values,
        "is_correct": verif_df["is_correct"].values,
        "p": prob,
    })
    idx = df.groupby(["id", "q"], sort=False)["p"].idxmax()
    return round(float(df.loc[idx, "is_correct"].mean()), 4)


def bleu_scores(references: list[str], hypotheses: list[str]) -> dict:
    """Compute corpus-level BLEU-1 and BLEU-4."""
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    smooth = SmoothingFunction().method1

    b1, b4 = [], []
    for ref, hyp in zip(references, hypotheses):
        ref_tok = ref.lower().split()
        hyp_tok = hyp.lower().split()
        b1.append(sentence_bleu([ref_tok], hyp_tok, weights=(1, 0, 0, 0), smoothing_function=smooth))
        b4.append(sentence_bleu([ref_tok], hyp_tok, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth))

    return {
        "bleu1": round(float(np.mean(b1)), 4),
        "bleu4": round(float(np.mean(b4)), 4),
    }


def rouge_scores(references: list[str], hypotheses: list[str]) -> dict:
    """Compute mean ROUGE-1, ROUGE-2, ROUGE-L F-measure."""
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    r1, r2, rL = [], [], []
    for ref, hyp in zip(references, hypotheses):
        res = scorer.score(ref, hyp)
        r1.append(res["rouge1"].fmeasure)
        r2.append(res["rouge2"].fmeasure)
        rL.append(res["rougeL"].fmeasure)

    return {
        "rouge1": round(float(np.mean(r1)), 4),
        "rouge2": round(float(np.mean(r2)), 4),
        "rougeL": round(float(np.mean(rL)), 4),
    }


def meteor_scores(references: list[str], hypotheses: list[str]) -> dict:
    """Compute mean METEOR score."""
    from nltk.translate.meteor_score import meteor_score

    scores = []
    for ref, hyp in zip(references, hypotheses):
        ref_tok = ref.lower().split()
        hyp_tok = hyp.lower().split()
        scores.append(meteor_score([ref_tok], hyp_tok))

    return {"meteor": round(float(np.mean(scores)), 4)}


def full_nlg_evaluation(references: list[str], hypotheses: list[str]) -> dict:
    """Compute all NLG metrics (BLEU, ROUGE, METEOR) in one call."""
    result = {}
    result.update(bleu_scores(references, hypotheses))
    result.update(rouge_scores(references, hypotheses))
    result.update(meteor_scores(references, hypotheses))
    return result
