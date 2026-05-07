"""Unified inference API for Model A and Model B.

Provides high-level functions for:
  - Question generation (Model A)
  - Answer verification (Model A)
  - Distractor generation (Model B)
  - Hint generation (Model B)
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

MODELS_A = PROJECT_ROOT / "models" / "model_a" / "traditional"
MODELS_B = PROJECT_ROOT / "models" / "model_b" / "traditional"

_cache: dict = {}


def _get(key, loader):
    if key not in _cache:
        _cache[key] = loader()
    return _cache[key]


def _load_tfidf():
    with open(MODELS_A / "tfidf_vectorizer.pkl", "rb") as f:
        return pickle.load(f)


def _load_onehot():
    with open(MODELS_A / "onehot_vectorizer.pkl", "rb") as f:
        return pickle.load(f)


def _load_rf_w2v():
    with open(MODELS_A / "rf_w2v.pkl", "rb") as f:
        return pickle.load(f)


def _load_distractor_rf():
    with open(MODELS_B / "distractor_rf.pkl", "rb") as f:
        return pickle.load(f)


def _load_glove():
    import gensim.downloader as api
    return api.load("glove-wiki-gigaword-100")


def generate_question(article: str) -> tuple[str, str]:
    """Generate a question and correct answer from an article.

    Returns (question_text, correct_answer).
    """
    from src.question_generator import generate_question as _gen
    tfidf = _get("tfidf", _load_tfidf)
    wv = _get("glove", _load_glove)
    return _gen(article, tfidf, wv)


def verify_options(article: str, question: str, options: list[str]) -> np.ndarray:
    """Predict P(correct) for each option. Returns array of shape (len(options),)."""
    from ui.app import verify_options as _verify
    onehot = _get("onehot", _load_onehot)
    tfidf = _get("tfidf", _load_tfidf)
    rf = _get("rf_w2v", _load_rf_w2v)
    wv = _get("glove", _load_glove)
    return _verify(article, question, options, onehot, tfidf, rf, wv)


def generate_distractors(article: str, question: str, correct: str, k: int = 3) -> list[str]:
    """Generate k plausible distractors for a given question and correct answer."""
    from src.model_b import generate_distractors as _dist
    tfidf = _get("tfidf", _load_tfidf)
    dist_rf = _get("distractor_rf", _load_distractor_rf)
    wv = _get("glove", _load_glove)
    return _dist(article, question, correct, dist_rf, tfidf, wv, k=k)


def generate_hints(article: str, question: str, k: int = 3) -> list[tuple[str, float]]:
    """Generate k graduated hints for a question. Returns list of (sentence, score)."""
    from src.model_b import generate_hints as _hints
    tfidf = _get("tfidf", _load_tfidf)
    return _hints(article, question, tfidf, k=k)


def full_pipeline(article: str) -> dict:
    """Run the complete pipeline: generate question, distractors, and hints.

    Returns dict with keys: question, correct_answer, distractors, hints, options.
    """
    import random
    question, correct = generate_question(article)
    distractors = generate_distractors(article, question, correct, k=3)
    hints = generate_hints(article, question, k=3)

    options = [correct] + distractors[:3]
    random.shuffle(options)
    correct_index = options.index(correct)

    return {
        "question": question,
        "correct_answer": correct,
        "distractors": distractors,
        "hints": hints,
        "options": options,
        "correct_index": correct_index,
    }
