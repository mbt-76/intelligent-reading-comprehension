"""Unit tests for the inference pipeline.

Tests cover:
  - Model loading (all pkl files exist and load correctly)
  - Question generation produces valid output
  - Answer verification returns probabilities for all options
  - Distractor generation returns the requested number of distractors
  - Hint generation returns scored sentences
  - Full pipeline integration test
  - Evaluate module metric computation
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

MODELS_A = PROJECT_ROOT / "models" / "model_a" / "traditional"
MODELS_B = PROJECT_ROOT / "models" / "model_b" / "traditional"
DATA_RAW = PROJECT_ROOT / "data" / "raw"

SAMPLE_ARTICLE = (
    "The Great Wall of China is one of the greatest wonders of the world. "
    "It was built over many centuries by different Chinese dynasties to protect "
    "the northern borders from various nomadic groups. The wall stretches over "
    "13,000 miles and is made of stone, brick, tamped earth, and other materials. "
    "Today it is a UNESCO World Heritage Site and attracts millions of visitors "
    "every year. Many sections of the wall have been restored for tourism."
)


class TestModelFiles:
    """Verify all required model files exist and are loadable."""

    @pytest.mark.parametrize("filename", [
        "tfidf_vectorizer.pkl",
        "onehot_vectorizer.pkl",
        "rf_w2v.pkl",
        "lr_w2v.pkl",
        "svm_w2v.pkl",
        "question_ranker.pkl",
        "rf.pkl",
        "lr.pkl",
        "svm.pkl",
        "kmeans_best.pkl",
        "kmeans_scaler.pkl",
    ])
    def test_model_a_file_exists(self, filename):
        path = MODELS_A / filename
        assert path.exists(), f"Missing model file: {path}"

    @pytest.mark.parametrize("filename", [
        "distractor_rf.pkl",
        "distractor_lr.pkl",
    ])
    def test_model_b_file_exists(self, filename):
        path = MODELS_B / filename
        assert path.exists(), f"Missing model file: {path}"

    def test_all_pkl_files_are_valid_pickle(self):
        for pkl_dir in [MODELS_A, MODELS_B]:
            for pkl_file in pkl_dir.glob("*.pkl"):
                with open(pkl_file, "rb") as f:
                    obj = pickle.load(f)
                assert obj is not None, f"Failed to load {pkl_file}"


class TestQuestionGeneration:
    """Test Model A question generation."""

    def test_generate_returns_tuple(self):
        from src.inference import generate_question
        result = generate_question(SAMPLE_ARTICLE)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_generated_question_is_string(self):
        from src.inference import generate_question
        question, answer = generate_question(SAMPLE_ARTICLE)
        assert isinstance(question, str)
        assert isinstance(answer, str)
        assert len(question) > 0
        assert len(answer) > 0

    def test_generated_question_ends_with_question_mark(self):
        from src.inference import generate_question
        question, _ = generate_question(SAMPLE_ARTICLE)
        assert question.strip().endswith("?"), f"Question should end with '?': {question}"


class TestAnswerVerification:
    """Test Model A answer verification."""

    def test_verify_returns_probabilities(self):
        from src.inference import verify_options
        options = ["The Great Wall", "The Eiffel Tower", "The Pyramids", "The Colosseum"]
        probs = verify_options(SAMPLE_ARTICLE, "What is one of the greatest wonders?", options)
        assert isinstance(probs, np.ndarray)
        assert probs.shape == (4,)

    def test_probabilities_are_valid(self):
        from src.inference import verify_options
        options = ["China", "France", "Egypt", "Italy"]
        probs = verify_options(SAMPLE_ARTICLE, "Which country built the Great Wall?", options)
        assert all(0 <= p <= 1 for p in probs), f"Probabilities out of range: {probs}"


class TestDistractorGeneration:
    """Test Model B distractor generation."""

    def test_generates_three_distractors(self):
        from src.inference import generate_distractors
        distractors = generate_distractors(
            SAMPLE_ARTICLE,
            "What is one of the greatest wonders?",
            "The Great Wall",
            k=3,
        )
        assert isinstance(distractors, list)
        assert len(distractors) == 3

    def test_distractors_are_strings(self):
        from src.inference import generate_distractors
        distractors = generate_distractors(
            SAMPLE_ARTICLE,
            "What is one of the greatest wonders?",
            "The Great Wall",
            k=3,
        )
        for d in distractors:
            assert isinstance(d, str)
            assert len(d) > 0


class TestHintGeneration:
    """Test Model B hint generation."""

    def test_generates_three_hints(self):
        from src.inference import generate_hints
        hints = generate_hints(SAMPLE_ARTICLE, "What is one of the greatest wonders?", k=3)
        assert isinstance(hints, list)
        assert len(hints) == 3

    def test_hints_have_scores(self):
        from src.inference import generate_hints
        hints = generate_hints(SAMPLE_ARTICLE, "What is one of the greatest wonders?", k=3)
        for text, score in hints:
            assert isinstance(text, str)
            assert isinstance(score, float)
            assert len(text) > 0


class TestFullPipeline:
    """Integration test for the complete pipeline."""

    def test_full_pipeline_returns_all_fields(self):
        from src.inference import full_pipeline
        result = full_pipeline(SAMPLE_ARTICLE)
        assert "question" in result
        assert "correct_answer" in result
        assert "distractors" in result
        assert "hints" in result
        assert "options" in result
        assert "correct_index" in result

    def test_full_pipeline_options_contain_correct_answer(self):
        from src.inference import full_pipeline
        result = full_pipeline(SAMPLE_ARTICLE)
        assert result["correct_answer"] in result["options"]
        assert result["options"][result["correct_index"]] == result["correct_answer"]

    def test_full_pipeline_has_four_options(self):
        from src.inference import full_pipeline
        result = full_pipeline(SAMPLE_ARTICLE)
        assert len(result["options"]) == 4


class TestEvaluateModule:
    """Test the evaluate.py metric utilities."""

    def test_binary_metrics(self):
        from src.evaluate import binary_metrics
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.4, 0.6, 0.9])
        metrics = binary_metrics(y_true, y_prob)
        assert "accuracy" in metrics
        assert "macro_f1" in metrics
        assert metrics["accuracy"] == 1.0

    def test_mcq_accuracy(self):
        from src.evaluate import mcq_accuracy
        df = pd.DataFrame({
            "id": ["q1", "q1", "q1", "q1"],
            "question_clean": ["test", "test", "test", "test"],
            "is_correct": [0, 0, 1, 0],
        })
        probs = np.array([0.1, 0.2, 0.8, 0.3])
        acc = mcq_accuracy(df, probs)
        assert acc == 1.0

    def test_bleu_scores(self):
        from src.evaluate import bleu_scores
        refs = ["the cat sat on the mat"]
        hyps = ["the cat sat on the mat"]
        scores = bleu_scores(refs, hyps)
        assert "bleu1" in scores
        assert "bleu4" in scores
        assert scores["bleu1"] > 0.9

    def test_full_nlg_evaluation(self):
        from src.evaluate import full_nlg_evaluation
        refs = ["the quick brown fox"]
        hyps = ["a fast brown fox"]
        result = full_nlg_evaluation(refs, hyps)
        assert "bleu1" in result
        assert "rouge1" in result
        assert "meteor" in result


class TestDataFiles:
    """Verify data files exist."""

    @pytest.mark.parametrize("split", ["train", "val", "test"])
    def test_raw_csv_exists(self, split):
        path = DATA_RAW / f"{split}.csv"
        assert path.exists(), f"Missing data file: {path}"

    def test_raw_csv_has_expected_columns(self):
        df = pd.read_csv(DATA_RAW / "test.csv", nrows=1)
        for col in ["id", "article", "question", "A", "B", "C", "D", "answer"]:
            assert col in df.columns, f"Missing column: {col}"
