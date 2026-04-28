# Intelligent Reading Comprehension and Quiz Generation System

BS(CS) Artificial Intelligence Course Project — FAST-NUCES Islamabad

**Students:** Muhammad bin Taimur (23i-0810), Syed Muhammad Mustafa (23i-0661)

## Overview

An AI-powered reading comprehension system built on the RACE dataset using classical machine learning (no neural networks). The system generates comprehension questions, verifies answers, creates plausible distractors, and provides graduated hints.

## Setup

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
```

## Project Structure

```
race_rc_project/
├── data/
│   ├── raw/                          # Original RACE CSV files
│   └── processed/                    # Feature-engineered data
├── models/
│   ├── model_a/traditional/          # Pickled sklearn models (Model A)
│   └── model_b/traditional/          # Pickled sklearn models (Model B)
├── src/
│   ├── preprocessing.py              # Dataset loading & feature engineering
│   ├── train_w2v_models.py           # Training script for Model A
│   ├── train_question_ranker.py      # Question ranker training
│   ├── question_generator.py         # Template-based question generation
│   ├── model_b.py                    # Training script for Model B
│   ├── inference.py                  # Unified inference API
│   └── evaluate.py                   # Metric computation
├── ui/
│   ├── app.py                        # Streamlit entry point
│   └── components/                   # Reusable UI components
├── notebooks/
│   ├── EDA.ipynb                     # Exploratory Data Analysis
│   ├── Model_A.ipynb                 # Model A baseline training
│   ├── Model_A_word2vec.ipynb        # Model A with Word2Vec features
│   └── Model_B.ipynb                 # Model B training
├── tests/
│   └── test_inference.py             # Unit tests
├── report/
│   └── final_report.pdf              # Final project report
├── requirements.txt
└── README.md
```

## Running

### 1. Preprocessing
```bash
python -m src.preprocessing
python -m src.build_w2v_features
```

### 2. Training (via notebooks)
Open and run the notebooks in order:
1. `notebooks/Model_A.ipynb`
2. `notebooks/Model_A_word2vec.ipynb`
3. `notebooks/Model_B.ipynb`

### 3. UI
```bash
streamlit run ui/app.py
```

### 4. Tests
```bash
pytest tests/test_inference.py -v
```

## Models

| Model | Task | MCQ-Acc (test) |
|-------|------|---------------|
| LR + W2V | Verification | 31.5% |
| SVM + W2V | Verification | 34.4% |
| RF + W2V | Verification | 41.8% |
| Ensemble | Verification | 41.3% |
| RF Ranker | Question Generation | 94.0% val acc |

## Dataset

RACE (Reading Comprehension from Examinations): 87,852 questions across 25,135 articles from Chinese middle and high school English exams.
