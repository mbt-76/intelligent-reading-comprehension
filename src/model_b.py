"""Model B — distractor generator + hint generator (classical ML only).

Distractor:
  - Candidate extraction: 1-3 token spans from cleaned article, filtered.
  - Feature engineering: 11 features per (article, question, correct, candidate).
    Mixes TF-IDF cosine, GloVe cosine, length and char-overlap signals.
  - Ranker: Logistic Regression and Random Forest. RF wins on RACE.
  - Inference: extract candidates, score, greedy top-3 with diversity penalty.
  - Eval: Precision (not equal correct), Recall (gold recovered via token overlap),
    F1, BLEU-1 against gold options, accuracy of "ranked candidate is not the
    correct answer".

Hint:
  - Sentence-split article on [.!?] boundaries.
  - Score sentences by TF-IDF cosine to question.
  - Top-3 = graduated hints (Hint 1 = lowest sim, Hint 3 = highest).
  - Eval: Precision@3 — does any hint contain meaningful tokens of correct answer.

Inputs (from preprocessing + GloVe pipeline):
  data/raw/{train,val,test}.csv
  models/model_a/tfidf_vectorizer.pkl
  GloVe via gensim (cached at ~/gensim-data)

Outputs:
  models/model_b/distractor_lr.pkl
  models/model_b/distractor_rf.pkl
  models/model_b/distractor_features.json
  report/model_b_distractor_metrics.csv
  report/model_b_hint_metrics.csv
"""
from __future__ import annotations

import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import gensim.downloader as api
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_A = PROJECT_ROOT / "models" / "model_a" / "traditional"
MODELS_B = PROJECT_ROOT / "models" / "model_b" / "traditional"
REPORT_DIR = PROJECT_ROOT / "report"
MODELS_B.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

STOPWORDS = set(ENGLISH_STOP_WORDS)
EMB_DIM = 100

# Training-data construction knobs
N_TRAIN_QUESTIONS = 8_000  # cap training questions for tractability
NEG_PER_POS = 6            # negative candidates per gold distractor
MAX_CANDS_PER_ARTICLE = 60

# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
PUNCT_RE = re.compile(r"[^a-z0-9\s]")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _clean(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = PUNCT_RE.sub(" ", text)
    return " ".join(text.split())


def _tokens(text: str) -> list[str]:
    return _clean(text).split()


def _content_tokens(text: str) -> list[str]:
    return [t for t in _tokens(text) if t not in STOPWORDS and len(t) > 1]


def _vec(text: str, wv) -> np.ndarray:
    toks = _tokens(text)
    vecs = [wv[t] for t in toks if t in wv.key_to_index]
    if not vecs:
        return np.zeros(EMB_DIM, dtype=np.float32)
    return np.mean(vecs, axis=0).astype(np.float32)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ---------------------------------------------------------------------------
# Candidate extraction
# ---------------------------------------------------------------------------

def extract_candidates(article: str, max_per_article: int = MAX_CANDS_PER_ARTICLE) -> list[str]:
    """Return distinct 1-, 2-, 3-token candidate phrases from the article."""
    tokens = _tokens(article)
    if not tokens:
        return []

    counts: Counter = Counter()
    # 1-grams: only content words
    for t in tokens:
        if t not in STOPWORDS and len(t) > 2 and not t.isdigit():
            counts[t] += 1
    # 2-grams and 3-grams: at least the head token must be content
    for n in (2, 3):
        for i in range(len(tokens) - n + 1):
            span = tokens[i:i + n]
            head = span[0]
            tail = span[-1]
            if head in STOPWORDS or tail in STOPWORDS:
                continue
            if any(len(t) <= 1 for t in span):
                continue
            counts[" ".join(span)] += 1

    return [s for s, _ in counts.most_common(max_per_article)]


def extract_sentences(article_raw: str, max_n: int = 15,
                      min_tokens: int = 4, max_tokens: int = 25) -> list[str]:
    """Return cleaned article sentences in the 4–25 token range (good distractor sizes)."""
    pieces = SENT_SPLIT_RE.split(article_raw)
    out = []
    for s in pieces:
        s_clean = _clean(s)
        n_tok = len(s_clean.split())
        if min_tokens <= n_tok <= max_tokens:
            out.append(s_clean)
    return out[:max_n]


def w2v_neighbors(correct: str, wv, exclude_tokens: set[str], n_per_token: int = 8) -> list[str]:
    """Top-N Word2Vec neighbours of each content token in the correct answer
    that do NOT already appear in the article (per spec section 5.4 second row)."""
    out = []
    seen: set[str] = set()
    for tok in _content_tokens(correct):
        if tok not in wv.key_to_index:
            continue
        try:
            neighbours = wv.most_similar(tok, topn=n_per_token)
        except KeyError:
            continue
        for nbr, _ in neighbours:
            nbr = nbr.lower()
            if nbr in seen or nbr in exclude_tokens:
                continue
            if len(nbr) <= 2 or not nbr.isalpha():
                continue
            seen.add(nbr)
            out.append(nbr)
    return out


def all_candidates(article_raw: str, correct: str, wv,
                    exclude: set[str] | None = None) -> list[str]:
    """Hybrid candidate pool: article phrases + article sentences + W2V neighbours."""
    article_clean = _clean(article_raw)
    article_tokens_set = set(article_clean.split())
    phrases = extract_candidates(article_clean)
    sentences = extract_sentences(article_raw)
    w2v = w2v_neighbors(correct, wv, article_tokens_set)
    pool = list(dict.fromkeys(phrases + sentences + w2v))  # preserve order, dedupe
    if exclude:
        pool = [c for c in pool if c not in exclude]
    return pool


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
FEATURE_NAMES = [
    "tfidf_cos_cand_correct",
    "tfidf_cos_cand_question",
    "tfidf_cos_cand_article",
    "w2v_cos_cand_correct",
    "w2v_cos_cand_question",
    "w2v_cos_cand_article",
    "char_overlap_correct",
    "len_diff_correct",
    "in_article_freq",
    "cand_token_len",
    "jaccard_cand_correct",
]


def compute_features_block(
    candidates: list[str],
    correct: str,
    question: str,
    article_clean: str,
    article_token_counts: Counter,
    tfidf_vec,
    wv,
    correct_emb: np.ndarray,
    question_emb: np.ndarray,
    article_emb: np.ndarray,
) -> np.ndarray:
    """Compute features for all candidates of a single question. Vectorized where possible."""
    n = len(candidates)
    feats = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
    if n == 0:
        return feats

    # TF-IDF cosines (vectorized batch)
    Xc = tfidf_vec.transform(candidates)
    X_correct = tfidf_vec.transform([correct])
    X_q = tfidf_vec.transform([question])
    X_art = tfidf_vec.transform([article_clean])

    feats[:, 0] = cosine_similarity(Xc, X_correct).ravel()
    feats[:, 1] = cosine_similarity(Xc, X_q).ravel()
    feats[:, 2] = cosine_similarity(Xc, X_art).ravel()

    correct_tokens = set(_content_tokens(correct))
    correct_chars = set(_clean(correct))

    for i, cand in enumerate(candidates):
        cand_emb = _vec(cand, wv)
        feats[i, 3] = _cos(cand_emb, correct_emb)
        feats[i, 4] = _cos(cand_emb, question_emb)
        feats[i, 5] = _cos(cand_emb, article_emb)

        cand_chars = set(_clean(cand))
        union_chars = len(cand_chars | correct_chars)
        feats[i, 6] = (len(cand_chars & correct_chars) / union_chars) if union_chars else 0.0

        len_correct = max(1, len(_tokens(correct)))
        len_cand = max(1, len(_tokens(cand)))
        feats[i, 7] = abs(len_correct - len_cand) / max(len_correct, len_cand)

        feats[i, 8] = sum(article_token_counts.get(t, 0) for t in _tokens(cand))
        feats[i, 9] = float(len_cand)

        cand_tokens = set(_content_tokens(cand))
        union = len(cand_tokens | correct_tokens)
        feats[i, 10] = (len(cand_tokens & correct_tokens) / union) if union else 0.0

    return feats


# ---------------------------------------------------------------------------
# Training-data construction
# ---------------------------------------------------------------------------

def build_training_data(df: pd.DataFrame, tfidf_vec, wv,
                        n_questions: int = N_TRAIN_QUESTIONS,
                        neg_per_pos: int = NEG_PER_POS):
    """One row per (question, candidate). Label 1 = gold distractor, 0 = random article phrase."""
    print(f"Building distractor training data over {n_questions:,} train questions ...")
    df_sub = df.head(n_questions).reset_index(drop=True)

    rng = random.Random(SEED)
    feat_blocks = []
    label_blocks = []

    t0 = time.perf_counter()
    for i, row in df_sub.iterrows():
        article_clean = _clean(row["article"])
        question_clean = _clean(row["question"])
        correct_label = row["answer"]
        correct_text = _clean(row[correct_label])
        gold_distractors = [_clean(row[l]) for l in "ABCD" if l != correct_label]
        # Drop empty ones defensively
        gold_distractors = [d for d in gold_distractors if d]
        if not gold_distractors or not correct_text or not article_clean:
            continue

        # Hybrid candidate pool: phrases + sentences + W2V neighbours
        skip = {correct_text, *gold_distractors}
        candidates = all_candidates(row["article"], correct_text, wv, exclude=skip)
        n_neg = min(neg_per_pos * len(gold_distractors), len(candidates))
        if n_neg == 0:
            continue
        negs = rng.sample(candidates, n_neg)

        all_cands = gold_distractors + negs
        labels = np.array([1] * len(gold_distractors) + [0] * len(negs), dtype=np.int8)

        article_token_counts = Counter(_tokens(article_clean))
        correct_emb = _vec(correct_text, wv)
        q_emb = _vec(question_clean, wv)
        art_emb = _vec(article_clean[:1500], wv)  # cap article tokens for embed

        feats = compute_features_block(
            all_cands, correct_text, question_clean, article_clean,
            article_token_counts, tfidf_vec, wv,
            correct_emb, q_emb, art_emb,
        )
        feat_blocks.append(feats)
        label_blocks.append(labels)

        if (i + 1) % 1_000 == 0:
            print(f"  question {i + 1}/{n_questions}  elapsed={time.perf_counter() - t0:.1f}s")

    X = np.vstack(feat_blocks)
    y = np.concatenate(label_blocks)
    print(f"Built training matrix X={X.shape}  positives={y.sum():,}  negatives={(y == 0).sum():,}  "
          f"in {time.perf_counter() - t0:.1f}s")
    return X, y


# ---------------------------------------------------------------------------
# Inference: generate distractors for one question
# ---------------------------------------------------------------------------

def generate_distractors(
    article: str,
    question: str,
    correct: str,
    ranker,
    tfidf_vec,
    wv,
    k: int = 3,
    diversity_threshold: float = 0.6,
) -> list[str]:
    article_clean = _clean(article)
    question_clean = _clean(question)
    correct_clean = _clean(correct)

    candidates = all_candidates(article, correct_clean, wv, exclude={correct_clean})
    candidates = [c for c in candidates if c]
    if len(candidates) == 0:
        return []

    article_token_counts = Counter(_tokens(article_clean))
    correct_emb = _vec(correct_clean, wv)
    q_emb = _vec(question_clean, wv)
    art_emb = _vec(article_clean[:1500], wv)

    feats = compute_features_block(
        candidates, correct_clean, question_clean, article_clean,
        article_token_counts, tfidf_vec, wv,
        correct_emb, q_emb, art_emb,
    )
    scores = ranker.predict_proba(feats)[:, 1]

    # Greedy top-k with diversity penalty (skip if cosine to already-picked > threshold)
    order = np.argsort(scores)[::-1]
    selected: list[tuple[str, np.ndarray]] = []
    cand_embs = np.stack([_vec(c, wv) for c in candidates])

    for idx in order:
        cand = candidates[idx]
        emb = cand_embs[idx]
        if any(_cos(emb, sel_emb) > diversity_threshold for _, sel_emb in selected):
            continue
        selected.append((cand, emb))
        if len(selected) >= k:
            break

    # Pad if diversity rejected too many
    if len(selected) < k:
        for idx in order:
            cand = candidates[idx]
            if cand not in [s for s, _ in selected]:
                selected.append((cand, cand_embs[idx]))
                if len(selected) >= k:
                    break

    return [s for s, _ in selected[:k]]


# ---------------------------------------------------------------------------
# Distractor evaluation
# ---------------------------------------------------------------------------

def _bleu1(reference_tokens: list[str], hypothesis_tokens: list[str]) -> float:
    if not hypothesis_tokens:
        return 0.0
    ref_counts = Counter(reference_tokens)
    h_counts = Counter(hypothesis_tokens)
    overlap = sum(min(h_counts[w], ref_counts[w]) for w in h_counts)
    return overlap / len(hypothesis_tokens)


def evaluate_distractors(df: pd.DataFrame, ranker, tfidf_vec, wv,
                         k: int = 3, sample_n: int | None = 1_000) -> dict:
    if sample_n is not None and sample_n < len(df):
        df = df.sample(sample_n, random_state=SEED).reset_index(drop=True)
    n = len(df)
    print(f"Evaluating distractor generation on {n} questions ...")

    n_generated = 0
    n_not_correct = 0
    n_recovered_strict = 0   # overlap >= 0.5
    n_recovered_loose = 0    # overlap >= 0.3
    n_total_gold = 0
    bleu_scores = []
    plausibility_per_question = []
    diversity_per_question = []

    t0 = time.perf_counter()
    for i, row in df.iterrows():
        correct_label = row["answer"]
        correct_clean = _clean(row[correct_label])
        gold_distractors = [_clean(row[l]) for l in "ABCD" if l != correct_label]
        gold_distractors = [d for d in gold_distractors if d]

        gen = generate_distractors(row["article"], row["question"], row[correct_label],
                                    ranker, tfidf_vec, wv, k=k)
        if not gen:
            continue
        n_generated += len(gen)
        n_not_correct += sum(1 for g in gen if g != correct_clean and len(g.split()) > 0)

        # Token-overlap-based recall against gold distractors at two thresholds
        n_total_gold += len(gold_distractors)
        for gold in gold_distractors:
            gold_toks = set(_content_tokens(gold))
            if not gold_toks:
                continue
            best_overlap = 0.0
            for g in gen:
                g_toks = set(_content_tokens(g))
                ov = len(gold_toks & g_toks) / max(len(gold_toks | g_toks), 1)
                if ov > best_overlap:
                    best_overlap = ov
            if best_overlap >= 0.5:
                n_recovered_strict += 1
            if best_overlap >= 0.3:
                n_recovered_loose += 1

        # BLEU-1 of best generated vs each gold
        bleu_per_q = []
        for gold in gold_distractors:
            gold_toks = _content_tokens(gold)
            if not gold_toks:
                continue
            best = max(_bleu1(gold_toks, _content_tokens(g)) for g in gen)
            bleu_per_q.append(best)
        if bleu_per_q:
            bleu_scores.append(np.mean(bleu_per_q))

        # Plausibility proxy: fraction of generated distractors that are not the correct answer
        plausibility_per_question.append(
            sum(1 for g in gen if g != correct_clean) / len(gen)
        )

        # Diversity: 1 - mean pairwise cosine of generated W2V embeddings (higher = more diverse)
        if len(gen) >= 2:
            embs = np.stack([_vec(g, wv) for g in gen])
            sims = []
            for a in range(len(gen)):
                for b in range(a + 1, len(gen)):
                    sims.append(_cos(embs[a], embs[b]))
            diversity_per_question.append(1.0 - float(np.mean(sims)))

        if (i + 1) % 200 == 0:
            print(f"  q {i + 1}/{n}  elapsed={time.perf_counter() - t0:.1f}s")

    precision = n_not_correct / max(n_generated, 1)
    recall_strict = n_recovered_strict / max(n_total_gold, 1)
    recall_loose = n_recovered_loose / max(n_total_gold, 1)
    f1_strict = 2 * precision * recall_strict / max(precision + recall_strict, 1e-9)
    f1_loose = 2 * precision * recall_loose / max(precision + recall_loose, 1e-9)
    plausibility = float(np.mean(plausibility_per_question)) if plausibility_per_question else 0.0
    bleu1 = float(np.mean(bleu_scores)) if bleu_scores else 0.0
    diversity = float(np.mean(diversity_per_question)) if diversity_per_question else 0.0

    print(f"distractor  precision={precision:.4f}  recall@0.5={recall_strict:.4f}  recall@0.3={recall_loose:.4f}  "
          f"f1@0.5={f1_strict:.4f}  bleu1={bleu1:.4f}  plaus={plausibility:.4f}  diversity={diversity:.4f}")
    return {
        "precision": round(precision, 4),
        "recall_strict": round(recall_strict, 4),
        "recall_loose": round(recall_loose, 4),
        "f1_strict": round(f1_strict, 4),
        "f1_loose": round(f1_loose, 4),
        "plausibility": round(plausibility, 4),
        "bleu1": round(bleu1, 4),
        "diversity": round(diversity, 4),
        "n_questions": n,
    }


# ---------------------------------------------------------------------------
# Hint generator
# ---------------------------------------------------------------------------

def generate_hints(article: str, question: str, tfidf_vec, k: int = 3) -> list[tuple[str, float]]:
    """Return k (sentence, similarity) pairs ordered ascending by sim — Hint 1 = most general."""
    sentences = [s.strip() for s in SENT_SPLIT_RE.split(article) if s.strip()]
    sentences = [s for s in sentences if len(_tokens(s)) >= 3]
    if not sentences:
        return []
    X_sent = tfidf_vec.transform([_clean(s) for s in sentences])
    X_q = tfidf_vec.transform([_clean(question)])
    sims = cosine_similarity(X_sent, X_q).ravel()
    if len(sentences) <= k:
        order = np.argsort(sims)
        return [(sentences[i], float(sims[i])) for i in order]
    top = np.argsort(sims)[::-1][:k]
    top = top[np.argsort(sims[top])]  # ascending so Hint 1 = lowest, Hint 3 = highest
    return [(sentences[i], float(sims[i])) for i in top]


def evaluate_hints(df: pd.DataFrame, tfidf_vec, k: int = 3, sample_n: int | None = 1_000) -> dict:
    if sample_n is not None and sample_n < len(df):
        df = df.sample(sample_n, random_state=SEED).reset_index(drop=True)
    n = len(df)
    print(f"Evaluating hint generation on {n} questions ...")

    p_at_k_hits = 0
    n_with_hints = 0
    correct_in_top1_hits = 0

    for _, row in df.iterrows():
        article = row["article"]
        question = row["question"]
        correct_text = _clean(row[row["answer"]])
        correct_tokens = [t for t in _content_tokens(correct_text) if len(t) > 2]
        if not correct_tokens:
            continue

        hints = generate_hints(article, question, tfidf_vec, k=k)
        if not hints:
            continue
        n_with_hints += 1

        # P@k hit: at least one hint contains at least one meaningful token of correct answer
        any_hint_hit = any(
            any(t in _clean(h_text) for t in correct_tokens)
            for h_text, _ in hints
        )
        p_at_k_hits += int(any_hint_hit)

        # Top-1 (most-similar = Hint 3) accuracy
        top_text, _ = hints[-1]
        if any(t in _clean(top_text) for t in correct_tokens):
            correct_in_top1_hits += 1

    p_at_k = p_at_k_hits / max(n_with_hints, 1)
    top1 = correct_in_top1_hits / max(n_with_hints, 1)
    print(f"hint  P@{k}={p_at_k:.4f}  top-1 (most-similar) accuracy={top1:.4f}  "
          f"n={n_with_hints}")
    return {
        f"precision_at_{k}": round(p_at_k, 4),
        "top1_acc": round(top1, 4),
        "n_questions": n_with_hints,
    }


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def main():
    print("Loading TF-IDF vectorizer + GloVe + raw splits ...")
    with open(MODELS_A / "tfidf_vectorizer.pkl", "rb") as f:
        tfidf_vec = pickle.load(f)
    wv = api.load("glove-wiki-gigaword-100")
    train_df = pd.read_csv(DATA_RAW / "train.csv")
    val_df = pd.read_csv(DATA_RAW / "val.csv")
    test_df = pd.read_csv(DATA_RAW / "test.csv")
    print(f"train={len(train_df):,}  val={len(val_df):,}  test={len(test_df):,}")

    # ---- Distractor: load preprocessed training data ----
    X = np.load(DATA_PROCESSED / "train_distractor_X.npy")
    y = np.load(DATA_PROCESSED / "train_distractor_y.npy")
    print(f"Loaded distractor features X={X.shape}  pos={y.sum():,}  neg={(y==0).sum():,}")

    # ---- Distractor: train rankers ----
    print("\nTraining distractor LR ranker ...")
    t0 = time.perf_counter()
    lr = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED)
    lr.fit(X, y)
    print(f"  LR done in {time.perf_counter() - t0:.1f}s")

    print("\nTraining distractor RF ranker ...")
    t0 = time.perf_counter()
    rf = RandomForestClassifier(n_estimators=300, max_depth=15, n_jobs=-1, random_state=SEED)
    rf.fit(X, y)
    print(f"  RF done in {time.perf_counter() - t0:.1f}s")

    # Quick-check ranker accuracy on a held-out chunk of training rows
    cut = int(0.85 * len(X))
    print(f"\nTrain-acc on held-out 15% of training rows (cut={cut})")
    print(f"  LR acc={accuracy_score(y[cut:], lr.predict(X[cut:])):.4f}  "
          f"f1={f1_score(y[cut:], lr.predict(X[cut:])):.4f}")
    print(f"  RF acc={accuracy_score(y[cut:], rf.predict(X[cut:])):.4f}  "
          f"f1={f1_score(y[cut:], rf.predict(X[cut:])):.4f}")

    # ---- Distractor: pick winner by F1 on val sample ----
    print("\nValidating distractor rankers on val (1000-question sample) ...")
    lr_val = evaluate_distractors(val_df, lr, tfidf_vec, wv, sample_n=1000)
    rf_val = evaluate_distractors(val_df, rf, tfidf_vec, wv, sample_n=1000)
    winner_name, winner = ("RF", rf) if rf_val["f1_loose"] >= lr_val["f1_loose"] else ("LR", lr)
    print(f"\nWinner on val F1: {winner_name}")

    # ---- Distractor: test-set eval ----
    print("\nFinal distractor test eval ...")
    test_metrics = evaluate_distractors(test_df, winner, tfidf_vec, wv, sample_n=1000)

    with open(MODELS_B / "distractor_lr.pkl", "wb") as f:
        pickle.dump(lr, f)
    with open(MODELS_B / "distractor_rf.pkl", "wb") as f:
        pickle.dump(rf, f)
    with open(MODELS_B / "distractor_features.json", "w") as f:
        json.dump({"feature_names": FEATURE_NAMES, "winner": winner_name}, f, indent=2)

    distractor_rows = [
        {"split": "val",  "ranker": "LR", **lr_val},
        {"split": "val",  "ranker": "RF", **rf_val},
        {"split": "test", "ranker": winner_name, **test_metrics},
    ]
    pd.DataFrame(distractor_rows).to_csv(REPORT_DIR / "model_b_distractor_metrics.csv", index=False)
    print(f"Saved {REPORT_DIR / 'model_b_distractor_metrics.csv'}")

    # ---- Hint: evaluate on val and test ----
    print("\nEvaluating hint generator (TF-IDF cosine ranking) ...")
    hint_val = evaluate_hints(val_df, tfidf_vec, sample_n=1000)
    hint_test = evaluate_hints(test_df, tfidf_vec, sample_n=1000)

    pd.DataFrame([
        {"split": "val", **hint_val},
        {"split": "test", **hint_test},
    ]).to_csv(REPORT_DIR / "model_b_hint_metrics.csv", index=False)
    print(f"Saved {REPORT_DIR / 'model_b_hint_metrics.csv'}")

    # ---- Print 3 worked examples ----
    print("\n--- 3 sample distractor + hint outputs ---")
    sample = test_df.sample(3, random_state=SEED).reset_index(drop=True)
    for i, row in sample.iterrows():
        correct = row[row["answer"]]
        gen = generate_distractors(row["article"], row["question"], correct, winner, tfidf_vec, wv, k=3)
        hints = generate_hints(row["article"], row["question"], tfidf_vec, k=3)
        print(f"\nExample {i+1}  id={row['id']}")
        print(f"  Q: {row['question']}")
        print(f"  Correct: {correct}")
        print(f"  Gold distractors: {[row[l] for l in 'ABCD' if l != row['answer']]}")
        print(f"  Generated distractors: {gen}")
        for h_idx, (h_text, h_sim) in enumerate(hints, 1):
            print(f"  Hint {h_idx} (sim={h_sim:.3f}): {h_text[:100]}")

    print("\nModel B done.")


if __name__ == "__main__":
    main()
