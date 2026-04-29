"""
Preprocessing pipeline for the RACE Reading Comprehension project.

Produces, for each split (train / val / test):
    - cleaned raw CSV under data/raw/
    - 4x-expanded verification CSV under data/processed/ (one row per option)
    - One-Hot and TF-IDF sparse feature matrices (.npz)
    - handcrafted lexical features (.npy)
    - cosine similarity features (.npy)
    - is_correct label vector (.npy)

Fitted vectorizers are saved with pickle under models/model_a/.

Run end-to-end:
    cd race_rc_project
    python -m src.preprocessing
or:
    python src/preprocessing.py
"""

from __future__ import annotations

import string
from collections import Counter
from pathlib import Path

import pickle
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import normalize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RACE_CSV = PROJECT_ROOT.parent / "race.csv"
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models" / "model_a" / "traditional"

EXPECTED_ROWS = 87_866
PUNCT_TABLE = str.maketrans("", "", string.punctuation)
STOPWORDS = ENGLISH_STOP_WORDS


# ---------------------------------------------------------------------------
# Loading + cleaning
# ---------------------------------------------------------------------------

def load_race(path: Path = RACE_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.columns[0].startswith("Unnamed") or df.columns[0] == "":
        df = df.drop(columns=df.columns[0])
    expected_cols = {"id", "article", "question", "A", "B", "C", "D", "answer"}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"missing expected columns: {missing}")
    if len(df) != EXPECTED_ROWS:
        print(f"[warn] expected {EXPECTED_ROWS} rows, got {len(df)}")
    nulls = df[list(expected_cols)].isnull().sum()
    if nulls.any():
        print(f"[warn] dropping rows with nulls:\n{nulls[nulls > 0].to_string()}")
        df = df.dropna(subset=list(expected_cols))
        print(f"[warn] {len(df):,} rows remain after dropna")
    return df.reset_index(drop=True)


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = text.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    text = text.translate(PUNCT_TABLE)
    text = " ".join(text.split())
    return text


def add_clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("article", "question", "A", "B", "C", "D"):
        out[f"{col}_clean"] = out[col].map(clean_text)
    return out


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------

def split_by_article(
    df: pd.DataFrame,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-9:
        raise ValueError("split fractions must sum to 1")

    groups = df["id"].to_numpy()
    gss1 = GroupShuffleSplit(n_splits=1, test_size=val_frac + test_frac, random_state=seed)
    train_idx, temp_idx = next(gss1.split(df, groups=groups))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    temp_df = df.iloc[temp_idx].reset_index(drop=True)

    rel_test = test_frac / (val_frac + test_frac)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
    val_idx, test_idx = next(gss2.split(temp_df, groups=temp_df["id"].to_numpy()))
    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)

    train_ids, val_ids, test_ids = set(train_df.id), set(val_df.id), set(test_df.id)
    assert not (train_ids & val_ids), "train/val article id leakage"
    assert not (train_ids & test_ids), "train/test article id leakage"
    assert not (val_ids & test_ids), "val/test article id leakage"

    return train_df, val_df, test_df


# ---------------------------------------------------------------------------
# Verification dataset (one row per option)
# ---------------------------------------------------------------------------

def build_verification_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Expand each question row into 4 option rows with is_correct label."""
    frames = []
    for label in ("A", "B", "C", "D"):
        chunk = pd.DataFrame({
            "id": df["id"].values,
            "article_clean": df["article_clean"].values,
            "question_clean": df["question_clean"].values,
            "option_text_clean": df[f"{label}_clean"].values,
            "option_label": label,
            "is_correct": (df["answer"].values == label).astype(np.int8),
        })
        frames.append(chunk)
    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["id", "option_label"], kind="stable").reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# Vectorizers
# ---------------------------------------------------------------------------

def fit_onehot_vectorizer(train_articles):
    vec = CountVectorizer(
        binary=True,
        max_features=10_000,
        stop_words="english",
        ngram_range=(1, 1),
        min_df=2,
    )
    vec.fit(train_articles)
    return vec


def fit_tfidf_vectorizer(train_articles):
    vec = TfidfVectorizer(
        max_features=10_000,
        stop_words="english",
        sublinear_tf=True,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        norm="l2",
    )
    vec.fit(train_articles)
    return vec


def make_combined_text(df: pd.DataFrame) -> list[str]:
    """Combine article (twice for emphasis) + question + option per TF-IDF manual ch.6.2."""
    return [
        f"{a} {a} {q} {o}"
        for a, q, o in zip(
            df["article_clean"].values,
            df["question_clean"].values,
            df["option_text_clean"].values,
        )
    ]


# ---------------------------------------------------------------------------
# Cosine similarity features
# ---------------------------------------------------------------------------

def row_cosine(A: sparse.spmatrix, B: sparse.spmatrix) -> np.ndarray:
    """Element-wise cosine similarity between aligned rows of two sparse matrices."""
    A_n = normalize(A, axis=1, norm="l2", copy=False)
    B_n = normalize(B, axis=1, norm="l2", copy=False)
    return np.asarray(A_n.multiply(B_n).sum(axis=1)).ravel().astype(np.float32)


def compute_cosine_features(
    df: pd.DataFrame,
    onehot_vec: CountVectorizer,
    tfidf_vec: TfidfVectorizer,
) -> np.ndarray:
    art_q = (df["article_clean"] + " " + df["question_clean"]).tolist()
    opt = df["option_text_clean"].tolist()
    q = df["question_clean"].tolist()

    X_aq_oh = onehot_vec.transform(art_q)
    X_opt_oh = onehot_vec.transform(opt)
    X_q_oh = onehot_vec.transform(q)

    X_aq_tf = tfidf_vec.transform(art_q)
    X_opt_tf = tfidf_vec.transform(opt)
    X_q_tf = tfidf_vec.transform(q)

    cos_aq_opt_oh = row_cosine(X_aq_oh, X_opt_oh)
    cos_q_opt_oh = row_cosine(X_q_oh, X_opt_oh)
    cos_aq_opt_tf = row_cosine(X_aq_tf, X_opt_tf)
    cos_q_opt_tf = row_cosine(X_q_tf, X_opt_tf)

    return np.stack(
        [cos_aq_opt_oh, cos_q_opt_oh, cos_aq_opt_tf, cos_q_opt_tf],
        axis=1,
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# Handcrafted lexical features
# ---------------------------------------------------------------------------

HANDCRAFTED_NAMES = [
    "article_len_tokens",
    "question_len_tokens",
    "option_len_tokens",
    "q_option_overlap",
    "q_option_jaccard",
    "art_option_overlap",
    "art_option_jaccard",
    "art_question_overlap",
    "art_question_jaccard",
    "option_in_article",
    "option_token_freq_in_article",
    "char_match_ratio",
]


def _tokens_no_stop(text: str) -> list[str]:
    return [t for t in text.split() if t not in STOPWORDS and len(t) > 1]


def _overlap_jaccard(a_tokens: list[str], b_tokens: list[str]) -> tuple[int, float]:
    sa, sb = set(a_tokens), set(b_tokens)
    overlap = len(sa & sb)
    union = len(sa | sb)
    jaccard = (overlap / union) if union else 0.0
    return overlap, jaccard


def compute_handcrafted_features(df: pd.DataFrame) -> np.ndarray:
    """Assumes df is sorted so rows sharing the same article are contiguous (e.g. by id)."""
    n = len(df)
    feats = np.zeros((n, len(HANDCRAFTED_NAMES)), dtype=np.float32)

    art_arr = df["article_clean"].values
    q_arr = df["question_clean"].values
    opt_arr = df["option_text_clean"].values

    prev_art: str | None = None
    art_tokens: list[str] = []
    art_counter: Counter = Counter()
    art_char_set: set[str] = set()

    for i in range(n):
        art = art_arr[i]
        q = q_arr[i]
        opt = opt_arr[i]

        if art != prev_art:
            art_tokens = _tokens_no_stop(art)
            art_counter = Counter(art_tokens)
            art_char_set = set(art)
            prev_art = art

        q_tokens = _tokens_no_stop(q)
        opt_tokens = _tokens_no_stop(opt)

        feats[i, 0] = len(art_tokens)
        feats[i, 1] = len(q_tokens)
        feats[i, 2] = len(opt_tokens)

        feats[i, 3], feats[i, 4] = _overlap_jaccard(q_tokens, opt_tokens)
        feats[i, 5], feats[i, 6] = _overlap_jaccard(art_tokens, opt_tokens)
        feats[i, 7], feats[i, 8] = _overlap_jaccard(art_tokens, q_tokens)

        feats[i, 9] = 1.0 if (opt and opt in art) else 0.0
        feats[i, 10] = sum(art_counter.get(tok, 0) for tok in opt_tokens)

        opt_char_set = set(opt)
        union = len(opt_char_set | art_char_set)
        feats[i, 11] = (len(opt_char_set & art_char_set) / union) if union else 0.0

    return feats


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_split_features(
    name: str,
    X_onehot: sparse.spmatrix,
    X_tfidf: sparse.spmatrix,
    X_handcrafted: np.ndarray,
    X_cosine: np.ndarray,
    y: np.ndarray,
) -> None:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    save_npz(DATA_PROCESSED / f"{name}_X_onehot.npz", X_onehot)
    save_npz(DATA_PROCESSED / f"{name}_X_tfidf.npz", X_tfidf)
    np.save(DATA_PROCESSED / f"{name}_handcrafted.npy", X_handcrafted)
    np.save(DATA_PROCESSED / f"{name}_cosine.npy", X_cosine)
    np.save(DATA_PROCESSED / f"{name}_y.npy", y)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_pipeline() -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[1/10] loading {RACE_CSV} ...")
    df_raw = load_race(RACE_CSV)
    print(f"       loaded {len(df_raw):,} rows, {df_raw['id'].nunique():,} unique articles")

    print("[2/10] cleaning text ...")
    df = add_clean_columns(df_raw)

    print("[3/10] splitting by article id ...")
    train_df, val_df, test_df = split_by_article(df)
    print(f"       train={len(train_df):,}  val={len(val_df):,}  test={len(test_df):,}")
    train_df.to_csv(DATA_RAW / "train.csv", index=False)
    val_df.to_csv(DATA_RAW / "val.csv", index=False)
    test_df.to_csv(DATA_RAW / "test.csv", index=False)

    print("[4/10] building verification datasets (1 row per option) ...")
    train_v = build_verification_dataset(train_df)
    val_v = build_verification_dataset(val_df)
    test_v = build_verification_dataset(test_df)
    print(f"       verification rows: train={len(train_v):,}  val={len(val_v):,}  test={len(test_v):,}")
    print(f"       y_train mean (should be ~0.25): {train_v['is_correct'].mean():.4f}")
    train_v.to_csv(DATA_PROCESSED / "train_verification.csv", index=False)
    val_v.to_csv(DATA_PROCESSED / "val_verification.csv", index=False)
    test_v.to_csv(DATA_PROCESSED / "test_verification.csv", index=False)

    print("[5/10] fitting One-Hot vectorizer on train articles ...")
    train_articles = train_df["article_clean"].drop_duplicates().tolist()
    print(f"       {len(train_articles):,} unique training articles for fit")
    onehot_vec = fit_onehot_vectorizer(train_articles)
    with open(MODELS_DIR / "onehot_vectorizer.pkl", "wb") as f:
        pickle.dump(onehot_vec, f)
    print(f"       One-Hot vocab size: {len(onehot_vec.vocabulary_):,}")

    print("[6/10] fitting TF-IDF vectorizer on train articles ...")
    tfidf_vec = fit_tfidf_vectorizer(train_articles)
    with open(MODELS_DIR / "tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(tfidf_vec, f)
    print(f"       TF-IDF vocab size: {len(tfidf_vec.vocabulary_):,}")

    summary_rows = []
    for name, vdf in (("train", train_v), ("val", val_v), ("test", test_v)):
        print(f"[7-9/10] processing {name} split ({len(vdf):,} rows) ...")
        combined = make_combined_text(vdf)

        X_onehot = onehot_vec.transform(combined)
        X_tfidf = tfidf_vec.transform(combined)

        X_handcrafted = compute_handcrafted_features(vdf)
        X_cosine = compute_cosine_features(vdf, onehot_vec, tfidf_vec)
        y = vdf["is_correct"].values.astype(np.int8)

        save_split_features(name, X_onehot, X_tfidf, X_handcrafted, X_cosine, y)

        summary_rows.append({
            "split": name,
            "rows": len(vdf),
            "onehot_shape": X_onehot.shape,
            "tfidf_shape": X_tfidf.shape,
            "handcrafted_shape": X_handcrafted.shape,
            "cosine_shape": X_cosine.shape,
            "y_mean": float(y.mean()),
            "tfidf_cos_correct_mean": float(X_cosine[y == 1, 2].mean()),
            "tfidf_cos_incorrect_mean": float(X_cosine[y == 0, 2].mean()),
        })

    print("[10/10] summary:")
    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False))

    print("\nSanity check — TF-IDF cosine(article+question, option) by class:")
    for r in summary_rows:
        diff = r["tfidf_cos_correct_mean"] - r["tfidf_cos_incorrect_mean"]
        print(
            f"  {r['split']:5s}  correct={r['tfidf_cos_correct_mean']:.4f}  "
            f"incorrect={r['tfidf_cos_incorrect_mean']:.4f}  diff={diff:+.4f}"
        )

    print("\nDone. Artifacts written to:")
    print(f"  {DATA_RAW}")
    print(f"  {DATA_PROCESSED}")
    print(f"  {MODELS_DIR}")


# ---------------------------------------------------------------------------
# Stage 2 — Model A Generation + Model B Distractor preprocessing
# (requires GloVe; run after base pipeline + build_w2v_features)
# ---------------------------------------------------------------------------

import re
import random

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
SEED = 42

# --- GloVe helpers ---

_EMB_DIM = 100


def _glove_vec(text: str, wv) -> np.ndarray:
    toks = clean_text(text).split()
    vecs = [wv[t] for t in toks if t in wv.key_to_index]
    if not vecs:
        return np.zeros(_EMB_DIM, dtype=np.float32)
    return np.mean(vecs, axis=0).astype(np.float32)


def _glove_cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# =====================================================================
# Model A Generation — question-quality training data
# =====================================================================

QGEN_FEATURE_NAMES = [
    "tfidf_cos_q_art", "tfidf_cos_a_art",
    "w2v_cos_q_art", "w2v_cos_a_art",
    "answer_in_article", "answer_token_overlap",
    "q_len", "a_len",
    "has_wh", "has_blank",
    "content_overlap", "article_coverage",
    "q_specificity",
]

_WH_WORDS = {"who", "what", "where", "when", "why", "how", "which", "whose"}


def compute_qgen_features(question: str, answer: str, article: str,
                           tfidf_vec, wv) -> np.ndarray:
    """13-dim feature vector for a (question, answer, article) triple."""
    from sklearn.metrics.pairwise import cosine_similarity as _cosine_sim
    f = np.zeros(len(QGEN_FEATURE_NAMES), dtype=np.float32)

    q_c = clean_text(question)
    a_c = clean_text(answer)
    art_c = clean_text(article)

    X_q = tfidf_vec.transform([q_c])
    X_a = tfidf_vec.transform([a_c])
    X_art = tfidf_vec.transform([art_c])

    f[0] = float(_cosine_sim(X_q, X_art).ravel()[0])
    f[1] = float(_cosine_sim(X_a, X_art).ravel()[0])

    q_emb = _glove_vec(question, wv)
    a_emb = _glove_vec(answer, wv)
    art_emb = _glove_vec(article[:3000], wv)
    f[2] = _glove_cos(q_emb, art_emb)
    f[3] = _glove_cos(a_emb, art_emb)

    f[4] = 1.0 if a_c in art_c else 0.0
    a_tokens = set(_tokens_no_stop(a_c))
    art_tokens = set(_tokens_no_stop(art_c))
    f[5] = len(a_tokens & art_tokens) / max(len(a_tokens), 1)
    f[6] = len(q_c.split())
    f[7] = len(a_c.split())
    first = q_c.split()[0] if q_c else ""
    f[8] = 1.0 if first in _WH_WORDS else 0.0
    f[9] = 1.0 if "_" in question else 0.0
    q_content = set(_tokens_no_stop(q_c))
    f[10] = len(q_content & art_tokens) / max(len(q_content), 1)
    f[11] = len(q_content & art_tokens) / max(len(art_tokens), 1)
    f[12] = float(np.sqrt(X_q.multiply(X_q).sum()))

    return f


def build_qgen_negatives_blanking(df: pd.DataFrame, n: int,
                                   rng: random.Random) -> list[dict]:
    """Bad questions via random sentence word-blanking."""
    negs: list[dict] = []
    indices = list(range(len(df)))
    while len(negs) < n:
        row = df.iloc[rng.choice(indices)]
        sents = [s.strip() for s in SENT_SPLIT_RE.split(row["article"]) if len(s.split()) >= 5]
        if not sents:
            continue
        sent = rng.choice(sents)
        words = sent.split()
        cands = [i for i, w in enumerate(words)
                 if w.lower().strip(".,;:!?") not in STOPWORDS and len(w.strip(".,;:!?")) > 2]
        if not cands:
            continue
        bi = rng.choice(cands)
        answer = words[bi].strip(".,;:!?")
        words[bi] = "_"
        negs.append({"question": " ".join(words), "answer": answer, "article": row["article"]})
    return negs


def build_qgen_negatives_shuffled(df: pd.DataFrame, n: int,
                                   rng: random.Random) -> list[dict]:
    """Bad questions by pairing real questions with wrong articles."""
    negs: list[dict] = []
    indices = list(range(len(df)))
    while len(negs) < n:
        i1, i2 = rng.sample(indices, 2)
        r1, r2 = df.iloc[i1], df.iloc[i2]
        if r1["id"] == r2["id"]:
            continue
        negs.append({
            "question": r1["question"], "answer": r1[r1["answer"]], "article": r2["article"],
        })
    return negs


def preprocess_qgen(train_df: pd.DataFrame, val_df: pd.DataFrame,
                     tfidf_vec, wv,
                     n_pos: int = 8000, n_neg_blank: int = 4000,
                     n_neg_shuffle: int = 4000) -> None:
    """Build and save question-generation training data."""
    rng = random.Random(SEED)

    for split_name, df, n_p, n_nb, n_ns in [
        ("train", train_df, n_pos, n_neg_blank, n_neg_shuffle),
        ("val", val_df, min(1000, len(val_df)), 500, 500),
    ]:
        print(f"  [{split_name}] building qgen data (pos={n_p}, neg_blank={n_nb}, neg_shuffle={n_ns}) ...")
        pos_sample = df.sample(min(n_p, len(df)), random_state=SEED).reset_index(drop=True)
        positives = [
            {"question": r["question"], "answer": r[r["answer"]], "article": r["article"]}
            for _, r in pos_sample.iterrows()
        ]
        neg_blank = build_qgen_negatives_blanking(df, n_nb, rng)
        neg_shuffle = build_qgen_negatives_shuffled(df, n_ns, rng)

        all_samples = positives + neg_blank + neg_shuffle
        y = np.array([1] * len(positives) + [0] * (len(neg_blank) + len(neg_shuffle)), dtype=np.int8)

        X = np.stack([
            compute_qgen_features(s["question"], s["answer"], s["article"], tfidf_vec, wv)
            for s in all_samples
        ]).astype(np.float32)

        np.save(DATA_PROCESSED / f"{split_name}_qgen_X.npy", X)
        np.save(DATA_PROCESSED / f"{split_name}_qgen_y.npy", y)
        print(f"  [{split_name}] saved qgen features: X={X.shape}  pos={y.sum()}  neg={(y==0).sum()}")


# =====================================================================
# Model B Distractor — distractor-ranking training data
# =====================================================================

DISTRACTOR_FEATURE_NAMES = [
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


def _extract_distractor_candidates(article_clean: str, max_n: int = 60) -> list[str]:
    """1-3 token candidate phrases from article (same as model_b.extract_candidates)."""
    tokens = clean_text(article_clean).split()
    if not tokens:
        return []
    from collections import Counter as _Counter
    counts: _Counter = _Counter()
    for t in tokens:
        if t not in STOPWORDS and len(t) > 2 and not t.isdigit():
            counts[t] += 1
    for n in (2, 3):
        for i in range(len(tokens) - n + 1):
            span = tokens[i:i + n]
            if span[0] in STOPWORDS or span[-1] in STOPWORDS:
                continue
            if any(len(t) <= 1 for t in span):
                continue
            counts[" ".join(span)] += 1
    return [s for s, _ in counts.most_common(max_n)]


def _w2v_neighbors(correct: str, wv, exclude: set[str], n_per: int = 8) -> list[str]:
    """W2V nearest neighbours of correct answer tokens not in article."""
    out: list[str] = []
    seen: set[str] = set()
    for tok in _tokens_no_stop(clean_text(correct)):
        if tok not in wv.key_to_index:
            continue
        try:
            nbrs = wv.most_similar(tok, topn=n_per)
        except KeyError:
            continue
        for nbr, _ in nbrs:
            nbr = nbr.lower()
            if nbr in seen or nbr in exclude or len(nbr) <= 2 or not nbr.isalpha():
                continue
            seen.add(nbr)
            out.append(nbr)
    return out


def compute_distractor_features(
    candidates: list[str], correct: str, question: str, article_clean: str,
    article_token_counts, tfidf_vec, wv,
    correct_emb: np.ndarray, q_emb: np.ndarray, art_emb: np.ndarray,
) -> np.ndarray:
    """11-dim features for each candidate (matches model_b.compute_features_block)."""
    from sklearn.metrics.pairwise import cosine_similarity as _cosine_sim
    n = len(candidates)
    feats = np.zeros((n, len(DISTRACTOR_FEATURE_NAMES)), dtype=np.float32)
    if n == 0:
        return feats

    Xc = tfidf_vec.transform(candidates)
    X_correct = tfidf_vec.transform([correct])
    X_q = tfidf_vec.transform([question])
    X_art = tfidf_vec.transform([article_clean])

    feats[:, 0] = _cosine_sim(Xc, X_correct).ravel()
    feats[:, 1] = _cosine_sim(Xc, X_q).ravel()
    feats[:, 2] = _cosine_sim(Xc, X_art).ravel()

    correct_tokens = set(_tokens_no_stop(correct))
    correct_chars = set(clean_text(correct))

    for i, cand in enumerate(candidates):
        cand_emb = _glove_vec(cand, wv)
        feats[i, 3] = _glove_cos(cand_emb, correct_emb)
        feats[i, 4] = _glove_cos(cand_emb, q_emb)
        feats[i, 5] = _glove_cos(cand_emb, art_emb)

        cand_chars = set(clean_text(cand))
        uc = len(cand_chars | correct_chars)
        feats[i, 6] = (len(cand_chars & correct_chars) / uc) if uc else 0.0

        len_c = max(1, len(clean_text(correct).split()))
        len_d = max(1, len(clean_text(cand).split()))
        feats[i, 7] = abs(len_c - len_d) / max(len_c, len_d)

        feats[i, 8] = sum(article_token_counts.get(t, 0) for t in clean_text(cand).split())
        feats[i, 9] = float(len_d)

        cand_tokens = set(_tokens_no_stop(cand))
        u = len(cand_tokens | correct_tokens)
        feats[i, 10] = (len(cand_tokens & correct_tokens) / u) if u else 0.0

    return feats


def preprocess_distractor(train_df: pd.DataFrame, tfidf_vec, wv,
                           n_questions: int = 8000,
                           neg_per_pos: int = 6) -> None:
    """Build and save distractor-ranking training data for Model B."""
    import time as _time
    rng = random.Random(SEED)
    df_sub = train_df.head(n_questions).reset_index(drop=True)

    feat_blocks: list[np.ndarray] = []
    label_blocks: list[np.ndarray] = []

    print(f"  building distractor training data over {len(df_sub):,} questions ...")
    t0 = _time.perf_counter()

    for i, row in df_sub.iterrows():
        art_c = clean_text(row["article"])
        q_c = clean_text(row["question"])
        correct_label = row["answer"]
        correct_text = clean_text(row[correct_label])
        gold = [clean_text(row[l]) for l in "ABCD" if l != correct_label]
        gold = [d for d in gold if d]
        if not gold or not correct_text or not art_c:
            continue

        art_tokens = art_c.split()
        art_token_set = set(art_tokens)
        phrases = _extract_distractor_candidates(art_c)

        sents = [clean_text(s) for s in SENT_SPLIT_RE.split(row["article"])
                 if 4 <= len(s.split()) <= 25][:15]
        w2v_nbrs = _w2v_neighbors(correct_text, wv, art_token_set)

        pool = list(dict.fromkeys(phrases + sents + w2v_nbrs))
        skip = {correct_text, *gold}
        pool = [c for c in pool if c and c not in skip]

        n_neg = min(neg_per_pos * len(gold), len(pool))
        if n_neg == 0:
            continue
        negs = rng.sample(pool, n_neg)

        all_cands = gold + negs
        labels = np.array([1] * len(gold) + [0] * len(negs), dtype=np.int8)

        from collections import Counter as _Counter
        art_counts = _Counter(art_c.split())
        c_emb = _glove_vec(correct_text, wv)
        q_emb = _glove_vec(q_c, wv)
        a_emb = _glove_vec(art_c[:1500], wv)

        feats = compute_distractor_features(
            all_cands, correct_text, q_c, art_c,
            art_counts, tfidf_vec, wv, c_emb, q_emb, a_emb,
        )
        feat_blocks.append(feats)
        label_blocks.append(labels)

        if (i + 1) % 2000 == 0:
            print(f"    question {i+1}/{len(df_sub)}  ({_time.perf_counter() - t0:.1f}s)")

    X = np.vstack(feat_blocks)
    y = np.concatenate(label_blocks)
    np.save(DATA_PROCESSED / "train_distractor_X.npy", X)
    np.save(DATA_PROCESSED / "train_distractor_y.npy", y)
    print(f"  saved distractor features: X={X.shape}  pos={y.sum():,}  neg={(y==0).sum():,}")


# =====================================================================
# Stage 2 orchestrator
# =====================================================================

def run_stage2() -> None:
    """Preprocessing stage 2: build training data for Model A generation
    and Model B distractor ranking. Requires GloVe."""
    import gensim.downloader as api
    import time as _time

    print("\n" + "=" * 60)
    print("STAGE 2 — Generation + Distractor preprocessing")
    print("=" * 60)

    print("\n[1/4] Loading GloVe (glove-wiki-gigaword-100) ...")
    t0 = _time.perf_counter()
    wv = api.load("glove-wiki-gigaword-100")
    print(f"       Loaded {len(wv.key_to_index):,} vectors in {_time.perf_counter() - t0:.1f}s")

    print("[2/4] Loading fitted TF-IDF vectorizer ...")
    with open(MODELS_DIR / "tfidf_vectorizer.pkl", "rb") as f:
        tfidf_vec = pickle.load(f)

    print("[3/4] Loading raw splits ...")
    train_df = pd.read_csv(DATA_RAW / "train.csv")
    val_df = pd.read_csv(DATA_RAW / "val.csv")
    print(f"       train={len(train_df):,}  val={len(val_df):,}")

    print("\n[3/4] Model A — Question Generation training data ...")
    preprocess_qgen(train_df, val_df, tfidf_vec, wv)

    print("\n[4/4] Model B — Distractor Ranking training data ...")
    preprocess_distractor(train_df, tfidf_vec, wv)

    print("\nStage 2 complete. Saved to:")
    for f in sorted(DATA_PROCESSED.glob("*qgen*")) + sorted(DATA_PROCESSED.glob("*distractor*")):
        print(f"  {f.name}")


if __name__ == "__main__":
    run_pipeline()
    run_stage2()
