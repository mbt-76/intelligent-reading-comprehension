"""
Streamlit UI — Intelligent Reading Comprehension & Quiz Generation System.

Four screens per spec section 6:
  1. Article Input  (two modes: Generate Quiz / Verify Answer)
  2. Question & Answer Quiz View
  3. Hint Panel
  4. Developer / Analytics Dashboard

Model A performs two tasks:
  - Generation: given a passage, generate a question + 4 options + correct answer
  - Verification: given passage + question + 4 options, predict which is correct

Model B:
  - Distractor generation (3 plausible wrong options)
  - Hint generation (3 graduated hints)

Run from project root:
    cd race_rc_project
    streamlit run ui/app.py
"""
from __future__ import annotations

import io
import random
import string
import sys
import time
from collections import Counter
from pathlib import Path

import pickle
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_RAW = PROJECT_ROOT / "data" / "raw"
MODELS_A = PROJECT_ROOT / "models" / "model_a" / "traditional"
MODELS_B = PROJECT_ROOT / "models" / "model_b" / "traditional"
REPORT_DIR = PROJECT_ROOT / "report"

STOPWORDS = set(ENGLISH_STOP_WORDS)
EMB_DIM = 100
PUNCT_TABLE = str.maketrans("", "", string.punctuation)


# ---------------------------------------------------------------------------
# Text helpers (match preprocessing.py exactly)
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower().replace("\n", " ").replace("\r", " ").replace("\t", " ")
    text = text.translate(PUNCT_TABLE)
    return " ".join(text.split())


def _tokens_no_stop(text: str) -> list[str]:
    return [t for t in text.split() if t not in STOPWORDS and len(t) > 1]


def _overlap_jaccard(a_tokens: list[str], b_tokens: list[str]) -> tuple[int, float]:
    sa, sb = set(a_tokens), set(b_tokens)
    overlap = len(sa & sb)
    union = len(sa | sb)
    return overlap, (overlap / union) if union else 0.0


def _text_to_vec(tokens: list[str], wv, dim: int = EMB_DIM) -> np.ndarray:
    vecs = [wv[t] for t in tokens if t in wv.key_to_index]
    if not vecs:
        return np.zeros(dim, dtype=np.float32)
    return np.mean(vecs, axis=0).astype(np.float32)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ---------------------------------------------------------------------------
# Cached resource loaders
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading ML models...")
def load_models():
    with open(MODELS_A / "tfidf_vectorizer.pkl", "rb") as fp:
        tfidf_vec = pickle.load(fp)
    with open(MODELS_A / "onehot_vectorizer.pkl", "rb") as fp:
        onehot_vec = pickle.load(fp)
    with open(MODELS_A / "rf_w2v.pkl", "rb") as fp:
        rf_w2v = pickle.load(fp)
    with open(MODELS_B / "distractor_rf.pkl", "rb") as fp:
        distractor_rf = pickle.load(fp)
    return tfidf_vec, onehot_vec, rf_w2v, distractor_rf


@st.cache_resource(show_spinner="Loading GloVe embeddings (first run takes ~30 s)...")
def load_glove():
    import gensim.downloader as api
    return api.load("glove-wiki-gigaword-100")


@st.cache_data(show_spinner=False)
def load_race_splits():
    dfs = {}
    for split in ("train", "val", "test"):
        p = DATA_RAW / f"{split}.csv"
        if p.exists():
            dfs[split] = pd.read_csv(p)
    return dfs


# ---------------------------------------------------------------------------
# Model A — Verification: compute 119-dim features for (article, q, option)
# ---------------------------------------------------------------------------

def _row_sparse_cos(A, B) -> float:
    An = normalize(A, axis=1, norm="l2", copy=False)
    Bn = normalize(B, axis=1, norm="l2", copy=False)
    return float(An.multiply(Bn).sum())


def compute_option_features(
    article_c: str, question_c: str, option_c: str,
    onehot_vec, tfidf_vec, wv,
) -> np.ndarray:
    """119-dim vector: handcrafted(12) + cosine(4) + w2v(103)."""
    art_tokens = _tokens_no_stop(article_c)
    q_tokens = _tokens_no_stop(question_c)
    opt_tokens = _tokens_no_stop(option_c)
    art_counter = Counter(art_tokens)
    art_char_set = set(article_c)

    h = np.zeros(12, dtype=np.float32)
    h[0] = len(art_tokens)
    h[1] = len(q_tokens)
    h[2] = len(opt_tokens)
    h[3], h[4] = _overlap_jaccard(q_tokens, opt_tokens)
    h[5], h[6] = _overlap_jaccard(art_tokens, opt_tokens)
    h[7], h[8] = _overlap_jaccard(art_tokens, q_tokens)
    h[9] = 1.0 if (option_c and option_c in article_c) else 0.0
    h[10] = sum(art_counter.get(t, 0) for t in opt_tokens)
    opt_char_set = set(option_c)
    union_chars = len(opt_char_set | art_char_set)
    h[11] = (len(opt_char_set & art_char_set) / union_chars) if union_chars else 0.0

    art_q = article_c + " " + question_c
    X_aq_oh = onehot_vec.transform([art_q])
    X_opt_oh = onehot_vec.transform([option_c])
    X_q_oh = onehot_vec.transform([question_c])
    X_aq_tf = tfidf_vec.transform([art_q])
    X_opt_tf = tfidf_vec.transform([option_c])
    X_q_tf = tfidf_vec.transform([question_c])

    cos = np.array([
        _row_sparse_cos(X_aq_oh, X_opt_oh),
        _row_sparse_cos(X_q_oh, X_opt_oh),
        _row_sparse_cos(X_aq_tf, X_opt_tf),
        _row_sparse_cos(X_q_tf, X_opt_tf),
    ], dtype=np.float32)

    art_emb = _text_to_vec(article_c.split()[:200], wv)
    q_emb = _text_to_vec(question_c.split(), wv)
    opt_emb = _text_to_vec(option_c.split(), wv)
    avg_emb = (art_emb + q_emb) / 2.0

    w = np.zeros(EMB_DIM + 3, dtype=np.float32)
    w[:EMB_DIM] = opt_emb
    w[EMB_DIM] = _cos(opt_emb, art_emb)
    w[EMB_DIM + 1] = _cos(opt_emb, q_emb)
    w[EMB_DIM + 2] = _cos(opt_emb, avg_emb)

    return np.concatenate([h, cos, w])


def verify_options(article, question, options, onehot_vec, tfidf_vec, rf_model, wv):
    """Return P(correct) for each option using Model A RF+W2V."""
    ac = clean_text(article)
    qc = clean_text(question)
    feats = np.stack([
        compute_option_features(ac, qc, clean_text(o), onehot_vec, tfidf_vec, wv)
        for o in options
    ]).astype(np.float32)
    return rf_model.predict_proba(feats)[:, 1]


# ---------------------------------------------------------------------------
# Model A — Generation wrapper
# ---------------------------------------------------------------------------

def run_question_generation(article, tfidf_vec, wv):
    from src.question_generator import generate_question
    return generate_question(article, tfidf_vec, wv)


# ---------------------------------------------------------------------------
# Model B wrappers
# ---------------------------------------------------------------------------

def run_distractor_generation(article, question, correct, tfidf_vec, distractor_rf, wv):
    from src.model_b import generate_distractors
    return generate_distractors(
        article, question, correct, distractor_rf, tfidf_vec, wv, k=3,
    )


def run_hint_generation(article, question, tfidf_vec):
    from src.model_b import generate_hints
    return generate_hints(article, question, tfidf_vec, k=3)


# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------

def init_session():
    defaults = {
        "page": "Article Input",
        "mode": None,
        "article": "",
        "question": "",
        "correct_answer": "",
        "options": [],
        "correct_index": -1,
        "distractors": [],
        "hints": [],
        "hints_revealed": 0,
        "answer_revealed": False,
        "quiz_submitted": False,
        "quiz_result": None,
        "model_a_probs": None,
        "inference_log": [],
        "gold_options": None,
        "verify_user_options": ["", "", "", ""],
        "verify_question": "",
        "verify_article": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_quiz_state():
    st.session_state.hints_revealed = 0
    st.session_state.answer_revealed = False
    st.session_state.quiz_submitted = False
    st.session_state.quiz_result = None
    st.session_state.model_a_probs = None


# ===================================================================
# Screen 1 — Article Input (two tabs: Generate / Verify)
# ===================================================================

def screen_article_input():
    st.header("Article Input")

    tab_gen, tab_ver = st.tabs([
        "Generate Quiz (Model A + B)",
        "Verify Answer (Model A)",
    ])

    # ------------------------------------------------------------------
    # Tab 1: Generate Quiz — user provides only a passage
    # ------------------------------------------------------------------
    with tab_gen:
        st.write(
            "Paste a reading passage below (or load a random RACE sample). "
            "Model A will **generate a question and identify the correct answer**. "
            "Model B will **generate 3 distractors and 3 hints**."
        )

        if st.button("Load Random RACE Sample", key="gen_load"):
            splits = load_race_splits()
            if not splits or "test" not in splits:
                st.error("RACE test data not found. Run preprocessing first.")
            else:
                row = splits["test"].sample(1).iloc[0]
                st.session_state.article = row["article"]
                st.session_state.gen_article = row["article"]
                st.session_state.gold_options = {
                    "A": row["A"], "B": row["B"], "C": row["C"], "D": row["D"],
                    "answer": row["answer"],
                    "question": row["question"],
                }
                st.rerun()

        article = st.text_area(
            "Reading Passage",
            value=st.session_state.article,
            height=220,
            placeholder="Paste your article text here...",
            key="gen_article",
        )

        if st.session_state.gold_options:
            with st.expander("RACE Original Question & Options (reference)"):
                gold = st.session_state.gold_options
                st.write(f"**Question:** {gold.get('question', 'N/A')}")
                for lbl in "ABCD":
                    tag = " **(correct)**" if lbl == gold["answer"] else ""
                    st.write(f"**{lbl}.** {gold[lbl]}{tag}")

        ready = bool(article and article.strip())

        if st.button("Generate Quiz", type="primary", disabled=not ready, key="gen_submit"):
            st.session_state.article = article

            tfidf_vec, _, _, distractor_rf = load_models()
            wv = load_glove()

            with st.spinner("Model A: Generating question & identifying correct answer..."):
                t0 = time.perf_counter()
                question, correct_answer = run_question_generation(article, tfidf_vec, wv)
                gen_time = time.perf_counter() - t0

            st.session_state.question = question
            st.session_state.correct_answer = correct_answer

            with st.spinner("Model B: Generating distractors..."):
                t0 = time.perf_counter()
                distractors = run_distractor_generation(
                    article, question, correct_answer, tfidf_vec, distractor_rf, wv,
                )
                dist_time = time.perf_counter() - t0

            with st.spinner("Model B: Generating hints..."):
                t0 = time.perf_counter()
                hints = run_hint_generation(article, question, tfidf_vec)
                hint_time = time.perf_counter() - t0

            while len(distractors) < 3:
                distractors.append(f"option {len(distractors) + 1}")

            options = [correct_answer] + distractors[:3]
            random.shuffle(options)

            st.session_state.mode = "generate"
            st.session_state.distractors = distractors
            st.session_state.hints = hints
            st.session_state.options = options
            st.session_state.correct_index = options.index(correct_answer)
            _reset_quiz_state()
            st.session_state.page = "Quiz View"

            st.session_state.inference_log.append({
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "action": "generate",
                "qgen_latency_s": round(gen_time, 2),
                "distractor_latency_s": round(dist_time, 2),
                "hint_latency_s": round(hint_time, 2),
            })
            st.rerun()

        if not ready:
            st.info("Paste a reading passage above, then click **Generate Quiz**.")

    # ------------------------------------------------------------------
    # Tab 2: Verify Answer — user provides passage + question + 4 options
    # ------------------------------------------------------------------
    with tab_ver:
        st.write(
            "Provide a passage, question, and four answer options. "
            "Select the option **you** think is correct, then Model A will "
            "**predict the correct answer** and compare with your choice."
        )

        if st.button("Load Random RACE Sample", key="ver_load"):
            splits = load_race_splits()
            if not splits or "test" not in splits:
                st.error("RACE test data not found. Run preprocessing first.")
            else:
                row = splits["test"].sample(1).iloc[0]
                st.session_state.verify_article = row["article"]
                st.session_state.ver_article = row["article"]
                st.session_state.verify_question = row["question"]
                st.session_state.ver_question = row["question"]
                st.session_state.verify_user_options = [
                    row["A"], row["B"], row["C"], row["D"],
                ]
                st.session_state.ver_opt_A = row["A"]
                st.session_state.ver_opt_B = row["B"]
                st.session_state.ver_opt_C = row["C"]
                st.session_state.ver_opt_D = row["D"]
                st.session_state.gold_options = {
                    "A": row["A"], "B": row["B"], "C": row["C"], "D": row["D"],
                    "answer": row["answer"],
                    "question": row["question"],
                }
                st.rerun()

        ver_article = st.text_area(
            "Reading Passage",
            value=st.session_state.verify_article,
            height=180,
            placeholder="Paste the article...",
            key="ver_article",
        )
        ver_question = st.text_input(
            "Question",
            value=st.session_state.verify_question,
            placeholder="e.g. What is the main idea?",
            key="ver_question",
        )

        st.write("**Four Answer Options:**")
        labels = ["A", "B", "C", "D"]
        ver_opts = []
        cols = st.columns(2)
        for i, lbl in enumerate(labels):
            with cols[i % 2]:
                val = st.text_input(
                    f"Option {lbl}",
                    value=st.session_state.verify_user_options[i],
                    key=f"ver_opt_{lbl}",
                )
                ver_opts.append(val)

        user_pick = st.radio(
            "Which option do **you** think is correct?",
            options=list(range(4)),
            format_func=lambda i: f"{labels[i]}. {ver_opts[i]}" if ver_opts[i] else f"{labels[i]}. (empty)",
            key="ver_pick",
            horizontal=True,
        )

        all_filled = (
            bool(ver_article and ver_article.strip())
            and bool(ver_question and ver_question.strip())
            and all(o.strip() for o in ver_opts)
        )

        if st.button("Verify with Model A", type="primary", disabled=not all_filled, key="ver_submit"):
            st.session_state.verify_article = ver_article
            st.session_state.verify_question = ver_question
            st.session_state.verify_user_options = ver_opts

            tfidf_vec, onehot_vec, rf_w2v, _ = load_models()
            wv = load_glove()

            with st.spinner("Model A is analysing all four options..."):
                t0 = time.perf_counter()
                probs = verify_options(
                    ver_article, ver_question, ver_opts,
                    onehot_vec, tfidf_vec, rf_w2v, wv,
                )
                verify_time = time.perf_counter() - t0

            model_pick = int(np.argmax(probs))

            gold = st.session_state.gold_options
            actual_correct = None
            if gold and gold.get("question") == ver_question:
                actual_correct = labels.index(gold["answer"])

            st.session_state.mode = "verify"
            st.session_state.article = ver_article
            st.session_state.question = ver_question
            st.session_state.options = ver_opts
            st.session_state.model_a_probs = probs.tolist()

            # Build quiz result for display
            if actual_correct is not None:
                st.session_state.correct_index = actual_correct
                st.session_state.correct_answer = ver_opts[actual_correct]
            else:
                st.session_state.correct_index = model_pick
                st.session_state.correct_answer = ver_opts[model_pick]

            st.session_state.quiz_submitted = True
            st.session_state.quiz_result = {
                "user_selected": user_pick,
                "correct_index": actual_correct if actual_correct is not None else -1,
                "model_a_pick": model_pick,
                "model_a_correct": (model_pick == actual_correct) if actual_correct is not None else None,
                "user_matches_model": user_pick == model_pick,
            }

            # Generate hints for this question too
            tfidf_vec_m, _, _, _ = load_models()
            hints = run_hint_generation(ver_article, ver_question, tfidf_vec_m)
            st.session_state.hints = hints
            st.session_state.hints_revealed = 0
            st.session_state.answer_revealed = False

            st.session_state.inference_log.append({
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "action": "verify",
                "verify_latency_s": round(verify_time, 2),
                "user_pick": labels[user_pick],
                "model_pick": labels[model_pick],
                "user_matches_model": user_pick == model_pick,
                "model_a_correct": (model_pick == actual_correct) if actual_correct is not None else "N/A",
            })

            st.session_state.page = "Quiz View"
            st.rerun()

        if not all_filled:
            st.info("Fill in the passage, question, and all four options.")


# ===================================================================
# Screen 2 — Quiz View
# ===================================================================

def screen_quiz_view():
    st.header("Question & Answer Quiz")

    if not st.session_state.options:
        st.warning("No quiz loaded yet. Go to **Article Input** first.")
        return

    mode = st.session_state.mode

    with st.expander("Reading Passage", expanded=False):
        st.write(st.session_state.article)

    st.subheader(st.session_state.question)

    labels = ["A", "B", "C", "D"]

    # ------------------------------------------------------------------
    # GENERATE mode: user takes the quiz, then clicks Check
    # ------------------------------------------------------------------
    if mode == "generate":
        display = [f"{labels[i]}.  {opt}" for i, opt in enumerate(st.session_state.options)]

        selected = st.radio(
            "Select your answer:",
            options=list(range(len(display))),
            format_func=lambda i: display[i],
            key="quiz_sel",
        )

        if st.button("Check Answer", type="primary"):
            tfidf_vec, onehot_vec, rf_w2v, _ = load_models()
            wv = load_glove()

            with st.spinner("Model A is verifying your answer..."):
                t0 = time.perf_counter()
                probs = verify_options(
                    st.session_state.article,
                    st.session_state.question,
                    st.session_state.options,
                    onehot_vec, tfidf_vec, rf_w2v, wv,
                )
                verify_time = time.perf_counter() - t0

            correct_idx = st.session_state.correct_index
            is_correct = selected == correct_idx
            model_pick = int(np.argmax(probs))

            st.session_state.quiz_submitted = True
            st.session_state.quiz_result = {
                "user_selected": selected,
                "correct_index": correct_idx,
                "is_correct": is_correct,
                "model_a_pick": model_pick,
                "model_a_correct": model_pick == correct_idx,
            }
            st.session_state.model_a_probs = probs.tolist()

            st.session_state.inference_log.append({
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "action": "verify",
                "verify_latency_s": round(verify_time, 2),
                "user_pick": labels[selected],
                "model_pick": labels[model_pick],
                "user_matches_model": selected == model_pick,
                "model_a_correct": model_pick == correct_idx,
            })
            st.rerun()

    # ------------------------------------------------------------------
    # VERIFY mode: results are already computed, show them directly
    # ------------------------------------------------------------------
    # (falls through to the result display below)

    # ------------------------------------------------------------------
    # Display results (both modes)
    # ------------------------------------------------------------------
    if st.session_state.quiz_submitted and st.session_state.quiz_result:
        res = st.session_state.quiz_result
        probs = st.session_state.model_a_probs
        model_pick = res["model_a_pick"]

        st.markdown("---")

        if mode == "generate":
            ci = res["correct_index"]
            correct_text = st.session_state.options[ci]
            if res.get("is_correct"):
                st.success(f"Correct!  The answer is **{labels[ci]}. {correct_text}**")
            else:
                ui = res["user_selected"]
                st.error(
                    f"Incorrect.  You chose **{labels[ui]}. {st.session_state.options[ui]}**.  "
                    f"The correct answer is **{labels[ci]}. {correct_text}**."
                )

        elif mode == "verify":
            user_sel = res["user_selected"]
            ci = res.get("correct_index", -1)

            st.write(f"**Your choice:** {labels[user_sel]}. {st.session_state.options[user_sel]}")
            st.write(
                f"**Model A's prediction:** {labels[model_pick]}. "
                f"{st.session_state.options[model_pick]}"
            )

            if ci >= 0 and ci != -1:
                st.write(
                    f"**Actual correct answer (from RACE):** "
                    f"{labels[ci]}. {st.session_state.options[ci]}"
                )
                if user_sel == ci:
                    st.success("Your answer matches the ground truth!")
                else:
                    st.error(
                        f"Your answer does not match the ground truth.  "
                        f"The correct answer is **{labels[ci]}**."
                    )
                if model_pick == ci:
                    st.info("Model A's prediction is correct.")
                else:
                    st.warning(
                        f"Model A predicted **{labels[model_pick]}** but the "
                        f"correct answer is **{labels[ci]}**."
                    )
            else:
                if user_sel == model_pick:
                    st.success("Your choice matches Model A's prediction!")
                else:
                    st.warning(
                        f"Model A disagrees — it predicts **{labels[model_pick]}** "
                        f"while you chose **{labels[user_sel]}**."
                    )

        # Show generated distractors after answer is revealed
        if mode == "generate" and st.session_state.distractors:
            with st.expander("Generated Distractors (Model B)"):
                st.write(f"**Correct answer:** {st.session_state.correct_answer}")
                st.write("**Distractors generated by Model B:**")
                for j, d in enumerate(st.session_state.distractors, 1):
                    st.write(f"{j}. {d}")

        # Model A confidence bars
        if probs is not None:
            st.markdown("---")
            st.markdown("**Model A Confidence (RF + Word2Vec)**")
            ci_display = res.get("correct_index", -1)
            for i, (opt, p) in enumerate(zip(st.session_state.options, probs)):
                tags = []
                if i == ci_display and ci_display >= 0:
                    tags.append("correct")
                if i == model_pick:
                    tags.append("model pick")
                tag_str = f"  ({', '.join(tags)})" if tags else ""
                st.write(f"**{labels[i]}.** {opt}{tag_str}")
                st.progress(min(float(p), 1.0), text=f"P(correct) = {p:.4f}")


# ===================================================================
# Screen 3 — Hint Panel
# ===================================================================

def screen_hints():
    st.header("Hint Panel")

    if not st.session_state.hints:
        st.warning("No hints available. Go to **Article Input** and submit a passage first.")
        return

    with st.expander("Reading Passage", expanded=False):
        st.write(st.session_state.article)

    st.subheader(st.session_state.question)
    st.markdown("---")

    hint_meta = [
        ("Hint 1 — General Clue", "A broad direction to point you in the right area."),
        ("Hint 2 — More Specific", "Narrows down the answer considerably."),
        ("Hint 3 — Near-Explicit", "Very close to the answer — read carefully."),
    ]

    hints = st.session_state.hints
    for i, (h_text, h_sim) in enumerate(hints):
        title, desc = hint_meta[i] if i < len(hint_meta) else (f"Hint {i+1}", "")

        if i < st.session_state.hints_revealed:
            st.info(f"**{title}**  _(relevance {h_sim:.3f})_\n\n{h_text}")
        elif i == st.session_state.hints_revealed:
            if st.button(f"Reveal {title}", key=f"hint_{i}"):
                st.session_state.hints_revealed = i + 1
                st.rerun()
            st.caption(desc)
        else:
            st.write(f"**{title}** — _reveal previous hints first_")

    st.markdown("---")
    all_shown = st.session_state.hints_revealed >= len(hints)

    if all_shown:
        if st.session_state.answer_revealed:
            st.success(f"The correct answer is: **{st.session_state.correct_answer}**")
        else:
            if st.button("Reveal Answer", type="primary"):
                st.session_state.answer_revealed = True
                st.rerun()
    else:
        st.caption(
            f"Reveal all {len(hints)} hints to unlock the answer "
            f"({st.session_state.hints_revealed}/{len(hints)} revealed)."
        )


# ===================================================================
# Screen 4 — Developer / Analytics Dashboard
# ===================================================================

def screen_dashboard():
    st.header("Developer / Analytics Dashboard")

    tab_a, tab_b, tab_log = st.tabs([
        "Model A Performance", "Model B Performance", "Session Log & Latency",
    ])

    with tab_a:
        csv_list = [
            ("model_a_w2v_metrics.csv", "Model A Verification — With Word2Vec Features"),
            ("model_a_traditional_metrics.csv", "Model A Verification — Baseline (no W2V)"),
            ("model_a_test_metrics.csv", "Model A Verification — Test Set"),
            ("question_ranker_metrics.csv", "Model A Generation — Question Ranker (RF)"),
            ("model_a_generation_nlg_metrics.csv", "Model A Generation — BLEU / ROUGE / METEOR"),
            ("model_a_kmeans_metrics.csv", "Model A — K-Means Clustering"),
        ]
        for fname, title in csv_list:
            p = REPORT_DIR / fname
            if p.exists():
                st.subheader(title)
                st.dataframe(pd.read_csv(p), width="stretch")

        verify_logs = [l for l in st.session_state.inference_log if l["action"] == "verify"]
        if verify_logs:
            st.subheader("Session Inference Summary")
            n = len(verify_logs)
            n_match = sum(1 for l in verify_logs if l.get("user_matches_model"))
            correct_logs = [l for l in verify_logs if l.get("model_a_correct") not in (None, "N/A")]
            n_model_correct = sum(1 for l in correct_logs if l["model_a_correct"])

            c1, c2, c3 = st.columns(3)
            c1.metric("Quizzes Taken", n)
            c2.metric("User Matches Model", f"{n_match}/{n}")
            if correct_logs:
                c3.metric("Model A Accuracy", f"{n_model_correct}/{len(correct_logs)}")
            else:
                c3.metric("Model A Accuracy", "N/A")

    with tab_b:
        for fname, title in [
            ("model_b_distractor_metrics.csv", "Distractor Generation — Classification Metrics"),
            ("model_b_distractor_nlg_metrics.csv", "Distractor Generation — BLEU / ROUGE / METEOR"),
            ("model_b_hint_metrics.csv", "Hint Generation"),
        ]:
            p = REPORT_DIR / fname
            if p.exists():
                st.subheader(title)
                st.dataframe(pd.read_csv(p), width="stretch")

    with tab_log:
        log = st.session_state.inference_log
        if log:
            log_df = pd.DataFrame(log)
            st.subheader("Inference Log")
            st.dataframe(log_df, width="stretch")

            latency_cols = [c for c in log_df.columns if c.endswith("_s")]
            if latency_cols:
                st.subheader("Latency per Request (seconds)")
                chart = log_df[["timestamp"] + latency_cols].copy()
                chart = chart.set_index("timestamp")
                st.bar_chart(chart)

            csv_buf = io.StringIO()
            log_df.to_csv(csv_buf, index=False)
            st.download_button(
                "Export Session Log as CSV",
                data=csv_buf.getvalue(),
                file_name="session_inference_log.csv",
                mime="text/csv",
            )
        else:
            st.info("No inferences recorded yet. Use the quiz to generate data.")


# ===================================================================
# Main
# ===================================================================

def main():
    st.set_page_config(
        page_title="RACE Reading Comprehension",
        page_icon="\U0001F4D6",
        layout="wide",
    )

    init_session()

    required = [
        MODELS_A / "tfidf_vectorizer.pkl",
        MODELS_A / "onehot_vectorizer.pkl",
        MODELS_A / "rf_w2v.pkl",
        MODELS_B / "distractor_rf.pkl",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        st.error(
            "Required model files not found. "
            "Run preprocessing and model training first.\n\n"
            "Missing:\n" + "\n".join(f"- `{m}`" for m in missing)
        )
        return

    st.sidebar.title("Navigation")
    pages = ["Article Input", "Quiz View", "Hint Panel", "Dashboard"]
    idx = pages.index(st.session_state.page) if st.session_state.page in pages else 0
    page = st.sidebar.radio("Go to", pages, index=idx)
    st.session_state.page = page

    st.sidebar.divider()
    st.sidebar.caption("RACE Reading Comprehension & Quiz Generation")
    st.sidebar.caption("BS(CS) AI Course Project — FAST-NUCES Islamabad")

    screens = {
        "Article Input": screen_article_input,
        "Quiz View": screen_quiz_view,
        "Hint Panel": screen_hints,
        "Dashboard": screen_dashboard,
    }
    screens[page]()


if __name__ == "__main__":
    main()
