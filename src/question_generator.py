"""
Model A — Question & Answer Generation (classical ML, no neural networks).

Pipeline per spec section 4.2.3 (Template-Based Question Generation with ML Ranking):
  Step 1: Extract candidate sentences from passage using TF-IDF keyword overlap.
  Step 2: Extract answer spans and apply Wh-word templates (Who/What/Where/When/Why)
          to transform candidate sentences into questions.
  Step 3: Rank generated questions using a trained Random Forest classifier
          scoring fluency and relevance features (13-dim feature vector).

Usage:
    from src.question_generator import generate_question
    question, correct_answer = generate_question(article_text, tfidf_vec, wv)
"""
from __future__ import annotations

import re
import string
from collections import Counter
from pathlib import Path

import pickle
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

STOPWORDS = set(ENGLISH_STOP_WORDS)
PUNCT_TABLE = str.maketrans("", "", string.punctuation)
# Sentence split: avoid splitting after abbreviations (Mr. Mrs. Dr. etc.) or single capitals
SENT_RE = re.compile(r"(?<![A-Z])(?<!Mr)(?<!Mrs)(?<!Ms)(?<!Dr)(?<!Prof)(?<!St)(?<!Jr)(?<!Sr)(?<!\d)(?<=[.!?])\s+")
EMB_DIM = 100

COMMON_VERBS = {
    "is", "are", "was", "were", "has", "have", "had", "do", "does", "did",
    "say", "said", "says", "get", "got", "go", "went", "gone", "make", "made",
    "know", "knew", "think", "thought", "take", "took", "see", "saw", "come",
    "came", "want", "wanted", "give", "gave", "use", "used", "find", "found",
    "tell", "told", "ask", "asked", "work", "worked", "seem", "seemed",
    "feel", "felt", "try", "tried", "leave", "left", "call", "called",
    "need", "needed", "become", "became", "keep", "kept", "let", "begin",
    "began", "show", "showed", "hear", "heard", "play", "played", "run",
    "ran", "move", "moved", "live", "lived", "believe", "believed",
    "bring", "brought", "happen", "happened", "write", "wrote",
    "provide", "provided", "sit", "sat", "stand", "stood", "lose", "lost",
    "pay", "paid", "meet", "met", "include", "included", "continue",
    "set", "learn", "learned", "change", "changed", "lead", "led",
    "understand", "understood", "watch", "watched", "follow", "followed",
    "stop", "stopped", "create", "created", "speak", "spoke", "read",
    "allow", "allowed", "add", "added", "spend", "spent", "grow", "grew",
    "open", "opened", "walk", "walked", "win", "won", "offer", "offered",
    "remember", "remembered", "consider", "considered", "appear", "appeared",
    "buy", "bought", "wait", "waited", "serve", "served", "die", "died",
    "send", "sent", "expect", "expected", "build", "built", "stay", "stayed",
    "fall", "fell", "cut", "reach", "reached", "kill", "killed",
    "remain", "remained", "suggest", "suggested", "raise", "raised",
    "pass", "passed", "sell", "sold", "require", "required", "report",
    "reported", "decide", "decided", "pull", "pulled", "means", "meant",
    "playing", "collecting", "trading", "running", "working", "living",
}

TIME_WORDS = {
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "morning", "afternoon", "evening", "night", "year", "month", "week", "day",
    "spring", "summer", "autumn", "winter", "century", "decade",
}
PLACE_CONTEXT = {
    "city", "town", "village", "country", "state", "river", "mountain",
    "lake", "island", "street", "road", "avenue", "park", "school",
    "university", "hospital", "church", "temple", "museum", "station",
    "airport", "building", "house", "hotel", "restaurant", "store",
    "in", "at", "near", "from",
}
PERSON_TITLES = {
    "mr", "mrs", "ms", "dr", "prof", "professor", "captain", "king",
    "queen", "prince", "princess", "president", "sir", "lady", "lord",
    "uncle", "aunt", "grandma", "grandpa", "father", "mother",
}


def _clean(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower().replace("\n", " ").replace("\r", " ").replace("\t", " ")
    text = text.translate(PUNCT_TABLE)
    return " ".join(text.split())


def _content_tokens(text: str) -> list[str]:
    return [t for t in _clean(text).split() if t not in STOPWORDS and len(t) > 1]


def _text_to_vec(tokens: list[str], wv) -> np.ndarray:
    vecs = [wv[t] for t in tokens if t in wv.key_to_index]
    if not vecs:
        return np.zeros(EMB_DIM, dtype=np.float32)
    return np.mean(vecs, axis=0).astype(np.float32)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ---------------------------------------------------------------------------
# Step 1: Extract candidate sentences ranked by importance
# ---------------------------------------------------------------------------

def extract_key_sentences(
    article: str, tfidf_vec, k: int = 5,
) -> list[tuple[str, float]]:
    """Return top-k sentences ranked by TF-IDF relevance to the article."""
    # Split on sentence boundaries AND newlines
    raw = re.split(r'(?<=[.!?])\s+|\n+', article)
    sentences = [s.strip() for s in raw if s.strip()]
    # Keep only clean, medium-length sentences
    sentences = [
        s for s in sentences
        if 6 <= len(s.split()) <= 25
        and not re.search(r'["\(\)\[\]{}<>]', s)
        and s.count(",") <= 3
    ]
    if not sentences:
        # Relax constraints slightly
        raw2 = re.split(r'(?<=[.!?])\s+|\n+', article)
        sentences = [s.strip() for s in raw2 if 5 <= len(s.strip().split()) <= 30]
    if not sentences:
        return []

    X_sents = tfidf_vec.transform([_clean(s) for s in sentences])
    X_art = tfidf_vec.transform([_clean(article)])
    sims = cosine_similarity(X_sents, X_art).ravel()

    n = len(sentences)
    position = np.array([1.0 - 0.2 * (i / max(n - 1, 1)) for i in range(n)])
    length_scores = np.array([
        1.0 if 8 <= len(s.split()) <= 25 else 0.7 for s in sentences
    ])

    scores = sims * position * length_scores
    top = np.argsort(scores)[::-1][:k]
    return [(sentences[i], float(scores[i])) for i in top]


# ---------------------------------------------------------------------------
# Step 2a: Extract answer spans from a sentence
# ---------------------------------------------------------------------------

def _find_capitalized_spans(sentence: str) -> list[str]:
    """Find capitalized proper-noun spans (not at sentence start)."""
    words = sentence.split()
    spans: list[str] = []
    current: list[str] = []

    for i, w in enumerate(words):
        stripped = w.strip(".,;:!?\"'()-")
        if not stripped:
            if current:
                spans.append(" ".join(current))
                current = []
            continue

        is_cap = stripped[0].isupper() and not stripped.isupper()
        is_content = stripped.lower() not in STOPWORDS and len(stripped) > 1

        if is_cap and is_content and i > 0:
            current.append(stripped)
        else:
            if current:
                spans.append(" ".join(current))
                current = []

    if current:
        spans.append(" ".join(current))

    return [s for s in spans if len(s) > 1 and len(s.split()) <= 4]


def _find_number_phrases(sentence: str) -> list[str]:
    """Find standalone numbers and year-like tokens."""
    matches = []
    for m in re.finditer(r"\b\d[\d,]*(?:\.\d+)?\b", sentence):
        phrase = m.group().strip()
        if phrase:
            matches.append(phrase)
    return matches


def _find_content_words(sentence: str, article: str) -> list[str]:
    """Find single important content words ranked by article frequency (returned lowercase)."""
    words = sentence.split()
    article_lower = article.lower()
    scored: list[tuple[str, float]] = []

    for w in words:
        stripped = w.strip(".,;:!?\"'()-")
        low = stripped.lower()
        if low in STOPWORDS or len(stripped) <= 3 or not stripped.isalpha():
            continue
        if low in COMMON_VERBS:
            continue
        freq = article_lower.count(low)
        scored.append((low, freq))

    scored.sort(key=lambda x: x[1], reverse=True)
    seen: set[str] = set()
    out: list[str] = []
    for w, _ in scored:
        if w not in seen:
            seen.add(w)
            out.append(w)
        if len(out) >= 3:
            break
    return out


def extract_answer_candidates(sentence: str, article: str) -> list[str]:
    """Return answer span candidates from a sentence, prioritised by type."""
    candidates: list[str] = []

    caps = _find_capitalized_spans(sentence)
    candidates.extend(caps)

    nums = _find_number_phrases(sentence)
    candidates.extend(nums)

    words = _find_content_words(sentence, article)
    candidates.extend(words)

    seen: set[str] = set()
    unique: list[str] = []
    for c in candidates:
        c = c.strip()
        if not c or len(c) <= 1:
            continue
        if re.search(r'[\(\)\[\]{}<>\-]{2}', c):
            continue
        if c.lower() in seen:
            continue
        if c.lower() in STOPWORDS or c.lower() in COMMON_VERBS:
            continue
        if c.lower().endswith("ly") and len(c) > 4 and c.isalpha():
            continue
        if re.search(re.escape(c), sentence, re.IGNORECASE):
            seen.add(c.lower())
            unique.append(c)
    return unique


# ---------------------------------------------------------------------------
# Step 2b: Classify answer type → select Wh-word
# ---------------------------------------------------------------------------

def classify_answer(answer: str, sentence: str) -> str:
    answer_lower = answer.lower()
    sent_lower = sentence.lower()

    if re.search(r"\d", answer):
        if any(tw in answer_lower for tw in TIME_WORDS):
            return "When"
        if re.fullmatch(r"\d{4}", answer.strip()):
            return "When"
        return "How many"

    if any(t in answer_lower.split() for t in PERSON_TITLES):
        return "Who"

    # Single capitalized word (likely a person name)
    THING_WORDS = {"kitchen", "project", "system", "program", "plan", "team", "group",
                   "company", "science", "technology", "digital", "games", "club", "society",
                   "organization", "laboratory", "university", "institute", "foundation",
                   "committee", "council", "department", "ministry", "association",
                   "museum", "library", "hospital", "school", "college", "daily",
                   "times", "trail", "island", "river", "mountain", "extract", "root"}
    if answer[0].isupper() and len(answer.split()) <= 3 and answer.replace(" ", "").isalpha():
        answer_words = set(answer_lower.split())
        if not answer_words & PLACE_CONTEXT and not answer_words & TIME_WORDS:
            if answer_words & THING_WORDS:
                return "What"
            return "Who"

    # Check if answer itself contains place indicators
    answer_words = set(answer_lower.split())
    if answer_words & (PLACE_CONTEXT - {"in", "at", "near", "from", "to"}):
        return "Where"

    # Check immediate preposition context for location
    idx = sent_lower.find(answer_lower)
    if idx >= 0:
        pre_ctx = sent_lower[max(0, idx - 15):idx].strip()
        if pre_ctx.endswith(("in", "at", "near", "from", "to")):
            return "Where"

    if answer[0].isupper():
        return "Who"

    if any(tw in answer_lower for tw in TIME_WORDS):
        return "When"

    return "What"


# ---------------------------------------------------------------------------
# Step 2c: Form question from sentence + answer
# ---------------------------------------------------------------------------

AUXILIARIES = {
    "is", "are", "was", "were", "has", "had", "have",
    "can", "could", "will", "would", "shall", "should", "may", "might", "must",
}


def _strip_trailing(text: str) -> str:
    """Strip trailing punctuation and whitespace."""
    return text.strip().rstrip(".!,;:\"' ")


def _is_clean(text: str) -> bool:
    """Check text doesn't have complex punctuation artifacts."""
    return not re.search(r'["\(\)\[\]{}<>]', text)


def form_question(sentence: str, answer: str, wh_word: str) -> str | None:
    """Transform sentence into a question by replacing the answer.

    Tries Wh-fronting first (produces natural questions), falls back to
    fill-in-the-blank (always grammatically correct).
    """
    match = re.search(re.escape(answer), sentence, re.IGNORECASE)
    if not match:
        return None

    start, end = match.span()

    # Try Wh-fronting on clean, simple sentences
    wh_q = _try_wh_question(sentence, answer, wh_word, start, end)
    if wh_q:
        return wh_q

    # Fill-in-the-blank: replace answer with _____ in the original sentence
    # Works on any sentence structure — always grammatically correct
    blanked = sentence[:start] + "_____" + sentence[end:]
    blanked = blanked.strip().rstrip(".!,;:")
    if len(blanked.split()) < 5 or len(blanked.split()) > 25:
        return None
    # Reject sentences with messy punctuation even for fill-in-blank
    if re.search(r'["\[\]{}<>]', blanked):
        return None
    return blanked + "."


def _try_wh_question(sentence: str, answer: str, wh_word: str, start: int, end: int) -> str | None:
    """Attempt Wh-fronted question. Returns None if sentence is too complex."""
    if re.search(r'["\(\)\[\]{}<>;:/\\%]', sentence) or sentence.count(",") > 2:
        return None
    if len(sentence.split()) > 20:
        return None
    sent_lower = sentence.lower()
    if re.search(r'\b(i|me|my|myself|you|your|yourself|we|our|us)\b', sent_lower):
        return None

    before = sentence[:start].strip().rstrip(",;: ")
    after = sentence[end:].strip().lstrip(",;: ")

    if not _is_clean(before) or not _is_clean(after):
        return None

    before_words = before.split() if before else []
    after_words = after.split() if after else []

    # Strategy 1: Answer at/near sentence start (subject position)
    if len(before_words) <= 1 and len(after_words) >= 4:
        first_after = after_words[0].lower().rstrip(".,;:")
        if first_after in AUXILIARIES or first_after in COMMON_VERBS:
            vp = _strip_trailing(after)
            if "," not in vp or vp.index(",") > 20:
                q = f"{wh_word} {vp}?"
                if 6 <= len(q.split()) <= 16:
                    return q[0].upper() + q[1:]

    # Strategy 2: After-part starts with an auxiliary
    if after_words and after_words[0].lower().rstrip(".,;:") in AUXILIARIES:
        aux = after_words[0].lower().rstrip(".,;:")
        rest_after = " ".join(after_words[1:])
        rest_after = _strip_trailing(rest_after)
        if len(before_words) <= 2 and rest_after and "," not in rest_after:
            if not any(w.lower() in {"so", "however", "but", "because", "although"} for w in rest_after.split()):
                q = f"{wh_word} {aux} {rest_after}?"
                if 6 <= len(q.split()) <= 15:
                    return q[0].upper() + q[1:]

    # Strategy 3: Auxiliary before the answer → inversion
    aux_found = None
    aux_idx = -1
    for i, w in enumerate(before_words):
        if w.lower().rstrip(".,;:") in AUXILIARIES:
            aux_found = w.lower().rstrip(".,;:")
            aux_idx = i
            break

    if aux_found is not None and aux_idx >= 0:
        subj = " ".join(before_words[:aux_idx]).lower()
        predicate = " ".join(before_words[aux_idx + 1:])
        tail = _strip_trailing(after) if after else ""
        parts = [p for p in [subj, predicate, tail] if p]
        remainder = " ".join(parts)
        if remainder and "," not in remainder:
            rem_lower = remainder.lower()
            if not re.search(r'\b(who|that|which|whose|whom|and|but|or|because)\b', rem_lower):
                first_rem_word = remainder.split()[0].lower()
                if first_rem_word not in {"however", "so", "but", "they", "he", "she", "it", "we", "i", "a", "an", "then", "not"}:
                    if 3 <= len(remainder.split()) <= 10:
                        q = f"{wh_word} {aux_found} {remainder}?"
                        if 6 <= len(q.split()) <= 14:
                            return q[0].upper() + q[1:]

    return None


# ---------------------------------------------------------------------------
# Step 3: Rank candidate questions using trained RF ranker
# ---------------------------------------------------------------------------

_RANKER_PATH = Path(__file__).resolve().parent.parent / "models" / "model_a" / "traditional" / "question_ranker.pkl"
_WH_WORDS = {"who", "what", "where", "when", "why", "how", "which", "whose"}

_cached_ranker = None


def _load_ranker():
    global _cached_ranker
    if _cached_ranker is None and _RANKER_PATH.exists():
        with open(_RANKER_PATH, "rb") as f:
            _cached_ranker = pickle.load(f)
    return _cached_ranker


def compute_ranker_features(
    question: str, answer: str, article: str, tfidf_vec, wv,
) -> np.ndarray:
    """13-dim feature vector matching train_question_ranker.py."""
    f = np.zeros(13, dtype=np.float32)
    q_clean = _clean(question)
    a_clean = _clean(answer)
    art_clean = _clean(article)

    X_q = tfidf_vec.transform([q_clean])
    X_a = tfidf_vec.transform([a_clean])
    X_art = tfidf_vec.transform([art_clean])

    f[0] = float(cosine_similarity(X_q, X_art).ravel()[0])
    f[1] = float(cosine_similarity(X_a, X_art).ravel()[0])

    if wv is not None:
        q_emb = _text_to_vec(q_clean.split(), wv)
        a_emb = _text_to_vec(a_clean.split(), wv)
        art_emb = _text_to_vec(art_clean.split()[:200], wv)
        f[2] = _cos(q_emb, art_emb)
        f[3] = _cos(a_emb, art_emb)

    f[4] = 1.0 if a_clean in art_clean else 0.0
    a_tokens = set(_content_tokens(answer))
    art_tokens = set(_content_tokens(article))
    f[5] = len(a_tokens & art_tokens) / max(len(a_tokens), 1)
    f[6] = len(q_clean.split())
    f[7] = len(a_clean.split())
    first_word = q_clean.split()[0] if q_clean else ""
    f[8] = 1.0 if first_word in _WH_WORDS else 0.0
    f[9] = 1.0 if "_" in question else 0.0
    q_content = set(_content_tokens(question))
    f[10] = len(q_content & art_tokens) / max(len(q_content), 1)
    f[11] = len(q_content & art_tokens) / max(len(art_tokens), 1)
    f[12] = float(np.sqrt(X_q.multiply(X_q).sum()))

    return f


def score_question(
    question: str, answer: str, article: str, tfidf_vec, wv,
) -> float:
    """Score a candidate question using the trained RF ranker (P(good_question))."""
    ranker = _load_ranker()
    feats = compute_ranker_features(question, answer, article, tfidf_vec, wv)
    if ranker is not None:
        return float(ranker.predict_proba(feats.reshape(1, -1))[0, 1])
    # Fallback if ranker file is missing
    return float(feats[0] * 0.3 + feats[2] * 0.2 + feats[5] * 0.2 + feats[7] / 10.0)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def _quality_ok(question: str) -> bool:
    """Post-generation quality filter for both Wh-questions and fill-in-the-blank."""
    if ".." in question or ",," in question:
        return False

    # Fill-in-the-blank: ends with "." and contains "_____"
    if "_____" in question:
        words = question.split()
        return 6 <= len(words) <= 25

    # Wh-question: must end with exactly one "?"
    if question.count("?") != 1 or not question.endswith("?"):
        return False
    words = question.split()
    if len(words) < 6 or len(words) > 18:
        return False
    first = words[0].lower()
    if first not in {"who", "what", "where", "when", "why", "how", "which", "according"}:
        return False
    last_content = words[-1].rstrip("?").lower()
    if last_content in {"mr", "mrs", "ms", "dr", "a", "an", "the", "and", "or", "but", "however"}:
        return False
    text = question[:-1]
    if re.search(r'\b(a|an|the)\s*$', text, re.IGNORECASE):
        return False
    return True


def generate_question(
    article: str, tfidf_vec, wv=None, n_candidates: int = 20,
) -> tuple[str, str]:
    """Generate a question and correct answer from an article.

    Returns (question_text, correct_answer).
    """
    if not article or len(article.strip()) < 80:
        return "What is this passage about?", "the topic described"

    key_sents = extract_key_sentences(article, tfidf_vec, k=8)
    if not key_sents:
        return _fallback_question(article)

    candidates: list[tuple[str, str, float]] = []

    for sent_text, sent_score in key_sents:
        answers = extract_answer_candidates(sent_text, article)
        for answer in answers[:4]:
            wh = classify_answer(answer, sent_text)
            question = form_question(sent_text, answer, wh)
            if question is None:
                continue
            if not _quality_ok(question):
                continue

            q_score = score_question(question, answer, article, tfidf_vec, wv)
            combined = q_score * 0.7 + sent_score * 0.3
            candidates.append((question, answer, combined))

        if len(candidates) >= n_candidates:
            break

    if not candidates:
        return _fallback_question(article)

    candidates.sort(key=lambda x: x[2], reverse=True)
    return candidates[0][0], candidates[0][1]


_FALLBACK_TEMPLATES_PERSON = [
    "What role does {answer} play in the passage?",
    "What is mentioned about {answer} in the passage?",
    "According to the passage, who is {answer}?",
]
_FALLBACK_TEMPLATES_THING = [
    "What does the passage say about {answer}?",
    "According to the passage, what is {answer}?",
    "What is important about {answer} in the passage?",
]

_fallback_counter = 0


def _fallback_question(article: str) -> tuple[str, str]:
    """Fallback when no good candidate is found — produce a simple factual question."""
    global _fallback_counter

    raw = re.split(r'(?<=[.!?])\s+|\n+', article)
    sentences = [s.strip() for s in raw if len(s.split()) >= 5]
    if not sentences:
        return "What is this passage about?", "the topic described"

    ORG_WORDS = {"science", "organization", "laboratory", "university", "games",
                  "company", "institute", "foundation", "committee", "council",
                  "department", "ministry", "association", "society", "group",
                  "program", "project", "system", "daily", "times", "trail",
                  "museum", "library", "hospital", "school", "college", "kitchen"}
    # Find a clean proper noun in the first few sentences
    for sent in sentences[:5]:
        caps = _find_capitalized_spans(sent)
        for c in caps:
            if c.replace(" ", "").isalpha() and len(c.split()) <= 3:
                c_words = set(c.lower().split())
                if c_words & ORG_WORDS:
                    tmpl = _FALLBACK_TEMPLATES_THING[_fallback_counter % 3]
                else:
                    tmpl = _FALLBACK_TEMPLATES_PERSON[_fallback_counter % 3]
                _fallback_counter += 1
                return tmpl.format(answer=c), c

    # Find a content noun (not a verb or adverb)
    for sent in sentences[:5]:
        words = sent.split()
        for w in words[1:]:
            stripped = w.strip(".,;:!?\"'()-")
            low = stripped.lower()
            if low in STOPWORDS or len(stripped) <= 3 or not stripped.isalpha():
                continue
            if low in COMMON_VERBS:
                continue
            if low.endswith("ly") and len(low) > 4:
                continue
            tmpl = _FALLBACK_TEMPLATES_THING[_fallback_counter % 3]
            _fallback_counter += 1
            return tmpl.format(answer=low), stripped

    return "What is the main idea of this passage?", "the topic described"


def generate_full_quiz(
    article: str, tfidf_vec, wv, distractor_ranker, n_distractors: int = 3,
) -> dict:
    """Generate a complete quiz: question + correct answer + distractors.

    Returns dict with keys: question, correct_answer, distractors, options,
    correct_index.
    """
    from src.model_b import generate_distractors
    import random

    question, correct_answer = generate_question(article, tfidf_vec, wv)

    distractors = generate_distractors(
        article, question, correct_answer,
        distractor_ranker, tfidf_vec, wv, k=n_distractors,
    )
    while len(distractors) < n_distractors:
        distractors.append(f"option {len(distractors) + 1}")

    options = [correct_answer] + distractors[:n_distractors]
    random.shuffle(options)
    correct_index = options.index(correct_answer)

    return {
        "question": question,
        "correct_answer": correct_answer,
        "distractors": distractors,
        "options": options,
        "correct_index": correct_index,
    }
