"""Rank short text snippets against a question by word overlap.

Uses TF-IDF cosine similarity when scikit-learn is available and falls back
to a plain keyword-overlap score otherwise. The corpus here is small (a care
guide plus one user's records), so the whole matrix is built per query and
nothing is cached or stored.
"""

import re
from dataclasses import dataclass

try:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    HAS_SKLEARN = True
except ImportError:  # pragma: no cover - exercised only without the ml extra
    HAS_SKLEARN = False
    ENGLISH_STOP_WORDS = frozenset()

TFIDF_MIN_SCORE = 0.15
KEYWORD_MIN_SCORE = 0.4
MIN_CONTENT_WORDS = 2
WORD = re.compile(r"[a-z0-9]+")


@dataclass
class Document:
    title: str
    text: str
    source: str


@dataclass
class Match:
    document: Document
    score: float


def content_words(text):
    return [word for word in WORD.findall((text or "").lower()) if word not in ENGLISH_STOP_WORDS and len(word) > 2]


def search(question, documents, top_k=3):
    question = (question or "").strip()
    if not question or not documents:
        return []
    if len(content_words(question)) < MIN_CONTENT_WORDS:
        return []

    if HAS_SKLEARN:
        scores = _tfidf_scores(question, documents)
        threshold = TFIDF_MIN_SCORE
    else:
        scores = [_keyword_score(question, document) for document in documents]
        threshold = KEYWORD_MIN_SCORE

    ranked = sorted(zip(documents, scores, strict=True), key=lambda pair: pair[1], reverse=True)
    return [Match(document, float(score)) for document, score in ranked[:top_k] if score >= threshold]


def _tfidf_scores(question, documents):
    corpus = [f"{document.title}. {document.text}" for document in documents]
    vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    matrix = vectorizer.fit_transform([*corpus, question])
    return cosine_similarity(matrix[-1], matrix[:-1])[0]


def _keyword_score(question, document):
    asked = set(content_words(question))
    if not asked:
        return 0.0
    known = set(WORD.findall(f"{document.title} {document.text}".lower()))
    return len(asked & known) / len(asked)
