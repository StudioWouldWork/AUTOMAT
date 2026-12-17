# Ported from automat-memory (2026-12-05); see automat/memory/__init__.py.
"""Tokenizing and cheap embeddings. No downloads: hashing vectors stand in for a real encoder."""

from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

_TOKEN = re.compile(r"[a-z0-9']+")
STOPWORDS = set(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "so",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "with",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "it",
        "its",
        "i",
        "you",
        "he",
        "she",
        "we",
        "they",
        "me",
        "my",
        "your",
        "our",
        "their",
        "this",
        "that",
        "these",
        "those",
        "do",
        "did",
        "does",
        "have",
        "has",
        "had",
        "not",
        "no",
        "yes",
        "just",
        "like",
        "um",
        "uh",
        "oh",
        "ok",
        "okay",
        "yeah",
        "right",
        "well",
        "what",
        "who",
        "how",
        "why",
        "when",
        "where",
        "there",
        "here",
        "then",
        "than",
        "as",
        "if",
        "from",
        "by",
        "about",
        "up",
        "out",
        "can",
        "could",
        "would",
        "will",
    ]
)

_hasher = HashingVectorizer(n_features=2**12, alternate_sign=False, norm="l2", ngram_range=(1, 2))


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def embed(texts: list[str]) -> np.ndarray:
    """Stateless, streaming-safe embedding. Swap for MiniCPM-o hidden states or a sentence encoder later."""
    if not texts:
        return np.zeros((0, 2**12))
    return _hasher.transform(texts).toarray()  # type: ignore[union-attr]  # sparse matrix


def cosine(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


def ngrams(toks: list[str], n_min: int = 3, n_max: int = 5) -> set[str]:
    out = set()
    for n in range(n_min, n_max + 1):
        for i in range(len(toks) - n + 1):
            g = toks[i : i + n]
            if sum(t not in STOPWORDS for t in g) >= 2:
                out.add(" ".join(g))
    return out


def resample(xs: list[float], k: int = 8) -> list[float]:
    if not xs:
        return [0.0] * k
    if len(xs) == 1:
        return [float(xs[0])] * k
    src = np.linspace(0, 1, len(xs))
    dst = np.linspace(0, 1, k)
    return [float(v) for v in np.interp(dst, src, xs)]
