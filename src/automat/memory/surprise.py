# Ported from automat-memory (2026-12-05); see automat/memory/__init__.py.
"""Surprise sources.

ContentModel: an interpolated trigram language model that learns online. It is a stand-in for MiniCPM-o's
per-token surprisal (and later for the slot room model). A cache built from retrieved episodes is mixed in, so
memory can lower surprise in a measurable way, the way a retrieved episode in a language model's context would.

LaughModel: the laugh-history baseline (TIC-TALK found recent laughter history is the strongest predictor of the
next laugh). Its surprise about laugh / no laugh is the ROOM slot's surprise.

SlotStats: running mean and variance of each slot's surprise, so surprise can be read relative to what was
expected (precision-weighted), which is what marks a boundary.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict, deque

from automat.memory.textutil import tokens

BOS = "<s>"


class ContentModel:
    def __init__(self, discount: float = 0.75, cache_weight: float = 0.25):
        self.d = discount
        self.cache_weight = cache_weight
        self.uni: Counter = Counter()
        self.bi: dict[str, Counter] = defaultdict(Counter)
        self.tri: dict[tuple, Counter] = defaultdict(Counter)
        self.total = 0

    # learning (the "overnight" consolidation step calls this with a whole session)
    def update(self, text: str) -> None:
        toks = [BOS, BOS] + tokens(text)
        for i in range(2, len(toks)):
            u, v, w = toks[i - 2], toks[i - 1], toks[i]
            self.uni[w] += 1
            self.bi[v][w] += 1
            self.tri[(u, v)][w] += 1
            self.total += 1

    VOCAB = 20000  # nominal vocabulary, so an untrained model is maximally surprised rather than certain

    def _p_uni(self, w: str) -> float:
        return (self.uni[w] + 0.5) / (self.total + 0.5 * self.VOCAB)

    def _p_bi(self, v: str, w: str) -> float:
        c = self.bi.get(v)
        if not c:
            return self._p_uni(w)
        n = sum(c.values())
        return max(c[w] - self.d, 0) / n + self.d * len(c) / n * self._p_uni(w)

    def _p_tri(self, u: str, v: str, w: str) -> float:
        c = self.tri.get((u, v))
        if not c:
            return self._p_bi(v, w)
        n = sum(c.values())
        return max(c[w] - self.d, 0) / n + self.d * len(c) / n * self._p_bi(v, w)

    def surprisal(self, text: str, cache: Cache | None = None) -> list[float]:
        """Bits per token. With a cache, p = (1 - λ) p_model + λ p_cache."""
        toks = [BOS, BOS] + tokens(text)
        out = []
        for i in range(2, len(toks)):
            p = self._p_tri(toks[i - 2], toks[i - 1], toks[i])
            if cache is not None and cache.n > 0:
                p = (1 - self.cache_weight) * p + self.cache_weight * cache.p(toks[i - 1], toks[i])
            out.append(-math.log2(max(p, 1e-12)))
        return out


class Cache:
    """Bigram/unigram cache from the text of retrieved episodes: what working memory holds right now."""

    def __init__(self, texts: list[str] | None = None):
        self.uni: Counter = Counter()
        self.bi: dict[str, Counter] = defaultdict(Counter)
        self.n = 0
        for t in texts or []:
            self.add(t)

    def add(self, text: str) -> None:
        toks = [BOS] + tokens(text)
        for v, w in zip(toks, toks[1:]):
            self.uni[w] += 1
            self.bi[v][w] += 1
            self.n += 1

    def p(self, v: str, w: str) -> float:
        pu = (self.uni[w] + 0.01) / (self.n + 0.01 * 5000)
        c = self.bi.get(v)
        if not c:
            return pu
        n = sum(c.values())
        return 0.6 * c[w] / n + 0.4 * pu


class LaughModel:
    """Laugh-history baseline: p(laugh) from the recent laugh rate, smoothed toward the long-run rate."""

    def __init__(self, window: int = 6, prior: float = 0.15):
        self.recent: deque = deque(maxlen=window)
        self.seen = 0
        self.laughs = 0
        self.prior = prior

    def p(self) -> float:
        base = (self.laughs + self.prior * 10) / (self.seen + 10)
        if not self.recent:
            return base
        rate = sum(self.recent) / len(self.recent)
        return min(max(0.5 * base + 0.5 * rate, 0.02), 0.98)

    def observe(self, laugh: bool) -> float:
        """Returns the room's surprise (bits) at the outcome, then learns from it."""
        p = self.p()
        s = -math.log2(p if laugh else 1 - p)
        self.recent.append(1 if laugh else 0)
        self.seen += 1
        self.laughs += int(laugh)
        return s


class SlotStats:
    """Expected surprise per slot: running mean and variance (EMA). z = (S - mean) / sd."""

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.mean: dict[str, float] = {}
        self.var: dict[str, float] = {}

    def z(self, slot: str, s: float) -> float:
        if slot not in self.mean:
            self.mean[slot], self.var[slot] = s, 1.0
            return 0.0
        m, v = self.mean[slot], self.var[slot]
        z = (s - m) / math.sqrt(max(v, 1e-3))
        a = self.alpha
        self.mean[slot] = (1 - a) * m + a * s
        self.var[slot] = (1 - a) * v + a * (s - m) ** 2
        return z

    def precision(self, slot: str) -> float:
        return 1.0 / max(self.var.get(slot, 1.0), 1e-3)


SURPRISE_CUES = ("what?", "wait", "no way", "really?", "whoa", "seriously", "hold on", "huh")


def shows_surprise(text: str) -> bool:
    """Crude cue that a speaker was surprised by the previous turn. A stand-in for a learned estimator of
    another slot's surprise, trained on laughter, as Theory proposes."""
    t = text.lower()
    return any(c in t for c in SURPRISE_CUES)
