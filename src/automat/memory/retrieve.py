# Ported from automat-memory (2026-12-05); see automat/memory/__init__.py.
"""Retrieval for prediction: what goes into working memory so the next moment is less surprising.

Three cues: who is here (CAST's character index, which can add candidates on its own, unlike CAST's fusion),
what is being said (gist similarity), and where the moment is heading (valence shape). Candidates are sampled
from a mix of relevance and uniform picks (Slot-JEPA's transition memory), so retrieval stays diverse.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from automat.memory.memory import MemoryStore
from automat.memory.textutil import cosine, embed
from automat.memory.types import Episode


@dataclass
class Weights:
    who: float = 1.0
    content: float = 2.0
    shape: float = 0.5
    hook: float = 0.5
    resolved: float = 0.3  # episodes that landed are worth more as context
    credit: float = 1.0  # episodes that saved surprise when retrieved before are worth more again
    temperature: float = 0.3
    gamma: float = 0.2  # share of uniform sampling, for diversity


def shape_similarity(a: list[float], b: list[float]) -> float:
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.std() < 1e-6 or y.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def retrieve(
    store: MemoryStore,
    present: set[str],
    cue_text: str = "",
    shape: list[float] | None = None,
    k: int = 3,
    w: Weights | None = None,
    seed: int = 0,
    exclude_session: str | None = None,
    random_only: bool = False,
) -> list[Episode]:
    w = w or Weights()
    pool = [e for e in store.episodes if e.session != exclude_session]
    if not pool:
        return []
    rng = np.random.default_rng(seed)
    if random_only:
        idx = rng.choice(len(pool), size=min(k, len(pool)), replace=False)
        return [pool[i] for i in idx]

    cue_vec = embed([cue_text])[0] if cue_text else None
    hook_phrases = {h for h, hk in store.hooks.items() if hk.is_slot and h in cue_text.lower()}
    scores = []
    for e in pool:
        people = set(e.main) | set(e.supporting)
        s = w.who * (len(present & people) / max(1, len(present | people)))
        if cue_vec is not None:
            s += w.content * cosine(cue_vec, e.gist_vec)
        if shape is not None:
            s += w.shape * shape_similarity(shape, e.shape)
        if hook_phrases:
            s += w.hook * len(hook_phrases & set(e.hooks))
        s += w.resolved * float(e.resolved)
        s += w.credit * max(-1.0, min(1.0, e.usefulness))
        scores.append(s)
    scores = np.asarray(scores)

    chosen: list[int] = []
    # character route: each present person's most relevant episode is guaranteed a place
    for person in sorted(present):
        mine = [i for i, e in enumerate(pool) if person in e.main or person in e.supporting]
        if mine and len(chosen) < k:
            best = max(mine, key=lambda i: scores[i])
            if best not in chosen:
                chosen.append(best)

    remaining = [i for i in range(len(pool)) if i not in chosen]
    while remaining and len(chosen) < k:
        z = scores[remaining] / w.temperature
        p = np.exp(z - z.max())
        p = (1 - w.gamma) * p / p.sum() + w.gamma / len(remaining)
        pick = remaining[int(rng.choice(len(remaining), p=p / p.sum()))]
        chosen.append(pick)
        remaining.remove(pick)
    return [pool[i] for i in chosen]
