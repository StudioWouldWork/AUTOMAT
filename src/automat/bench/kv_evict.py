"""Which cached keys and values to keep when the KV cache is full: keep-or-drop as eviction.

The model reads a long text in chunks. After each chunk, every layer's cache is cut back to a
fixed budget of token slots. A policy decides which slots stay. Every policy keeps the first
`sinks` tokens (the attention sinks StreamingLLM found) and, except `recent`, the newest
`recent_frac` of the rest; the policies differ only in how they fill the remaining slots:

- `recent`: the newest tokens (StreamingLLM: sinks plus a sliding window).
- `random`: a random choice (the floor any score must beat).
- `h2o`: the tokens that have received the most attention so far, per layer (H2O, Zhang et al.
  2023: "heavy hitters").
- `surprise`: the tokens that were most surprising when they were read (bits, -log2 p). Every
  token costs the same bytes of cache, so surprise per byte ranks exactly like surprise per token.
- `ledger`: keep-or-drop. A token enters with credit for its surprise and keeps its slot while it
  keeps being used: the rank of its surprise averaged with the rank of its recent use (attention
  received, decayed each chunk), so a surprising token that nothing ever looks at again loses
  its slot, and a plain token that keeps being read stays.

This module is the bookkeeping, in numpy, so it can be tested without a model. `scripts/kv_evict.py`
runs it against Qwen3 with torch.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

POLICIES = ("recent", "random", "h2o", "surprise", "ledger")


def _ranks(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Ranks in [0, 1], ties broken by order (higher value, higher rank)."""
    n = len(x)
    if n <= 1:
        return np.zeros(n)
    r = np.empty(n)
    r[np.argsort(x, kind="stable")] = np.arange(n)
    return r / (n - 1)


def choose_keep(
    score: NDArray[np.float64],
    budget: int,
    *,
    sinks: int = 4,
    recent: int = 0,
) -> NDArray[np.int64]:
    """Slots to keep (sorted): the first `sinks`, the last `recent`, then the best by `score`.

    `score` is aligned with the cache slots, oldest first. Returns every slot when the cache
    already fits.
    """
    n = len(score)
    if n <= budget:
        return np.arange(n)
    if sinks + recent > budget:
        raise ValueError("sinks + recent must fit in the budget")
    fixed = np.zeros(n, dtype=bool)
    fixed[: min(sinks, n)] = True
    if recent:
        fixed[n - recent :] = True
    free = np.flatnonzero(~fixed)
    room = budget - int(fixed.sum())
    best = free[np.argsort(-score[free], kind="stable")[:room]]
    return np.sort(np.concatenate([np.flatnonzero(fixed), best]))


@dataclass
class LayerBook:
    """What one layer's cache holds, slot by slot (aligned with its keys and values)."""

    pos: NDArray[np.int64] = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    attn_total: NDArray[np.float64] = field(default_factory=lambda: np.zeros(0))
    attn_recent: NDArray[np.float64] = field(default_factory=lambda: np.zeros(0))

    def append(self, pos: NDArray[np.int64]) -> None:
        self.pos = np.concatenate([self.pos, pos])
        self.attn_total = np.concatenate([self.attn_total, np.zeros(len(pos))])
        self.attn_recent = np.concatenate([self.attn_recent, np.zeros(len(pos))])

    def add_attention(self, received: NDArray[np.float64], decay: float) -> None:
        """`received`: attention mass each slot got from this chunk's queries (summed)."""
        self.attn_total = self.attn_total + received
        self.attn_recent = decay * self.attn_recent + received

    def keep(self, idx: NDArray[np.int64]) -> None:
        self.pos = self.pos[idx]
        self.attn_total = self.attn_total[idx]
        self.attn_recent = self.attn_recent[idx]


def slot_scores(
    policy: str,
    book: LayerBook,
    surprise_bits: NDArray[np.float64],
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Score per slot for `choose_keep` (higher stays). `surprise_bits` is indexed by position."""
    if policy == "recent":
        return book.pos.astype(np.float64)
    if policy == "random":
        return rng.random(len(book.pos))
    if policy == "h2o":
        return book.attn_total
    s = surprise_bits[book.pos]
    if policy == "surprise":
        return s
    if policy == "ledger":
        return 0.5 * _ranks(s) + 0.5 * _ranks(book.attn_recent)
    raise ValueError(f"unknown policy {policy!r}")


def plan(policy: str, budget: int, sinks: int, recent_frac: float) -> tuple[int, int]:
    """(sinks, recent window) for a policy at a budget."""
    if policy == "recent":
        return sinks, budget - sinks
    return sinks, int(round(recent_frac * (budget - sinks)))


def long_range_repeats(
    ids: NDArray[np.int64],
    pieces: list[str],
    *,
    min_gap: int,
    min_chars: int = 4,
) -> NDArray[np.bool_]:
    """Tokens that repeat an earlier token more than `min_gap` back and not since.

    These are where an old memory can pay: the model can copy them only if the earlier copy is
    still in the cache. Short pieces (punctuation, "the") are left out with `min_chars`.
    """
    last: dict[int, int] = {}
    out = np.zeros(len(ids), dtype=bool)
    for t, tok in enumerate(ids.tolist()):
        p = last.get(tok)
        if p is not None and t - p > min_gap and len(pieces[t].strip()) >= min_chars:
            out[t] = True
        last[tok] = t
    return out


def near_boundary(
    times: NDArray[np.float64], bounds: NDArray[np.float64], within: float
) -> NDArray[np.bool_]:
    """Whether each time is within `within` seconds of a boundary."""
    if len(bounds) == 0:
        return np.zeros(len(times), dtype=bool)
    d = np.abs(times[:, None] - bounds[None, :]).min(axis=1)
    return d <= within
