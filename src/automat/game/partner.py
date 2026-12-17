"""A partner that knows the world, and the channel between it and AUTOMAT.

AUTOMAT grounds itself: it does not know it is in a game and has no English. The partner (a
world model, MiniCPM-o 4.5 in the real runs) sees the same screen, can read it, and has seen the
game before. They talk only through a narrow channel, and only when one of them wants to:

- AUTOMAT cries when it is stuck (its learning has been flat for `flip_at` steps, the flip's
  pressure), never while it is still learning.
- The partner speaks unprompted when its own wish to talk rises (MiniCPM's listen-to-speak
  log-odds), and answers a cry.

What crosses is not a word AUTOMAT could read. The partner's answer is forced onto a small
vocabulary (`VOCAB`), and AUTOMAT hears only a bare symbol: an id with no meaning attached,
shuffled per run so no mapping is handed over. What a symbol means it has to learn from what
follows hearing it (agent.py, `hear`). Every message is counted: the messages are the help.

Both sides' surprise is logged: AUTOMAT's own, and the partner's (its distribution over the
vocabulary, in bits of entropy, and its wish to talk).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

VOCAB = ("up", "down", "left", "right", "a", "b", "start", "wait")
MSG_DIM = 64  # size of a neural message


@dataclass
class Said:
    word: str  # what the partner meant, for us; AUTOMAT never sees it
    probs: dict[str, float]  # its distribution over the vocabulary
    wants: float = 0.0  # its wish to talk, log2 P(speak)/P(listen), when it has one
    extra: dict[str, Any] = field(default_factory=dict)  # free text, latency, its own surprise

    @property
    def entropy(self) -> float:
        p = np.array([v for v in self.probs.values() if v > 0])
        return float(-(p * np.log2(p)).sum()) if len(p) else 0.0


@dataclass
class Look:
    """What the partner makes of a screen without speaking: its own state, cheap to get."""

    wants: float  # its wish to talk (bits), the trained conversational habit
    kl: float | None  # its own surprise: how far this screen moved its prediction (bits)
    confidence: float  # 1 - entropy of its (contrasted) button answer / log2(len(VOCAB))
    probs: np.ndarray  # its contrasted answer, reused if it then speaks
    seconds: float = 0.0
    vec: np.ndarray | None = None  # a neural message: its own state, not a word (MSG_DIM)


class Partner(Protocol):
    def wants_to_talk(self, frames: list[np.ndarray]) -> float: ...

    def look(self, frames: list[np.ndarray]) -> Look: ...

    def answer(self, frames: list[np.ndarray], cry: bool, look: Look | None = None) -> Said: ...

    def choose(self, frames: list[np.ndarray], notes: list[str]) -> np.ndarray: ...

    def read(self, frames: list[np.ndarray]) -> str: ...


class RandomPartner:
    """Knows nothing: says a symbol at random. The control for 'any message helps'."""

    def __init__(self, seed: int = 0, rate: float = 0.0) -> None:
        self.rng = np.random.default_rng(seed)
        self.rate = rate

    def wants_to_talk(self, frames: list[np.ndarray]) -> float:
        return 10.0 if self.rng.random() < self.rate else -10.0

    def look(self, frames: list[np.ndarray]) -> Look:
        p = self.rng.dirichlet(np.ones(len(VOCAB)))
        h = float(-(p * np.log2(p + 1e-12)).sum())
        vec = self.rng.standard_normal(MSG_DIM).astype(np.float32)
        vec /= np.linalg.norm(vec) + 1e-9
        return Look(
            self.wants_to_talk(frames), float(self.rng.exponential()), 1 - h / 3.0, p, vec=vec
        )

    def choose(self, frames: list[np.ndarray], notes: list[str]) -> np.ndarray:
        return self.rng.dirichlet(np.ones(len(VOCAB)))

    def read(self, frames: list[np.ndarray]) -> str:
        return ""

    def answer(self, frames: list[np.ndarray], cry: bool, look: Look | None = None) -> Said:
        w = VOCAB[int(self.rng.integers(len(VOCAB)))]
        return Said(w, {v: 1.0 / len(VOCAB) for v in VOCAB})


class Channel:
    """The run's codebook: each vocabulary word gets a symbol id AUTOMAT hears, shuffled."""

    def __init__(self, seed: int = 0) -> None:
        ids = np.random.default_rng(seed + 7919).permutation(len(VOCAB))
        self.symbol = {w: int(i) for w, i in zip(VOCAB, ids, strict=True)}


def make_partner(name: str, seed: int = 0) -> Partner:
    if name == "random":
        return RandomPartner(seed)
    if name == "minicpm":
        from automat.game.partner_minicpm import MiniCPMPartner

        return MiniCPMPartner(seed=seed)
    raise ValueError(f"unknown partner {name!r}")
