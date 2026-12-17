"""Self-contingency: what changes when AUTOMAT presses a button (The Scientist in the Crib).

Infants find themselves first by finding what they control: the mobile that moves when they kick.
This learns, from the screen and the sound alone, which parts of the world each button moves.

The screen is cut into 8x8-pixel cells. After each press, a cell has changed if its mean
brightness moved by more than `thresh`. Per button it keeps how often each cell changed, and how
much of the screen changed in all. Two things fall out without any RAM:

- Its body: the cells that change on a walk press even when the rest of the screen holds still.
- A wall: a walk press where the world did not move (little of the screen changed). It expected
  the world to scroll and it did not: a violated expectation, grounded in pixels.

Sound is kept per press too (loudness), so a bump sound at a wall can be found the same way.
`score` grades the sense-walls against the true position, which is only used for grading.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

WALK = ("up", "down", "left", "right")


@dataclass
class Contingency:
    cell: int = 8
    thresh: float = 6.0  # grey levels a cell must move to count as changed
    still: float = 0.15  # a walk press that changed less than this share of the screen: a wall
    n: dict[str, int] = field(default_factory=dict)
    changed: dict[str, np.ndarray] = field(default_factory=dict)
    still_n: int = 0
    still_changed: np.ndarray | None = None
    _prev: np.ndarray | None = None
    log: list[tuple[str, float, float]] = field(default_factory=list)  # button, share, loudness

    def _cells(self, frame: np.ndarray) -> np.ndarray:
        g = frame.mean(axis=2) if frame.ndim == 3 else frame.astype(float)
        h, w = g.shape[0] // self.cell, g.shape[1] // self.cell
        return g[: h * self.cell, : w * self.cell].reshape(h, self.cell, w, self.cell).mean((1, 3))

    def reset(self, frame: np.ndarray) -> None:
        self._prev = self._cells(frame)

    def see(self, button: str, frame: np.ndarray, loudness: float = 0.0) -> bool:
        """Take the screen after a press. True when a walk press left the world still."""
        cur = self._cells(frame)
        if self._prev is None:
            self._prev = cur
            return False
        ch = np.abs(cur - self._prev) > self.thresh
        self._prev = cur
        share = float(ch.mean())
        self.n[button] = self.n.get(button, 0) + 1
        acc = self.changed.get(button)
        self.changed[button] = ch.astype(float) if acc is None else acc + ch
        self.log.append((button, share, loudness))
        wall = button in WALK and share < self.still
        if wall and share > 0:  # something moved while the world held still: that is its body
            self.still_n += 1
            self.still_changed = (
                ch.astype(float) if self.still_changed is None else self.still_changed + ch
            )
        return wall

    def body(self, top: int = 6) -> list[tuple[int, int]]:
        """The cells that move with it when nothing else does."""
        if self.still_changed is None or not self.still_n:
            return []
        p = self.still_changed / self.still_n
        idx = np.argsort(p.ravel())[::-1][:top]
        return [(int(i // p.shape[1]), int(i % p.shape[1])) for i in idx if p.ravel()[i] > 0.3]

    def contingency(self) -> dict[str, float]:
        """Per button: how much more of the screen it moves than pressing anything at all."""
        total = sum(self.n.values())
        if not total:
            return {}
        base = float(np.sum(list(self.changed.values()), axis=0).mean()) / total
        return {b: round(float(self.changed[b].mean() / self.n[b] - base), 3) for b in self.n}

    def summary(self) -> dict[str, Any]:
        return {
            "presses": sum(self.n.values()),
            "contingency": self.contingency(),
            "body_cells": self.body(),
            "still_walk_presses": self.still_n,
        }


def score(walls: list[bool], truth: list[bool]) -> dict[str, Any]:
    """Precision and recall of sense-walls against true blocked walk presses (grading only)."""
    tp = sum(a and b for a, b in zip(walls, truth, strict=True))
    fp = sum(a and not b for a, b in zip(walls, truth, strict=True))
    fn = sum(b and not a for a, b in zip(walls, truth, strict=True))
    return {
        "walk_presses": len(walls),
        "true_walls": tp + fn,
        "precision": round(tp / (tp + fp), 3) if tp + fp else None,
        "recall": round(tp / (tp + fn), 3) if tp + fn else None,
    }
