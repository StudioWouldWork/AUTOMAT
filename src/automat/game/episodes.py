"""Episodes cut at surprise, kept in an episodic store, recalled when surprise calls for it.

A boundary falls where a slot's surprise is far above what that slot usually feels (z-score), or
at a hard edge: a new map, or a battle starting or ending. Each episode keeps its transitions, so
recalling it replays them into the predictors: the with-memory condition of the repeat test.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from automat.game.events import Change
from automat.game.predict import Transition


class SlotZ:
    """Running mean and spread of each slot's surprise (exponential), for z-scores."""

    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha
        self.mean: dict[str, float] = {}
        self.var: dict[str, float] = {}

    def z(self, slot: str, s: float) -> float:
        if slot not in self.mean:
            self.mean[slot], self.var[slot] = s, 1.0
            return 0.0
        m, v = self.mean[slot], self.var[slot]
        z = (s - m) / math.sqrt(v + 1e-6)
        d = s - m
        self.mean[slot] = m + self.alpha * d
        self.var[slot] = (1 - self.alpha) * (v + self.alpha * d * d)
        return z


@dataclass
class Episode:
    id: str
    start: int
    end: int
    reason: str  # why it started: "surprise:<slot>", "map", "battle", "start"
    places: set[int] = field(default_factory=set)
    slots: set[str] = field(default_factory=set)
    texts: list[str] = field(default_factory=list)  # verbatim, never paraphrased
    surprise: float = 0.0
    progress: float = 0.0
    transitions: list[Transition] = field(default_factory=list)
    recalls: int = 0


class EpisodeStore:
    def __init__(self, z_cut: float = 2.5, min_len: int = 5, max_kept: int = 500):
        self.z_cut, self.min_len, self.max_kept = z_cut, min_len, max_kept
        self.zs = SlotZ()
        self.kept: list[Episode] = []
        self.cur: Episode | None = None
        self._n = 0

    def _open(self, step: int, reason: str) -> None:
        self._n += 1
        self.cur = Episode(id=f"ep{self._n}", start=step, end=step, reason=reason)

    def _close(self) -> Episode | None:
        ep, self.cur = self.cur, None
        if ep is None or ep.end - ep.start + 1 < self.min_len:
            return None
        self.kept.append(ep)
        if len(self.kept) > self.max_kept:  # forget the least recalled, oldest first
            self.kept.remove(min(self.kept, key=lambda e: (e.recalls, e.start)))
        return ep

    def observe(
        self,
        step: int,
        map_id: int,
        text: str,
        ts: list[Transition],
        surprise: dict[str, float],
        changes: list[Change],
        progress: float = 0.0,
        hard_edges: bool = True,
    ) -> tuple[Episode | None, str | None]:
        """Add a step. Returns (episode just closed or None, reason a new one started or None).
        hard_edges False: no cut at map or battle changes read from RAM, only at surprise."""
        reason = None
        hard = [
            c.kind
            for c in changes
            if hard_edges and c.kind in ("map_entered", "battle_started", "battle_ended")
        ]
        zs = {slot: self.zs.z(slot, s) for slot, s in surprise.items()}
        if self.cur is None:
            reason = "start"
        elif hard:
            reason = "map" if hard[0] == "map_entered" else "battle"
        elif self.cur.end - self.cur.start + 1 >= self.min_len:
            top = max(zs, key=lambda k: zs[k], default=None)
            if top is not None and zs[top] > self.z_cut:
                reason = f"surprise:{top}"
        closed = None
        if reason:
            closed = self._close() if self.cur else None
            self._open(step, reason)
        ep = self.cur
        assert ep is not None
        ep.end = step
        ep.places.add(map_id)
        ep.slots.update(surprise)
        if text and (not ep.texts or ep.texts[-1] != text):
            ep.texts.append(text)
        ep.surprise += sum(surprise.values())
        ep.progress += progress
        ep.transitions.extend(ts)
        return closed, reason

    def recall(self, map_id: int, k: int = 3) -> list[Episode]:
        """Episodes from this place, most surprising first: what a surprise here brings back."""
        hits = [e for e in self.kept if map_id in e.places]
        hits.sort(key=lambda e: e.surprise, reverse=True)
        for e in hits[:k]:
            e.recalls += 1
        return hits[:k]
