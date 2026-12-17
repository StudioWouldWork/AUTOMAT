"""Per-slot predictors that learn online, and the surprise they feel.

Each slot predicts one discrete outcome of the next step from a fine context, backing off to a
coarser one while the fine context is new (like the trigram model in automat.memory.surprise).
Counts can decay, so what is not revisited fades unless memory brings it back.

Slots and what each predicts:
  map       the next place (map, x, y), given the place and the action
  SELF      what the action did: moved, blocked, new text, battle, other
  text      the next dialogue line, given the line on screen and the action
  mon:...   one per party Pokémon: its HP going down, same or up, or fainting
  opponent  the opponent's HP going down, same or up, while a battle runs

Surprise is -log2 p(outcome) in bits. This is the stage 2 stand-in for the Pokémon JEPA's latent
prediction error: cheap enough for the laptop, and it learns from repeats.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Hashable
from dataclasses import dataclass

from automat.game.state import GameState


class CountModel:
    """P(outcome | context) from counts: Witten-Bell interpolation, fine -> coarse -> uniform.

    A context that has seen u distinct outcomes in n observations gives seen outcomes their
    counts and passes u / (n + u) of its mass down to the coarser level, so one sighting already
    makes an outcome likely there, and a new context falls back on the coarse one.
    """

    def __init__(self, n_outcomes: int = 64):
        self.n_outcomes = n_outcomes  # size of the outcome space, for the uniform floor
        self.fine: dict[Hashable, dict[Hashable, float]] = defaultdict(lambda: defaultdict(float))
        self.coarse: dict[Hashable, dict[Hashable, float]] = defaultdict(lambda: defaultdict(float))

    @staticmethod
    def _level(table: dict[Hashable, float] | None, y: Hashable, lower: float) -> float:
        if not table:
            return lower
        n, u = sum(table.values()), len(table)
        return (table.get(y, 0.0) + u * lower) / (n + u)

    def prob(self, fine: Hashable, coarse: Hashable, y: Hashable) -> float:
        pc = self._level(self.coarse.get(coarse), y, 1.0 / self.n_outcomes)
        return self._level(self.fine.get(fine), y, pc)

    def expected_surprise(self, fine: Hashable, coarse: Hashable) -> float:
        """Entropy of the prediction in bits, over outcomes seen in either context."""
        seen = set(self.fine.get(fine, {})) | set(self.coarse.get(coarse, {}))
        if not seen:
            return math.log2(self.n_outcomes)
        # Totals once per call, not once per outcome: re-summing the table for every outcome
        # made a step cost (outcomes x table size), which grew without bound in one room.
        ft, ct = self.fine.get(fine), self.coarse.get(coarse)
        floor = 1.0 / self.n_outcomes
        cn, cu = (sum(ct.values()), len(ct)) if ct else (0.0, 0)
        fn, fu = (sum(ft.values()), len(ft)) if ft else (0.0, 0)

        def p(y: Hashable) -> float:
            pc = (ct.get(y, 0.0) + cu * floor) / (cn + cu) if ct else floor
            return (ft.get(y, 0.0) + fu * pc) / (fn + fu) if ft else pc

        ps = [p(y) for y in seen]
        rest = max(0.0, 1.0 - sum(ps))
        h = -sum(p * math.log2(p) for p in ps if p > 0)
        if rest > 0:
            h += -rest * math.log2(rest / max(1, self.n_outcomes - len(seen)))
        return h

    def update(self, fine: Hashable, coarse: Hashable, y: Hashable, weight: float = 1.0) -> None:
        self.fine[fine][y] += weight
        self.coarse[coarse][y] += weight

    def decay(self, factor: float) -> None:
        for tables in (self.fine, self.coarse):
            for table in tables.values():
                for y in table:
                    table[y] *= factor


def _hp_change(before: int, after: int) -> str:
    if after == 0 and before > 0:
        return "fainted"
    return "down" if after < before else ("up" if after > before else "same")


def self_outcome(prev: GameState, cur: GameState) -> str:
    if cur.in_battle != prev.in_battle:
        return "battle"
    if (cur.map_id, cur.x, cur.y) != (prev.map_id, prev.x, prev.y):
        return "moved"
    if cur.text != prev.text and cur.text:
        return "text"
    return "nothing"


@dataclass(frozen=True)
class Transition:
    """One step as the predictors see it. Episodes keep these so memory can replay them."""

    slot: str
    fine: Hashable
    coarse: Hashable
    outcome: Hashable


def transitions(prev: GameState, action: str, cur: GameState) -> list[Transition]:
    place = (prev.map_id, prev.x, prev.y)
    out = [
        Transition("map", (place, action), (prev.map_id, action), (cur.map_id, cur.x, cur.y)),
        Transition(
            "SELF",
            (place, prev.text, prev.battle, action),
            (prev.battle, bool(prev.text), action),
            self_outcome(prev, cur),
        ),
    ]
    if prev.text or cur.text:
        out.append(Transition("text", (prev.text, action), (prev.map_id, action), cur.text))
    before = {m.slot: m for m in prev.party}
    opp = prev.opponent.species_id if prev.opponent else 0
    for m in cur.party:
        p = before.get(m.slot)
        if p is None:
            continue
        lead = p.position == 0
        out.append(
            Transition(
                m.slot,
                (prev.battle, opp, lead, action),
                (prev.battle, lead),
                _hp_change(p.hp, m.hp),
            )
        )
    if prev.opponent and cur.opponent:
        out.append(
            Transition(
                "opponent",
                (opp, prev.opponent.level, action),
                (prev.battle, action),
                _hp_change(prev.opponent.hp, cur.opponent.hp),
            )
        )
    return out


class SlotPredictors:
    """One CountModel per slot kind; party Pokémon share a model but keep their own slot names."""

    def __init__(self, decay: float = 1.0):
        self.decay_factor = decay
        self.models: dict[str, CountModel] = {}

    def _model(self, slot: str) -> CountModel:
        kind = "mon" if slot.startswith("mon:") else slot
        if kind not in self.models:
            self.models[kind] = CountModel(n_outcomes=4096 if kind in ("map", "text") else 8)
        return self.models[kind]

    def surprise(self, t: Transition) -> float:
        return -math.log2(self._model(t.slot).prob(t.fine, t.coarse, t.outcome))

    def learn(self, t: Transition, weight: float = 1.0) -> None:
        self._model(t.slot).update(t.fine, t.coarse, t.outcome, weight)

    def step(self, ts: list[Transition]) -> dict[str, float]:
        """Surprise for each transition, then learn from it. Returns slot -> bits."""
        if self.decay_factor < 1.0:
            for m in self.models.values():
                m.decay(self.decay_factor)
        out = {}
        for t in ts:
            out[t.slot] = self.surprise(t)
            self.learn(t)
        return out

    def next_place(self, prev: GameState, action: str) -> tuple[tuple[int, int, int] | None, float]:
        """Where the map slot expects this action to lead, and the map slot's uncertainty."""
        m = self._model("map")
        place = (prev.map_id, prev.x, prev.y)
        fine, coarse = (place, action), (prev.map_id, action)
        table = m.fine.get(fine)
        guess = max(table, key=lambda y: table[y]) if table else None
        return guess, m.expected_surprise(fine, coarse)  # type: ignore[return-value]

    def expected(self, prev: GameState, action: str) -> float:
        """Expected SELF surprise of an action here: how unsure AUTOMAT is about what it does."""
        place = (prev.map_id, prev.x, prev.y)
        return self._model("SELF").expected_surprise(
            (place, prev.text, prev.battle, action), (prev.battle, bool(prev.text), action)
        )
