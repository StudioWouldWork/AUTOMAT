"""Game events: what changed between two consecutive states.

These go in the event log as GameEvent payloads. Per-step states stay in the run's states.jsonl.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from automat.game.state import BADGES, GameState
from automat.schema.events import GameEventKind

RIVAL_OPPONENTS = frozenset({225, 242, 243})  # 200 + rival trainer classes (pret: OPP_RIVAL1..3)


@dataclass(frozen=True)
class Change:
    kind: GameEventKind
    slot: str | None = None
    value: float | None = None
    detail: dict[str, float | int | str] = field(default_factory=dict)


def diff(prev: GameState, cur: GameState) -> list[Change]:
    out: list[Change] = []
    if not cur.started:
        return out
    if not prev.started:
        return [Change("game_started", "map", cur.map_id, {})]
    if cur.map_id != prev.map_id:
        out.append(Change("map_entered", "map", cur.map_id, {"from": prev.map_id}))

    # The battle flag sets a few frames before the opponent's data loads, so the start counts once
    # the opponent has a level.
    def ready(s: GameState) -> bool:
        return s.in_battle and s.opponent is not None and s.opponent.level > 0

    if ready(cur) and not ready(prev):
        opp = cur.opponent
        trainer = opp.trainer if opp else 0
        slot = "rival" if trainer in RIVAL_OPPONENTS else ("trainer" if trainer else "wild")
        detail: dict[str, float | int | str] = {"battle": cur.battle, "opponent": trainer}
        if opp:
            detail |= {"species": opp.species_id, "level": opp.level}
        out.append(Change("battle_started", slot, None, detail))
    if prev.in_battle and not cur.in_battle:
        won = cur.battle == 0 and any(not m.fainted for m in cur.party)
        out.append(Change("battle_ended", None, 1.0 if won else 0.0, {"battle": prev.battle}))
    before = {m.slot: m for m in prev.party}
    for m in cur.party:
        p = before.get(m.slot)
        if p is None:
            out.append(Change("joined_party", m.slot, m.level, {"species": m.species_id}))
            continue
        if p.hp > 0 and m.hp == 0:
            out.append(Change("fainted", m.slot, m.level, {"species": m.species_id}))
        if m.level > p.level:
            out.append(Change("level_up", m.slot, m.level, {"species": m.species_id}))
        if m.species_id != p.species_id:
            out.append(Change("evolved", m.slot, m.species_id, {"from": p.species_id}))
    now = {m.slot for m in cur.party}
    for slot, p in before.items():
        if slot not in now:
            out.append(Change("left_party", slot, p.level, {"species": p.species_id}))
    # Only a wild battle can end in a catch. Looking at a starter in Oak's lab shows its Pokédex
    # page, which sets the owned flag for a moment and clears it again: that was firing "caught".
    if cur.owned > prev.owned and prev.battle == 1:
        out.append(Change("caught", None, cur.owned, {}))
    for i, name in enumerate(BADGES):
        if cur.badges & (1 << i) and not prev.badges & (1 << i):
            out.append(Change("badge", None, i + 1, {"badge": name}))
    party_down = prev.party and all(m.fainted for m in prev.party)
    if party_down and any(not m.fainted for m in cur.party) and cur.map_id != prev.map_id:
        out.append(Change("whiteout", None, None, {"map": cur.map_id}))
    new_flags = cur.flag_bits - prev.flag_bits
    if new_flags:
        out.append(Change("story_flags", None, len(new_flags), {"total": cur.event_flags}))
    return out


class StuckWatch:
    """Flags a stretch where nothing new happens: the same few places and texts over `window` steps.

    Fires once when a stretch starts, then again only after play has moved on.
    """

    def __init__(self, window: int = 200, max_distinct: int = 6):
        self.window, self.max_distinct = window, max_distinct
        self._recent: list[tuple[int, int, int, str, int]] = []
        self._stuck = False

    def update(self, s: GameState) -> Change | None:
        if not s.started:  # menus and naming screens in the intro are not being stuck
            return None
        self._recent.append((s.map_id, s.x, s.y, s.text, s.battle))
        if len(self._recent) > self.window:
            self._recent.pop(0)
        if len(self._recent) < self.window:
            return None
        distinct = len(set(self._recent))
        if distinct <= self.max_distinct and not self._stuck:
            self._stuck = True
            return Change("stuck", "map", float(distinct), {"window": self.window})
        if distinct > 2 * self.max_distinct:
            self._stuck = False
        return None
