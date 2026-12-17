"""Staying alive: learned preferences, the pragmatic half of choosing.

Curiosity alone sends AUTOMAT back into the grass at 3 HP, again and again (the Route 1 whiteout
loop of the first journey runs). In active inference the fix is a prior preference over outcomes:
fainting is a dispreferred observation, so an option's score pays for how likely it is to lead
there. Nothing here says which places are dangerous or where to heal. Both are learned:

- risk of fainting, by HP band, for each battle option it took (fight, run, ...), credited at the
  end of each battle;
- risk of fainting per battle on each map, by HP band at the battle's start;
- heal places: where its lead's HP rose outside a battle, not by a level up or a whiteout, and
  which way it was facing. With low HP it walks back to the nearest one and presses A there.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from automat.game.events import Change
from automat.game.state import GameState

Place = tuple[int, int, int]


def hp_band(s: GameState) -> int:
    """0 low (under a third), 1 middling, 2 healthy. 2 with no party, which has nothing to lose."""
    if not s.party:
        return 2
    f = s.party[0].hp_frac
    return 0 if f < 1 / 3 else 1 if f < 2 / 3 else 2


@dataclass
class Rate:
    bad: float = 0.0
    n: float = 0.0

    def p(self, prior_bad: float = 0.5, prior_n: float = 2.0) -> float:
        return (self.bad + prior_bad) / (self.n + prior_n)


@dataclass
class Drives:
    low_band: int = 0  # at or below this band it heads for a heal place
    option_risk: dict[tuple[int, str], Rate] = field(default_factory=dict)
    map_risk: dict[tuple[int, int], Rate] = field(default_factory=dict)
    heals: dict[Place, str] = field(default_factory=dict)  # place -> facing when it healed
    facing: str = "down"
    _battle_options: list[tuple[int, str]] = field(default_factory=list)
    _battle_start: tuple[int, int] | None = None
    faints: int = 0
    healed: bool = False  # the last step healed it
    _battle_lost: bool = False

    def p_faint(self, s: GameState, option: str) -> float:
        """Learned chance that this option, now, ends in fainting. Only battle options carry it."""
        if not s.in_battle:
            return 0.0
        r = self.option_risk.get((hp_band(s), option))
        return r.p() if r else Rate().p()

    def map_danger(self, map_id: int, band: int) -> float:
        """Learned chance that a battle on this map, started in this HP band, ends in fainting.
        Zero for maps where it has never fought: no battles seen there means no risk known."""
        r = self.map_risk.get((map_id, band))
        return r.bad / (r.n + 2.0) if r else 0.0

    def wants_heal(self, s: GameState) -> bool:
        return bool(s.party) and hp_band(s) <= self.low_band and not s.in_battle

    def observe(
        self, prev: GameState, action: str, option: str, cur: GameState, changes: list[Change]
    ) -> None:
        kinds = {c.kind for c in changes}
        if action in ("up", "down", "left", "right") and not prev.in_battle and not prev.text:
            self.facing = action
        if cur.in_battle and not prev.in_battle:
            self._battle_options = []
            self._battle_start = (cur.map_id, hp_band(cur))
            self._battle_lost = False
        # The lead going from some HP to none: one faint, counted once (the whiteout that
        # follows a few steps later is the same loss).
        fainted = (
            bool(prev.party and cur.party)
            and prev.party[0].slot == cur.party[0].slot
            and prev.party[0].hp > 0
            and cur.party[0].hp == 0
        )
        if fainted:
            self.faints += 1
        if prev.in_battle and not self._battle_lost:
            if not self._battle_options or self._battle_options[-1][1] != option:
                self._battle_options.append((hp_band(prev), option))
            if fainted or "whiteout" in kinds:
                self._end_battle(True)
                self._battle_lost = True
            elif not cur.in_battle:
                self._end_battle(False)
        self.healed = False
        if (
            prev.party
            and cur.party
            and not prev.in_battle
            and not cur.in_battle
            and prev.party[0].slot == cur.party[0].slot
            and cur.party[0].hp > prev.party[0].hp
            and cur.party[0].level == prev.party[0].level
            and "whiteout" not in kinds
            and any(m.hp > 0 for m in prev.party)  # a whiteout's free heal, seen without maps
            and (prev.map_id, prev.x, prev.y) == (cur.map_id, cur.x, cur.y)
        ):
            self.heals[(cur.map_id, cur.x, cur.y)] = self.facing
            self.healed = True

    def reset_battle(self) -> None:
        self._battle_options, self._battle_start, self._battle_lost = [], None, False

    def _end_battle(self, fainted: bool) -> None:
        for key in set(self._battle_options):
            r = self.option_risk.setdefault(key, Rate())
            r.n += 1
            r.bad += float(fainted)
        if self._battle_start:
            r = self.map_risk.setdefault(self._battle_start, Rate())
            r.n += 1
            r.bad += float(fainted)
        self._battle_options, self._battle_start = [], None

    def summary(self) -> dict[str, object]:
        return {
            "faints": self.faints,
            "heal_places": [list(p) for p in self.heals],
            "fight_risk_by_band": {
                b: round(self.option_risk[(b, "fight")].p(), 2)
                for b in range(3)
                if (b, "fight") in self.option_risk
            },
            "run_risk_by_band": {
                b: round(self.option_risk[(b, "run")].p(), 2)
                for b in range(3)
                if (b, "run") in self.option_risk
            },
        }
