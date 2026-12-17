"""Party sheets: one running stat sheet per party slot, plus the rival.

Carried over from the film memory work (docs/dream_settings.md on the film branch): per-character
stat sheets updated after every episode and tidied at night did about as well as kept episodes,
and helped on top of them. Notes are kept verbatim from the game, never rewritten by a model,
because rewritten gists did worse. Sheets are the small-context memory; kept episodes are for
large contexts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from automat.game.events import Change
from automat.game.state import GameState


@dataclass
class Sheet:
    slot: str
    name: str = ""
    species: list[int] = field(default_factory=list)  # history, so evolutions show
    joined_step: int | None = None
    left_step: int | None = None
    level: int = 0
    level_ups: int = 0
    faints: int = 0
    battles: int = 0  # battles started while in the party
    surprise: float = 0.0  # summed surprise attributed to this slot
    progress: float = 0.0  # summed learning progress on this slot
    episodes: list[str] = field(default_factory=list)  # kept episode IDs that involve it
    notes: list[tuple[int, str]] = field(default_factory=list)  # (step, verbatim game text)

    def line(self) -> str:
        """One line for small contexts."""
        bits = [f"{self.name or self.slot} L{self.level}"]
        if self.level_ups:
            bits.append(f"{self.level_ups} level-ups")
        if self.faints:
            bits.append(f"fainted {self.faints}x")
        if len(set(self.species)) > 1:
            bits.append("evolved")
        if self.left_step is not None:
            bits.append("gone")
        bits.append(f"{len(self.episodes)} memories")
        return ", ".join(bits)


class PartySheets:
    def __init__(self, max_notes: int = 12):
        self.max_notes = max_notes
        self.sheets: dict[str, Sheet] = {}

    def _get(self, slot: str) -> Sheet:
        if slot not in self.sheets:
            self.sheets[slot] = Sheet(slot)
        return self.sheets[slot]

    def observe(self, s: GameState, changes: list[Change]) -> None:
        """Update after a step (or an episode): names, levels and what just happened."""
        for m in s.party:
            sh = self._get(m.slot)
            sh.name, sh.level = m.name, m.level
            if not sh.species or sh.species[-1] != m.species_id:
                sh.species.append(m.species_id)
            if sh.joined_step is None:
                sh.joined_step = s.step
        for c in changes:
            if c.kind == "battle_started":
                for m in s.party:
                    self._get(m.slot).battles += 1
                if c.slot == "rival":
                    self._get("rival").battles += 1
            elif c.slot is None or c.slot not in self.sheets:
                continue
            elif c.kind == "fainted":
                self.sheets[c.slot].faints += 1
            elif c.kind == "level_up":
                self.sheets[c.slot].level_ups += 1
            elif c.kind == "left_party":
                self.sheets[c.slot].left_step = s.step
        if s.text and changes:
            for c in changes:
                if c.slot in self.sheets:
                    self.sheets[c.slot].notes.append((s.step, s.text))

    def credit(self, slot: str, surprise: float, progress: float | None = None) -> None:
        sh = self._get(slot)
        sh.surprise += surprise
        if progress is not None:
            sh.progress += progress

    def attach_episode(self, episode: str, slots: list[str]) -> None:
        for slot in slots:
            sh = self._get(slot)
            if episode not in sh.episodes:
                sh.episodes.append(episode)

    def tidy(self) -> None:
        """Nightly: drop repeated notes and keep the latest few per sheet."""
        for sh in self.sheets.values():
            seen: set[str] = set()
            kept = []
            for step, text in reversed(sh.notes):
                if text not in seen:
                    seen.add(text)
                    kept.append((step, text))
            sh.notes = sorted(kept[: self.max_notes])

    def favourite(self) -> str | None:
        """The slot with the most learning progress: the plan's predicted "favourite"."""
        mons = [s for s in self.sheets.values() if s.slot.startswith("mon:")]
        return max(mons, key=lambda s: s.progress).slot if mons else None

    def render(self) -> str:
        return "\n".join(sh.line() for sh in self.sheets.values())

    def to_json(self) -> list[dict[str, Any]]:
        return [asdict(s) for s in self.sheets.values()]
