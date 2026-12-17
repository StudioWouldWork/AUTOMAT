"""Game state read from RAM at one decision step. Plain numbers and names, no formatted text."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

BADGES = ("Boulder", "Cascade", "Thunder", "Rainbow", "Soul", "Marsh", "Volcano", "Earth")
STATUS_BITS = {3: "poisoned", 4: "burned", 5: "frozen", 6: "paralyzed"}


@dataclass(frozen=True)
class PartyMon:
    slot: str  # stable id across reordering and evolution: DVs plus original trainer ID
    position: int  # 0 to 5, its place in the party right now
    species_id: int  # internal index number, not the Pokédex number
    name: str  # nickname from RAM (defaults to the species name in capitals)
    level: int
    hp: int
    max_hp: int
    status: int  # raw status byte
    moves: tuple[int, ...]  # move IDs, zeros dropped
    exp: int

    @property
    def hp_frac(self) -> float:
        return self.hp / self.max_hp if self.max_hp else 0.0

    @property
    def fainted(self) -> bool:
        return self.hp == 0

    @property
    def status_names(self) -> list[str]:
        names = [n for bit, n in STATUS_BITS.items() if self.status & (1 << bit)]
        if self.status & 0x07:
            names.insert(0, "asleep")
        return names


@dataclass(frozen=True)
class Opponent:
    species_id: int
    name: str
    level: int
    hp: int
    max_hp: int
    trainer: int  # 0 for a wild Pokémon, else the opponent ID (200 + trainer class)

    @property
    def hp_frac(self) -> float:
        return self.hp / self.max_hp if self.max_hp else 0.0


@dataclass(frozen=True)
class GameState:
    step: int
    map_id: int
    x: int
    y: int
    party: tuple[PartyMon, ...]
    battle: int  # 0 none, 1 wild, 2 trainer, 255 lost
    opponent: Opponent | None
    badges: int  # bit field, Boulder is bit 0
    money: int
    owned: int  # Pokédex species caught
    seen: int
    event_flags: int  # how many story event flags are set
    text: str = ""  # what the dialogue box shows, if anything
    started: bool = True  # False during the title screen and Oak's intro, before a game exists
    flag_bits: frozenset[int] = field(default_factory=frozenset)  # which event flags are set

    @property
    def badge_names(self) -> list[str]:
        return [n for i, n in enumerate(BADGES) if self.badges & (1 << i)]

    @property
    def in_battle(self) -> bool:
        return self.battle in (1, 2)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["flag_bits"] = sorted(self.flag_bits)
        return d
