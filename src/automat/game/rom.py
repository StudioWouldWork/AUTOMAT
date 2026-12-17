"""Species and move names, read from the player's own ROM at start-up.

No name tables are stored in this repo. Offsets are for the English Red/Blue ROM (pret/pokered:
MonsterNames at 07:421E, MoveNames at 2C:4000). Each table is checked against its first entry; a
ROM that does not match gets numbered names instead of wrong ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from automat.game.charmap import END, decode

SPECIES_NAMES = 0x1C21E  # 190 names, 10 bytes each, no terminator when a name fills all 10
SPECIES_COUNT, SPECIES_LEN = 190, 10
MOVE_NAMES = 0xB0000  # 165 names, each ended by 0x50
MOVE_COUNT = 165


@dataclass
class Names:
    species: dict[int, str] = field(default_factory=dict)
    moves: dict[int, str] = field(default_factory=dict)

    def species_name(self, i: int) -> str:
        return self.species.get(i, f"species {i}")

    def move_name(self, i: int) -> str:
        return self.moves.get(i, f"move {i}")


def read_names(rom: bytes) -> Names:
    names = Names()
    if len(rom) > SPECIES_NAMES + SPECIES_COUNT * SPECIES_LEN:
        species = {
            i + 1: decode(
                rom[SPECIES_NAMES + i * SPECIES_LEN : SPECIES_NAMES + (i + 1) * SPECIES_LEN]
            )
            for i in range(SPECIES_COUNT)
        }
        if species[1] == "RHYDON":  # index 1 is Rhydon in every English Red/Blue ROM
            names.species = species
    if len(rom) > MOVE_NAMES:
        moves: dict[int, str] = {}
        pos = MOVE_NAMES
        for i in range(1, MOVE_COUNT + 1):
            end = rom.find(bytes([END]), pos, pos + 20)
            if end < 0:
                break
            moves[i] = decode(rom[pos:end])
            pos = end + 1
        if moves.get(1) == "POUND":
            names.moves = moves
    return names
