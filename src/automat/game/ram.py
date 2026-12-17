"""Read a GameState from Pokémon Red/Blue (English) RAM.

Addresses are from the Data Crystal RAM map (datacrystal.tcrf.net/wiki/Pokemon_Red:RAM_map) and
pret/pokered's wram.asm. `mem` is anything indexable by address that returns a byte, such as
PyBoy's `pyboy.memory` or a dict in tests. The harness only reads memory, never writes it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from automat.game.charmap import decode
from automat.game.state import GameState, Opponent, PartyMon


class Memory(Protocol):
    def __getitem__(self, addr: int, /) -> int: ...


# Player and map
PLAYER_NAME = 0xD158
MAP_ID = 0xD35E
POS_Y = 0xD361
POS_X = 0xD362
BADGES = 0xD356
MONEY = 0xD347  # 3 bytes, BCD
OWNED = 0xD2F7  # 19 bytes, one bit per species
SEEN = 0xD30A  # 19 bytes
EVENT_FLAGS = 0xD747  # 320 bytes (wEventFlags)
EVENT_FLAGS_LEN = 320

# Party
PARTY_COUNT = 0xD163
PARTY_MONS = 0xD16B  # first of six 44-byte structs
PARTY_MON_SIZE = 44
PARTY_NICKS = 0xD2B5  # six 11-byte names
NAME_LEN = 11
# Offsets inside one party struct
O_SPECIES, O_HP, O_STATUS, O_MOVES, O_OT_ID, O_EXP = 0x00, 0x01, 0x04, 0x08, 0x0C, 0x0E
O_DVS, O_LEVEL, O_MAX_HP = 0x1B, 0x21, 0x22

# Battle
IS_IN_BATTLE = 0xD057  # 0 none, 1 wild, 2 trainer, 0xFF lost
CUR_OPPONENT = 0xD059  # opponent ID; 200 + trainer class for trainers
ENEMY_NICK = 0xCFDA
ENEMY_SPECIES = 0xCFE5
ENEMY_HP = 0xCFE6
ENEMY_LEVEL = 0xCFF3
ENEMY_MAX_HP = 0xCFF4

# Screen: 20 x 18 tiles; the dialogue box is the bottom six rows
TILE_MAP = 0xC3A0
SCREEN_W, SCREEN_H = 20, 18
BOX_TOP = 12  # the dialogue box's top border row
BOX_CORNER = 0x79  # top-left border tile of a text box


def _u16(mem: Memory, addr: int) -> int:
    return (mem[addr] << 8) | mem[addr + 1]


def _bytes(mem: Memory, addr: int, n: int) -> list[int]:
    return [mem[addr + i] for i in range(n)]


def _bcd(data: list[int]) -> int:
    value = 0
    for b in data:
        value = value * 100 + (b >> 4) * 10 + (b & 0x0F)
    return value


def _bits(data: list[int]) -> int:
    return sum(bin(b).count("1") for b in data)


def _set_bits(data: list[int]) -> frozenset[int]:
    return frozenset(i * 8 + j for i, b in enumerate(data) for j in range(8) if b & (1 << j))


def read_party(mem: Memory, names: Callable[[int], str] | None = None) -> tuple[PartyMon, ...]:
    count = min(mem[PARTY_COUNT], 6)
    party = []
    for i in range(count):
        base = PARTY_MONS + i * PARTY_MON_SIZE
        species = mem[base + O_SPECIES]
        nick = decode(_bytes(mem, PARTY_NICKS + i * NAME_LEN, NAME_LEN))
        dvs = _u16(mem, base + O_DVS)
        ot = _u16(mem, base + O_OT_ID)
        exp = (mem[base + O_EXP] << 16) | _u16(mem, base + O_EXP + 1)
        party.append(
            PartyMon(
                slot=f"mon:{ot:04x}:{dvs:04x}",
                position=i,
                species_id=species,
                name=nick or (names(species) if names else f"species {species}"),
                level=mem[base + O_LEVEL],
                hp=_u16(mem, base + O_HP),
                max_hp=_u16(mem, base + O_MAX_HP),
                status=mem[base + O_STATUS],
                moves=tuple(m for m in _bytes(mem, base + O_MOVES, 4) if m),
                exp=exp,
            )
        )
    return tuple(party)


def read_opponent(mem: Memory) -> Opponent | None:
    if mem[IS_IN_BATTLE] not in (1, 2):
        return None
    opp = mem[CUR_OPPONENT]
    return Opponent(
        species_id=mem[ENEMY_SPECIES],
        name=decode(_bytes(mem, ENEMY_NICK, NAME_LEN)),
        level=mem[ENEMY_LEVEL],
        hp=_u16(mem, ENEMY_HP),
        max_hp=_u16(mem, ENEMY_MAX_HP),
        trainer=opp if opp >= 200 else 0,
    )


def read_text(mem: Memory) -> str:
    """The dialogue box's text, or "" when no box is shown.

    Overworld tiles overlap the font's byte range, so text is read only when the box's top-left
    border tile is there, and only inside the border.
    """
    if mem[TILE_MAP + BOX_TOP * SCREEN_W] != BOX_CORNER:
        return ""
    rows = []
    for r in range(BOX_TOP + 1, SCREEN_H - 1):
        row = _bytes(mem, TILE_MAP + r * SCREEN_W + 1, SCREEN_W - 2)
        rows.append(decode(row, stop_at_end=False))
    return " ".join(r for r in rows if r)


def read_state(mem: Memory, step: int = 0, names: Callable[[int], str] | None = None) -> GameState:
    flags = _bytes(mem, EVENT_FLAGS, EVENT_FLAGS_LEN)
    # Before New Game fills in the name, map 0 is a default, not Pallet Town. This is only the
    # first cut: the recorder's IntroLatch decides when play has really begun.
    started = mem[PLAYER_NAME] not in (0x00, 0x50, 0xFF)
    return GameState(
        step=step,
        map_id=mem[MAP_ID],
        x=mem[POS_X],
        y=mem[POS_Y],
        party=read_party(mem, names),
        battle=mem[IS_IN_BATTLE],
        opponent=read_opponent(mem),
        badges=mem[BADGES],
        money=_bcd(_bytes(mem, MONEY, 3)),
        owned=_bits(_bytes(mem, OWNED, 19)),
        seen=_bits(_bytes(mem, SEEN, 19)),
        event_flags=_bits(flags),
        text=read_text(mem),
        flag_bits=_set_bits(flags),
        started=started,
    )
