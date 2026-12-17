"""Pokémon Red/Blue (English) text encoding: one byte per character, 0x50 ends a string.

Covers letters, digits and common punctuation. Control codes and box-border tiles decode to a space,
so the same table works for name strings and for the on-screen tile map.
"""

from __future__ import annotations

from collections.abc import Iterable

END = 0x50

_TABLE: dict[int, str] = {0x7F: " ", 0x54: "POKé", 0x9A: "(", 0x9B: ")", 0x9C: ":", 0x9D: ";"}
_TABLE.update({0x9E: "[", 0x9F: "]", 0xBA: "é", 0xBB: "'d", 0xBC: "'l", 0xBD: "'s", 0xBE: "'t"})
_TABLE.update({0xBF: "'v", 0xE0: "'", 0xE1: "PK", 0xE2: "MN", 0xE3: "-", 0xE4: "'r", 0xE5: "'m"})
_TABLE.update({0xE6: "?", 0xE7: "!", 0xE8: ".", 0xEF: "♂", 0xF0: "¥", 0xF1: "×", 0xF2: "."})
_TABLE.update({0xF3: "/", 0xF4: ",", 0xF5: "♀"})
_TABLE.update({0x80 + i: chr(ord("A") + i) for i in range(26)})
_TABLE.update({0xA0 + i: chr(ord("a") + i) for i in range(26)})
_TABLE.update({0xF6 + i: str(i) for i in range(10)})


def decode(data: Iterable[int], stop_at_end: bool = True) -> str:
    """Decode game bytes. Unknown bytes (control codes, border tiles) become spaces."""
    out: list[str] = []
    for b in data:
        if b == END and stop_at_end:
            break
        out.append(_TABLE.get(b, " "))
    return " ".join("".join(out).split())


def encode(text: str) -> list[int]:
    """Encode plain letters, digits and simple punctuation, ending with 0x50. For tests."""
    rev = {v: k for k, v in _TABLE.items() if len(v) == 1}
    return [rev.get(c, 0x7F) for c in text] + [END]
