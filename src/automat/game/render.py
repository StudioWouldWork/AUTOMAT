"""One line of text per step: what the self model reads (Qwen3-8B in the plan).

Plain words in a fixed order, so the line's surprise comes from the game and not the format.
"""

from __future__ import annotations

from collections.abc import Callable

from automat.game.maps import map_name
from automat.game.state import GameState, PartyMon


def _mon(m: PartyMon, move_name: Callable[[int], str] | None) -> str:
    bits = [f"{m.name} L{m.level} {m.hp}/{m.max_hp}HP"]
    if m.fainted:
        bits.append("fainted")
    bits.extend(m.status_names)
    if move_name:
        bits.append("(" + ", ".join(move_name(x) for x in m.moves) + ")")
    return " ".join(bits)


def render(
    s: GameState,
    species_name: Callable[[int], str] | None = None,
    move_name: Callable[[int], str] | None = None,
) -> str:
    if not s.started:
        return f'Intro, no game yet. Text: "{s.text}"' if s.text else "Intro, no game yet."
    parts = [f"{map_name(s.map_id)} ({s.x},{s.y})."]
    if s.party:
        parts.append("Party: " + "; ".join(_mon(m, move_name) for m in s.party) + ".")
    else:
        parts.append("No Pokémon yet.")
    if s.opponent:
        o = s.opponent
        kind = "Trainer battle" if s.battle == 2 else "Wild battle"
        name = o.name or (species_name(o.species_id) if species_name else f"species {o.species_id}")
        parts.append(f"{kind}: {name} L{o.level} {o.hp}/{o.max_hp}HP.")
    if s.text:
        parts.append(f'Text: "{s.text}"')
    parts.append(f"Badges {len(s.badge_names)}, caught {s.owned}, ¥{s.money}.")
    return " ".join(parts)
