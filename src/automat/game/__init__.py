"""Pokémon Red as AUTOMAT's first game (Spec step 8; docs/pokemon.md).

RAM reader, per-step text line, game events, party sheets, learning progress, and a PyBoy wrapper
and recorder (the `game` extra). Everything except `emulator` and `record` runs without a ROM.
"""

from automat.game.events import Change, StuckWatch, diff
from automat.game.progress import ProgressMeter, learning_progress
from automat.game.ram import read_state
from automat.game.render import render
from automat.game.sheets import PartySheets, Sheet
from automat.game.state import GameState, Opponent, PartyMon

__all__ = [
    "Change",
    "GameState",
    "Opponent",
    "PartyMon",
    "PartySheets",
    "ProgressMeter",
    "Sheet",
    "StuckWatch",
    "diff",
    "learning_progress",
    "read_state",
    "render",
]
