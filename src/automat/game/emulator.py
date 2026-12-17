"""PyBoy wrapper for Pokémon Red: one decision step = one button press and the frames after it.

Needs the `game` extra (`uv sync --extra game`) and a ROM dumped from a cartridge you own. Nothing
here writes game memory.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np

from automat.game.ram import read_state
from automat.game.rom import Names, read_names
from automat.game.state import GameState

BUTTONS = ("a", "b", "start", "select", "up", "down", "left", "right")
ACTIONS = (*BUTTONS, "wait")


class Game:
    def __init__(
        self,
        rom: str | Path,
        frames_per_step: int = 24,
        sound: bool = False,
        speed: int = 0,  # 0 = as fast as possible
        fresh: bool = False,  # ignore the battery save next to the ROM: a true new game
    ):
        from pyboy import PyBoy  # pyright: ignore[reportMissingImports]

        self.rom_path = Path(rom)
        self.names: Names = read_names(self.rom_path.read_bytes())
        self.frames_per_step = frames_per_step
        # PyBoy loads `<rom>.ram` (the in-game save) by itself unless given cartridge RAM. Blank
        # RAM fails the game's save checksum, so the title menu offers only NEW GAME. The file
        # on disk is never written: close() stops without saving.
        ram = io.BytesIO(bytes(0x8000)) if fresh else None
        self.pyboy: Any = PyBoy(
            str(self.rom_path), window="null", sound_emulated=sound, ram_file=ram
        )
        self.pyboy.set_emulation_speed(speed)
        self.sound = sound
        self.audio = np.zeros((0, 2), np.int8)  # the last step's samples, (n, 2) int8 stereo
        self.sample_rate = int(self.pyboy.sound.sample_rate) if sound else 0
        self.step_count = 0

    def state(self) -> GameState:
        return read_state(self.pyboy.memory, self.step_count, self.names.species_name)

    def act(self, action: str) -> GameState:
        if action not in ACTIONS:
            raise ValueError(f"unknown action {action!r}")
        if action != "wait":
            self.pyboy.button(action, 8)  # held 8 frames: long enough to register a step
        if self.sound:
            # The sound buffer holds one frame's samples, so tick frame by frame to hear it all.
            parts = []
            for f in range(self.frames_per_step):
                self.pyboy.tick(1, f == self.frames_per_step - 1, True)
                parts.append(np.asarray(self.pyboy.sound.ndarray).copy())
            self.audio = np.concatenate(parts) if parts else np.zeros((0, 2), np.int8)
        else:
            self.pyboy.tick(self.frames_per_step, True)
        self.step_count += 1
        return self.state()

    def screen(self) -> np.ndarray:
        return np.asarray(self.pyboy.screen.ndarray)[..., :3].copy()

    def save(self) -> bytes:
        buf = io.BytesIO()
        self.pyboy.save_state(buf)
        return buf.getvalue()

    def load(self, data: bytes) -> None:
        self.pyboy.load_state(io.BytesIO(data))

    def close(self) -> None:
        self.pyboy.stop(save=False)
