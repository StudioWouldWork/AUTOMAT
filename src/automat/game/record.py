"""Record a play run into a run folder: states, text lines, game events and frames.

Layout of runs/<name>/:
  config.json      what was run, the git commit and the machine
  states.jsonl     one GameState per step
  lines.txt        one rendered text line per step (what the self model reads)
  events.jsonl     ActionTaken and GameEvent events in the shared schema
  frames.npy       optional, one RGB frame every `frame_every` steps
  sheets.json      the party sheets at the end
"""

from __future__ import annotations

import json
import platform
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from automat.game.events import Change, StuckWatch, diff
from automat.game.render import render
from automat.game.sheets import PartySheets
from automat.game.state import GameState
from automat.schema import EventLog
from automat.schema.events import ActionTaken, GameEvent

Policy = Callable[[GameState], tuple[str, float]]


@dataclass
class RecordConfig:
    rom: str
    out: str
    steps: int = 2000
    seed: int = 0
    frames_per_step: int = 24
    frame_every: int = 0  # 0 = no frames
    start_state: str | None = None  # a PyBoy save state to begin from


def _commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def log_changes(log: EventLog, step: int, changes: list[Change], game: str = "pokemon_red") -> None:
    for c in changes:
        log.emit(
            GameEvent(
                game=game, step=step, kind=c.kind, slot=c.slot, value=c.value, detail=c.detail
            ),
            t=float(step),
        )


class TextSettler:
    """Keeps dialogue text only once it has stopped typing out.

    The game prints text a letter at a time, so a step can catch half a line. Text counts once
    it reads the same on two steps in a row; until then the state carries no text.
    """

    def __init__(self) -> None:
        self._last = ""

    def settle(self, s: GameState) -> GameState:
        raw = s.text
        stable = raw if raw and raw == self._last else ""
        self._last = raw
        return replace(s, text=stable)


class IntroLatch:
    """Decides when the game has really started: control is back with the player.

    The name byte fills in when New Game is picked, and the map switches to Red's bedroom while
    Oak is still talking, so neither marks the end of the intro. The game counts as started from
    the first step where the player has walked on a real map with no dialogue showing, or at
    once if there is a party or story progress (a save state from mid-game). It never unlatches.
    """

    def __init__(self) -> None:
        self.started = False
        self._spot: tuple[int, int, int] | None = None

    def __call__(self, s: GameState) -> GameState:
        if not self.started:
            if s.party or s.event_flags:
                self.started = True
            elif s.started and s.map_id != 0 and not s.text:
                spot = (s.map_id, s.x, s.y)
                if self._spot is None:
                    self._spot = spot
                elif spot != self._spot:
                    self.started = True
        return s if s.started == self.started else replace(s, started=self.started)


def record(cfg: RecordConfig, policy: Policy | None = None) -> Path:
    from automat.game.emulator import Game
    from automat.game.policy import BiasedRandom

    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        **cfg.__dict__,
        "commit": _commit(),
        "machine": platform.node(),
        "rom_names_ok": None,
    }
    game = Game(cfg.rom, frames_per_step=cfg.frames_per_step)
    meta["rom_names_ok"] = bool(game.names.species and game.names.moves)
    if cfg.start_state:
        game.load(Path(cfg.start_state).read_bytes())
    play = policy or BiasedRandom(cfg.seed)
    log = EventLog(out / "events.jsonl", source="pokemon_red")
    sheets = PartySheets()
    stuck = StuckWatch()
    settle = TextSettler()
    intro = IntroLatch()
    frames: list[np.ndarray] = []
    prev = intro(game.state())
    with (out / "states.jsonl").open("w") as fs, (out / "lines.txt").open("w") as fl:
        for step in range(cfg.steps):
            action, prob = play(prev)
            log.emit(ActionTaken(action=action, probability=prob), t=float(step))
            cur = intro(settle.settle(game.act(action)))
            changes = diff(prev, cur)
            flag = stuck.update(cur)
            if flag:
                changes.append(flag)
            log_changes(log, cur.step, changes)
            sheets.observe(cur, changes)
            fs.write(json.dumps(cur.to_json()) + "\n")
            fl.write(render(cur, game.names.species_name, game.names.move_name) + "\n")
            if cfg.frame_every and step % cfg.frame_every == 0:
                frames.append(game.screen())
            prev = cur
    game.close()
    sheets.tidy()
    if frames:
        np.save(out / "frames.npy", np.stack(frames))
    (out / "sheets.json").write_text(json.dumps(sheets.to_json(), indent=1))
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    return out
