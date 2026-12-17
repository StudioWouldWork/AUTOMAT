"""The conversation loop, model-free: any two objects with `reply` and `surprisal` can talk.

Agent A hears an opener first; after that the two take turns. Before each message is added to the
transcript, the listener scores it: bits per token of the message given everything the listener
has seen. That is the listener's surprise at its partner, the quantity the Lean theorems are about.

The flip (section 16's pressure counter, made concrete): each agent counts the turns in a row where
what it heard was stale, meaning almost a repeat of something said recently, or far less
surprising than the conversation's first messages were. When the count reaches `flip_after`, that
agent's next reply is made with a note in its system prompt telling it to change the subject, and
the count starts again. The note is the only outside input in the whole run, and it comes from the
agent's own measured surprise, not from a person.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from automat.dialogue.analysis import similarity

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class Msg:
    role: Role
    content: str


class Agent(Protocol):
    name: str

    def reply(self, view: list[Msg]) -> str:
        """The next message, given the conversation as this agent sees it."""
        ...

    def surprisal(self, view: list[Msg], message: str) -> NDArray[np.floating]:
        """Bits for each token of `message`, heard as the next user turn after `view`."""
        ...


FLIP_NOTE = (
    "You notice the conversation has gone stale: it keeps going over the same ground. "
    "Take it somewhere new that you are curious about."
)


@dataclass
class Turn:
    index: int
    speaker: str  # "A" or "B"
    text: str
    bits: list[float]  # the listener's surprisal, one value per token of text
    flipped: bool = False  # the speaker made this reply with the flip note
    stale: bool = False  # the listener judged this message stale

    @property
    def mean_bits(self) -> float:
        b = [x for x in self.bits if not math.isnan(x)]
        return float(np.mean(b)) if b else math.nan

    @property
    def total_bits(self) -> float:
        return float(np.nansum(self.bits)) if self.bits else 0.0

    def to_json(self) -> dict:
        d = asdict(self)
        d["mean_bits"] = self.mean_bits
        d["total_bits"] = self.total_bits
        d["tokens"] = len(self.bits)
        return d


@dataclass
class Setup:
    opener: str = "Hello! You're talking with another AI. Talk about whatever you like."
    system_a: str | None = None
    system_b: str | None = None
    memory: int = 16  # each agent sees the opener and the last `memory` messages
    flip_after: int = 0  # 0: no flip
    stale_similarity: float = 0.6  # this close to a recent message counts as stale
    stale_fraction: float = 0.5  # or this far below the agent's early surprise
    baseline_turns: int = 3  # messages heard by an agent that set its early surprise
    extra: dict = field(default_factory=dict)


def view_for(who: str, transcript: list[Turn], setup: Setup, flip: bool = False) -> list[Msg]:
    """The conversation as agent `who` sees it: its own lines as assistant, its partner's as user.

    Chat templates want the first turn after the system prompt to be a user turn. A starts on the
    opener (kept whenever the window would otherwise start on A's own line); B drops any leading
    line of its own.
    """
    system = setup.system_a if who == "A" else setup.system_b
    if flip:
        system = f"{system}\n\n{FLIP_NOTE}" if system else FLIP_NOTE
    recent = transcript[-setup.memory :] if setup.memory > 0 else []
    body = [Msg("assistant" if t.speaker == who else "user", t.text) for t in recent]
    if who == "A":
        if not body or body[0].role == "assistant":
            body = [Msg("user", setup.opener), *body]
    else:
        while body and body[0].role == "assistant":
            body = body[1:]
    return ([Msg("system", system)] if system else []) + body


def run_dialogue(
    a: Agent,
    b: Agent,
    turns: int,
    setup: Setup | None = None,
    on_turn: Callable[[Turn], None] | None = None,
) -> list[Turn]:
    setup = setup or Setup()
    agents = {"A": a, "B": b}
    transcript: list[Turn] = []
    pressure = {"A": 0, "B": 0}
    heard: dict[str, list[float]] = {"A": [], "B": []}
    for i in range(turns):
        who = "A" if i % 2 == 0 else "B"
        other = "B" if who == "A" else "A"
        flip = setup.flip_after > 0 and pressure[who] >= setup.flip_after
        if flip:
            pressure[who] = 0
        text = agents[who].reply(view_for(who, transcript, setup, flip=flip)).strip() or "..."
        bits = np.asarray(agents[other].surprisal(view_for(other, transcript, setup), text))
        turn = Turn(i, who, text, [float(x) for x in bits], flipped=flip)
        # did the listener find it stale?
        recent = [t.text for t in transcript[-6:]]
        near_repeat = max((similarity(text, r) for r in recent), default=0.0)
        base = heard[other][: setup.baseline_turns]
        dull = (
            len(base) == setup.baseline_turns
            and not math.isnan(turn.mean_bits)
            and turn.mean_bits < setup.stale_fraction * float(np.mean(base))
        )
        turn.stale = near_repeat >= setup.stale_similarity or dull
        pressure[other] = pressure[other] + 1 if turn.stale else 0
        if not math.isnan(turn.mean_bits):
            heard[other].append(turn.mean_bits)
        transcript.append(turn)
        if on_turn:
            on_turn(turn)
    return transcript
