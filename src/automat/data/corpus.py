"""The common corpus format.

A `Session` is one recording: a podcast episode, a stand-up special, a live show. Its `show` is the
unit that splits hold out whole (a podcast series, a comedian), so one show's vocabulary never leaks
from training into testing. Lines carry raw numbers only; media stays outside, referenced by path.

The fields match automat-memory's utterances (session, t, speaker, text, laugh), plus word times
when a source has them (StandUp4AI does) and an end time.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from automat.schema.events import Utterance

Genre = Literal["standup", "podcast", "live", "other"]
Reaction = Literal["laughter", "applause", "singing", "other"]


class Word(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str
    t_start: float
    t_end: float
    laugh_after: bool = False  # StandUp4AI: laughter right after this word


class Line(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    t_start: float
    t_end: float | None = None
    set: str | None = None  # which performer's set, when a session has several
    speaker: str
    text: str
    laugh: bool = False  # room (or co-host) laughter right after this line
    reaction: Reaction | None = None  # any shared reaction right after it; laughter if laugh is set
    words: list[Word] = Field(default_factory=list)

    @model_validator(mode="after")
    def _laugh_is_a_reaction(self) -> Line:
        if self.laugh and self.reaction is None:
            object.__setattr__(self, "reaction", "laughter")
        return self

    @property
    def landed(self) -> bool:
        """The room shared a reaction: laughter, applause, singing along. What a hook needs."""
        return self.reaction is not None


class Session(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    show: str  # the unit held out whole by splits: a podcast series, a comedian
    genre: Genre
    source: str  # which dataset or reader it came from
    language: str = "en"
    title: str | None = None
    media: str | None = None  # path or URL to audio/video; never committed
    duration: float | None = None  # seconds
    lines: list[Line] = Field(default_factory=list)

    def utterance_events(self) -> Iterator[Utterance]:
        """The session as schema events, for anything that reads the event log."""
        for line in self.lines:
            yield Utterance(
                session=self.id,
                set=line.set,
                t_start=line.t_start,
                t_end=line.t_end,
                speaker=line.speaker,
                text=line.text,
                laugh=line.laugh,
                reaction=line.reaction,
            )


def write_sessions(sessions: Iterable[Session], path: str | Path) -> None:
    """One session per line, JSONL."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for s in sessions:
            f.write(s.model_dump_json() + "\n")


def read_sessions(path: str | Path) -> list[Session]:
    with Path(path).open(encoding="utf-8") as f:
        return [Session.model_validate_json(line) for line in f if line.strip()]
