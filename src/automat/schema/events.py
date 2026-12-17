"""Event types, version 0.

Every event has the same envelope: a unique ID (so replays are harmless), a sequence number from
its source, a time in seconds on the master clock, the source that wrote it, a type, and a typed
payload. The envelope matches what automat-memory already writes, so its logs validate as-is.

Payloads carry raw numbers (seconds, bits, states), never formatted strings. Raw audio and video
never go in events; they stay in the media plane and are referenced by time (D23).
"""

from __future__ import annotations

import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = 0


class Payload(BaseModel):
    """Base for every payload. Unknown fields are refused so typos fail loudly."""

    model_config = ConfigDict(extra="forbid", frozen=True)


# --- Show and identity (from the web app and Show Control) -----------------------------------


class SessionStarted(Payload):
    """One recording or one night: a podcast episode, a stand-up special, a live show."""

    session: str
    show: str  # the series or comedian the session belongs to
    genre: Literal["standup", "podcast", "live", "other"]


class SessionEnded(Payload):
    session: str


class SetStarted(Payload):
    """One performer's turn inside a session. A special is one set; a showcase night has many."""

    session: str
    set: str
    performer: str


class SetEnded(Payload):
    session: str
    set: str
    performer: str


class CheckedIn(Payload):
    person: str
    session: str


class ConsentChanged(Payload):
    person: str
    scope: Literal["record", "release", "remember"]
    granted: bool


class ClipReleased(Payload):
    clip: str
    session: str
    t_start: float
    t_end: float
    people: list[str] = Field(default_factory=list)


class RosterUpdated(Payload):
    people: list[str]


class ActionTaken(Payload):
    action: str
    probability: float | None = Field(default=None, ge=0, le=1)  # for off-policy evaluation
    params: dict[str, float] = Field(default_factory=dict)


# --- Perception ------------------------------------------------------------------------------


class RoomLaugh(Payload):
    t_start: float
    t_end: float
    intensity: float = Field(ge=0)


class Utterance(Payload):
    session: str
    t_start: float
    t_end: float | None = None
    set: str | None = None
    speaker: str
    text: str
    laugh: bool = False  # room (or co-host) laughter right after this utterance
    reaction: Literal["laughter", "applause", "singing", "other"] | None = None


class TrackStarted(Payload):
    track: str


class TrackEnded(Payload):
    track: str


class TrackUpdated(Payload):
    track: str
    position: tuple[float, float, float]  # metres, world frame (FLU, Z up)
    keypoints: list[tuple[float, float, float]] = Field(default_factory=list)
    boxes: dict[str, tuple[float, float, float, float]] = Field(
        default_factory=dict
    )  # camera -> xyxy
    confidence: float = Field(ge=0, le=1)


class PtzState(Payload):
    device: str
    pan: float  # degrees
    tilt: float  # degrees


# --- Surprise and the room model -------------------------------------------------------------


class SlotSurprise(Payload):
    """Surprise about one slot at one moment, from whichever model is the current source."""

    slot: str
    surprise: float  # bits
    expected_surprise: float | None = None  # what the model expected to feel (precision)
    estimated_slot_surprise: float | None = None  # the slot's own surprise, as AUTOMAT reads it
    model: str


class SharedEvent(Payload):
    kind: str  # laugh, applause, singing along, gasp, ...
    t_start: float
    t_end: float
    slots: list[str] = Field(default_factory=list)


# --- Games AUTOMAT plays (Pokémon Red first; docs/pokemon.md) --------------------------------


GameEventKind = Literal[
    "game_started",
    "map_entered",
    "battle_started",
    "battle_ended",
    "joined_party",
    "left_party",
    "fainted",
    "level_up",
    "evolved",
    "caught",
    "badge",
    "whiteout",
    "story_flags",
    "stuck",
]


class GameEvent(Payload):
    """Something that happened in a game, found by comparing two consecutive states.

    Per-step states stay in the run's states.jsonl; only changes become events.
    """

    game: str
    step: int = Field(ge=0)
    kind: GameEventKind
    slot: str | None = None  # a party slot (mon:<OT ID>:<DVs>), "map", "rival", "trainer", "wild"
    value: float | None = None
    detail: dict[str, float | int | str] = Field(default_factory=dict)


# --- Memory (as automat-memory writes them) --------------------------------------------------
# Memory payloads are still settling, so they keep their fields open for now.


class OpenPayload(Payload):
    model_config = ConfigDict(extra="allow", frozen=True)


class SurprisePeak(OpenPayload):
    slot: str | None = None


class EpisodeClosed(OpenPayload):
    episode: str | None = None


class SlotCreated(OpenPayload):
    slot: str | None = None


class SlotUpdated(OpenPayload):
    slot: str | None = None


class SlotDeleted(OpenPayload):
    slot: str | None = None


class HookPromoted(OpenPayload):
    phrase: str | None = None


class MemoryRetrieved(OpenPayload):
    pass


class CallbackDetected(OpenPayload):
    pass


_PAYLOADS: dict[str, type[Payload]] = {
    cls.__name__: cls
    for cls in (
        SessionStarted,
        SessionEnded,
        SetStarted,
        SetEnded,
        CheckedIn,
        ConsentChanged,
        ClipReleased,
        RosterUpdated,
        ActionTaken,
        RoomLaugh,
        Utterance,
        TrackStarted,
        TrackEnded,
        TrackUpdated,
        PtzState,
        SlotSurprise,
        SharedEvent,
        GameEvent,
        SurprisePeak,
        EpisodeClosed,
        SlotCreated,
        SlotUpdated,
        SlotDeleted,
        HookPromoted,
        MemoryRetrieved,
        CallbackDetected,
    )
}

EVENT_TYPES: tuple[str, ...] = tuple(_PAYLOADS)


def payload_model(event_type: str) -> type[Payload]:
    try:
        return _PAYLOADS[event_type]
    except KeyError:
        raise ValueError(f"unknown event type {event_type!r}") from None


class Event(BaseModel):
    """The envelope. `payload` is validated against the model for `type`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    seq: int = Field(ge=0)
    t: float  # seconds on the master clock (or from session start, offline)
    source: str
    type: str
    payload: dict[str, Any]
    v: int = SCHEMA_VERSION

    def model_post_init(self, __context: Any) -> None:
        payload_model(self.type).model_validate(self.payload)

    def typed_payload(self) -> Payload:
        return payload_model(self.type).model_validate(self.payload)


def make_event(
    payload: Payload, *, t: float, source: str, seq: int = 0, id: str | None = None
) -> Event:
    return Event(
        id=id or str(uuid.uuid4()),
        seq=seq,
        t=t,
        source=source,
        type=type(payload).__name__,
        payload=payload.model_dump(mode="json"),
    )


def json_schema() -> dict[str, Any]:
    """One JSON Schema document: the envelope plus every payload under $defs.

    This file is what other codebases (the Rust web app) pin and read.
    """
    defs = {name: cls.model_json_schema() for name, cls in _PAYLOADS.items()}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"AUTOMAT events v{SCHEMA_VERSION}",
        "envelope": Event.model_json_schema(),
        "payloads": defs,
    }
