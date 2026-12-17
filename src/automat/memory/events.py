# Ported from automat-memory (2026-12-05); see automat/memory/__init__.py.
"""Memory's event output, checked against the shared schema (automat.schema).

Memory reads its surprise from an episode stream and writes these events; it never imports the room
model, and the room model never imports it. Raw media never goes in events (D23).
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path

from automat.schema.events import Event

TYPES = (
    "SurprisePeak",
    "EpisodeClosed",
    "SlotCreated",
    "SlotUpdated",
    "SlotDeleted",
    "HookPromoted",
    "MemoryRetrieved",
    "CallbackDetected",
)


class EventLog:
    def __init__(self, path: str | Path | None = None, source: str = "memory"):
        self.path = Path(path) if path else None
        self.source = source
        self.events: list[dict] = []
        self._seq = 0

    def emit(self, type_: str, payload: dict, t: float | None = None) -> dict:
        if type_ not in TYPES:
            raise ValueError(f"memory does not write {type_!r}")
        self._seq += 1
        event = Event(
            id=str(uuid.uuid4()),
            seq=self._seq,
            t=t if t is not None else time.monotonic(),
            source=self.source,
            type=type_,
            payload=payload,
        )
        ev = event.model_dump(mode="json")
        self.events.append(ev)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(event.model_dump_json() + "\n")
        return ev
