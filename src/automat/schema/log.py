"""Append-only JSONL event log. Reading drops repeated IDs, so replaying a log is harmless."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from automat.schema.events import Event, Payload, make_event


class EventLog:
    def __init__(self, path: str | Path, source: str):
        self.path = Path(path)
        self.source = source
        self._seq = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, payload: Payload, t: float) -> Event:
        self._seq += 1
        event = make_event(payload, t=t, source=self.source, seq=self._seq)
        self.append(event)
        return event

    def append(self, event: Event) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(event.model_dump_json() + "\n")


def read_events(path: str | Path) -> Iterator[Event]:
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw = json.loads(line)
            raw.setdefault("v", 0)
            event = Event.model_validate(raw)
            if event.id in seen:
                continue
            seen.add(event.id)
            yield event
