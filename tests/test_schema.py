import json

import pytest
from pydantic import ValidationError

from automat.schema import EVENT_TYPES, EventLog, make_event, read_events
from automat.schema.events import Event, RoomLaugh, SlotSurprise, json_schema


def test_round_trip_and_replay_is_harmless(tmp_path):
    log = EventLog(tmp_path / "events.jsonl", source="test")
    a = log.emit(RoomLaugh(t_start=1.0, t_end=2.5, intensity=0.7), t=1.0)
    log.emit(SlotSurprise(slot="ROOM", surprise=3.2, model="trigram"), t=1.1)
    log.append(a)  # replayed
    events = list(read_events(log.path))
    assert [e.type for e in events] == ["RoomLaugh", "SlotSurprise"]
    assert events[0].typed_payload() == RoomLaugh(t_start=1.0, t_end=2.5, intensity=0.7)


def test_bad_payload_is_refused():
    with pytest.raises(ValidationError):
        Event(id="x", seq=1, t=0, source="s", type="RoomLaugh", payload={"t_start": 0})
    with pytest.raises(ValueError):
        Event(id="x", seq=1, t=0, source="s", type="NotAType", payload={})


def test_reads_automat_memory_events(tmp_path):
    """automat-memory's log lines (no `v` field, open memory payloads) validate as-is."""
    line = {
        "id": "8a1",
        "seq": 3,
        "t": 12.0,
        "source": "memory",
        "type": "EpisodeClosed",
        "payload": {"episode": "ep01-003", "reason": "surprise:ROOM", "laughs": 2},
    }
    p = tmp_path / "events.jsonl"
    p.write_text(json.dumps(line) + "\n")
    (e,) = read_events(p)
    assert e.type == "EpisodeClosed" and e.v == 0


def test_json_schema_covers_every_type():
    schema = json_schema()
    assert set(schema["payloads"]) == set(EVENT_TYPES)
    json.dumps(schema)


def test_make_event_names_type_from_payload():
    e = make_event(RoomLaugh(t_start=0, t_end=1, intensity=1), t=0, source="perception")
    assert e.type == "RoomLaugh"


def test_session_and_set_events():
    from automat.schema.events import SessionStarted, SetStarted

    s = make_event(
        SessionStarted(session="ep-12", show="small-hours", genre="podcast"), t=0, source="data"
    )
    k = make_event(SetStarted(session="night-3", set="set-2", performer="MAYA"), t=0, source="show")
    assert s.type == "SessionStarted" and k.payload["set"] == "set-2"
