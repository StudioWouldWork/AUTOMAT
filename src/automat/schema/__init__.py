"""Event schema v0: the only contract between AUTOMAT's parts (Spec: Repo layout and contracts)."""

from automat.schema.events import (
    EVENT_TYPES,
    SCHEMA_VERSION,
    Event,
    make_event,
    payload_model,
)
from automat.schema.log import EventLog, read_events

__all__ = [
    "EVENT_TYPES",
    "SCHEMA_VERSION",
    "Event",
    "EventLog",
    "make_event",
    "payload_model",
    "read_events",
]
