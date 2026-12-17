"""The memory-first track: surprise-segmented, character-and-scene episodic memory on transcripts.

Ported from automat-memory, an earlier prototype
(2026-12-03 to 05, last version with 10 passing tests). Changes in the port:
- imports are absolute (`automat.memory.*`);
- `events.EventLog` validates every event against `automat.schema` before writing it;
- `ingest.from_session` reads the common corpus format (`automat.data.Session`);
- the command line moved to `automat memory ...`.
The algorithms are unchanged. Stand-ins to replace are listed in the module docstrings and in
the Spec's "Memory-first track".
"""

from automat.memory.ingest import (
    from_session,
    from_word_labels,
    read_jsonl,
    read_sessions,
    read_text_transcript,
)
from automat.memory.memory import Config, MemoryStore
from automat.memory.pipeline import State, build, evaluate, laugh_baseline, run_session
from automat.memory.retrieve import Weights, retrieve
from automat.memory.types import ROOM, Episode, Hook, Sheet, Utterance

__all__ = [
    "ROOM",
    "Config",
    "Episode",
    "Hook",
    "MemoryStore",
    "Sheet",
    "State",
    "Utterance",
    "Weights",
    "build",
    "evaluate",
    "from_session",
    "from_word_labels",
    "laugh_baseline",
    "read_jsonl",
    "read_sessions",
    "read_text_transcript",
    "retrieve",
    "run_session",
]
