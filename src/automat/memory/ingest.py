# Ported from automat-memory (2026-12-05); see automat/memory/__init__.py.
"""Readers for podcast transcripts and stand-up laughter data. Both become the same thing: utterances with a
speaker and a laugh flag. A podcast's co-host laughter and a stand-up audience's laughter both fill the ROOM slot."""

from __future__ import annotations

import json
import re
from pathlib import Path

from automat.data.corpus import Session
from automat.memory.types import Utterance

_LINE = re.compile(r"^\[(?:(\d+):)?(\d+):(\d+)\]\s*([^:]+):\s*(.*)$")
_LAUGH = re.compile(r"\[(laughter|laughs|laughing|audience laughs)\]", re.I)


def read_text_transcript(path: str | Path, session: str | None = None) -> list[Utterance]:
    """Format, one utterance per line:  [mm:ss] SPEAKER: text  (or [h:mm:ss]).
    A [laughter] marker anywhere in the line marks laughter right after it. Lines starting with # are comments."""
    path = Path(path)
    session = session or path.stem
    out: list[Utterance] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        m = _LINE.match(raw)
        if not m:
            continue
        h, mnt, sec, speaker, text = m.groups()
        t = (int(h or 0) * 3600) + int(mnt) * 60 + int(sec)
        laugh = bool(_LAUGH.search(text))
        text = _LAUGH.sub("", text).strip()
        if text:
            out.append(
                Utterance(
                    session=session,
                    t=float(t),
                    speaker=speaker.strip().upper(),
                    text=text,
                    laugh=laugh,
                )
            )
        elif laugh and out:  # a line that is only laughter attaches to the previous utterance
            out[-1].laugh = True
    return out


def read_jsonl(path: str | Path) -> list[Utterance]:
    """One JSON object per line: {"session", "t", "speaker", "text", "laugh"}."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out.append(
                Utterance(
                    session=d["session"],
                    t=float(d["t"]),
                    speaker=d["speaker"].upper(),
                    text=d["text"],
                    laugh=bool(d.get("laugh", False)),
                )
            )
    return out


def from_word_labels(
    words: list[dict], session: str, speaker: str = "PERFORMER"
) -> list[Utterance]:
    """StandUp4AI-style input: [{"word", "start", "end", "laugh"}], where laugh marks words the audience laughs
    right after (or during). Words are grouped into sentence-like utterances at end punctuation or at a laugh."""
    out: list[Utterance] = []
    buf: list[str] = []
    t0 = None
    for w in words:
        if t0 is None:
            t0 = float(w["start"])
        buf.append(w["word"])
        if w.get("laugh") or w["word"].rstrip().endswith((".", "?", "!")):
            out.append(
                Utterance(
                    session=session,
                    t=t0,
                    speaker=speaker,
                    text=" ".join(buf),
                    laugh=bool(w.get("laugh")),
                )
            )
            buf, t0 = [], None
    if buf:
        out.append(Utterance(session=session, t=t0 or 0.0, speaker=speaker, text=" ".join(buf)))
    return out


def read_sessions(folder: str | Path) -> list[list[Utterance]]:
    """Every *.txt or *.jsonl in a folder, sorted by name; each file is one session (episode of the show)."""
    sessions = []
    for p in sorted(Path(folder).iterdir()):
        if p.suffix == ".txt":
            sessions.append(read_text_transcript(p))
        elif p.suffix == ".jsonl":
            sessions.append(read_jsonl(p))
    return [s for s in sessions if s]


def from_session(session: Session) -> list[Utterance]:
    """The common corpus format (automat.data) as memory's utterances. Speakers are upper-cased."""
    return [
        Utterance(
            session=session.id,
            t=line.t_start,
            speaker=line.speaker.upper(),
            text=line.text,
            laugh=line.laugh,
            reaction=line.reaction,
        )
        for line in session.lines
        if line.text.strip()
    ]
