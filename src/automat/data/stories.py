"""Readers for spoken-story datasets with human event boundaries and recall.

Two sources, both downloaded outside the repo (see docs/segmentation.md):

- Naturalistic Free Recall (Raccah et al. 2024, OSF h2pkv, CC0): four stories (pieman, eyespy,
  oregontrail, baseball) with audio, transcripts, forced-aligned TextGrids, and 229 people's
  spoken recalls.
- Michelmann et al. 2021 (Zenodo 5071942, CC-BY 4.0): 205 people pressing a key at every event
  boundary while listening to "Pieman", twice (runs 1 and 2), as one 0/1 value per millisecond on
  the 450 s clock of the Narratives fMRI dataset's `pieman_audio.wav` (15 s of music first). Its
  word timings (`rep_results.csv`) are on the same clock, so Pieman uses that audio and those
  times; the NFRD copy of Pieman is a different cut (489.8 s).

A story becomes a `Session` with one line per sentence. Text and punctuation come from the
transcript; times come from the aligner's words, matched to the transcript word by word.
"""

from __future__ import annotations

import csv
import difflib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from automat.data.corpus import Line, Session, Word

NFRD_STORIES = ("pieman", "eyespy", "oregontrail", "baseball")
_SENTENCE_END = re.compile(r"[.!?][\"')\]]*$")


def norm(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower())


@dataclass(frozen=True)
class TimedWord:
    text: str
    t_start: float
    t_end: float


def align_transcript(transcript: str, timed: Sequence[TimedWord]) -> list[Word]:
    """Give each transcript word a time from the aligner's words.

    The aligner's words are what was said (lower case, hyphenated words split, fillers added);
    the transcript is what to read (punctuation, case). Matching runs on normalized words. A
    transcript word matched to several aligner words spans them; words the aligner never timed get
    times spread between their neighbours; aligner-only words (fillers) are dropped.
    """
    words = transcript.split()
    a = [norm(w) for w in words]
    b = [norm(w.text) for w in timed]
    times: list[tuple[float, float] | None] = [None] * len(words)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for op, i0, i1, j0, j1 in sm.get_opcodes():
        if op == "equal":
            for k in range(i1 - i0):
                times[i0 + k] = (timed[j0 + k].t_start, timed[j0 + k].t_end)
        elif op == "replace":
            # spread the aligner span over the transcript words in proportion
            n = i1 - i0
            edges = np.linspace(j0, j1, n + 1)
            for k in range(n):
                lo = int(np.floor(edges[k]))
                hi = max(lo + 1, int(np.ceil(edges[k + 1])))
                times[i0 + k] = (timed[lo].t_start, timed[min(hi, j1) - 1].t_end)
    # fill words the aligner skipped
    known = [i for i, t in enumerate(times) if t is not None]
    if not known:
        raise ValueError("no transcript word matched the aligner's words")
    for i, t in enumerate(times):
        if t is not None:
            continue
        before = max((k for k in known if k < i), default=None)
        after = min((k for k in known if k > i), default=None)
        t0 = times[before][1] if before is not None else times[after][0]  # type: ignore[index]
        t1 = times[after][0] if after is not None else times[before][1]  # type: ignore[index]
        times[i] = (t0, max(t0, t1))
    out = []
    for w, t in zip(words, times, strict=True):
        assert t is not None
        out.append(Word(text=w, t_start=float(t[0]), t_end=float(max(t[0], t[1]))))
    return out


def sentence_lines(words: Sequence[Word], speaker: str = "NARRATOR") -> list[Line]:
    """One line per sentence, ending at a word that ends in . ! or ?"""
    lines: list[Line] = []
    cur: list[Word] = []
    for w in words:
        cur.append(w)
        if _SENTENCE_END.search(w.text):
            lines.append(_line(cur, speaker))
            cur = []
    if cur:
        lines.append(_line(cur, speaker))
    return lines


def _line(words: list[Word], speaker: str) -> Line:
    return Line(
        t_start=words[0].t_start,
        t_end=words[-1].t_end,
        speaker=speaker,
        text=" ".join(w.text for w in words),
        words=list(words),
    )


def read_textgrid_words(path: Path, tier: str = "word") -> list[TimedWord]:
    """Words from a short-format Praat TextGrid (what p2fa writes), skipping silences."""
    raw = [s.strip() for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
    i = 0
    while i < len(raw):
        if raw[i] == '"IntervalTier"' and raw[i + 1].strip('"').lower() == tier:
            n = int(raw[i + 4])
            out = []
            for k in range(n):
                t0, t1, label = raw[i + 5 + 3 * k : i + 8 + 3 * k]
                text = label.strip('"')
                if text and text.lower() not in {"sp", "sil", "{sl}", "<sil>"}:
                    out.append(TimedWord(text, float(t0), float(t1)))
            return out
        i += 1
    raise ValueError(f"no {tier!r} tier in {path}")


def read_michelmann_words(path: Path) -> list[TimedWord]:
    """Word onsets and offsets from Michelmann et al.'s `rep_results.csv` (Pieman)."""
    with path.open(encoding="utf-8") as f:
        return [
            TimedWord(r["word"], float(r["word_onsets"]), float(r["word_offsets"]))
            for r in csv.DictReader(f)
        ]


def story_session(
    story: str, transcript: str, timed: Sequence[TimedWord], *, media: str, duration: float
) -> Session:
    return Session(
        id=story,
        show=story,  # each story is its own unit for splits
        genre="other",
        source="naturalistic-free-recall",
        title=story,
        media=media,
        duration=duration,
        lines=sentence_lines(align_transcript(transcript, timed)),
    )


# human boundaries


def agreement_curve(presses: NDArray[np.integer], bin_s: float = 1.0) -> NDArray[np.float64]:
    """Share of annotators who pressed in each bin, from (annotators, ms) 0/1 presses."""
    n, ms = presses.shape
    width = int(round(bin_s * 1000))
    bins = ms // width
    pressed = presses[:, : bins * width].reshape(n, bins, width).max(axis=2)
    return pressed.mean(axis=0)


def consensus_boundaries(
    presses: NDArray[np.integer],
    *,
    window_s: float = 5.0,
    pctl: float = 95.0,
    n_perm: int = 1000,
    seed: int = 0,
) -> NDArray[np.float64]:
    """Boundary times agreed on above chance, the method of the NFRD paper (after Michelmann).

    Presses are pooled into `window_s` windows; a window is a boundary when more annotators pressed
    in it than in `pctl` of windows after shuffling each annotator's windows. Each boundary sits at
    the millisecond of peak agreement in its window; of two boundaries closer than one window, the
    one with less agreement is dropped.
    """
    n, ms = presses.shape
    w = int(round(window_s * 1000))
    nw = ms // w
    win = presses[:, : nw * w].reshape(n, nw, w).max(axis=2).astype(bool)
    rng = np.random.default_rng(seed)
    null = np.concatenate(
        [rng.permuted(win, axis=1).sum(axis=0) for _ in range(n_perm)]
    )  # shuffles each annotator's windows independently
    threshold = np.percentile(null, pctl)
    agree = presses.mean(axis=0)
    peaks = []
    for k in np.flatnonzero(win.sum(axis=0) > threshold):
        seg = agree[k * w : (k + 1) * w]
        peaks.append(k * w + int(np.argmax(seg)))
    keep: list[int] = []
    for p in peaks:
        if keep and p - keep[-1] <= w:
            if agree[p] > agree[keep[-1]]:
                keep[-1] = p
        else:
            keep.append(p)
    return np.array(keep, dtype=np.float64) / 1000.0


def read_recalls(folder: Path, story: str) -> dict[str, str]:
    """Each participant's cleaned recall of a story, from NFRD `data/recall_transcripts/<story>`."""
    out = {}
    for p in sorted((folder / story).glob(f"*_{story}.txt")):
        out[p.name.split("_")[0]] = p.read_text(encoding="utf-8", errors="replace").strip()
    return out
