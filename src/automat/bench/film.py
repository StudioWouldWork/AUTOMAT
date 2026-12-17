"""Episodes in a film: does the picture, the sound or the dialogue decide where one event ends?

A film gives three streams on one clock. Each gets its own surprise curve on the duplex loop's
1 s grid (see scripts/film_surprise.py): MiniCPM-o watching (video), listening (audio), or both
(omni); the change in the vision tower's frame embedding (embed); and the subtitle words' bits
from a text model, summed per second (text, plain next-token prediction, the control).

Cutting rules, all on that grid:

- one curve's own EM-LLM cuts (a cut where a value tops the mean + 1 sd of what came before);
- `joint`: EM-LLM cuts on the sum of the z-scored curves, one grouping for all streams;
- `union`: every stream's cuts, merged when closer than `merge` s;
- `vote`: only places where at least two streams cut within `tolerance` s of each other.

This module holds the parts that need no model: subtitles to timed words, curves to cuts,
agreement between cut sets with a circular-shift null, and words grouped into episodes.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from automat.bench.segmentation import emllm_boundaries

_TIME = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")
_TAG = re.compile(r"<[^>]+>|\{[^}]+\}")


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float


def _seconds(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 10 ** len(ms)


def srt_words(path: Path) -> list[Word]:
    """Words of a SubRip file, each cue's span shared out over its words by length."""
    text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    out: list[Word] = []
    for block in re.split(r"\n\s*\n", text):
        lines = [x for x in block.strip().split("\n") if x.strip()]
        for i, line in enumerate(lines):
            m = _TIME.search(line)
            if not m:
                continue
            a, b = _seconds(*m.groups()[:4]), _seconds(*m.groups()[4:])
            ws = _TAG.sub("", " ".join(lines[i + 1 :])).split()
            if not ws:
                break
            weights = np.array([len(w) + 1 for w in ws], dtype=float)
            edges = a + (b - a) * np.concatenate([[0.0], np.cumsum(weights) / weights.sum()])
            out += [Word(w, float(edges[j]), float(edges[j + 1])) for j, w in enumerate(ws)]
            break
    return out


def per_second(words: Sequence[Word], bits: Sequence[float], grid: NDArray[np.float64]) -> NDArray:
    """Bits per grid unit: each word's bits go to the unit its end falls in (the moment it has
    been heard). Unit k covers (grid[k-1], grid[k]]; units with no words get 0."""
    out = np.zeros(len(grid))
    ends = np.array([w.end for w in words])
    k = np.searchsorted(grid, ends, side="left")
    for i, b in zip(k, bits, strict=True):
        if 0 <= i < len(grid) and np.isfinite(b):
            out[i] += b
    return out


def zscore(x: NDArray) -> NDArray[np.float64]:
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x)
    sd = x[ok].std()
    z = (x - x[ok].mean()) / (sd if sd > 0 else 1.0)
    return np.where(ok, z, 0.0)


def cuts(value: NDArray, min_gap: int = 8) -> NDArray[np.intp]:
    """EM-LLM cuts (grid indices) on one curve."""
    return emllm_boundaries(np.asarray(value, dtype=np.float64), min_gap=min_gap)


def joint_cuts(curves: Sequence[NDArray], min_gap: int = 8) -> NDArray[np.intp]:
    """EM-LLM cuts on the sum of the z-scored curves."""
    return cuts(np.sum([zscore(c) for c in curves], axis=0), min_gap)


def union_cuts(sets: Sequence[NDArray], merge: int = 3) -> NDArray[np.intp]:
    """All cuts of all sets; a cut closer than `merge` to the last kept one is dropped."""
    out: list[int] = []
    for c in sorted(int(x) for s in sets for x in s):
        if not out or c - out[-1] >= merge:
            out.append(c)
    return np.array(out, dtype=np.intp)


def vote_cuts(sets: Sequence[NDArray], tolerance: int = 2, need: int = 2) -> NDArray[np.intp]:
    """Cuts where at least `need` of the sets cut within `tolerance` of each other (the earliest
    member of each such cluster)."""
    out: list[int] = []
    for c in union_cuts(sets, merge=1):
        n = sum(bool(np.any(np.abs(np.asarray(s) - c) <= tolerance)) for s in sets)
        if n >= need and (not out or c - out[-1] > tolerance):
            out.append(int(c))
    return np.array(out, dtype=np.intp)


def match_f1(a: NDArray, b: NDArray, tolerance: int = 2) -> float:
    """F1 of cut set `a` against `b`, a cut matching if one in the other set is within
    `tolerance` units (each cut matched at most once, greedily in time order)."""
    a, b = np.sort(np.asarray(a)), np.sort(np.asarray(b))
    if len(a) == 0 or len(b) == 0:
        return 0.0
    used = np.zeros(len(b), dtype=bool)
    hits = 0
    for c in a:
        free = np.where(~used & (np.abs(b - c) <= tolerance))[0]
        if len(free):
            used[free[np.argmin(np.abs(b[free] - c))]] = True
            hits += 1
    p, r = hits / len(a), hits / len(b)
    return 0.0 if hits == 0 else 2 * p * r / (p + r)


def agreement(
    a: NDArray, b: NDArray, n: int, tolerance: int = 2, shifts: int = 1000, seed: int = 0
) -> tuple[float, float, float]:
    """F1 between two cut sets on an n-unit grid, the mean F1 when `a` is circularly shifted by
    a random offset (at least 10 units), and the share of shifts that do at least as well."""
    f1 = match_f1(a, b, tolerance)
    rng = np.random.default_rng(seed)
    null = np.array(
        [
            match_f1((np.asarray(a) + rng.integers(10, n - 10)) % n, b, tolerance)
            for _ in range(shifts)
        ]
    )
    return f1, float(null.mean()), float((1 + (null >= f1).sum()) / (1 + shifts))


def episodes(cut_idx: NDArray, lo: int, hi: int) -> list[tuple[int, int]]:
    """Grid spans [a, b) between cuts, restricted to [lo, hi)."""
    edges = [lo, *[int(c) for c in cut_idx if lo < c < hi], hi]
    return [(a, b) for a, b in zip(edges[:-1], edges[1:], strict=True) if b > a]


def words_in(words: Sequence[Word], grid: NDArray, span: tuple[int, int]) -> list[int]:
    """Indices of words that end inside grid span [a, b) (unit a covers (grid[a-1], grid[a]])."""
    a, b = span
    lo = grid[a - 1] if a > 0 else -np.inf
    hi = grid[b - 1]
    return [i for i, w in enumerate(words) if lo < w.end <= hi]
