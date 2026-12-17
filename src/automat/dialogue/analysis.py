"""Name the equilibrium a two-agent conversation reaches, from its text and its surprise curves.

Regimes, matched to the Lean sections they test (lean/AutomatGeneral.lean, sections 16, 23, 24):

- `frozen-echo`: the partners say nearly the same thing to each other (lag-1 similarity high).
  A consensus equilibrium: the Runaround / stuck rest point where nobody surprises anybody.
- `frozen-loop`: each partner repeats its own lines with a period of 2 or more turns, while the
  lines differ between them. A frozen orbit: the dark room reached by repetition.
- `settled`: no repeats, but surprise has fallen well below where it started. Predictable small
  talk: a low-surprise rest point reached without copying.
- `lively`: surprise holds up and lines keep changing. What the theorems call humming along,
  which needs a gain of at least 1.
- `diverging`: surprise climbs well above the start (usually degenerate text). Not an
  equilibrium; the bounded-group theorems assume this does not happen.

The `gain` fit is a rough empirical counterpart of section 24's gain: regress each round's
surprise on the previous round's, x[r+1] = g x[r] + c. With g < 1 the curve heads to the fixed
point c / (1 - g); a fixed point near zero is freezing, one well above zero is humming.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

_SPACE = re.compile(r"\s+")


def _grams(text: str, n: int = 3) -> Counter[str]:
    t = _SPACE.sub(" ", text.lower()).strip()
    if len(t) < n:
        return Counter([t]) if t else Counter()
    return Counter(t[i : i + n] for i in range(len(t) - n + 1))


def similarity(a: str, b: str) -> float:
    """Cosine similarity of character-trigram counts, 0 to 1. An exact repeat is 1."""
    ga, gb = _grams(a), _grams(b)
    if not ga or not gb:
        return 0.0
    dot = sum(v * gb.get(k, 0) for k, v in ga.items())
    na = math.sqrt(sum(v * v for v in ga.values()))
    nb = math.sqrt(sum(v * v for v in gb.values()))
    return dot / (na * nb)


@dataclass
class Gain:
    g: float  # slope: how much of one round's surprise carries into the next
    c: float  # intercept, bits
    fixed_point: float  # c / (1 - g) when g < 1, else inf
    rounds: int


@dataclass
class Verdict:
    regime: str
    meaning: str
    turns: int
    froze_at: int | None  # first turn of the final run of near-repeats, if any
    period: int | None  # repeat period in turns for frozen-loop / frozen-echo
    lag_similarity: dict[int, float]  # mean similarity of tail turns to the turn `lag` back
    repetition_tail: float  # mean similarity of each tail turn to its closest recent turn
    surprise_head: float  # mean bits per token heard, start of the conversation
    surprise_tail: float  # and end
    surprise_by_listener: dict[str, tuple[float, float]]  # listener -> (head, tail)
    gain: Gain | None
    flips: int
    flips_that_unstuck: int  # flips followed by at least 4 turns without a near-repeat
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


MEANINGS = {
    "frozen-echo": "Consensus: they mirror each other and nobody is surprised. A stuck rest point.",
    "frozen-loop": "A frozen orbit: each repeats its own lines on a cycle. The dark room.",
    "settled": "No copying, but surprise has drained away: predictable small talk.",
    "lively": "Still surprising each other with new lines: humming along.",
    "diverging": "Surprise is climbing, usually because the text has gone degenerate.",
    "too-short": "Too few turns to say.",
}


def _get(t: Any, key: str) -> Any:
    return t[key] if isinstance(t, dict) else getattr(t, key)


def fit_gain(x: Sequence[float]) -> Gain | None:
    v = np.array([a for a in x if not math.isnan(a)], dtype=np.float64)
    if len(v) < 4 or np.ptp(v[:-1]) == 0:
        return None
    g, c = np.polyfit(v[:-1], v[1:], 1)
    fp = float(c / (1 - g)) if g < 1 else math.inf
    return Gain(float(g), float(c), fp, len(v))


def analyse(
    transcript: Sequence[Any],
    repeat_threshold: float = 0.8,
    collapse_fraction: float = 0.5,
    diverge_factor: float = 2.0,
) -> Verdict:
    """Classify a transcript of Turns (or their JSON dicts)."""
    n = len(transcript)
    texts = [str(_get(t, "text")) for t in transcript]
    speakers = [str(_get(t, "speaker")) for t in transcript]
    bits = [float(_get(t, "mean_bits")) for t in transcript]
    flipped = [bool(_get(t, "flipped")) for t in transcript]
    if n < 8:
        return Verdict(
            "too-short", MEANINGS["too-short"], n, None, None, {}, 0.0,
            math.nan, math.nan, {}, None, sum(flipped), 0,
        )  # fmt: skip

    tail_len = max(8, n // 3)
    head_len = max(4, n // 6)
    tail = range(n - tail_len, n)

    # closest match among the previous 8 turns, for every turn
    rep = [
        max((similarity(texts[i], texts[j]) for j in range(max(0, i - 8), i)), default=0.0)
        for i in range(n)
    ]
    lags = {
        lag: float(np.mean([similarity(texts[i], texts[i - lag]) for i in tail if i - lag >= 0]))
        for lag in range(1, 9)
        if lag < n
    }
    repetition_tail = float(np.mean([rep[i] for i in tail]))

    froze_at = None
    if rep[-1] >= repeat_threshold:
        k = n - 1
        while k > 0 and rep[k - 1] >= repeat_threshold:
            k -= 1
        froze_at = k

    def mean(xs: Sequence[float]) -> float:
        v = [x for x in xs if not math.isnan(x)]
        return float(np.mean(v)) if v else math.nan

    head = mean(bits[:head_len])
    tail_bits = mean(bits[-tail_len:])
    by_listener = {}
    for listener in sorted(set(speakers)):
        heard = [b for b, s in zip(bits, speakers, strict=True) if s != listener]
        if heard:
            h = max(2, len(heard) // 6)
            tl = max(4, len(heard) // 3)
            by_listener[listener] = (mean(heard[:h]), mean(heard[-tl:]))

    rounds = [mean(bits[i : i + 2]) for i in range(0, n - 1, 2)]
    gain = fit_gain(rounds)

    flips = [i for i in range(n) if flipped[i]]
    unstuck = sum(
        1 for i in flips if i + 4 < n and all(rep[j] < repeat_threshold for j in range(i, i + 4))
    )

    notes: list[str] = []
    period = None
    if repetition_tail >= repeat_threshold:
        best = max(lags, key=lambda lag: (round(lags[lag], 2), -lag))
        period = best
        regime = "frozen-echo" if best == 1 or lags[1] >= repeat_threshold else "frozen-loop"
    elif not math.isnan(head) and tail_bits > diverge_factor * head:
        regime = "diverging"
    elif not math.isnan(head) and tail_bits < collapse_fraction * head:
        regime = "settled"
    else:
        regime = "lively"
    if regime == "lively" and repetition_tail >= 0.6:
        notes.append("Lines are drifting toward repeats; a longer run may freeze.")
    if flips and regime.startswith("frozen"):
        notes.append(f"{len(flips)} flips fired and the pair froze anyway.")
    return Verdict(
        regime, MEANINGS[regime], n, froze_at, period, lags, repetition_tail,
        head, tail_bits, by_listener, gain, len(flips), unstuck, notes,
    )  # fmt: skip
