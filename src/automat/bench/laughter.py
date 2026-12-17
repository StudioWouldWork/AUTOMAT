"""Does a language model's surprise predict where an audience laughs?

A joke is a surprise that pays off: the setup builds a prediction, the punchline breaks it in a way
that suddenly makes sense, and the room laughs. Laughter is a free, timestamped label for
"surprise worth keeping". This module turns transcripts with laughter marks into one row per
sentence, with surprise features from a causal LM and plain baselines, and scores them.

Two sources:

- StandUp4AI (Barriere et al., Findings of EMNLP 2025; CC BY-NC 4.0): stand-up sets from YouTube,
  Whisper word times, and laughter detected in the audio, tagged per word (B/I/L/U). A word tagged
  B or U is the last word before a laugh starts.
- TED transcripts (the Kaggle "TED Talks" dump, 2,467 talks): human transcribers mark
  "(Laughter)" inline. No times, so lines are indexed by position.

What is measured per sentence (line), all in bits per word unless noted:

- `s_mean`, `s_max`, `s_last`: in-context surprise (mean, peak, the last word: the punch word).
- `a_mean`: the same sentence scored alone, with no setup.
- `gain = a_mean - s_mean`: how many bits per word the setup explains. A punchline that only makes
  sense given its setup has a high gain. This is resolution without peeking past the sentence.
- `fun_in`: `automat.reward.fun` (smoothed, floor- and noise-gated drops in surprise) summed over
  the sentence's words. Also no peeking.
- `drop_after`: `s_max` minus the mean surprise of the next 10 words: the literal "spike, then a
  quick drop". It reads words spoken after the laugh started (comedians say "yeah", "thank you"
  into a laugh), so it can learn the laugh's own aftermath. Reported, flagged as leaky.
- Baselines: `pos` (place in the set, 0 to 1), `n_words`, `q` and `ex` (ends with ? or !), and
  `hist` (share of the previous 10 lines that got a laugh; recent laughter is the strongest known
  predictor of the next one, TIC-TALK).

The model-free parts are tested on the CPU; scoring needs torch and transformers.
"""

from __future__ import annotations

import csv
import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from automat.data.corpus import Line, Session, Word
from automat.reward.resolution import fun
from automat.surprise.text_lm import layout, surprisal, token_words

LAUGH_START = {"B", "U"}
_END = re.compile(r"[.?!…]+[\"')\]]*$")

FEATURES_SURPRISE = ["s_mean", "s_max", "s_last"]
FEATURES_RESOLVED = ["a_mean", "gain", "fun_in"]
FEATURES_LEAKY = ["drop_after"]
FEATURES_BASE = ["pos", "n_words", "q", "ex", "hist"]


# ---------------------------------------------------------------- readers


def lines_from_words(words: Sequence[Word], *, max_words: int = 60) -> list[Line]:
    """Group words into sentences at sentence-final punctuation (Whisper punctuates).

    A line laughs if any of its words is followed by a laugh. Runs without punctuation are cut at
    `max_words` so one unpunctuated stretch does not swallow a set.
    """
    lines: list[Line] = []
    cur: list[Word] = []

    def flush() -> None:
        if cur:
            lines.append(
                Line(
                    t_start=cur[0].t_start,
                    t_end=cur[-1].t_end,
                    speaker="comic",
                    text=" ".join(w.text for w in cur),
                    laugh=any(w.laugh_after for w in cur),
                    words=list(cur),
                )
            )
            cur.clear()

    for w in words:
        cur.append(w)
        if _END.search(w.text) or len(cur) >= max_words:
            flush()
    flush()
    return lines


def read_standup4ai_csv(path: Path, *, show: str | None = None) -> Session:
    """One StandUp4AI word file (columns text, timestamp "[t0, t1]", label) as a Session."""
    words: list[Word] = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            text = (row["text"] or "").strip()
            if not text:
                continue
            t0, t1 = (float(x) for x in row["timestamp"].strip("[] ").split(","))
            words.append(
                Word(
                    text=text,
                    t_start=t0,
                    t_end=max(t1, t0),
                    laugh_after=row["label"] in LAUGH_START,
                )
            )
    return Session(
        id=path.stem,
        show=show or path.stem,
        genre="standup",
        source="standup4ai",
        lines=lines_from_words(words),
    )


# paragraphs in the dump run together with no space ("ourselves.So"), hence the last branch
_SENT = re.compile(r"(?<=[.?!])\s+|(?<=[.?!][\"'”’])\s*|(?<=[a-z][.?!])(?=[A-Z])")
_MARK = re.compile(r"\(([A-Za-z ]+)\)")


def ted_lines(transcript: str) -> list[tuple[str, bool]]:
    """Split a TED transcript into sentences; a sentence laughs if "(Laughter)" follows it.

    Other parentheticals (Applause, Music) are dropped. Sentences are cut at . ? ! and at marks.
    """
    out: list[tuple[str, bool]] = []
    pos = 0
    for m in [*_MARK.finditer(transcript), None]:
        chunk = transcript[pos : m.start()] if m else transcript[pos:]
        for s in _SENT.split(chunk):
            s = s.strip()
            if s:
                out.append((s, False))
        if m is None:
            break
        if m.group(1).strip().lower() == "laughter" and out and not out[-1][1]:
            out[-1] = (out[-1][0], True)
        pos = m.end()
    return out


def read_ted(path: Path, n: int, seed: int = 0, min_lines: int = 20) -> list[Session]:
    """`n` talks drawn at random (fixed seed) from transcripts.csv, as Sessions."""
    csv.field_size_limit(1 << 26)
    # the dump was saved as Mac Roman (0xD1 is an em dash)
    with path.open(newline="", encoding="mac_roman") as f:
        rows = list(csv.DictReader(f))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    out: list[Session] = []
    for k in order:
        r = rows[int(k)]
        sents = ted_lines(r["transcript"])
        if len(sents) < min_lines:
            continue
        slug = r["url"].rstrip("/").split("/")[-1].strip()
        lines = [
            Line(t_start=float(i), t_end=float(i + 1), speaker="speaker", text=t, laugh=lf)
            for i, (t, lf) in enumerate(sents)
        ]
        out.append(Session(id=slug, show=slug, genre="other", source="ted", lines=lines))
        if len(out) >= n:
            break
    return out


# ---------------------------------------------------------------- scoring


def word_bits_from_tokens(
    bits: NDArray[np.float64], words: Sequence[int], n_words: int
) -> NDArray[np.float64]:
    """Sum token bits into the words they start in. A word with no scored token is NaN."""
    out = np.zeros(n_words)
    seen = np.zeros(n_words, dtype=bool)
    for b, w in zip(bits, words, strict=True):
        if w >= 0 and not math.isnan(b):
            out[w] += b
            seen[w] = True
    out[~seen] = np.nan
    return out


def session_word_bits(
    session: Session, tokenizer: Any, score: Callable, max_context: int, stride: int
) -> NDArray[np.float64]:
    """In-context bits for every word of the session, in reading order."""
    text, spans = layout(session, speakers=False)
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    ids = list(enc["input_ids"])
    offsets = [tuple(o) for o in enc["offset_mapping"]]
    bits = surprisal(ids, score, max_context, stride)
    return word_bits_from_tokens(bits, token_words(offsets, spans), len(spans))


def line_words(line: Line) -> list[str]:
    return line.text.split()


def alone_word_bits(
    lines: Sequence[Line], tokenizer: Any, score_batch: Callable[[list[list[int]]], list[NDArray]]
) -> list[NDArray[np.float64]]:
    """Each line scored on its own, after a bare newline (so its first word is scored too)."""
    texts = ["\n" + ln.text for ln in lines]
    encs = [tokenizer(t, return_offsets_mapping=True, add_special_tokens=False) for t in texts]
    lps = score_batch([list(e["input_ids"]) for e in encs])
    out = []
    for t, e, lp in zip(texts, encs, lps, strict=True):
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", t)]
        bits = np.concatenate([[np.nan], -np.asarray(lp, dtype=np.float64) / math.log(2)])
        offs = [tuple(o) for o in e["offset_mapping"]]
        idx = _starts_in(offs, spans)
        out.append(word_bits_from_tokens(bits, idx, len(spans)))
    return out


def _starts_in(offsets: Sequence[tuple[int, int]], spans: Sequence[tuple[int, int]]) -> list[int]:
    from automat.surprise.text_lm import WordSpan

    ws = [WordSpan(a, b, 0.0, 0.0, "") for a, b in spans]
    return token_words(offsets, ws)


# ---------------------------------------------------------------- features


@dataclass(frozen=True)
class Row:
    session: str
    source: str
    i: int
    laugh: bool
    values: dict[str, float]
    # False for a line whose laugh starts before its last two words: the rest was spoken into the
    # laugh (ASR is worse there), so its surprise is not all "before the laugh"
    clean: bool = True


def _nanmean(a: NDArray[np.float64]) -> float:
    a = a[~np.isnan(a)]
    return float(a.mean()) if a.size else math.nan


def features(
    session: Session,
    word_bits: NDArray[np.float64],
    alone: Sequence[NDArray[np.float64]],
    *,
    hist_window: int = 10,
    after_words: int = 10,
    fun_window: int = 4,
) -> list[Row]:
    """One row per line. `word_bits` covers every word of the session in order."""
    lines = session.lines
    sizes = [len(line_words(ln)) for ln in lines]
    if sum(sizes) != len(word_bits):
        raise ValueError("word_bits does not match the session's words")
    filled = np.where(np.isnan(word_bits), np.nanmedian(word_bits), word_bits)
    f = fun(filled, floor=0.0, window=fun_window)
    # f[k] is the drop from smoothed step k to k+1, ending at word k + fun_window
    fun_at = np.zeros(len(word_bits))
    fun_at[fun_window : fun_window + len(f)] = f
    rows: list[Row] = []
    start = 0
    laughs = [ln.laugh for ln in lines]
    n = len(lines)
    for i, ln in enumerate(lines):
        end = start + sizes[i]
        wb = word_bits[start:end]
        ok = wb[~np.isnan(wb)]
        after = word_bits[end : end + after_words]
        s_mean = _nanmean(wb)
        s_max = float(ok.max()) if ok.size else math.nan
        a_mean = _nanmean(alone[i])
        prev = laughs[max(0, i - hist_window) : i]
        text = ln.text.rstrip("\"')”’ ")
        rows.append(
            Row(
                session=session.id,
                source=session.source,
                i=i,
                laugh=ln.laugh,
                clean=not ln.laugh or not ln.words or any(w.laugh_after for w in ln.words[-2:]),
                values={
                    "s_mean": s_mean,
                    "s_max": s_max,
                    "s_last": float(ok[-1]) if ok.size else math.nan,
                    "a_mean": a_mean,
                    "gain": a_mean - s_mean,
                    "fun_in": float(fun_at[start:end].sum()),
                    "drop_after": s_max - _nanmean(after) if after.size else math.nan,
                    "pos": i / max(n - 1, 1),
                    "n_words": float(sizes[i]),
                    "q": float(text.endswith("?")),
                    "ex": float(text.endswith("!")),
                    "hist": float(np.mean(prev)) if prev else 0.0,
                },
            )
        )
        start = end
    return rows


# ---------------------------------------------------------------- evaluation


def auc(y: NDArray[np.bool_], x: NDArray[np.float64]) -> float:
    """Area under the ROC curve (Mann-Whitney), ties counted half. NaN rows dropped."""
    from scipy.stats import rankdata

    ok = ~np.isnan(x)
    y, x = y[ok], x[ok]
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return math.nan
    r = rankdata(x)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def grouped_cv_scores(
    X: NDArray[np.float64],
    y: NDArray[np.bool_],
    groups: Sequence[str],
    *,
    folds: int = 5,
    seed: int = 0,
) -> NDArray[np.float64]:
    """Out-of-fold logistic-regression scores, whole sessions held out together."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    uniq = sorted(set(groups))
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(uniq), np.arange(len(uniq)) % folds, strict=True))
    g = np.array([fold_of[s] for s in groups])
    out = np.full(len(y), np.nan)
    for k in range(folds):
        test = g == k
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        model.fit(X[~test], y[~test])
        out[test] = model.predict_proba(X[test])[:, 1]
    return out


def bootstrap_auc_diff(
    y: NDArray[np.bool_],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    groups: Sequence[str],
    *,
    n: int = 1000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """AUC(a) - AUC(b) and a 95% interval, resampling whole sessions."""
    garr = np.asarray(groups)
    uniq = np.unique(garr)
    idx = {s: np.flatnonzero(garr == s) for s in uniq}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        pick = np.concatenate([idx[s] for s in rng.choice(uniq, len(uniq))])
        diffs.append(auc(y[pick], a[pick]) - auc(y[pick], b[pick]))
    d = np.asarray(diffs)
    d = d[~np.isnan(d)]
    return auc(y, a) - auc(y, b), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def matrix(rows: Iterable[Row], names: Sequence[str]) -> NDArray[np.float64]:
    return np.array([[r.values[k] for k in names] for r in rows], dtype=np.float64)
