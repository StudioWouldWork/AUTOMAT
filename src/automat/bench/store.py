"""A memory store that lives through a whole film, rebuilt by a dreaming pass between sessions.

The film is cut into sessions (say 10 minutes each, like separate sittings). After each session
the store is rebuilt from what it held plus the new session, under a word budget, and the next
session is read with only the store as context. The store's worth is the bits it saves on the
next session's carried words (content words heard before and not in the last 100 words).

Policies for the rebuild:

- `recent`: the latest words heard (a sliding window).
- `random`: whole episodes, kept at random from everything heard (reservoir style).
- `surprise`: the episodes with the highest mean surprise (EM-LLM's choice).
- `entity`: the dreaming pass. Episodes are regrouped around the names that recur (characters,
  places, things people name) and the places the camera keeps returning to: each recurring name
  keeps its first mention (who it is) and its latest ones (where things stand), the names that
  have come up in the most sessions first, and each kept line is tagged with a few words
  describing the scene it was said in.
- `entity+payoff`: as `entity`, but a name whose lines paid off on the last session moves up.

This module has no model in it: lines, names, items, the rebuild and the rendering.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from automat.bench.film import Word

# Capitalized tokens that are not names (pronoun forms, titles kept with the name that follows,
# interjections Whisper capitalizes mid-sentence).
NOT_NAMES = frozenset(
    """I I'm I've I'll I'd Mr Mrs Miss Ms Dr Doc Oh OK Okay Thank Thanks Yes No Well Hey Sir God
    Lord Mister Madam Ma'am Mama Papa Dad Mom End The A""".split()  # noqa: SIM905
)
_END = (".", "?", "!")


@dataclass(frozen=True)
class Line:
    """A sentence of subtitles."""

    text: str
    start: float
    end: float
    names: tuple[str, ...] = ()


@dataclass(frozen=True)
class Item:
    """One thing a store can hold: some lines, where and when they were heard, and why."""

    session: int
    start: float
    end: float
    text: str
    names: tuple[str, ...] = ()
    scene: str = ""  # a few words describing the place (a caption of a frame)
    surprise: float = 0.0
    key: str = ""  # the name it was kept for, under `entity`
    rand: float = 0.0  # a fixed random draw, so `random` is a true reservoir

    @property
    def tagged_words(self) -> int:
        """Words it takes under `entity`: its text, its scene tag and its name label."""
        return self.n_words + len(self.scene.split()) + 1

    @property
    def n_words(self) -> int:
        return len(self.text.split())


def name_of(token: str) -> str:
    """The bare name in a token ("Hildy's," -> "Hildy"), or "" if it is not name-shaped."""
    t = re.sub(r"[^A-Za-z']", "", token)
    t = re.sub(r"'s?$", "", t)
    if len(t) < 2 or not t[0].isupper() or t in NOT_NAMES or t.isupper() and len(t) > 3:
        return ""
    return t


def lines_of(words: Sequence[Word]) -> list[Line]:
    """Sentences, cut after . ? or !, with the names in each (capitalized words that do not
    start a sentence)."""
    out: list[Line] = []
    cur: list[Word] = []
    for w in words:
        cur.append(w)
        if w.text.endswith(_END):
            out.append(_line(cur))
            cur = []
    if cur:
        out.append(_line(cur))
    return out


def _line(ws: Sequence[Word]) -> Line:
    names = tuple(dict.fromkeys(n for w in ws[1:] if (n := name_of(w.text))))
    return Line(" ".join(w.text for w in ws), ws[0].start, ws[-1].end, names)


def retag(lines: Sequence[Line], known: set[str]) -> list[Line]:
    """Add a name that starts its line ("Hildy, wait.") when it is a name seen mid-line too."""
    out = []
    for ln in lines:
        first = name_of(ln.text.split()[0]) if ln.text else ""
        if first in known and first not in ln.names:
            ln = replace(ln, names=(first, *ln.names))
        out.append(ln)
    return out


def recurring_names(
    lines: Sequence[Line], session_of: Sequence[int], min_count: int = 3
) -> dict[str, set[int]]:
    """Names said at least `min_count` times, with the sessions they came up in."""
    count: dict[str, int] = {}
    where: dict[str, set[int]] = {}
    for ln, s in zip(lines, session_of, strict=True):
        for n in ln.names:
            count[n] = count.get(n, 0) + 1
            where.setdefault(n, set()).add(s)
    return {n: where[n] for n, c in count.items() if c >= min_count}


def mention_items(
    lines: Sequence[Line], session: int, scene_at: Sequence[str] = (), context: int = 1
) -> list[Item]:
    """Each line that names someone, with the `context` lines after it (the reply)."""
    out = []
    for i, ln in enumerate(lines):
        if not ln.names:
            continue
        span = lines[i : i + 1 + context]
        out.append(
            Item(
                session,
                ln.start,
                span[-1].end,
                " ".join(x.text for x in span),
                ln.names,
                scene_at[i] if scene_at else "",
            )
        )
    return out


@dataclass
class Store:
    policy: str
    budget: int  # words
    items: list[Item] = field(default_factory=list)
    recent: list[str] = field(default_factory=list)  # for `recent`
    payoff: dict[str, float] = field(default_factory=dict)  # name -> bits saved, last session

    @property
    def n_words(self) -> int:
        if self.policy == "recent":
            return len(self.recent)
        if self.policy.startswith("entity"):
            return sum(it.tagged_words for it in self.items)
        return sum(it.n_words for it in self.items)


def _fill(cands: Sequence[Item], order: Sequence[int], budget: int) -> list[Item]:
    kept, used = [], 0
    for i in order:
        if used + cands[i].n_words <= budget:
            kept.append(cands[i])
            used += cands[i].n_words
    return sorted(kept, key=lambda it: it.start)


def rebuild(
    store: Store,
    episodes: Sequence[Item],
    mentions: Sequence[Item],
    seen_words: Sequence[str],
    names: dict[str, set[int]],
) -> Store:
    """The dreaming pass: the store after one more session. `episodes` and `mentions` are the
    new session's items; `names` maps each recurring name to the sessions it came up in."""
    p, budget = store.policy, store.budget
    if p == "none":
        return store
    if p == "recent":
        return replace(store, recent=list(seen_words[-budget:]))
    if p in ("random", "surprise"):
        cands = [*store.items, *episodes]
        # random: a fixed draw per episode, so the store is a reservoir of all heard so far
        keys = [it.rand if p == "random" else it.surprise for it in cands]
        return replace(
            store, items=_fill(cands, [int(i) for i in np.argsort(-np.asarray(keys))], budget)
        )
    # entity / entity+payoff
    cands = [it for it in [*store.items, *mentions] if any(n in names for n in it.names)]
    score = {n: float(len(s)) for n, s in names.items()}
    if p == "entity+payoff":
        for n, v in store.payoff.items():
            if n in score:
                score[n] += 2.0 * np.sign(v)
    # the top names only, about one per 50 words, so each keeps more than its introduction
    ranked = sorted(score, key=lambda n: (-score[n], n))[: max(3, budget // 50)]
    # per name: its first mention, then its latest ones, newest first
    queues: dict[str, list[Item]] = {}
    taken: set[tuple[float, str]] = set()
    for n in ranked:
        mine = sorted((it for it in cands if n in it.names), key=lambda it: it.start)
        if mine:
            queues[n] = [mine[0], *reversed(mine[1:])]
    kept: list[Item] = []
    used = 0
    progress = True
    while progress:  # round robin over names, best first, until nothing more fits
        progress = False
        for n in ranked:
            q = queues.get(n, [])
            while q:
                it = q.pop(0)
                if (it.start, it.text) in taken:
                    continue
                if used + it.tagged_words <= budget:
                    kept.append(replace(it, key=n))
                    taken.add((it.start, it.text))
                    used += it.tagged_words
                    progress = True
                break
    return replace(store, items=sorted(kept, key=lambda it: it.start))


def render(store: Store) -> str:
    """The store as text for the next session. `entity` groups lines under the name they were
    kept for, each with its scene tag; the others list their lines in film order."""
    if store.policy == "recent":
        return " ".join(store.recent)
    if not store.items:
        return ""
    if not store.policy.startswith("entity"):
        return " ".join(it.text for it in store.items)
    groups: dict[str, list[Item]] = {}
    for it in store.items:
        groups.setdefault(it.key, []).append(it)
    parts = []
    for n, its in groups.items():
        out, last = [], None
        for it in its:  # a scene tag only where the place changes
            out.append(f"({it.scene}) {it.text}" if it.scene and it.scene != last else it.text)
            last = it.scene
        parts.append(f"{n}: {' '.join(out)}")
    return "\n".join(parts)
