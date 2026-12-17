"""Dreaming across films: the dreamer picks its memory setting from all the nights it has lived,
not just this film's.

    uv run python scripts/dream_lifelong.py CURVES_DIR [CURVES_DIR ...]

Reads each film's dream.json and dream_v2.json (scripts/film_dream.py, both grids) and pools their
settings. For each session, at each context size, three dreamers pick a setting by its mean
floor-subtracted saving on the nights they know, with the Duet for One gauge (recall nothing if
that setting's running mean is not positive):

- `this film`: the sessions of this film before tonight (as in film_dream.py);
- `other films first`: every session of the other films, then this film's earlier sessions (the
  robot watched the other films before this one);
- `in order`: the films in the order given, so the first film learns alone.

Compared with the latest lines and the best fixed setting in hindsight. Prints the table and the
settings picked most often.
"""

import sys
from collections import Counter
from json import loads
from pathlib import Path

import numpy as np

dirs = [Path(a).expanduser() for a in sys.argv[1:]]
films = {}
for d in dirs:
    o = loads((d / "dream.json").read_text())
    if (d / "dream_v2.json").exists():
        v2 = loads((d / "dream_v2.json").read_text())
        o["score"].update(v2["score"])
    films[d.name] = o
names = list(films)
settings = sorted(set.intersection(*(set(o["score"]) for o in films.values())))
HAND = "gap8 epi1.00 tau0.6 free"
boot = np.random.default_rng(1)


def gain(film: str, t: str, C: str, s: str) -> float:
    o = films[film]
    return o["score"][t][C][s] - o["floors"][C].get(s, 0.0)


def pick(known: list[tuple[str, str]], C: str) -> str:
    if not known:
        return HAND
    return max(settings, key=lambda t: np.mean([gain(f, t, C, s) for f, s in known]))


def ci(v: np.ndarray) -> str:
    bs = [boot.choice(v, len(v)).mean() for _ in range(2000)]
    return f"{v.mean():5.2f} [{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}]"


for C in ("300", "800", "2000"):
    res: dict[str, list[float]] = {"latest lines": [], "this film": [], "other films first": [],
                                   "in order": []}  # fmt: skip
    picked: Counter[str] = Counter()
    for fi, f in enumerate(names):
        o = films[f]
        ss = [str(s) for s in o["sessions"]]
        others = [(g, str(s)) for g in names if g != f for s in films[g]["sessions"]]
        earlier = [(g, str(s)) for g in names[:fi] for s in films[g]["sessions"]]
        for k, s in enumerate(ss):
            mine = [(f, x) for x in ss[:k]]
            res["latest lines"].append(o["recent"][C][s])
            for label, known in (("this film", mine), ("other films first", others + mine),
                                 ("in order", earlier + mine)):  # fmt: skip
                t = pick(known, C)
                gauge = np.mean([films[g]["score"][t][C][x] for g, x in known]) if known else 1
                res[label].append(o["score"][t][C][s] if gauge > 0 else 0.0)
                if label == "other films first":
                    picked[t] += 1
    fixed = {t: np.array([films[f]["score"][t][C][str(s)] for f in names
                          for s in films[f]["sessions"]]) for t in settings}  # fmt: skip
    best = max(fixed, key=lambda t: fixed[t].mean())
    print(f"\ncontext {C} tokens ({len(settings)} settings): bits saved per carried word")
    for k, v in res.items():
        print(f"  {k:22s} {ci(np.array(v))}")
    print(f"  {'best fixed':22s} {ci(fixed[best])}  ({best})")
    print("  most picked (other films first):", picked.most_common(3))
