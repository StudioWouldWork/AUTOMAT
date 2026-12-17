"""Is a kept frame worth its tokens? The film carry-over test with pictures in the memory.

    uv run python scripts/film_memory_frames.py CURVES_DIR [--grouping joint]

Same splits as scripts/modality_cuts.py (keep from the last WINDOW s, then read the next
B_SECONDS of dialogue), but MiniCPM-o's language model reads, so a memory can hold video frames
(64 tokens each). The episodes come from one grouping's cuts (CURVES_DIR/cuts.json), chosen in a
random order under a 10% word budget, the same choice for every condition of a split:

- `words`: the chosen episodes' subtitle words;
- `words+frames`: the same, each episode's words after its middle frame;
- `frames`: the middle frames alone;
- `storyboard`: the middle frame of every episode in the window, no words;
- `words@cost`: random episodes' words up to the token count of `words+frames` (plain text at
  the price of the pictures).

Writes CURVES_DIR/frames_memory.json and prints bits saved per carried word and per 100 memory
tokens, against no memory.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from automat.bench.carryover import carried_mask
from automat.bench.film import Word, episodes, words_in
from automat.bench.omni_memory import NEAR, OmniReader
from automat.surprise.minicpm import video_frames

WINDOW, B_SECONDS, STEP, BUDGET = 600, 180, 180, 0.1
HEAD, TAIL = "Notes from an earlier session:", "\nThe story continues:"

ap = argparse.ArgumentParser()
ap.add_argument("dir", type=Path)
ap.add_argument("--grouping", default="joint")
args = ap.parse_args()
d: Path = args.dir
grid = np.load(d / "curves.npz")["t"]
n = len(grid)
cset = np.array(json.loads((d / "cuts.json").read_text())["cuts"][args.grouping])
words = [Word(w["text"], w["start"], w["end"]) for w in json.loads((d / "words.json").read_text())]
texts = [w.text for w in words]
video = next(d.glob("clip.*[!v]"))  # clip.mp4 / clip.mov, not clip.wav
splits = list(range(WINDOW, n - B_SECONDS, STEP))

# the middle frame of every episode in any window
all_eps = sorted({e for s in splits for e in episodes(cset, s - WINDOW, s)})
mids = sorted({(grid[a] + grid[b - 1]) / 2 for a, b in all_eps})
frame_at = dict(zip(mids, video_frames(video, mids), strict=True))


def mid(e: tuple[int, int]) -> object:
    return frame_at[(grid[e[0]] + grid[e[1] - 1]) / 2]


reader = OmniReader()
rows = []
for s in splits:
    lo, hi = s - WINDOW, s
    a_idx = words_in(words, grid, (lo, hi))
    b_idx = words_in(words, grid, (hi, hi + B_SECONDS))
    a_w, b_w = [texts[i] for i in a_idx], [texts[i] for i in b_idx]
    b_text = " ".join(b_w)
    carried = carried_mask(a_w, b_w)
    near = np.arange(len(b_w)) < NEAR
    budget = max(10, int(round(BUDGET * len(a_w))))
    eps = episodes(cset, lo, hi)
    ep_words = [words_in(words, grid, e) for e in eps]
    order = np.random.default_rng(s).permutation(len(eps))
    chosen: list[int] = []
    used = 0
    for i in order:
        if ep_words[i] and used + len(ep_words[i]) <= budget:
            chosen.append(int(i))
            used += len(ep_words[i])
    chosen.sort()

    def say(idx: list[int]) -> str:
        return " ".join(texts[j] for j in idx)

    conds: dict[str, list] = {
        "none": [],
        "words": [say([j for i in chosen for j in ep_words[i]])],
        "words+frames": [x for i in chosen for x in (mid(eps[i]), say(ep_words[i]))],
        "frames": [mid(eps[i]) for i in chosen],
        "storyboard": [mid(e) for e in eps],
    }
    res = {}
    for c, parts in conds.items():
        res[c] = reader.word_bits([HEAD, *parts, TAIL], b_text)
    # plain text at the cost of words+frames: random episodes' words until the tokens match
    target = res["words+frames"][1]
    extra: list[int] = []
    for i in order:
        trial = sorted(extra + [int(i)])
        bits, tokens = reader.word_bits(
            [HEAD, say([j for k in trial for j in ep_words[k]]), TAIL], b_text
        )
        if tokens > target:
            break
        extra, res["words@cost"] = trial, (bits, tokens)
    base_bits, base_tok = res["none"]
    ok = np.isfinite(base_bits)
    for c, (bits, tokens) in res.items():
        gain = base_bits - bits
        rows.append(
            {
                "split": s,
                "condition": c,
                "tokens": tokens - base_tok,
                "gain_carried": float(gain[ok & carried].mean()),
                "gain_near": float(gain[ok & carried & near].mean()),
                "gain_far": float(gain[ok & carried & ~near].mean()),
                "gain_other": float(gain[ok & ~carried].mean()),
            }
        )
    print(f"split {s}: {len(chosen)}/{len(eps)} episodes, carried {int(carried.sum())}", flush=True)
(d / f"frames_memory.{args.grouping}.json").write_text(json.dumps(rows, indent=1))

print(
    f"\n{'memory':13s} {'tokens':>6s} {'carried':>7s} {'near':>6s} {'far':>6s}"
    f" {'other':>6s} {'/100tok':>7s}"
)
for c in ["words", "words+frames", "frames", "storyboard", "words@cost"]:
    r = [x for x in rows if x["condition"] == c]
    if not r:
        continue
    tok = np.mean([x["tokens"] for x in r])
    g = {
        k: np.mean([x[k] for x in r])
        for k in ("gain_carried", "gain_near", "gain_far", "gain_other")
    }
    print(
        f"{c:13s} {tok:6.0f} {g['gain_carried']:7.2f} {g['gain_near']:6.2f} {g['gain_far']:6.2f}"
        f" {g['gain_other']:6.2f} {100 * g['gain_carried'] / max(tok, 1):7.2f}"
    )
