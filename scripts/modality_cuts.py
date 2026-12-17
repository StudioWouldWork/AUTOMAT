"""Do picture, sound and dialogue cut a film into the same episodes, and which cut makes the best
memory?

    uv run python scripts/modality_cuts.py CURVES_DIR [--memory]

CURVES_DIR is an output of scripts/film_surprise.py. Writes CURVES_DIR/cuts.json (cut sets and
their pairwise agreement) and, with --memory, CURVES_DIR/memory.json (the carry-over test:
keep the subtitle words of the best episodes of the last WINDOW s, under a 10% word budget,
then read the next B_SECONDS of dialogue in a fresh context).
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from automat.bench.carryover import NOTE_PREFIX, STORY_PREFIX, Reader, carried_mask, summarize
from automat.bench.film import (
    Word,
    agreement,
    cuts,
    episodes,
    joint_cuts,
    union_cuts,
    vote_cuts,
    words_in,
    zscore,
)

# The streams. MiniCPM-o's duplex streams use `speak` (it was the measure whose EM-LLM cuts
# matched people on Pieman); kl is reported alongside.
STREAMS = {
    "video": "video_speak",
    "audio": "audio_speak",
    "omni": "omni_speak",
    "embed": "embed",
    "text": "text",
    "shot": "shot",
    "loud": "loud",
    "video_kl": "video_kl",
    "audio_kl": "audio_kl",
    "omni_kl": "omni_kl",
}
# One stream per modality, for joint / union / vote. The picture's stream is the frame embedding:
# MiniCPM-o watching silent video is near certain it should keep listening (0.02 bits of
# entropy on Tears of Steel), so its duplex readout barely moves with the picture.
SEPARATE = ("embed", "audio", "text")
WINDOW, B_SECONDS, STEP, BUDGET, SEEDS = 600, 180, 180, 0.1, 3

ap = argparse.ArgumentParser()
ap.add_argument("dir", type=Path)
ap.add_argument("--memory", action="store_true")
args = ap.parse_args()
d: Path = args.dir
z = np.load(d / "curves.npz")
grid = z["t"]
n = len(grid)
curve = {k: np.nan_to_num(z[v], nan=0.0) for k, v in STREAMS.items()}
cutsets = {k: cuts(c) for k, c in curve.items()}
sep = [curve[k] for k in SEPARATE]
cutsets["joint"] = joint_cuts(sep)
cutsets["union"] = union_cuts([cutsets[k] for k in SEPARATE])
cutsets["vote"] = vote_cuts([cutsets[k] for k in SEPARATE])
joint_curve = np.sum([zscore(c) for c in sep], axis=0)
curve["joint"] = curve["union"] = curve["vote"] = joint_curve

names = list(cutsets)
agree = {}
for i, a in enumerate(names):
    for b in names[i + 1 :]:
        f1, null, p = agreement(cutsets[a], cutsets[b], n)
        rho = float(spearmanr(curve[a], curve[b]).statistic)  # pyright: ignore
        agree[f"{a}|{b}"] = {"f1": f1, "null": null, "p": p, "rho": rho}
(d / "cuts.json").write_text(
    json.dumps(
        {"n": n, "cuts": {k: v.tolist() for k, v in cutsets.items()}, "agreement": agree}, indent=1
    )
)
print(f"{n} s; cuts per stream:", {k: len(v) for k, v in cutsets.items()})
print(f"{'pair':22s} {'F1':>5s} {'null':>5s} {'p':>6s} {'rho':>5s}")
for k, v in agree.items():
    a, b = k.split("|")
    if a in ("video", "audio", "omni", "embed", "text", "shot") and b in (
        "audio", "omni", "embed", "text", "shot", "loud", "joint",
    ):  # fmt: skip
        print(f"{k:22s} {v['f1']:5.2f} {v['null']:5.2f} {v['p']:6.3f} {v['rho']:5.2f}")

if not args.memory:
    raise SystemExit
words = [Word(w["text"], w["start"], w["end"]) for w in json.loads((d / "words.json").read_text())]
texts = [w.text for w in words]
reader = Reader()
scores, kept = [], {}
GROUPINGS = ["video", "audio", "omni", "embed", "text", "shot", "joint", "union", "vote"]
for s in range(WINDOW, n - B_SECONDS, STEP):
    lo, hi = s - WINDOW, s
    a_idx = words_in(words, grid, (lo, hi))
    b_idx = words_in(words, grid, (hi, hi + B_SECONDS))
    a_w, b_w = [texts[i] for i in a_idx], [texts[i] for i in b_idx]
    b_text = " ".join(b_w)
    carried = carried_mask(a_w, b_w)
    budget = max(10, int(round(BUDGET * len(a_w))))
    todo = [
        ("none", "", "-"),
        ("full", " ".join(a_w), "-"),
        ("recent", " ".join(a_w[-budget:]), "-"),
    ]
    even = list(range(lo, hi, 20))[1:]  # 20 s chunks, about as many as the streams' episodes
    groups = {g: cutsets[g] for g in GROUPINGS} | {"chunks": np.array(even)}
    rng = np.random.default_rng(s)
    for g, cset in groups.items():
        eps = episodes(cset, lo, hi)
        ep_words = [words_in(words, grid, e) for e in eps]
        own = curve.get(g, joint_curve)
        rankings = {"surprise": [float(own[a:b].mean()) for a, b in eps]}
        for seed in range(SEEDS):
            rankings[f"random{seed}"] = list(rng.random(len(eps)))
        for rank, score in rankings.items():
            chosen: list[int] = []
            for i in np.argsort(-np.asarray(score), kind="stable"):
                if ep_words[i] and len(chosen) + len(ep_words[i]) <= budget:
                    chosen += ep_words[i]
            chosen.sort()
            todo.append((g, " ".join(texts[i] for i in chosen), rank))
    for cond, memory, rank in todo:
        bits = reader.word_bits(NOTE_PREFIX + (memory or "(none)") + STORY_PREFIX, b_text)
        sc = summarize("film", float(s), budget, cond, memory, bits, carried)
        scores.append(asdict(sc) | {"rank": rank})
        kept[f"{s}|{cond}|{rank}"] = memory
    print(
        f"split {s} s: A {len(a_w)} words, B {len(b_w)}, carried {int(carried.sum())}", flush=True
    )
(d / "memory.json").write_text(json.dumps({"scores": scores, "memories": kept}, indent=1))

# bits saved per carried word versus no memory, mean over splits (95% bootstrap interval)
base = {sc["split"]: sc["bits_carried"] for sc in scores if sc["condition"] == "none"}
table: dict[tuple[str, str], list[float]] = {}
for sc in scores:
    rank = "random" if sc["rank"].startswith("random") else sc["rank"]
    table.setdefault((sc["condition"], rank), []).append(base[sc["split"]] - sc["bits_carried"])
splits = sorted(base)
boot = np.random.default_rng(0)
print(f"\n{'memory':10s} {'ranking':9s} {'saved':>6s}  95% CI   (bits per carried word)")
for (cond, rank), v in sorted(table.items(), key=lambda kv: -np.mean(kv[1])):
    if cond == "none":
        continue
    per = np.array(v).reshape(len(splits), -1).mean(axis=1)
    bs = [boot.choice(per, len(per)).mean() for _ in range(2000)]
    lo_, hi_ = np.percentile(bs, [2.5, 97.5])
    print(f"{cond:10s} {rank:9s} {per.mean():6.2f}  [{lo_:.2f}, {hi_:.2f}]")
