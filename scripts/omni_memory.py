"""Memory across modalities on the NFRD stories: audio versus transcript, per token and horizon.

    uv run python scripts/omni_memory.py ../data

Writes DATA/runs/<time>-omni-memory/scores.json and prints mean gains over story x split.
"""

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from automat.bench.carryover import carried_mask, words
from automat.bench.omni_memory import NEAR, OmniReader, OmniScore
from automat.surprise.audio import load_mono

BUDGET = 0.1
SR = 16000
data = Path(sys.argv[1]).expanduser().resolve()
stories = [json.loads(x) for x in (data / "derived" / "stories.jsonl").read_text().splitlines()]
out = data / "runs" / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-omni-memory")
out.mkdir(parents=True)
reader = OmniReader()
HEAD, TAIL = "Notes from an earlier session:", "\nThe story continues:"
scores = []
rng = np.random.default_rng(0)


def clip(x, a, b):
    return x[int(a * SR) : int(b * SR)].astype(np.float32)


for s in stories:
    x, _ = load_mono(Path(s["media"]), SR)
    lines = s["lines"]
    for split in (1 / 3, 1 / 2, 2 / 3):
        k = int(round(split * len(lines)))
        a_lines = lines[:k]
        a_w = words(" ".join(ln["text"] for ln in a_lines))
        b_w = words(" ".join(ln["text"] for ln in lines[k:]))[:600]
        b_text = " ".join(b_w)
        carried = carried_mask(a_w, b_w)
        near = carried & (np.arange(len(b_w)) < NEAR)
        far = carried & ~near
        dur = a_lines[-1]["t_end"] - a_lines[0]["t_start"]
        budget = BUDGET * dur
        recent, total = [], 0.0
        for ln in reversed(a_lines):
            recent.insert(0, ln)
            total += ln["t_end"] - ln["t_start"]
            if total >= budget:
                break
        order = rng.permutation(len(a_lines))
        rand, total = [], 0.0
        for i in order:
            rand.append(int(i))
            total += a_lines[i]["t_end"] - a_lines[i]["t_start"]
            if total >= budget:
                break
        rand = [a_lines[i] for i in sorted(rand)]

        def audio_of(ls, x=x):
            gap = np.zeros(int(0.3 * SR), dtype=np.float32)
            pieces = []
            for ln in ls:
                pieces += [clip(x, ln["t_start"], ln["t_end"]), gap]
            return np.concatenate(pieces[:-1])

        def secs(ls):
            return float(sum(ln["t_end"] - ln["t_start"] for ln in ls))

        conds = {
            "none": ([], 0.0),
            "text-recent": ([" ".join(ln["text"] for ln in recent)], secs(recent)),
            "audio-recent": ([audio_of(recent)], secs(recent)),
            "text-random": ([" ... ".join(ln["text"] for ln in rand)], secs(rand)),
            "audio-random": ([audio_of(rand)], secs(rand)),
            "text-full": ([" ".join(a_w)], dur),
            "audio-full": ([clip(x, a_lines[0]["t_start"], a_lines[-1]["t_end"])], dur),
        }
        bits, toks = {}, {}
        for name, (mem, _sec) in conds.items():
            parts = [HEAD, *(mem or ["(none)"]), TAIL]
            bits[name], toks[name] = reader.word_bits(parts, b_text)
        # plain next-token prediction at the audio memory's price: the latest words of A that
        # fit in as many tokens as the recent audio took
        target = toks["audio-recent"] - toks["none"]
        lo = 0
        for n in range(1, len(a_w) + 1):
            if len(reader.tok(" ".join(a_w[-n:]), add_special_tokens=False)["input_ids"]) > target:
                break
            lo = n
        eq = " ".join(a_w[-lo:])
        bits["text-equal-tokens"], toks["text-equal-tokens"] = reader.word_bits(
            [HEAD, eq, TAIL], b_text
        )
        conds["text-equal-tokens"] = ([eq], float("nan"))
        for name, (_, sec) in conds.items():
            d = bits["none"] - bits[name]
            scores.append(
                OmniScore(
                    s["id"],
                    split,
                    name,
                    sec,
                    toks[name] - toks["none"],
                    float(d[carried].mean()),
                    float(d[near].mean()) if near.any() else np.nan,
                    float(d[far].mean()) if far.any() else np.nan,
                    float(d[~carried].mean()),
                )
            )
        print(s["id"], round(split, 2), {c: toks[c] - toks["none"] for c in toks}, flush=True)

rows = [asdict(r) for r in scores]
(out / "scores.json").write_text(json.dumps(rows, indent=2))
names = list(dict.fromkeys(r["condition"] for r in rows))
print(
    f"{'memory':<18}{'tokens':>8}{'carried':>9}{'near':>8}{'far':>8}{'other':>8}{'per 100 tok':>12}"
)
for c in names:
    rs = [r for r in rows if r["condition"] == c]
    t = np.mean([r["tokens"] for r in rs])
    g = np.mean([r["gain_carried"] for r in rs])
    print(
        f"{c:<18}{t:>8.0f}{g:>9.3f}{np.nanmean([r['gain_near'] for r in rs]):>8.3f}"
        f"{np.nanmean([r['gain_far'] for r in rs]):>8.3f}"
        f"{np.mean([r['gain_other'] for r in rs]):>8.3f}{(100 * g / t if t else 0):>12.3f}"
    )
print(out)
