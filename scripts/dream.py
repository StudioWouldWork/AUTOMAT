"""Dreaming: measure what each kept episode was worth, learn what predicts it, test the rule.

    uv run python scripts/dream.py ../data

For every story x split, each EM-LLM episode of part A is tried alone as memory, and its value is
the surprisal it saves on part B's carried words, per word kept. Then, leaving one story out at a
time, a linear rule on episode features (z-scored within each split) is fitted on the other
stories, and used to choose memory for the held-out story under the 10% budget. That choice is
scored like the other conditions in scripts/carryover.py, against random and EM-LLM's surprise
choice on the same episodes.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from automat.bench.carryover import (
    FEATURES,
    NOTE_PREFIX,
    STORY_PREFIX,
    Reader,
    carried_mask,
    episode_features,
    episode_values,
    episodes_emllm,
    pick,
    render,
    words,
)

BUDGET = 0.1
data = Path(sys.argv[1]).expanduser().resolve()
stories = [json.loads(x) for x in (data / "derived" / "stories.jsonl").read_text().splitlines()]
out = data / "runs" / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-dream")
out.mkdir(parents=True)
reader = Reader()
cases = []
for s in stories:
    sents = [ln["text"] for ln in s["lines"]]
    for split in (1 / 3, 1 / 2, 2 / 3):
        k = int(round(split * len(sents)))
        a_text = " ".join(sents[:k])
        a_w = words(a_text)
        b_w = words(" ".join(sents[k:]))[:600]
        b_text = " ".join(b_w)
        carried = carried_mask(a_w, b_w)
        a_bits = reader.word_bits("", a_text)
        a_bits[0] = np.nan
        eps = episodes_emllm(a_bits)
        feats = episode_features(a_w, a_bits, eps)
        vals = episode_values(reader, a_w, eps, b_text, carried)
        cases.append(
            dict(
                story=s["id"],
                split=split,
                a_w=a_w,
                b_text=b_text,
                carried=carried,
                eps=eps,
                feats=feats,
                vals=vals,
            )
        )
        print(s["id"], round(split, 2), len(eps), "episodes", flush=True)


def z(x):
    sd = x.std(0)
    return (x - x.mean(0)) / np.where(sd > 0, sd, 1)


print("feature vs episode value (Spearman, mean over splits):")
for j, f in enumerate(FEATURES):
    r = [spearmanr(c["feats"][:, j], c["vals"]).statistic for c in cases]
    print(f"  {f:<10} {np.mean(r):+.3f}  (positive in {sum(x > 0 for x in r)}/{len(r)} splits)")


def gain(c, spans):
    mem = render(c["a_w"], spans)
    base = reader.word_bits(NOTE_PREFIX + "(none)" + STORY_PREFIX, c["b_text"])
    bits = reader.word_bits(NOTE_PREFIX + mem + STORY_PREFIX, c["b_text"])
    return float(base[c["carried"]].mean() - bits[c["carried"]].mean())


rows = []
rng = np.random.default_rng(0)
for held in sorted({c["story"] for c in cases}):
    train = [c for c in cases if c["story"] != held]
    x = np.vstack([z(c["feats"]) for c in train])
    y = np.concatenate([z(c["vals"][:, None])[:, 0] for c in train])
    w = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]
    for c in [c for c in cases if c["story"] == held]:
        budget = max(10, int(round(BUDGET * len(c["a_w"]))))
        pred = np.column_stack([np.ones(len(c["eps"])), z(c["feats"])]) @ w
        row = dict(
            story=held, split=c["split"], weights=dict(zip(FEATURES, w[1:].tolist(), strict=True))
        )
        row["dream"] = gain(c, pick(c["eps"], pred, budget))
        row["oracle"] = gain(c, pick(c["eps"], c["vals"], budget))
        row["emllm"] = gain(c, pick(c["eps"], c["feats"][:, 0], budget))
        row["random"] = float(
            np.mean([gain(c, pick(c["eps"], rng.random(len(c["eps"])), budget)) for _ in range(3)])
        )
        rows.append(row)
        print(
            held,
            round(c["split"], 2),
            {k: round(v, 3) for k, v in row.items() if isinstance(v, float) and k != "split"},
            flush=True,
        )

(out / "dream.json").write_text(json.dumps(rows, indent=2))
for k in ("oracle", "dream", "emllm", "random"):
    v = np.array([r[k] for r in rows])
    print(f"{k:<7} carried gain {v.mean():+.3f} bits/word")
d = np.array([r["dream"] - r["random"] for r in rows])
boots = [rng.choice(d, len(d)).mean() for _ in range(4000)]
print(
    f"dream - random {d.mean():+.3f} "
    f"[{np.quantile(boots, 0.025):+.3f}, {np.quantile(boots, 0.975):+.3f}]"
)
print(out)
