"""Memory as the model's own cached state versus the same words read again, on the NFRD stories.

    uv run python scripts/kv_memory.py ../data

Same two-session test as scripts/carryover.py (Qwen3-8B, 10% budget). Each choice of spans is
kept two ways: as text re-read in a fresh context, and as the key/value cache the model built
for those tokens while reading all of part A (EM-LLM's way of keeping an episode).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from automat.bench.carryover import (
    NOTE_PREFIX,
    STORY_PREFIX,
    Reader,
    carried_mask,
    episodes_emllm,
    kept_token_bits,
    pick,
    render,
    words,
)

data = Path(sys.argv[1]).expanduser().resolve()
stories = [json.loads(x) for x in (data / "derived" / "stories.jsonl").read_text().splitlines()]
out = data / "runs" / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-kv-memory")
out.mkdir(parents=True)
reader = Reader()
rng = np.random.default_rng(0)
rows = []
for s in stories:
    sents = [ln["text"] for ln in s["lines"]]
    for split in (1 / 3, 1 / 2, 2 / 3):
        k = int(round(split * len(sents)))
        a_text = " ".join(sents[:k])
        a_w = words(a_text)
        a_text = " ".join(a_w)
        b_w = words(" ".join(sents[k:]))[:600]
        b_text = " ".join(b_w)
        carried = carried_mask(a_w, b_w)
        a_bits = reader.word_bits("", a_text)
        a_bits[0] = np.nan
        eps = episodes_emllm(a_bits)
        budget = max(10, int(round(0.1 * len(a_w))))
        choices = {
            "recent": [(len(a_w) - budget, len(a_w))],
            "emllm": pick(eps, [float(np.nanmean(a_bits[a:b])) for a, b in eps], budget),
            "random": pick(eps, list(rng.random(len(eps))), budget),
            "all": [(0, len(a_w))],
        }
        none = reader.word_bits(NOTE_PREFIX + "(none)" + STORY_PREFIX, b_text)
        row = {"story": s["id"], "split": split}
        for name, spans in choices.items():
            text = reader.word_bits(NOTE_PREFIX + render(a_w, spans) + STORY_PREFIX, b_text)
            kv = kept_token_bits(reader, a_text, spans, b_text)
            row[f"{name}-text"] = float((none - text)[carried].mean())
            row[f"{name}-state"] = float((none - kv)[carried].mean())
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
(out / "kv.json").write_text(json.dumps(rows, indent=2))
for name in ("recent", "emllm", "random", "all"):
    t = np.array([r[f"{name}-text"] for r in rows])
    v = np.array([r[f"{name}-state"] for r in rows])
    d = v - t
    boots = [rng.choice(d, len(d)).mean() for _ in range(4000)]
    print(
        f"{name:<7} text {t.mean():+.3f}  state {v.mean():+.3f}  state-text {d.mean():+.3f} "
        f"[{np.quantile(boots, 0.025):+.3f}, {np.quantile(boots, 0.975):+.3f}]"
    )
print(out)
