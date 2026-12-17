"""Step 2 memory in the model: run the two-session carry-over test on the NFRD stories.

    uv run python scripts/carryover.py ../data

Writes DATA/runs/<time>-carryover/{scores.json, memories.json} and prints, per condition and
budget, how much the memory lowers surprisal of part B against no memory (bits per word), on
carried words and on the rest, with 95% bootstrap intervals over story x split.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from automat.bench.carryover import Reader, as_dicts, run_story

data = Path(sys.argv[1]).expanduser().resolve()
stories = [json.loads(x) for x in (data / "derived" / "stories.jsonl").read_text().splitlines()]
out = data / "runs" / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-carryover")
out.mkdir(parents=True)
reader = Reader()
scores, memories = [], {}
for s in stories:
    sc, mem = run_story(reader, s["id"], [ln["text"] for ln in s["lines"]])
    scores += sc
    memories.update(mem)
    print(s["id"], "done", flush=True)
(out / "scores.json").write_text(json.dumps(as_dicts(scores), indent=2))
(out / "memories.json").write_text(json.dumps(memories, indent=2))

rows = as_dicts(scores)
base = {(r["story"], r["split"]): r for r in rows if r["condition"] == "none"}
full = {(r["story"], r["split"]): r for r in rows if r["condition"] == "full"}
rng = np.random.default_rng(0)


def ci(x):
    x = np.asarray(x)
    boots = [rng.choice(x, len(x)).mean() for _ in range(2000)]
    return x.mean(), np.quantile(boots, 0.025), np.quantile(boots, 0.975)


print(f"{'condition':<10}{'budget':>7}{'carried gain':>26}{'other gain':>26}{'share of full':>15}")
by = {}
for r in rows:
    k = (r["story"], r["split"])
    full_gain = base[k]["bits_carried"] - full[k]["bits_carried"]
    # budget as a share of part A (none = 0, full = 1)
    by.setdefault((r["condition"], r["budget"] / max(1, full[k]["memory_words"])), []).append(
        (
            base[k]["bits_carried"] - r["bits_carried"],
            base[k]["bits_other"] - r["bits_other"],
            (base[k]["bits_carried"] - r["bits_carried"]) / full_gain if full_gain > 0 else np.nan,
        )
    )
table = {}
for (cond, frac), vals in by.items():
    table.setdefault((cond, round(frac, 1)), []).extend(vals)
for (cond, frac), vals in sorted(table.items(), key=lambda x: (x[0][1], x[0][0])):
    v = np.array(vals)
    c, o, sh = ci(v[:, 0]), ci(v[:, 1]), np.nanmean(v[:, 2])
    print(
        f"{cond:<10}{frac:>7.1f}   {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]"
        f"   {o[0]:+.3f} [{o[1]:+.3f}, {o[2]:+.3f}]   {sh:>10.2f}"
    )
print(out)
