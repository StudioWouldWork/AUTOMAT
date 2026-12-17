"""Tables and figures for scripts/kv_evict.py runs.

    python scripts/kv_evict_report.py PPL_DIR PASSKEY_DIR DATA_DIR OUT_DIR MODEL_DIR

PPL_DIR and PASSKEY_DIR are kv_evict.py output folders (the two halves can run in parallel).
Writes OUT_DIR/summary.json and the figures, and prints the markdown tables used in
docs/kv_eviction.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
from transformers import AutoTokenizer

from automat.bench.kv_evict import POLICIES, long_range_repeats, near_boundary
from automat.data.stories import align_transcript, consensus_boundaries, read_michelmann_words

ppl_dir, pk_dir, data, out = (Path(a) for a in sys.argv[1:5])
model_dir = sys.argv[5]  # the checkpoint the runs used, for its tokenizer
out.mkdir(parents=True, exist_ok=True)
tok = AutoTokenizer.from_pretrained(model_dir)
rng = np.random.default_rng(0)
summary: dict[str, object] = {}

ppl = json.loads((ppl_dir / "results.json").read_text())
docs = sorted({r["doc"] for r in ppl})
budgets = sorted({r["budget"] for r in ppl if r["budget"]})
CHUNK = 32


def load(doc: str, policy: str, budget: int | None) -> dict[str, np.ndarray]:
    return dict(np.load(ppl_dir / f"tokens_{doc}_{policy}_{budget}.npz"))


def boot_ci(x: np.ndarray, n: int = 5000) -> tuple[float, float]:
    """95% bootstrap CI of the mean over documents."""
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# 1. Perplexity after the cache first fills, and bits on long-range repeats.
rows = []
for b in budgets:
    for doc in docs:
        full = load(doc, "full", None)
        ids = full["ids"]
        pieces = [tok.decode([int(t)]) for t in ids]
        after = np.arange(len(ids)) >= b + CHUNK  # before this every policy holds everything
        rep = long_range_repeats(ids, pieces, min_gap=b) & after
        for p in POLICIES:
            r = load(doc, p, b)
            rows.append(
                {
                    "doc": doc,
                    "budget": b,
                    "policy": p,
                    "bits": float(np.nanmean(r["bits"][after])),
                    "full_bits": float(np.nanmean(full["bits"][after])),
                    "rep_bits": float(np.nanmean(r["bits"][rep])),
                    "rep_full": float(np.nanmean(full["bits"][rep])),
                    "n_rep": int(rep.sum()),
                }
            )
summary["per_doc"] = rows

lines = [
    "| Budget | Policy | Bits/token | vs recent (CI) | Docs better "
    "| Long-range repeats | vs recent (CI) |"
]
lines.append("| --- | --- | --- | --- | --- | --- | --- |")
table = []
for b in budgets:
    full_bits = np.mean(
        [r["full_bits"] for r in rows if r["budget"] == b and r["policy"] == "recent"]
    )
    full_rep = np.mean(
        [r["rep_full"] for r in rows if r["budget"] == b and r["policy"] == "recent"]
    )
    lines.append(f"| {b} | full cache | {full_bits:.3f} | | | {full_rep:.3f} | |")
    base = {r["doc"]: r for r in rows if r["budget"] == b and r["policy"] == "recent"}
    for p in POLICIES:
        mine = [r for r in rows if r["budget"] == b and r["policy"] == p]
        d = np.array([r["bits"] - base[r["doc"]]["bits"] for r in mine])
        dr = np.array([r["rep_bits"] - base[r["doc"]]["rep_bits"] for r in mine])
        bits = np.mean([r["bits"] for r in mine])
        rb = np.mean([r["rep_bits"] for r in mine])
        if p == "recent":
            lines.append(f"| {b} | {p} | {bits:.3f} | | | {rb:.3f} | |")
        else:
            lo, hi = boot_ci(d)
            lo2, hi2 = boot_ci(dr)
            lines.append(
                f"| {b} | {p} | {bits:.3f} | {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | "
                f"{int((d < 0).sum())}/{len(d)} | {rb:.3f} | "
                f"{dr.mean():+.3f} [{lo2:+.3f}, {hi2:+.3f}] |"
            )
        table.append(
            {"budget": b, "policy": p, "bits": bits, "rep_bits": rb, "d_vs_recent": float(d.mean())}
        )
summary["ppl_table"] = table
print("\n".join(lines))
print()

# Share of the gap to the full cache that each policy closes.
gap_lines = ["| Budget | " + " | ".join(p for p in POLICIES if p != "recent") + " |"]
gap_lines.append("| --- |" + " --- |" * (len(POLICIES) - 1))
for b in budgets:
    rec = np.mean([r["bits"] for r in rows if r["budget"] == b and r["policy"] == "recent"])
    full_bits = np.mean(
        [r["full_bits"] for r in rows if r["budget"] == b and r["policy"] == "recent"]
    )
    cells = []
    for p in POLICIES:
        if p == "recent":
            continue
        x = np.mean([r["bits"] for r in rows if r["budget"] == b and r["policy"] == p])
        cells.append(f"{(rec - x) / (rec - full_bits):.0%}")
    gap_lines.append(f"| {b} | " + " | ".join(cells) + " |")
print("Share of the recent-window gap to the full cache closed:")
print("\n".join(gap_lines))
print()

# 2. Passkey.
pk = json.loads((pk_dir / "results.json").read_text())
pk_lines = ["| Budget | Policy | All 4 digits right | Digits right | Answer bits |"]
pk_lines.append("| --- | --- | --- | --- | --- |")
pk_table = []
for b in [None] + budgets:
    for p in ["full"] if b is None else POLICIES:
        rs = [r for r in pk if r["budget"] == b and r["policy"] == p]
        if not rs:
            continue
        a = np.mean([r["all_digits_right"] for r in rs])
        dg = np.mean([r["digits_right"] for r in rs])
        ab = np.mean([r["answer_bits"] for r in rs])
        pk_lines.append(f"| {b or 'full'} | {p} | {a:.0%} ({len(rs)}) | {dg:.0%} | {ab:.1f} |")
        pk_table.append(
            {"budget": b, "policy": p, "all": a, "digits": dg, "bits": ab, "n": len(rs)}
        )
summary["passkey"] = pk_table
print("\n".join(pk_lines))
print()

# 3. Pieman: do the tokens a policy holds on to sit at event boundaries?
seg = data / "nfrd" / "segmentation"
timed = read_michelmann_words(seg / "rep_results.csv")
transcript = (data / "nfrd" / "story_transcript" / "pieman_transcript.txt").read_text(
    encoding="utf-8", errors="ignore"
)
text = " ".join(transcript.split())
words = align_transcript(text, timed)
presses = sio.loadmat(str(seg / "alldata_run2.mat"))["alldata_run2"]
bounds = consensus_boundaries(presses)
enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
# word start offsets in `text` (align_transcript keeps whitespace words in order)
starts, pos = [], 0
for w in text.split(" "):
    starts.append(pos)
    pos += len(w) + 1
starts_a = np.array(starts)
word_t = np.array([w.t_start for w in words], dtype=float)
tok_word = np.clip(
    np.searchsorted(starts_a, [max(a, 0) for a, _ in enc["offset_mapping"]], side="right") - 1,
    0,
    len(words) - 1,
)
full = load("pieman", "full", None)
n = len(full["ids"])
tok_t = word_t[tok_word[:n]]
ok = np.isfinite(tok_t)
speech = (timed[0].t_start, timed[-1].t_end)
WITHIN = 3.0


def boundary_effect(
    value: np.ndarray, mask: np.ndarray, n_shift: int = 2000
) -> tuple[float, float]:
    """Mean value near boundaries minus elsewhere, and a circular-shift p-value (one-sided)."""
    near = near_boundary(tok_t, bounds, WITHIN)
    m = mask & ok

    def eff(nb: np.ndarray) -> float:
        return float(value[m & nb].mean() - value[m & ~nb].mean())

    real = eff(near)
    span = speech[1] - speech[0]
    null = []
    for _ in range(n_shift):
        s = rng.uniform(10.0, span - 10.0)
        sb = (bounds - speech[0] + s) % span + speech[0]
        null.append(eff(near_boundary(tok_t, sb, WITHIN)))
    return real, float((np.array(null) >= real).mean())


bnd_lines = ["| Measure | Budget | Near boundary minus elsewhere | p (circular shift) |"]
bnd_lines.append("| --- | --- | --- | --- |")
bnd = []
surp = full["bits"].copy()
surp[0] = np.nan
e, pv = boundary_effect(np.nan_to_num(surp), np.isfinite(surp))
bnd_lines.append(f"| surprise as read (bits) | full | {e:+.2f} | {pv:.3f} |")
bnd.append({"measure": "surprise", "budget": None, "effect": e, "p": pv})
for b in budgets:
    for p in POLICIES:
        r = load("pieman", p, b)
        old = np.arange(n) < n - b  # tokens that had a chance to be evicted
        life = r["lifetime"] / np.maximum(
            n - np.arange(n), 1
        )  # share of its remaining story it stayed
        e, pv = boundary_effect(life, old)
        bnd_lines.append(
            f"| {p}: share of the rest of the story kept | {b} | {e:+.3f} | {pv:.3f} |"
        )
        bnd.append({"measure": p, "budget": b, "effect": e, "p": pv})
summary["pieman_boundaries"] = bnd
summary["pieman_n_boundaries"] = len(bounds)
print(f"Pieman: {len(bounds)} consensus boundaries, {n} tokens, within {WITHIN} s")
print("\n".join(bnd_lines))

(out / "summary.json").write_text(json.dumps(summary, indent=1))

# Figure: bits per token against budget, one line per policy.
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for p in POLICIES:
    ys = [
        np.mean([r["bits"] for r in rows if r["budget"] == b and r["policy"] == p]) for b in budgets
    ]
    yr = [
        np.mean([r["rep_bits"] for r in rows if r["budget"] == b and r["policy"] == p])
        for b in budgets
    ]
    axes[0].plot(budgets, ys, marker="o", label=p)
    axes[1].plot(budgets, yr, marker="o", label=p)
for ax, key, title in [
    (axes[0], "full_bits", "All tokens"),
    (axes[1], "rep_full", "Long-range repeats"),
]:
    fb = [
        np.mean([r[key] for r in rows if r["budget"] == b and r["policy"] == "recent"])
        for b in budgets
    ]
    ax.plot(budgets, fb, "k--", label="full cache")
    ax.set_xscale("log", base=2)
    ax.set_xticks(budgets, [str(b) for b in budgets])
    ax.set_xlabel("cache budget (token slots per layer)")
    ax.set_ylabel("bits per token")
    ax.set_title(title)
axes[0].legend()
fig.suptitle("Qwen3-0.6B, 8 texts of up to 2048 tokens: lower is better")
fig.tight_layout()
fig.savefig(out / "kv_eviction_bits.png", dpi=150)
print("wrote", out)
