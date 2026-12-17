"""Run conversations, write them to a run folder, and draw the surprise curves.

A run folder holds one subfolder per conversation (`turns.jsonl`, `transcript.md`,
`verdict.json`, `surprise.png`) and a `sweep.csv` with one verdict per row.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from automat.dialogue.analysis import Verdict, analyse, similarity
from automat.dialogue.loop import Agent, Setup, Turn, run_dialogue


@dataclass
class Plan:
    model_a: str = "Qwen/Qwen3-1.7B"
    model_b: str = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    turns: int = 60
    temperatures: Sequence[float] = (0.7,)
    flip_after: Sequence[int] = (0,)
    seeds: Sequence[int] = (0,)
    max_new_tokens: int = 96
    quantize: str = "none"
    dtype: str = "bfloat16"
    device: str = "cuda"
    setup: Setup = field(default_factory=Setup)


def slug(model_id: str) -> str:
    return model_id.split("/")[-1].lower().replace(".", "")


def write_conversation(
    folder: Path, transcript: list[Turn], names: dict[str, str], meta: dict[str, Any]
) -> Verdict:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "turns.jsonl").open("w", encoding="utf-8") as f:
        for t in transcript:
            f.write(json.dumps(t.to_json()) + "\n")
    verdict = analyse(transcript)
    (folder / "verdict.json").write_text(
        json.dumps({"meta": meta, "verdict": verdict.to_json()}, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    lines = [f"# {names['A']} and {names['B']}", "", f"Regime: **{verdict.regime}**. "
             f"{verdict.meaning}", ""]  # fmt: skip
    for t in transcript:
        flag = " (flip)" if t.flipped else ""
        lines.append(
            f"**{t.index} {names[t.speaker]}**{flag} · heard at {t.mean_bits:.2f} bits/token"
        )
        lines += [t.text, ""]
    (folder / "transcript.md").write_text("\n".join(lines), encoding="utf-8")
    plot(folder / "surprise.png", transcript, names, verdict)
    return verdict


def plot(path: Path, transcript: list[Turn], names: dict[str, str], verdict: Verdict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, height_ratios=[3, 2])
    for who, color in (("A", "#1f6feb"), ("B", "#d1242f")):
        listener = "B" if who == "A" else "A"
        xs = [t.index for t in transcript if t.speaker == who]
        ys = [t.mean_bits for t in transcript if t.speaker == who]
        ax.plot(xs, ys, "o-", ms=3, color=color, label=f"{names[listener]} hearing {names[who]}")
    for t in transcript:
        if t.flipped:
            ax.axvline(t.index, color="#888", lw=0.8, ls=":")
    ax.set_ylabel("surprise (bits/token)")
    ax.set_title(f"{verdict.regime}: {verdict.meaning}", fontsize=9, loc="left")
    ax.legend(fontsize=8, frameon=False)
    texts = [t.text for t in transcript]
    rep = [
        max((similarity(texts[i], texts[j]) for j in range(max(0, i - 8), i)), default=0.0)
        for i in range(len(texts))
    ]
    bx.plot(range(len(rep)), rep, color="#444", lw=1.2)
    bx.set_ylim(0, 1.02)
    bx.set_ylabel("closest recent line")
    bx.set_xlabel("turn")
    for a in (ax, bx):
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_plan(plan: Plan, out: Path, agents: Mapping[str, Agent] | None = None) -> Path:
    """Run every (temperature, flip, seed) combination. `agents` overrides model loading (tests)."""
    from automat.dialogue.hf import HFChatAgent, seed_everything

    stamp = time.strftime("%Y%m%d-%H%M%S")
    root = out / f"{stamp}-{slug(plan.model_a)}-x-{slug(plan.model_b)}"
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for temp, flip, seed in itertools.product(plan.temperatures, plan.flip_after, plan.seeds):
        if agents is None:
            a: Agent = HFChatAgent(
                plan.model_a, temperature=temp, max_new_tokens=plan.max_new_tokens,
                quantize=plan.quantize, dtype=plan.dtype, device=plan.device,  # type: ignore[arg-type]
            )  # fmt: skip
            b: Agent = HFChatAgent(
                plan.model_b, temperature=temp, max_new_tokens=plan.max_new_tokens,
                quantize=plan.quantize, dtype=plan.dtype, device=plan.device,  # type: ignore[arg-type]
            )  # fmt: skip
        else:
            a, b = agents["A"], agents["B"]
        seed_everything(seed)
        setup = Setup(**{**plan.setup.__dict__, "flip_after": flip})
        name = f"t{temp:g}-flip{flip}-seed{seed}"
        print(f"\n== {name}", flush=True)

        def show(t: Turn) -> None:
            first = t.text.replace("\n", " ")[:90]
            print(f"  {t.index:>3} {t.speaker} {t.mean_bits:5.2f} bits  {first}", flush=True)

        transcript = run_dialogue(a, b, plan.turns, setup, on_turn=show)
        names = {"A": f"A ({a.name})", "B": f"B ({b.name})"}
        meta = {"temperature": temp, "flip_after": flip, "seed": seed, "a": a.name, "b": b.name}
        v = write_conversation(root / name, transcript, names, meta)
        print(f"  -> {v.regime} (froze at {v.froze_at}, period {v.period})", flush=True)
        rows.append(
            {
                "run": name, **meta, "regime": v.regime, "froze_at": v.froze_at,
                "period": v.period, "repetition_tail": round(v.repetition_tail, 3),
                "surprise_head": round(v.surprise_head, 3),
                "surprise_tail": round(v.surprise_tail, 3),
                "gain_g": None if v.gain is None else round(v.gain.g, 3),
                "fixed_point": None if v.gain is None or math.isinf(v.gain.fixed_point)
                else round(v.gain.fixed_point, 3),
                "flips": v.flips, "flips_that_unstuck": v.flips_that_unstuck,
            }
        )  # fmt: skip
    with (root / "sweep.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return root
