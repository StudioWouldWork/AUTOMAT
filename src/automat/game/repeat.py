"""Repeat test: play the same stretch again and again from one save state.

Three conditions, several seeds, each repeat restarting from the save:
  reset   fresh predictors and memory every repeat (no learning carried over)
  learn   predictors carried over, fading between repeats, no episodic recall
  memory  as learn, plus recall of kept episodes when surprise peaks
Online learning shows as surprise falling across repeats in learn and memory but not in reset;
memory should fall faster or sit lower, because recall undoes the fading.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from automat.game.agent import Agent, AgentConfig, StepRecord

CONDITIONS = ("reset", "learn", "memory")


@dataclass
class RepeatConfig:
    rom: str
    start_state: str
    out: str
    repeats: int = 5
    seeds: int = 3
    options: int = 200  # options per repeat
    between: float = 0.3  # how much of the predictors survives between repeats


def kind(slot: str) -> str:
    return "mon" if slot.startswith("mon:") else slot


def repeat_stats(records: list[StepRecord]) -> dict[str, Any]:
    by: dict[str, list[float]] = defaultdict(list)
    for r in records:
        for slot, bits in r.surprise.items():
            by[kind(slot)].append(bits)
    return {
        "steps": len(records),
        "places": len({r.map_id for r in records}),
        "tiles": len({(r.map_id, r.tile) for r in records}),
        "recalls": sum(len(r.recalled) for r in records),
        "surprise": {k: float(np.mean(v)) for k, v in sorted(by.items())},
        "surprise_all": float(np.mean([b for v in by.values() for b in v])) if by else 0.0,
    }


def run_repeats(cfg: RepeatConfig) -> Path:
    from automat.game.emulator import Game

    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    save = Path(cfg.start_state).read_bytes()
    game = Game(cfg.rom)
    results: list[dict[str, Any]] = []
    for cond in CONDITIONS:
        for seed in range(cfg.seeds):
            agent = None
            for rep in range(cfg.repeats):
                if agent is None or cond == "reset":
                    agent = Agent(AgentConfig(memory=cond == "memory"), seed=seed * 1000 + rep)
                else:
                    agent.forget(cfg.between)
                    agent.rng = np.random.default_rng(seed * 1000 + rep)
                game.load(save)
                start = game.state()
                records = agent.play(start, game.act, cfg.options)
                results.append(
                    {
                        "condition": cond,
                        "seed": seed,
                        "repeat": rep,
                        **repeat_stats(records),
                        **agent.summary(),
                    }
                )
    game.close()
    (out / "results.json").write_text(json.dumps(results, indent=1))
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    (out / "summary.md").write_text(summary_table(results))
    return out


def summary_table(results: list[dict[str, Any]]) -> str:
    reps = sorted({r["repeat"] for r in results})
    lines = ["Mean surprise per step (bits), averaged over seeds", ""]
    lines.append("| Condition | " + " | ".join(f"Repeat {r + 1}" for r in reps) + " |")
    lines.append("| --- |" + " --- |" * len(reps))
    for cond in CONDITIONS:
        row = []
        for r in reps:
            xs = [x["surprise_all"] for x in results if x["condition"] == cond and x["repeat"] == r]
            row.append(f"{np.mean(xs):.2f}" if xs else "")
        lines.append(f"| {cond} | " + " | ".join(row) + " |")
    lines += ["", "Tiles visited per repeat (exploration), averaged over seeds", ""]
    lines.append("| Condition | " + " | ".join(f"Repeat {r + 1}" for r in reps) + " |")
    lines.append("| --- |" + " --- |" * len(reps))
    for cond in CONDITIONS:
        row = []
        for r in reps:
            xs = [x["tiles"] for x in results if x["condition"] == cond and x["repeat"] == r]
            row.append(f"{np.mean(xs):.0f}" if xs else "")
        lines.append(f"| {cond} | " + " | ".join(row) + " |")
    lines.append("")
    last = [x for x in results if x["repeat"] == reps[-1]]
    for cond in CONDITIONS:
        xs = [x for x in last if x["condition"] == cond]
        if xs:
            skills = sorted({s for x in xs for s in x["skills"]})
            places = np.mean([x["places"] for x in xs])
            recalls = np.mean([x["recalls"] for x in xs])
            lines.append(
                f"- {cond}, last repeat: {places:.1f} places, {recalls:.0f} recalls, "
                f"skills: {', '.join(skills) or 'none'}"
            )
    return "\n".join(lines) + "\n"
