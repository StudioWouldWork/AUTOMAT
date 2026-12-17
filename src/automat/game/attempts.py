"""Attempts and splits: AUTOMAT plays the same stretch again and again, speedrun style.

Each attempt starts from the same save. With memory, the same agent (and its place map) plays
every attempt, keeping what it learned: predictors, episodes, skills, its own map, risks and
heal places. Without, each attempt is a fresh agent. Every attempt's split times are logged:
the step it first reached each milestone. Then, as LiveSplit does:

- segment times: steps from one milestone to the next;
- gold splits: the best time for each segment over the attempts so far;
- personal best: the fastest full attempt; sum of best: the golds added up, the run that the
  best segments from different attempts would make if they could be stitched together.

Memory against fresh is the test of `keeping_a_memory_never_hurts_on_average`: do the splits
fall with memory, and stay flat without? The gap between personal best and sum of best is the
part no single attempt has put together yet.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from automat.game.journey import JourneyConfig, journey, new_agent
from automat.game.maps import map_name


@dataclass
class AttemptsConfig:
    journey: JourneyConfig  # out is the root; each attempt writes to out/attemptNN
    attempts: int = 5
    memory: bool = True
    milestones: tuple[int, ...] = (12, 1)  # maps, in order: Route 1, then Viridian City


def splits(first_entry: dict[str, int], milestones: tuple[int, ...]) -> list[int | None]:
    """Step each milestone was first reached, in order; None from the first one missed."""
    out: list[int | None] = []
    for m in milestones:
        step = first_entry.get(str(m))
        if step is None or (out and (out[-1] is None or step < out[-1])):
            out.append(None)
        else:
            out.append(step)
    return out


def segments(split: list[int | None]) -> list[int | None]:
    """Steps from one milestone to the next (the first from the start)."""
    starts = [0, *split[:-1]]
    return [None if s is None or a is None else s - a for a, s in zip(starts, split, strict=True)]


def best(rows: list[list[int | None]]) -> list[int | None]:
    cols = list(zip(*rows, strict=True)) if rows else []
    return [min((v for v in col if v is not None), default=None) for col in cols]


def run_attempts(cfg: AttemptsConfig) -> dict[str, Any]:
    root = Path(cfg.journey.out)
    root.mkdir(parents=True, exist_ok=True)
    agent = new_agent(cfg.journey) if cfg.memory else None
    places = None
    if cfg.memory and cfg.journey.places:
        from automat.game.places import LatentPlaces

        places = LatentPlaces(
            cfg.journey.places,
            threshold=cfg.journey.place_threshold,
            blank_player=cfg.journey.blank_player,
        )
    table = []
    for n in range(cfg.attempts):
        jc = replace(cfg.journey, out=str(root / f"attempt{n:02d}"), seed=cfg.journey.seed + n)
        a = agent if cfg.memory else new_agent(jc)
        summary = journey(jc, agent=a, places=places)
        split = splits(summary["first_entry"], cfg.milestones)
        seg = segments(split)
        table.append(
            {
                "attempt": n,
                "splits": split,
                "segments": seg,
                "reached_goal_at_step": summary["reached_goal_at_step"],
                "steps": summary["steps"],
                "tiles_known": summary["tiles_known"],
                "faints": summary["faints"],
                "place_map_f1": summary.get("place_map", {}).get("f1"),
            }
        )
        golds = best([r["segments"] for r in table])
        finished = [r["splits"][-1] for r in table if r["splits"][-1] is not None]
        report = {
            "config": {**asdict(cfg), "journey": asdict(cfg.journey)},
            "milestones": [map_name(m) for m in cfg.milestones],
            "attempts": table,
            "gold_segments": golds,
            "sum_of_best": _sum(golds),
            "personal_best": min(finished) if finished else None,
        }
        (root / "splits.json").write_text(json.dumps(report, indent=1))
    return report


def splits_table(report: dict[str, Any]) -> str:
    names = report["milestones"]
    lines = ["attempt | " + " | ".join(names) + " | tiles | faints", "---" * (len(names) + 3)]
    for r in report["attempts"]:
        cells = ["-" if s is None else str(s) for s in r["splits"]]
        lines.append(
            f"{r['attempt']} | " + " | ".join(cells) + f" | {r['tiles_known']} | {r['faints']}"
        )
    lines.append(f"gold segments: {report['gold_segments']}")
    lines.append(f"sum of best: {report['sum_of_best']}  personal best: {report['personal_best']}")
    return "\n".join(lines)


def _sum(xs: list[int | None]) -> int | None:
    vals = [x for x in xs if x is not None]
    return sum(vals) if xs and len(vals) == len(xs) else None
