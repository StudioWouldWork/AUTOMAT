"""One mind, many bodies: the first-principles learner on every core at once.

The learner is one serial loop, so by itself it uses one core. Here `bodies` copies of the game
run in their own processes, each with a replica of the same memory. Every `sync_every` steps each
body hands in the counts it added since the last exchange and takes in everyone else's. Counts
are sufficient statistics, so adding them is exact: after an exchange every body holds the same
memory, the one a single learner would have after all of their experience (the shared ledger,
UNIFIED section 43). Screens are content hashes, so the bodies share one map; a body is drawn
to what no body has tried yet, which spreads them out. There is no randomness anywhere: bodies
differ only in the order they break ties in. The partner, if any, talks to body 0 on the GPU.

The run ends when any body earns a badge or reaches the Hall of Fame.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from automat.game.first import FirstConfig, first_journey


def _body(k: int, cfg: FirstConfig, conn: Any) -> None:
    def exchange(agent: Any, progress: dict[str, Any]) -> bool:
        conn.send(
            (
                "delta",
                {"cells": agent.pred.take_delta(), "places": agent.places.take_delta()},
                progress,
            )
        )
        msg = conn.recv()
        if msg[0] == "stop":
            return True
        for d in msg[1]:
            agent.pred.absorb(d["cells"])
            agent.places.absorb(d["places"])
        return False

    try:
        s = first_journey(cfg, body=k, exchange=exchange)
        conn.send(("done", None, s))
    except Exception as e:  # report and leave; the hive goes on without this body
        conn.send(("error", None, {"error": repr(e)}))


def hive(cfg: FirstConfig, bodies: int) -> dict[str, Any]:
    import multiprocessing as mp

    ctx = mp.get_context("fork")
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    pipes, procs = [], []
    for k in range(bodies):
        here, there = ctx.Pipe()
        bcfg = replace(cfg, out=str(out / f"body{k}"), partner=cfg.partner if k == 0 else "")
        # not a daemon: a body may start its own child (the partner, on the GPU)
        p = ctx.Process(target=_body, args=(k, bcfg, there), daemon=False)
        p.start()
        pipes.append(here)
        procs.append(p)
    t0 = time.time()
    alive = set(range(bodies))
    last: dict[int, dict[str, Any]] = {}
    finals: dict[int, dict[str, Any]] = {}
    rounds, done_by = 0, None
    merge_secs: list[float] = []
    while alive:
        deltas: dict[int, Any] = {}
        for k in sorted(alive):
            kind, delta, prog = pipes[k].recv()
            if kind == "delta":
                deltas[k], last[k] = delta, prog
            else:
                finals[k] = prog
                if kind == "done" and prog.get("ended_by") in ("badge", "hall_of_fame"):
                    done_by = (k, prog["ended_by"])
        alive -= set(finals)
        rounds += 1
        tm = time.time()
        stop = done_by is not None
        for k in sorted(deltas):
            if stop:
                pipes[k].send(("stop", None))
            else:
                pipes[k].send(("merged", [d for j, d in deltas.items() if j != k]))
        merge_secs.append(round(time.time() - tm, 2))
        if stop:
            for k in sorted(deltas):
                kind, _, prog = pipes[k].recv()
                finals[k] = prog
            alive.clear()
        view = {**_hive_view(last, t0, rounds), "exchange_seconds_last": merge_secs[-5:]}
        (out / "progress.json").write_text(json.dumps(view, indent=1))
    for p in procs:
        p.join(timeout=60)
        if p.is_alive():
            p.terminate()
    summary = {
        "bodies": bodies,
        "rounds": rounds,
        "ended_by": None if done_by is None else {"body": done_by[0], "how": done_by[1]},
        "seconds": round(time.time() - t0, 1),
        "hive": _hive_view(last, t0, rounds),
        "bodies_final": {str(k): finals.get(k) for k in range(bodies)},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary


def _hive_view(last: dict[int, dict[str, Any]], t0: float, rounds: int) -> dict[str, Any]:
    maps: dict[str, int] = {}
    badges: dict[str, int] = {}
    for prog in last.values():
        for m, t in prog.get("maps", {}).items():
            maps[m] = min(maps.get(m, t), t)
        for b, t in prog.get("badges", {}).items():
            badges[b] = min(badges.get(b, t), t)
    return {
        "seconds": round(time.time() - t0, 1),
        "rounds": rounds,
        "steps_total": sum(p.get("step", 0) for p in last.values()),
        "badges": badges,
        "maps_first_step_in_any_body": dict(sorted(maps.items(), key=lambda kv: kv[1])),
        "screens_shared": max((p.get("screens", 0) for p in last.values()), default=0),
        "per_body": {
            str(k): {
                key: p.get(key)
                for key in ("step", "maps", "tiles_true", "fun_smoothed", "rss_mb", "upkeep_price")
            }
            for k, p in sorted(last.items())
        },
    }
