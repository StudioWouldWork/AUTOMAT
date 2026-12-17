"""Gap to the best possible score, from lm-eval sample logs.

Reads every samples_*.jsonl under a max-score run folder (docs/max-scores.md) and prints, per task
and filter: accuracy with a 95% Wilson interval, the gap to the benchmark's ceiling, the questions
missed, and GPU joules per stage when the run logged power.csv. Standard library only.

    uv run python scripts/maxscore_gap.py runs/maxscore/<run> --ceiling 1.0
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def read_samples(run: Path) -> dict[tuple[str, str], list[dict]]:
    """(task, filter) -> sample records, keeping the last record per doc_id."""
    out: dict[tuple[str, str], dict[int, dict]] = defaultdict(dict)
    for f in sorted(run.rglob("samples_*.jsonl")):
        task = f.stem.removeprefix("samples_").rsplit("_", 1)[0]
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            out[(task, r.get("filter", "none"))][r["doc_id"]] = r
    for f in sorted(run.glob("gate*/picks.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[(f.parent.name, "trust gate")][r["doc_id"]] = r
    return {k: [v[i] for i in sorted(v)] for k, v in out.items()}


def joules(run: Path) -> dict[str, float]:
    """GPU joules per stage, integrating power.csv between the run's stage timestamps."""
    p = run / "power.csv"
    names = [n for n in ("t0_greedy", "t0_maj8", "t0_gate", "t_end") if (run / n).exists()]
    if not p.exists() or len(names) < 2 or names[-1] != "t_end":
        return {}
    t = {n: float((run / n).read_text().strip()) for n in names}
    rows: list[tuple[float, float]] = []
    for line in p.read_text().splitlines():
        try:
            ts, w = (s.strip() for s in line.split(","))
            rows.append((datetime.strptime(ts, "%Y/%m/%d %H:%M:%S.%f").timestamp(), float(w)))
        except ValueError:
            continue
    stages = {a.removeprefix("t0_"): (t[a], t[b]) for a, b in zip(names, names[1:], strict=False)}
    out = {}
    for name, (a, b) in stages.items():
        e = 0.0
        for (t0, w0), (t1, w1) in zip(rows, rows[1:], strict=False):
            lo, hi = max(t0, a), min(t1, b)
            if hi > lo:
                e += (w0 + w1) / 2 * (hi - lo)
        out[name] = e
    return out


def report(run: Path, ceiling: float, show_misses: int) -> str:
    lines = [f"# Gap to ceiling: {run.name}", "", f"Ceiling: {ceiling:.1%}", ""]
    lines += [
        "| Task | Filter | n | Score | 95% interval | Gap to ceiling |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    misses: dict[tuple[str, str], list[dict]] = {}
    for (task, filt), recs in sorted(read_samples(run).items()):
        n = len(recs)
        k = sum(1 for r in recs if r.get("exact_match", 0) >= 1)
        lo, hi = wilson(k, n)
        score, gap = f"{k / n:.1%}", f"{ceiling - k / n:+.1%}"
        lines.append(f"| {task} | {filt} | {n} | {score} | {lo:.1%} to {hi:.1%} | {gap} |")
        misses[(task, filt)] = [r for r in recs if r.get("exact_match", 0) < 1]
    e = joules(run)
    if e:
        lines += ["", "GPU energy: " + ", ".join(f"{s} {j / 1000:.1f} kJ" for s, j in e.items())]
    for (task, filt), rs in misses.items():
        if not rs:
            continue
        lines += ["", f"## Missed: {task} / {filt} ({len(rs)})", ""]
        for r in rs[:show_misses]:
            got = r.get("filtered_resps")
            lines.append(
                f"- doc {r['doc_id']}: target {str(r.get('target'))[-40:]!r}, got {str(got)[:80]!r}"
            )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Gap to the best possible score, from lm-eval sample logs."
    )
    ap.add_argument("run", type=Path)
    ap.add_argument(
        "--ceiling", type=float, default=1.0, help="best possible score, after label noise"
    )
    ap.add_argument("--show-misses", type=int, default=50)
    a = ap.parse_args()
    print(report(a.run, a.ceiling, a.show_misses))


if __name__ == "__main__":
    main()
