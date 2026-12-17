"""The mixer bench: ask a pool of models, grade against ground truth, mix, keep or drop, report.

    runs/<UTC time>-<name>/
      config.yaml        the config as run
      manifest.json      git commit, machine, versions
      replies.jsonl      every model reply and its grade (no keys, no images)
      steps.<pool>.jsonl what each task taught each pool's mixer
      summary.json, summary.md, curves.png

Several pools can share one run. Each (model, task) pair is asked at most once per run and the
reply is shared, so a text-only pool and a vision pool are compared on the same answers, and the
real spend is the union of what the pools asked for. Each pool is charged only for its own calls.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import random
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from automat import __version__
from automat.bench.run import RunFolder, _git_commit
from automat.mixer.mix import Mixer, MixerConfig, Step, Vote
from automat.mixer.models import Predictor, Reply, build
from automat.mixer.tasks import Task, coding_tasks, grade, vision_tasks


@dataclass
class PoolSpec:
    name: str
    predictors: list[str]  # predictor names (model name + "@view"); "*" means all
    mixer: dict[str, Any] = field(default_factory=dict)  # MixerConfig overrides


@dataclass
class MixerRunConfig:
    name: str
    models: list[dict[str, Any]]
    pools: list[PoolSpec]
    code: bool = True
    vision: int = 20
    passes: int = 1
    seed: int = 0
    runs_dir: Path = Path("runs")
    cache: Path | None = None  # reply cache shared across runs; real backends only
    max_usd: float = 1.0  # hard stop for real spend in one run (shadow prices don't count)

    @classmethod
    def load(cls, path: str | Path) -> MixerRunConfig:
        path = Path(path)
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        raw["pools"] = [
            PoolSpec(**p) for p in raw.get("pools", [{"name": "all", "predictors": ["*"]}])
        ]
        for k in ("runs_dir", "cache"):
            if raw.get(k) is not None:
                raw[k] = (path.parent / raw[k]).resolve()
        return cls(**raw)


def make_tasks(cfg: MixerRunConfig) -> list[Task]:
    tasks = (coding_tasks() if cfg.code else []) + vision_tasks(cfg.vision, cfg.seed)
    out: list[Task] = []
    rng = random.Random(cfg.seed)
    for _ in range(cfg.passes):
        batch = tasks[:]
        rng.shuffle(batch)
        out += batch
    return out


def _task_hash(t: Task) -> str:
    h = hashlib.sha256((t.prompt + (t.image_prompt or "")).encode())
    if t.png:
        h.update(t.png)
    return h.hexdigest()[:12]


class ReplyCache:
    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.data: dict[str, dict[str, Any]] = {}
        if path and path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.data[row["key"]] = row

    @staticmethod
    def key(p: Predictor, t: Task) -> str:
        return f"{p.name}|{getattr(p, 'model', 'sim')}|{t.id}|{_task_hash(t)}"

    def get(self, p: Predictor, t: Task) -> Reply | None:
        row = self.data.get(self.key(p, t))
        return Reply(**row["reply"]) if row else None

    def put(self, p: Predictor, t: Task, r: Reply) -> None:
        if self.path is None or r.error or r.graded is not None:
            return
        row = {"key": self.key(p, t), "reply": asdict(r)}
        self.data[row["key"]] = row
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


def _eligible(p: Predictor, t: Task) -> bool:
    return p.view == "text" or t.png is not None


def run_mixer(cfg: MixerRunConfig) -> Path:
    preds: dict[str, Predictor] = {}
    for spec in cfg.models:
        for p in build(spec, cfg.seed):
            preds[p.name] = p
    pools: dict[str, tuple[PoolSpec, Mixer]] = {}
    known = {f.name for f in fields(MixerConfig)}
    for ps in cfg.pools:
        names = list(preds) if ps.predictors == ["*"] else ps.predictors
        missing = [n for n in names if n not in preds]
        if missing:
            raise ValueError(f"pool {ps.name}: unknown predictors {missing}; have {list(preds)}")
        bad = set(ps.mixer) - known
        if bad:
            raise ValueError(f"pool {ps.name}: unknown mixer settings {sorted(bad)}")
        ps.predictors = names
        pools[ps.name] = (ps, Mixer(names, MixerConfig(seed=cfg.seed, **ps.mixer)))

    run = RunFolder.create(cfg.runs_dir, cfg.name)
    cfg_dump = {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()}
    (run.path / "config.yaml").write_text(yaml.safe_dump(cfg_dump, sort_keys=False))
    (run.path / "manifest.json").write_text(
        json.dumps(
            {
                "git": _git_commit(),
                "machine": platform.node(),
                "python": platform.python_version(),
                "automat": __version__,
            },
            indent=2,
        )
    )
    cache = ReplyCache(cfg.cache)
    tasks = make_tasks(cfg)
    spent = 0.0
    steps: dict[str, list[Step]] = {n: [] for n in pools}
    replies_f = (run.path / "replies.jsonl").open("w", encoding="utf-8")
    stopped: str | None = None
    try:
        for i, task in enumerate(tasks):
            plans: dict[str, tuple[list[str], list[str]]] = {}
            for name, (ps, mixer) in pools.items():
                avail = [n for n in ps.predictors if _eligible(preds[n], task)]
                plans[name] = mixer.plan(avail)
            wanted = sorted({n for k, pr in plans.values() for n in k + pr})
            if any(cache.get(preds[n], task) is None for n in wanted) and spent >= cfg.max_usd:
                stopped = f"spend cap {cfg.max_usd} USD reached before task {i}"
                break
            votes: dict[str, Vote] = {}
            quota = False
            for n in wanted:
                p = preds[n]
                if hasattr(p, "clock"):
                    p.clock = i  # type: ignore[attr-defined]
                r = cache.get(p, task)
                fresh = r is None
                if r is None:
                    r = p.ask(task)
                    cache.put(p, task, r)
                    spent += r.cost_usd
                replies_f.write(
                    json.dumps(
                        {
                            "i": i,
                            "task": task.id,
                            "predictor": n,
                            "cost_usd": r.cost_usd,
                            "shadow_usd": r.shadow_usd,
                            "tokens": [r.prompt_tokens, r.completion_tokens],
                            "latency_s": round(r.latency_s, 3),
                            "cached": not fresh,
                            "error": r.error,
                            "text": r.text[:4000],
                        }
                    )
                    + "\n"
                )
                if r.error:  # a failed call teaches nothing about the model's answers
                    quota = quota or "HTTP 429" in r.error
                    continue
                key, ok = r.graded if r.graded is not None else grade(task, r.text)
                votes[n] = Vote(n, key, ok, r.cost_usd + r.shadow_usd, task.kind)
            if quota:
                stopped = f"rate limit or daily quota hit at task {i}; cached replies are kept"
                break
            for name, (_, mixer) in pools.items():
                kept, probed = plans[name]
                vs = [votes[n] for n in kept + probed if n in votes]
                steps[name].append(mixer.observe(task.id, vs, task.space, probed))
    finally:
        replies_f.close()

    for name, ss in steps.items():
        with (run.path / f"steps.{name}.jsonl").open("w", encoding="utf-8") as f:
            for s in ss:
                f.write(json.dumps(asdict(s)) + "\n")
    summary = summarize(pools, steps, tasks, spent)
    summary["stopped"] = stopped
    (run.path / "summary.json").write_text(json.dumps(summary, indent=2))
    (run.path / "summary.md").write_text(summary_md(summary))
    plot(steps, run.path / "curves.png")
    return run.path


def _per_usd(bits: float, usd: float) -> float | None:
    return bits / usd if usd > 0 else None


def summarize(
    pools: dict[str, tuple[PoolSpec, Mixer]],
    steps: dict[str, list[Step]],
    tasks: list[Task],
    spent: float,
) -> dict[str, Any]:
    kinds = {t.id: t.kind for t in tasks}
    out: dict[str, Any] = {"tasks": len(tasks), "real_spend_usd": spent, "pools": {}}
    for name, (_, mixer) in pools.items():
        ss = steps[name]
        cost = sum(s.cost_usd for s in ss)
        gained = sum(s.prior_bits - s.surprise for s in ss)  # what the pool told us about truths
        learned = sum(s.surprise_naive - s.surprise for s in ss)  # what learning added
        calls = sum(len(s.called) + len(s.probed) for s in ss)
        by_kind: dict[str, dict[str, float]] = {}
        for k in sorted(set(kinds.values())):
            ks = [s for s in ss if kinds[s.task] == k]
            if ks:
                c = sum(s.cost_usd for s in ks)
                b = sum(s.prior_bits - s.surprise for s in ks)
                by_kind[k] = {
                    "tasks": len(ks),
                    "accuracy": sum(s.answer_correct for s in ks) / len(ks),
                    "bits": b,
                    "usd": c,
                    "bits_per_usd": _per_usd(b, c) or math.inf,
                    "bits_per_call": b / max(1, sum(len(s.called) + len(s.probed) for s in ks)),
                    "mean_surprise": sum(s.surprise for s in ks) / len(ks),
                }
        half = ss[len(ss) // 2 :]
        models = {}
        for p, st in mixer.stats.items():
            models[p] = {
                "calls": st.calls,
                "accuracy": st.correct / st.calls if st.calls else None,
                "mean_surprise": st.surprise_sum / st.calls if st.calls else None,
                "saved_bits": st.saved_bits,
                "usd": st.spent_usd,
                "saved_bits_per_usd": _per_usd(st.saved_bits, st.spent_usd),
                "saved_bits_per_call": st.saved_bits / st.calls if st.calls else None,
                "kept": st.kept,
                "drops": st.drops,
                "rejoins": st.rejoins,
                "history": st.history,
            }
        out["pools"][name] = {
            "tasks": len(ss),
            "calls": calls,
            "usd": cost,
            "accuracy": sum(s.answer_correct for s in ss) / max(1, len(ss)),
            "bits_gained": gained,
            "bits_learned": learned,
            "bits_per_usd": _per_usd(gained, cost),
            "bits_per_call": gained / max(1, calls),
            "mean_surprise_second_half": sum(s.surprise for s in half) / max(1, len(half)),
            "by_kind": by_kind,
            "models": models,
        }
    return out


def _f(x: Any, nd: int = 2) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return "inf" if math.isinf(x) else f"{x:,.{nd}f}"
    return str(x)


def summary_md(s: dict[str, Any]) -> str:
    lines = [f"# Mixer run: {s['tasks']} tasks, real spend ${s['real_spend_usd']:.4f}", ""]
    if s.get("stopped"):
        lines += [f"Stopped early: {s['stopped']}.", ""]
    lines += ["USD columns include shadow prices for free calls; real spend is the line above.", ""]
    lines += [
        "| Pool | Calls | USD | Accuracy | Bits gained | Bits learned | Bits/USD | Bits/call |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for n, p in s["pools"].items():
        lines.append(
            f"| {n} | {p['calls']} | {p['usd']:.4f} | {p['accuracy']:.2f}"
            f" | {_f(p['bits_gained'], 1)}"
            f" | {_f(p['bits_learned'], 1)} | {_f(p['bits_per_usd'], 0)}"
            f" | {_f(p['bits_per_call'])} |"
        )
    for n, p in s["pools"].items():
        lines += [
            "",
            f"## {n}",
            "",
            "| Task kind | Tasks | Accuracy | Bits | USD | Bits/USD | Bits/call |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for k, v in p["by_kind"].items():
            lines.append(
                f"| {k} | {v['tasks']} | {v['accuracy']:.2f} | {_f(v['bits'], 1)} | {v['usd']:.4f}"
                f" | {_f(v['bits_per_usd'], 0)} | {_f(v['bits_per_call'])} |"
            )
        lines += [
            "",
            "| Model | Calls | Accuracy | Saved bits | USD | Saved bits/USD | Kept |"
            " Drops/rejoins |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for m, v in p["models"].items():
            lines.append(
                f"| {m} | {v['calls']} | {_f(v['accuracy'])} | {_f(v['saved_bits'], 1)}"
                f" | {v['usd']:.4f} | {_f(v['saved_bits_per_usd'], 0)} | {v['kept']}"
                f" | {v['drops']}/{v['rejoins']} |"
            )
    return "\n".join(lines) + "\n"


def plot(steps: dict[str, list[Step]], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    for name, ss in steps.items():
        cb, cu = 0.0, 0.0
        xs, ys = [], []
        for s in ss:
            cb += s.prior_bits - s.surprise
            cu += s.cost_usd
            xs.append(cu)
            ys.append(cb)
        a.plot(xs, ys, label=name)
        # surprise as a share of the prior, so 16-bit code tasks and 4-bit grids share an axis;
        # tasks the pool could not answer at all (no eligible model) are left out
        pts = [(s.index, s.surprise / s.prior_bits) for s in ss if s.called or s.probed]
        w = 15
        sm = [
            sum(v for _, v in pts[max(0, i - w + 1) : i + 1]) / min(w, i + 1)
            for i in range(len(pts))
        ]
        b.plot([i for i, _ in pts], sm, label=name)
    a.set_xlabel("USD spent (with shadow prices)")
    a.set_ylabel("bits gained (cumulative)")
    a.set_title("Bits per dollar")
    b.set_xlabel("task")
    b.set_ylabel("mixer surprise / prior (15-task mean)")
    b.set_title("Learning curve")
    a.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
